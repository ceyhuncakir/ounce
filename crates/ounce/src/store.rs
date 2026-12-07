//! Finding a store on disk and reading the runs inside it.
//!
//! ```text
//! .ounce/
//!   runs/<run id>/
//!     meta.json        identity, config, status
//!     summary.json     digest of the metrics, heartbeat
//!     metrics.jsonl    scalar metrics
//!     system.jsonl     CPU, memory and GPU samples
//!     events.jsonl     events
//!     tensors.jsonl    weight and gradient statistics
//!     artifacts.jsonl  artifact versions
//!     output.jsonl     what the program printed
//!     code.diff        uncommitted changes when the run started
//!     requirements.txt installed packages
//!     stop.json        a request to stop, left by `ounce stop`
//!   objects/<aa>/<sha256>   artifact contents, stored once per distinct file
//!   mirror.json        present in a copy of a store from another machine
//! ```

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::meta::{META_FILE, RunMeta, Status, StopRequest};
use crate::record::{ArtifactRecord, EventRecord, OutputRecord, Scalars, TensorRecord, read_jsonl};
use crate::summary::{METRICS_FILE, Summary};
use crate::util::{hostname, now, pid_alive, valid_ident, write_atomic};

/// Name of the directory a store lives in when it is found by walking up
/// from the working directory.
pub const STORE_DIR: &str = ".ounce";
/// Environment variable that names the store directory explicitly.
pub const ENV_DIR: &str = "OUNCE_DIR";

pub(crate) const SYSTEM_FILE: &str = "system.jsonl";
pub(crate) const EVENTS_FILE: &str = "events.jsonl";
pub(crate) const TENSORS_FILE: &str = "tensors.jsonl";
pub(crate) const ARTIFACTS_FILE: &str = "artifacts.jsonl";
pub(crate) const OUTPUT_FILE: &str = "output.jsonl";
pub(crate) const DIFF_FILE: &str = "code.diff";
pub(crate) const PACKAGES_FILE: &str = "requirements.txt";
pub(crate) const STOP_FILE: &str = "stop.json";
const MIRROR_FILE: &str = "mirror.json";

/// A "running" run whose process has not written for this long is taken to
/// have crashed. The writer proves it is alive every few seconds.
pub const STALE_AFTER_SECS: f64 = 30.0;

/// A directory of runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    root: PathBuf,
}

/// Marks a store as a copy of one that lives elsewhere, brought up to date
/// by `ounce sync`. A copy cannot know what happened after its last sync, so
/// its runs are judged as of that moment, and nothing should be written to
/// it by hand.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Mirror {
    /// Where the original is: `host:path`, or a path.
    pub source: String,
    /// When the copy was last brought up to date (Unix seconds).
    pub synced: f64,
}

/// What [`Store::gc`] removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    /// Files deleted.
    pub objects: u64,
    /// Bytes freed.
    pub bytes: u64,
}

impl Store {
    /// A store rooted at `root`, whether or not anything exists there yet.
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The store's directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Where the runs are, one directory each.
    pub fn runs_dir(&self) -> PathBuf {
        self.root.join("runs")
    }

    /// Where artifact contents are kept.
    pub fn objects_dir(&self) -> PathBuf {
        self.root.join("objects")
    }

    /// Where the contents of a file with this hash live.
    pub fn object_path(&self, sha256: &str) -> PathBuf {
        let (prefix, _) = sha256.split_at(sha256.len().min(2));
        self.objects_dir().join(prefix).join(sha256)
    }

    /// Whether a store has been created here.
    pub fn exists(&self) -> bool {
        self.runs_dir().is_dir()
    }

    /// What this store is a copy of, if it is one.
    pub fn mirror(&self) -> Option<Mirror> {
        let bytes = fs::read(self.root.join(MIRROR_FILE)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Mark this store as a copy, or record a fresh sync.
    ///
    /// # Errors
    ///
    /// Fails when the marker cannot be written.
    pub fn set_mirror(&self, mirror: &Mirror) -> Result<()> {
        let path = self.root.join(MIRROR_FILE);
        let bytes = serde_json::to_vec(mirror).map_err(|e| Error::json(&path, e))?;
        write_atomic(&path, &bytes).map_err(|e| Error::io(&path, e))
    }

    /// Create the directories of a store if they are missing.
    ///
    /// # Errors
    ///
    /// Fails when a directory cannot be created.
    pub fn create(root: impl Into<PathBuf>) -> Result<Self> {
        let store = Self::at(root);
        for dir in [store.runs_dir(), store.objects_dir()] {
            fs::create_dir_all(&dir).map_err(|e| Error::io(&dir, e))?;
        }
        // Runs and checkpoints rarely belong in version control; keep the
        // store out of `git status` unless the user decides otherwise.
        let ignore = store.root.join(".gitignore");
        if !ignore.exists() {
            let _ = fs::write(
                &ignore,
                "# created by ounce; delete to track runs in git\n*\n",
            );
        }
        Ok(store)
    }

    /// The nearest `.ounce` directory in `start` or one of its parents.
    pub fn find_from(start: &Path) -> Option<Self> {
        start
            .ancestors()
            .map(|dir| Self::at(dir.join(STORE_DIR)))
            .find(Self::exists)
    }

    /// Locate an existing store for reading: `explicit`, else `$OUNCE_DIR`,
    /// else the nearest `.ounce` above the working directory.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::NoStore`] when there is none, and with
    /// [`Error::Invalid`] when the directory given, or named by `$OUNCE_DIR`,
    /// is not a store.
    pub fn find(explicit: Option<&Path>) -> Result<Self> {
        if let Some(dir) = explicit.map(Path::to_path_buf).or_else(env_dir) {
            let store = Self::at(&dir);
            return if store.exists() {
                Ok(store)
            } else {
                Err(Error::invalid(format!(
                    "{} is not an ounce store (no runs/ directory inside)",
                    dir.display()
                )))
            };
        }
        let cwd = std::env::current_dir().map_err(|e| Error::io(".", e))?;
        Self::find_from(&cwd).ok_or(Error::NoStore { searched: cwd })
    }

    /// Locate the store a new run should go to, creating it when needed:
    /// `explicit`, else `$OUNCE_DIR`, else the nearest existing `.ounce`
    /// above the working directory, else a new `.ounce` right here.
    ///
    /// # Errors
    ///
    /// Fails when the store cannot be created.
    pub fn find_or_create(explicit: Option<&Path>) -> Result<Self> {
        if let Some(dir) = explicit.map(Path::to_path_buf).or_else(env_dir) {
            return Self::create(dir);
        }
        let cwd = std::env::current_dir().map_err(|e| Error::io(".", e))?;
        match Self::find_from(&cwd) {
            Some(store) => Self::create(store.root),
            None => Self::create(cwd.join(STORE_DIR)),
        }
    }

    /// Every readable run, newest first.
    ///
    /// # Errors
    ///
    /// Fails when the runs directory cannot be listed. A run whose metadata
    /// cannot be read is left out, not reported.
    pub fn runs(&self) -> Result<Vec<RunInfo>> {
        let dir = self.runs_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(Error::io(&dir, e)),
        };
        let as_of = self.mirror().map(|m| m.synced);
        let mut runs: Vec<RunInfo> = entries
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            // A directory without readable metadata is a run being created
            // this instant, or debris; either way not something to list.
            .filter_map(|path| RunInfo::load(&path).ok())
            .map(|run| RunInfo { as_of, ..run })
            .collect();
        runs.sort_by(|a, b| {
            b.meta
                .created
                .total_cmp(&a.meta.created)
                .then_with(|| a.meta.id.cmp(&b.meta.id))
        });
        Ok(runs)
    }

    /// Number of run directories, without reading them.
    pub(crate) fn run_count(&self) -> usize {
        fs::read_dir(self.runs_dir()).map_or(0, |entries| {
            entries.filter_map(std::result::Result::ok).count()
        })
    }

    /// The run with exactly this id.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::RunNotFound`] when there is no such run, and when
    /// the run's files cannot be read.
    pub fn run(&self, id: &str) -> Result<RunInfo> {
        if !valid_ident(id) {
            return Err(Error::RunNotFound(id.to_owned()));
        }
        let dir = self.runs_dir().join(id);
        if !dir.join(META_FILE).is_file() {
            return Err(Error::RunNotFound(id.to_owned()));
        }
        let as_of = self.mirror().map(|m| m.synced);
        Ok(RunInfo {
            as_of,
            ..RunInfo::load(&dir)?
        })
    }

    /// Find one run by a human-friendly reference. See [`pick`].
    ///
    /// # Errors
    ///
    /// Fails with [`Error::RunNotFound`] when nothing matches and with
    /// [`Error::AmbiguousRun`] when several runs do.
    pub fn resolve(&self, reference: &str) -> Result<RunInfo> {
        let mut runs = self.runs()?;
        let index = pick(&runs, reference)?;
        Ok(runs.swap_remove(index))
    }

    /// Delete a run's directory. Artifact contents stay until [`Store::gc`].
    ///
    /// # Errors
    ///
    /// Fails when there is no such run, or its directory cannot be deleted.
    pub fn remove(&self, id: &str) -> Result<()> {
        let run = self.run(id)?;
        fs::remove_dir_all(&run.dir).map_err(|e| Error::io(&run.dir, e))
    }

    /// Delete artifact contents that no run refers to any more.
    ///
    /// Objects younger than `grace` are kept: a run may be in the middle of
    /// attaching them.
    ///
    /// # Errors
    ///
    /// Fails when the runs or the objects cannot be read, or an object cannot
    /// be deleted.
    pub fn gc(&self, grace: Duration) -> Result<GcReport> {
        let mut referenced: HashSet<String> = HashSet::new();
        for run in self.runs()? {
            for artifact in run.artifacts()? {
                if artifact.stored {
                    referenced.extend(artifact.files.into_iter().map(|f| f.sha256));
                }
            }
        }
        let mut report = GcReport::default();
        let objects = self.objects_dir();
        let shards = match fs::read_dir(&objects) {
            Ok(shards) => shards,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(report),
            Err(e) => return Err(Error::io(&objects, e)),
        };
        let cutoff = SystemTime::now().checked_sub(grace);
        let old_enough = |meta: &fs::Metadata| match (meta.modified(), cutoff) {
            (Ok(modified), Some(cutoff)) => modified <= cutoff,
            _ => false,
        };
        for shard in shards.filter_map(std::result::Result::ok) {
            let shard_path = shard.path();
            let Ok(meta) = shard.metadata() else { continue };
            if !meta.is_dir() {
                // Leftover of an interrupted copy.
                if old_enough(&meta) && fs::remove_file(&shard_path).is_ok() {
                    report.objects += 1;
                    report.bytes += meta.len();
                }
                continue;
            }
            let Ok(files) = fs::read_dir(&shard_path) else {
                continue;
            };
            for file in files.filter_map(std::result::Result::ok) {
                let name = file.file_name().to_string_lossy().into_owned();
                let Ok(meta) = file.metadata() else { continue };
                if referenced.contains(&name) || !old_enough(&meta) {
                    continue;
                }
                if fs::remove_file(file.path()).is_ok() {
                    report.objects += 1;
                    report.bytes += meta.len();
                }
            }
            // Fails, harmlessly, while the shard still holds objects.
            let _ = fs::remove_dir(&shard_path);
        }
        Ok(report)
    }
}

fn env_dir() -> Option<PathBuf> {
    std::env::var_os(ENV_DIR)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Choose one run out of `runs` (which must be newest first).
///
/// In order of precedence a reference can be:
/// `latest`, `@` or `@N` (the N-th newest, `@0` being the newest); a full
/// run id; a run name; a unique prefix of an id; a unique prefix of a name.
///
/// # Errors
///
/// Fails with [`Error::RunNotFound`] when nothing matches and with
/// [`Error::AmbiguousRun`] when a prefix matches several runs.
pub fn pick(runs: &[RunInfo], reference: &str) -> Result<usize> {
    let reference = reference.trim();
    let not_found = || Error::RunNotFound(reference.to_owned());

    let nth = match reference {
        "latest" | "@" => Some(0),
        _ => reference
            .strip_prefix('@')
            .and_then(|n| n.parse::<usize>().ok()),
    };
    if let Some(n) = nth {
        return if n < runs.len() {
            Ok(n)
        } else {
            Err(not_found())
        };
    }
    if reference.is_empty() {
        return Err(not_found());
    }

    let unique = |matches: Vec<usize>| -> Option<Result<usize>> {
        match matches.as_slice() {
            [] => None,
            [one] => Some(Ok(*one)),
            many => Some(Err(Error::AmbiguousRun {
                reference: reference.to_owned(),
                candidates: many
                    .iter()
                    .map(|&i| format!("{} ({})", runs[i].meta.id, runs[i].meta.name))
                    .collect(),
            })),
        }
    };
    let matching = |pred: &dyn Fn(&RunInfo) -> bool| -> Vec<usize> {
        runs.iter()
            .enumerate()
            .filter(|(_, r)| pred(r))
            .map(|(i, _)| i)
            .collect()
    };

    let rules: [&dyn Fn(&RunInfo) -> bool; 4] = [
        &|r| r.meta.id == reference,
        &|r| r.meta.name == reference,
        &|r| r.meta.id.starts_with(reference),
        &|r| r.meta.name.starts_with(reference),
    ];
    for rule in rules {
        if let Some(result) = unique(matching(rule)) {
            return result;
        }
    }
    Err(not_found())
}

/// A run as found on disk: its metadata and metric digest, plus access to
/// everything else it recorded.
#[derive(Clone, Debug)]
pub struct RunInfo {
    /// The run's directory.
    pub dir: PathBuf,
    /// The contents of its `meta.json`.
    pub meta: RunMeta,
    /// The digest of its metrics.
    pub summary: Summary,
    /// In a copy of a store from elsewhere: when it was last synced. The
    /// run is judged as of then, since nothing later is known about it.
    pub as_of: Option<f64>,
}

impl RunInfo {
    /// Read the run in `dir`.
    ///
    /// # Errors
    ///
    /// Fails when its metadata or its metrics cannot be read.
    pub fn load(dir: &Path) -> Result<Self> {
        let meta = RunMeta::load(dir)?;
        let summary = Summary::load(dir).map_err(|e| Error::io(dir, e))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            meta,
            summary,
            as_of: None,
        })
    }

    /// The run's id.
    pub fn id(&self) -> &str {
        &self.meta.id
    }

    /// The run's name.
    pub fn name(&self) -> &str {
        &self.meta.name
    }

    /// The run's status right now. Differs from the stored status in one
    /// case: a run recorded as running whose process is gone is `Crashed`.
    pub fn status(&self) -> Status {
        self.status_at(now())
    }

    /// The status as judged at `now` (Unix seconds). See [`RunInfo::status`].
    pub fn status_at(&self, now: f64) -> Status {
        if self.meta.status != Status::Running {
            return self.meta.status;
        }
        // Only the original can ask the operating system about the process.
        let same_host = !self.meta.host.is_empty() && self.meta.host == hostname();
        if self.as_of.is_none() && same_host && !pid_alive(self.meta.pid) {
            return Status::Crashed;
        }
        if self.clock(now) - self.last_sign_of_life() > STALE_AFTER_SECS {
            return Status::Crashed;
        }
        Status::Running
    }

    /// The latest moment anything is known about this run: now, or the last
    /// sync of a copy.
    fn clock(&self, now: f64) -> f64 {
        self.as_of.map_or(now, |synced| synced.min(now))
    }

    fn last_sign_of_life(&self) -> f64 {
        self.summary.heartbeat.max(self.meta.started)
    }

    /// Seconds the run has spent working, across resumes.
    pub fn runtime(&self) -> f64 {
        self.runtime_at(now())
    }

    /// Seconds spent working as of `now` (Unix seconds). See
    /// [`RunInfo::runtime`].
    pub fn runtime_at(&self, now: f64) -> f64 {
        let current = match self.status_at(now) {
            Status::Running => self.clock(now) - self.meta.started,
            Status::Crashed => self.last_sign_of_life() - self.meta.started,
            // `runtime` already includes the final stretch.
            _ => 0.0,
        };
        self.meta.runtime + current.max(0.0)
    }

    /// How much of the run is done, from 0 to 1, when it said how many
    /// steps it means to take.
    pub fn progress(&self) -> Option<f64> {
        let total = self.meta.total_steps.filter(|total| *total > 0)?;
        let done = self.summary.step.map_or(0, |step| step.saturating_add(1));
        Some((done as f64 / total as f64).min(1.0))
    }

    /// Steps per second: lately while the run is going, over the whole
    /// stretch once it has ended.
    pub fn rate_at(&self, now: f64) -> Option<f64> {
        if self.status_at(now) == Status::Running {
            self.summary.pace.recent()
        } else {
            self.summary.pace.overall()
        }
    }

    /// Seconds until a running run reaches its last step, at the speed it
    /// has been going lately.
    pub fn eta_at(&self, now: f64) -> Option<f64> {
        if self.status_at(now) != Status::Running {
            return None;
        }
        let total = self.meta.total_steps?;
        let done = self.summary.step.map_or(0, |step| step.saturating_add(1));
        let rate = self.summary.pace.recent()?;
        let since_last = self
            .summary
            .pace
            .last
            .map_or(0.0, |mark| self.clock(now) - mark.0);
        Some((total.saturating_sub(done) as f64 / rate - since_last.max(0.0)).max(0.0))
    }

    /// When the run stopped, or last showed activity if it is still going.
    pub fn last_activity(&self) -> f64 {
        self.meta.ended.unwrap_or_else(|| self.last_sign_of_life())
    }

    /// Step of the most recent log call, if there was one.
    pub fn last_step(&self) -> Option<u64> {
        self.summary.step
    }

    /// The file holding the scalar metrics.
    pub fn metrics_path(&self) -> PathBuf {
        self.dir.join(METRICS_FILE)
    }

    /// The file holding CPU, memory and GPU samples.
    pub fn system_path(&self) -> PathBuf {
        self.dir.join(SYSTEM_FILE)
    }

    /// The file holding the events.
    pub fn events_path(&self) -> PathBuf {
        self.dir.join(EVENTS_FILE)
    }

    /// The file holding weight and gradient statistics.
    pub fn tensors_path(&self) -> PathBuf {
        self.dir.join(TENSORS_FILE)
    }

    /// The file listing artifact versions.
    pub fn artifacts_path(&self) -> PathBuf {
        self.dir.join(ARTIFACTS_FILE)
    }

    /// The file holding what the program printed.
    pub fn output_path(&self) -> PathBuf {
        self.dir.join(OUTPUT_FILE)
    }

    /// The uncommitted changes the run was started with, as a patch. Only
    /// there when [`crate::GitInfo::patch`] says so.
    pub fn diff_path(&self) -> PathBuf {
        self.dir.join(DIFF_FILE)
    }

    /// The packages that were installed, one `name==version` per line.
    pub fn packages_path(&self) -> PathBuf {
        self.dir.join(PACKAGES_FILE)
    }

    /// A request for the run to stop, if one was made.
    pub fn stop_request(&self) -> Option<StopRequest> {
        let bytes = fs::read(self.dir.join(STOP_FILE)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Ask the run to stop. The run notices within a second or two, and
    /// stops when its program next asks [`crate::Run::should_stop`].
    ///
    /// # Errors
    ///
    /// Fails when the request cannot be written into the run's directory.
    pub fn request_stop(&self, reason: &str) -> Result<()> {
        let path = self.dir.join(STOP_FILE);
        let request = StopRequest {
            t: now(),
            reason: reason.to_owned(),
        };
        let bytes = serde_json::to_vec(&request).map_err(|e| Error::json(&path, e))?;
        write_atomic(&path, &bytes).map_err(|e| Error::io(&path, e))
    }

    /// The full history of every scalar metric.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn scalars(&self) -> Result<Scalars> {
        let path = self.metrics_path();
        Scalars::load(&path).map_err(|e| Error::io(path, e))
    }

    /// CPU, memory and GPU samples, in the same shape as the metrics.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn system(&self) -> Result<Scalars> {
        let path = self.system_path();
        Scalars::load(&path).map_err(|e| Error::io(path, e))
    }

    /// Every event the run recorded, oldest first.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn events(&self) -> Result<Vec<EventRecord>> {
        let path = self.events_path();
        read_jsonl(&path).map_err(|e| Error::io(path, e))
    }

    /// Every weight and gradient snapshot, oldest first.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn tensors(&self) -> Result<Vec<TensorRecord>> {
        let path = self.tensors_path();
        read_jsonl(&path).map_err(|e| Error::io(path, e))
    }

    /// Every artifact version the run attached, oldest first.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn artifacts(&self) -> Result<Vec<ArtifactRecord>> {
        let path = self.artifacts_path();
        read_jsonl(&path).map_err(|e| Error::io(path, e))
    }

    /// What the program printed, line by line.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn output(&self) -> Result<Vec<OutputRecord>> {
        let path = self.output_path();
        read_jsonl(&path).map_err(|e| Error::io(path, e))
    }
}
