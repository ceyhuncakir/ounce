//! Writing a run.
//!
//! Logging is a hand-off: [`Run::log`] stamps the values and passes them to a
//! background thread, which owns every file of the run. The training loop
//! never waits for the disk unless it logs faster than the disk can follow.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Map, Value};

use crate::artifact::{ArtifactOptions, ingest};
use crate::error::{Error, Result};
use crate::meta::{FORMAT_VERSION, GitInfo, RunMeta, Status, update_meta};
use crate::names;
use crate::record::{ArtifactRecord, EventRecord, Level, TensorRecord, write_scalar_line};
use crate::store::{ARTIFACTS_FILE, EVENTS_FILE, RunInfo, SYSTEM_FILE, Store, TENSORS_FILE};
use crate::summary::{METRICS_FILE, SUMMARY_FILE, Summary};
use crate::system::Sampler;
use crate::tensor::{DEFAULT_BINS, TensorStats};
use crate::util::{hostname, now, random_id, valid_ident, write_atomic};

/// Messages waiting for the writer. When the queue is full, logging blocks
/// until the writer catches up instead of growing without bound.
const QUEUE_CAPACITY: usize = 8192;

type MetaChange = Box<dyn FnOnce(&mut RunMeta) + Send>;

pub(crate) enum Msg {
    Scalars {
        step: u64,
        t: f64,
        values: Vec<(String, f64)>,
    },
    System {
        step: u64,
        t: f64,
        values: Vec<(String, f64)>,
    },
    Event(EventRecord),
    Tensor(Box<TensorRecord>),
    Artifact(Box<ArtifactRecord>),
    Meta(MetaChange),
    Flush(SyncSender<()>),
    Finish {
        status: Status,
        error: Option<String>,
        ack: SyncSender<()>,
    },
}

/// Telling a process apart from the children it forks.
///
/// A forked child inherits every handle but none of the threads, so a run's
/// writer does not exist there. Each handle remembers the fork generation it
/// was created in; in a child the generation has moved on and the handle
/// goes quiet, instead of filling a queue nobody will ever drain.
#[cfg(unix)]
mod fork {
    use std::sync::Once;
    use std::sync::atomic::{AtomicU32, Ordering};

    static GENERATION: AtomicU32 = AtomicU32::new(0);
    static REGISTER: Once = Once::new();

    extern "C" fn in_child() {
        GENERATION.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn generation() -> u32 {
        REGISTER.call_once(|| {
            // SAFETY: the handler only bumps an atomic, which is allowed in
            // the restricted context right after a fork.
            unsafe {
                libc::pthread_atfork(None, None, Some(in_child));
            }
        });
        GENERATION.load(Ordering::Relaxed)
    }
}

#[cfg(not(unix))]
mod fork {
    pub(super) fn generation() -> u32 {
        0
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic elsewhere must not stop a run from being closed properly.
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------------------
// Starting a run
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Resume {
    No,
    Reference(String),
    IfExists,
}

/// Settings for a new run. Create one with [`init`], adjust it, then call
/// [`Init::start`].
///
/// ```no_run
/// let run = ounce::init("mnist")
///     .config(serde_json::json!({"lr": 1e-3, "batch_size": 64}))
///     .tag("baseline")
///     .start()?;
/// for step in 0..1000 {
///     let loss = 1.0 / (step as f64 + 1.0);
///     run.log([("train/loss", loss)]);
/// }
/// run.finish()?;
/// # Ok::<(), ounce::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Init {
    project: Option<String>,
    store: Option<PathBuf>,
    name: Option<String>,
    id: Option<String>,
    resume: Resume,
    config: Map<String, Value>,
    tags: Vec<String>,
    notes: Option<String>,
    command: Option<Vec<String>>,
    env: Map<String, Value>,
    capture_git: bool,
    system_interval: Option<Duration>,
    flush_interval: Duration,
    heartbeat_interval: Duration,
    problem: Option<String>,
}

/// Begin describing a run in `project`.
pub fn init(project: impl Into<String>) -> Init {
    Init::new().project(project)
}

impl Default for Init {
    fn default() -> Self {
        Init::new()
    }
}

impl Init {
    pub fn new() -> Init {
        Init {
            project: None,
            store: None,
            name: None,
            id: None,
            resume: Resume::No,
            config: Map::new(),
            tags: Vec::new(),
            notes: None,
            command: None,
            env: Map::new(),
            capture_git: true,
            system_interval: Some(Duration::from_secs(10)),
            flush_interval: Duration::from_millis(500),
            heartbeat_interval: Duration::from_secs(5),
            problem: None,
        }
    }

    /// Group the run under a project. Defaults to the name of the working
    /// directory.
    pub fn project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Use this directory as the store instead of looking for one.
    pub fn store(mut self, dir: impl Into<PathBuf>) -> Self {
        self.store = Some(dir.into());
        self
    }

    /// Display name. Defaults to a generated one such as `brisk-heron-12`.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Choose the run id instead of a random one. Useful together with
    /// [`Init::resume_if_exists`] for jobs that may be restarted.
    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Continue an existing run, found by id, name or any other reference
    /// [`crate::pick`] accepts. Steps carry on from where it stopped.
    pub fn resume(mut self, reference: impl Into<String>) -> Self {
        self.resume = Resume::Reference(reference.into());
        self
    }

    /// With an explicit [`Init::id`]: continue that run when it exists,
    /// create it when it does not.
    pub fn resume_if_exists(mut self, yes: bool) -> Self {
        self.resume = if yes { Resume::IfExists } else { Resume::No };
        self
    }

    /// Hyperparameters and settings: anything that serialises to a map.
    /// Can be called more than once; later keys win.
    pub fn config(mut self, config: impl Serialize) -> Self {
        match serde_json::to_value(config) {
            Ok(Value::Object(map)) => self.config.extend(map),
            Ok(Value::Null) => {}
            Ok(_) => {
                self.problem = Some("config must be a map from names to values".to_owned());
            }
            Err(e) => self.problem = Some(format!("config cannot be serialised: {e}")),
        }
        self
    }

    pub fn tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }

    pub fn tags<T: Into<String>>(mut self, tags: impl IntoIterator<Item = T>) -> Self {
        self.tags.extend(tags.into_iter().map(Into::into));
        self
    }

    pub fn notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = Some(notes.into());
        self
    }

    /// The command line to record. Defaults to this process's arguments.
    pub fn command(mut self, command: Vec<String>) -> Self {
        self.command = Some(command);
        self
    }

    /// Record a fact about the environment, such as a library version.
    pub fn env(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Whether to record the git commit, branch and dirty state of the
    /// working directory. On by default.
    pub fn capture_git(mut self, yes: bool) -> Self {
        self.capture_git = yes;
        self
    }

    /// How often to sample CPU, memory and GPU load; `None` turns it off.
    /// Defaults to every ten seconds.
    pub fn system_interval(mut self, interval: Option<Duration>) -> Self {
        self.system_interval = interval.filter(|d| !d.is_zero());
        self
    }

    /// How long logged values may sit in memory before they reach the disk.
    /// Defaults to half a second.
    pub fn flush_interval(mut self, interval: Duration) -> Self {
        self.flush_interval = interval.max(Duration::from_millis(1));
        self
    }

    /// Create (or resume) the run and start its writer.
    pub fn start(self) -> Result<Run> {
        if let Some(problem) = &self.problem {
            return Err(Error::invalid(problem.clone()));
        }
        if let Some(id) = self.id.as_deref().filter(|id| !valid_ident(id)) {
            return Err(Error::invalid(format!(
                "run id '{id}' may only contain letters, digits, '.', '_' and '-' (at most 64)"
            )));
        }
        let unusable = |name: &str| name.trim().is_empty() || name.chars().any(char::is_control);
        if self.name.as_deref().is_some_and(unusable) {
            return Err(Error::invalid("run name must be visible text on one line"));
        }
        let store = Store::find_or_create(self.store.as_deref())?;
        let cwd = std::env::current_dir().unwrap_or_default();

        let existing = match &self.resume {
            Resume::No => None,
            Resume::Reference(reference) => Some(store.resolve(reference)?),
            Resume::IfExists => match &self.id {
                Some(id) => store.run(id).ok(),
                None => {
                    return Err(Error::invalid(
                        "resuming 'if it exists' needs an explicit run id to look for",
                    ));
                }
            },
        };

        let started = now();
        let command = self
            .command
            .clone()
            .unwrap_or_else(|| std::env::args().collect());
        let (meta, dir, summary) = match existing {
            Some(info) => {
                if info.status() == Status::Running {
                    return Err(Error::invalid(format!(
                        "run {} ({}) is still being written by process {} on {}",
                        info.meta.id, info.meta.name, info.meta.pid, info.meta.host
                    )));
                }
                let heartbeat = info.summary.heartbeat;
                let settings = self.clone();
                let cwd = cwd.clone();
                let meta = update_meta(&info.dir, move |m| {
                    if m.status == Status::Running {
                        // The previous stretch crashed; credit what it did.
                        m.runtime += (heartbeat - m.started).max(0.0);
                    }
                    m.status = Status::Running;
                    m.started = started;
                    m.ended = None;
                    m.error = None;
                    m.resumes += 1;
                    m.host = hostname().to_owned();
                    m.pid = std::process::id();
                    m.cwd = cwd.to_string_lossy().into_owned();
                    m.command = command;
                    m.config.extend(settings.config);
                    m.env.extend(settings.env);
                    for tag in settings.tags {
                        if !m.tags.contains(&tag) {
                            m.tags.push(tag);
                        }
                    }
                    if let Some(notes) = settings.notes {
                        m.notes = notes;
                    }
                })?;
                (meta, info.dir, info.summary)
            }
            None => {
                let (id, dir) = create_run_dir(&store, self.id.as_deref())?;
                let project = self.project.clone().unwrap_or_else(|| {
                    cwd.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .filter(|n| !n.is_empty())
                        .unwrap_or_else(|| "default".to_owned())
                });
                let name = self
                    .name
                    .clone()
                    .map(|n| n.trim().to_owned())
                    .unwrap_or_else(|| names::generate(store.run_count()));
                let meta = RunMeta {
                    format: FORMAT_VERSION,
                    id,
                    name,
                    project,
                    status: Status::Running,
                    created: started,
                    started,
                    ended: None,
                    runtime: 0.0,
                    config: self.config.clone(),
                    summary: Map::new(),
                    tags: dedup(self.tags.clone()),
                    notes: self.notes.clone().unwrap_or_default(),
                    host: hostname().to_owned(),
                    pid: std::process::id(),
                    cwd: cwd.to_string_lossy().into_owned(),
                    command,
                    git: None,
                    env: self.env.clone(),
                    error: None,
                    resumes: 0,
                };
                meta.save(&dir)?;
                (meta, dir, Summary::default())
            }
        };

        // Pick up artifact versions from before a resume.
        let mut artifacts: HashMap<String, ArtifactRecord> = HashMap::new();
        if meta.resumes > 0 {
            let info = RunInfo {
                dir: dir.clone(),
                meta: meta.clone(),
                summary: Summary::default(),
            };
            for record in info.artifacts()? {
                match artifacts.get(&record.name) {
                    Some(seen) if seen.version >= record.version => {}
                    _ => {
                        artifacts.insert(record.name.clone(), record);
                    }
                }
            }
        }

        let last_step = Arc::new(AtomicI64::new(summary.step.map(|s| s as i64).unwrap_or(-1)));
        let error = Arc::new(Mutex::new(None));
        let writer = Writer::open(
            dir.clone(),
            summary,
            self.flush_interval,
            self.heartbeat_interval,
            Arc::clone(&error),
        )?;
        let (tx, rx) = mpsc::sync_channel::<Msg>(QUEUE_CAPACITY);
        let worker = thread::Builder::new()
            .name("ounce-writer".into())
            .spawn(move || worker(rx, writer))
            .map_err(|e| Error::io(&dir, e))?;

        let sampler = self
            .system_interval
            .and_then(|interval| Sampler::spawn(interval, tx.clone(), Arc::clone(&last_step)));
        let capture = self.capture_git.then(|| {
            let tx = tx.clone();
            thread::spawn(move || {
                if let Some(git) = git_info(&cwd) {
                    let _ = tx.send(Msg::Meta(Box::new(move |m| m.git = Some(git))));
                }
            })
        });

        Ok(Run {
            shared: Arc::new(Shared {
                id: meta.id,
                name: meta.name,
                project: meta.project,
                dir,
                store,
                tx,
                last_step,
                closed: AtomicBool::new(false),
                detached: AtomicBool::new(false),
                owner_pid: std::process::id(),
                generation: fork::generation(),
                error,
                worker: Mutex::new(Some(worker)),
                sampler: Mutex::new(sampler),
                capture: Mutex::new(capture),
                artifacts: Mutex::new(artifacts),
            }),
        })
    }
}

fn dedup(tags: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(tags.len());
    for tag in tags {
        if !out.contains(&tag) {
            out.push(tag);
        }
    }
    out
}

fn create_run_dir(store: &Store, wanted: Option<&str>) -> Result<(String, PathBuf)> {
    let runs = store.runs_dir();
    for _ in 0..32 {
        let id = wanted.map(str::to_owned).unwrap_or_else(|| random_id(8));
        let dir = runs.join(&id);
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok((id, dir)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if wanted.is_some() {
                    return Err(Error::invalid(format!(
                        "a run with id '{id}' already exists (resume it, or choose another id)"
                    )));
                }
            }
            Err(e) => return Err(Error::io(&dir, e)),
        }
    }
    Err(Error::invalid("could not find an unused run id"))
}

fn git_info(cwd: &Path) -> Option<GitInfo> {
    let git = |args: &[&str]| -> Option<String> {
        let output = Command::new("git")
            .args(args)
            .current_dir(cwd)
            // Looking must not take locks that a concurrent `git` would trip on.
            .env("GIT_OPTIONAL_LOCKS", "0")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let commit = git(&["rev-parse", "HEAD"]).filter(|c| !c.is_empty())?;
    Some(GitInfo {
        commit,
        branch: git(&["rev-parse", "--abbrev-ref", "HEAD"]).unwrap_or_default(),
        dirty: git(&["status", "--porcelain", "--untracked-files=no"])
            .is_some_and(|out| !out.is_empty()),
    })
}

// ---------------------------------------------------------------------------
// The handle
// ---------------------------------------------------------------------------

/// An active run. Cheap to clone and safe to share between threads.
///
/// The run ends when [`Run::finish`] is called, or when the last handle is
/// dropped. A process that dies without either leaves the run marked as
/// running; readers notice the missing process and report it as crashed.
#[derive(Clone)]
pub struct Run {
    shared: Arc<Shared>,
}

struct Shared {
    id: String,
    name: String,
    project: String,
    dir: PathBuf,
    store: Store,
    tx: SyncSender<Msg>,
    /// Step of the latest log call, or -1 before the first.
    last_step: Arc<AtomicI64>,
    closed: AtomicBool,
    detached: AtomicBool,
    owner_pid: u32,
    /// The fork generation this handle was created in.
    generation: u32,
    error: Arc<Mutex<Option<String>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    sampler: Mutex<Option<Sampler>>,
    capture: Mutex<Option<JoinHandle<()>>>,
    /// Newest version of each artifact name.
    artifacts: Mutex<HashMap<String, ArtifactRecord>>,
}

impl std::fmt::Debug for Run {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Run")
            .field("id", &self.shared.id)
            .field("name", &self.shared.name)
            .field("project", &self.shared.project)
            .field("dir", &self.shared.dir)
            .finish()
    }
}

impl Shared {
    /// Whether this handle is in the process that owns the run.
    fn owned(&self) -> bool {
        !self.detached.load(Ordering::Relaxed) && fork::generation() == self.generation
    }

    fn active(&self) -> bool {
        !self.closed.load(Ordering::Relaxed) && self.owned()
    }

    fn send(&self, msg: Msg) {
        if self.active() {
            // Fails only when the writer is gone; its error is reported by
            // `flush` and `finish`.
            let _ = self.tx.send(msg);
        }
    }

    fn current_step(&self) -> Option<u64> {
        u64::try_from(self.last_step.load(Ordering::Relaxed)).ok()
    }

    fn background_error(&self) -> Result<()> {
        match lock(&self.error).clone() {
            Some(msg) => Err(Error::Background(msg)),
            None => Ok(()),
        }
    }

    fn finish(&self, status: Status, error: Option<String>) -> Result<()> {
        // A forked child holds a copy of this handle but not the writer
        // thread: the run belongs to the parent, so the child leaves it be.
        if !self.owned() || self.owner_pid != std::process::id() {
            return Ok(());
        }
        if self.closed.swap(true, Ordering::SeqCst) {
            return self.background_error();
        }
        drop(lock(&self.sampler).take());
        if let Some(capture) = lock(&self.capture).take() {
            let _ = capture.join();
        }
        let (ack, done) = mpsc::sync_channel(1);
        if self.tx.send(Msg::Finish { status, error, ack }).is_ok() {
            let _ = done.recv();
        }
        if let Some(worker) = lock(&self.worker).take() {
            let _ = worker.join();
        }
        self.background_error()
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let _ = if thread::panicking() {
            self.finish(
                Status::Failed,
                Some("the thread holding the run panicked".to_owned()),
            )
        } else {
            self.finish(Status::Finished, None)
        };
    }
}

impl Run {
    pub fn id(&self) -> &str {
        &self.shared.id
    }

    pub fn name(&self) -> &str {
        &self.shared.name
    }

    pub fn project(&self) -> &str {
        &self.shared.project
    }

    /// The directory holding this run's files.
    pub fn dir(&self) -> &Path {
        &self.shared.dir
    }

    pub fn store(&self) -> &Store {
        &self.shared.store
    }

    /// Step of the most recent [`Run::log`], if there was one.
    pub fn step(&self) -> Option<u64> {
        self.shared.current_step()
    }

    /// Whether the run still accepts data.
    pub fn is_active(&self) -> bool {
        self.shared.active()
    }

    /// Log scalar metrics at the next step (the previous step plus one,
    /// starting from zero). Returns the step used.
    ///
    /// ```no_run
    /// # let run = ounce::init("demo").start()?;
    /// run.log([("train/loss", 0.31), ("train/acc", 0.92)]);
    /// # Ok::<(), ounce::Error>(())
    /// ```
    pub fn log<K, I>(&self, values: I) -> u64
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, f64)>,
    {
        self.log_values(None, collect(values))
    }

    /// Log scalar metrics at an explicit step.
    pub fn log_at<K, I>(&self, step: u64, values: I) -> u64
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, f64)>,
    {
        self.log_values(Some(step), collect(values))
    }

    /// Log already-collected values; `step` of `None` means the next step.
    /// An empty list logs nothing and does not advance the step.
    pub fn log_values(&self, step: Option<u64>, values: Vec<(String, f64)>) -> u64 {
        let shared = &self.shared;
        if values.is_empty() || !shared.active() {
            return shared.current_step().unwrap_or(0);
        }
        let step = match step {
            Some(step) => {
                shared
                    .last_step
                    .store(step.min(i64::MAX as u64) as i64, Ordering::Relaxed);
                step
            }
            None => (shared.last_step.fetch_add(1, Ordering::Relaxed) + 1).max(0) as u64,
        };
        shared.send(Msg::Scalars {
            step,
            t: now(),
            values,
        });
        step
    }

    /// Record something that happened.
    pub fn event(&self, level: Level, msg: impl Into<String>) {
        self.event_with(level, msg, Value::Null);
    }

    /// Record something that happened, with structured fields attached.
    pub fn event_with(&self, level: Level, msg: impl Into<String>, data: Value) {
        self.shared.send(Msg::Event(EventRecord {
            t: now(),
            s: self.shared.current_step(),
            level,
            msg: msg.into(),
            data,
        }));
    }

    /// Record precomputed statistics of a tensor. `step` of `None` means the
    /// run's current step.
    pub fn log_tensor_stats(
        &self,
        name: impl Into<String>,
        kind: impl Into<String>,
        shape: Vec<u64>,
        stats: TensorStats,
        step: Option<u64>,
    ) {
        let shared = &self.shared;
        shared.send(Msg::Tensor(Box::new(TensorRecord {
            t: now(),
            s: step.or_else(|| shared.current_step()).unwrap_or(0),
            name: name.into(),
            kind: kind.into(),
            shape,
            stats,
        })));
    }

    /// Record the distribution of a weight tensor (or any other values).
    pub fn log_tensor(&self, name: impl Into<String>, kind: impl Into<String>, data: &[f32]) {
        let stats = TensorStats::from_f32(data, DEFAULT_BINS);
        self.log_tensor_stats(name, kind, vec![data.len() as u64], stats, None);
    }

    /// Attach a file or directory as a new version of an artifact.
    ///
    /// Attaching the same contents under the same name again returns the
    /// existing version instead of creating a new one.
    pub fn log_artifact(
        &self,
        path: impl AsRef<Path>,
        options: ArtifactOptions,
    ) -> Result<ArtifactRecord> {
        let shared = &self.shared;
        if !shared.active() {
            return Err(Error::invalid("the run has already finished"));
        }
        let path = path.as_ref();
        let source = std::fs::canonicalize(path).map_err(|e| Error::io(path, e))?;
        let name = match options.name {
            Some(name) => name,
            None => source
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        };
        if !valid_ident(&name) {
            return Err(Error::invalid(format!(
                "artifact name '{name}' may only contain letters, digits, '.', '_' and '-'"
            )));
        }
        for alias in &options.aliases {
            let looks_like_version = alias == "latest"
                || alias
                    .strip_prefix('v')
                    .unwrap_or(alias)
                    .parse::<u32>()
                    .is_ok();
            if !valid_ident(alias) || looks_like_version {
                return Err(Error::invalid(format!(
                    "'{alias}' cannot be used as an artifact alias"
                )));
            }
        }

        let ingested = ingest(&shared.store, &source, options.store)?;

        let mut latest = lock(&shared.artifacts);
        if let Some(previous) = latest.get(&name) {
            let same_contents = previous.digest == ingested.digest
                && (previous.stored || !options.store)
                && options.aliases.iter().all(|a| previous.aliases.contains(a));
            if same_contents {
                return Ok(previous.clone());
            }
        }
        let record = ArtifactRecord {
            t: now(),
            s: options.step.or_else(|| shared.current_step()),
            version: latest.get(&name).map_or(0, |p| p.version + 1),
            name: name.clone(),
            kind: options.kind,
            source: source.to_string_lossy().into_owned(),
            is_dir: ingested.is_dir,
            digest: ingested.digest,
            size: ingested.size,
            stored: options.store,
            files: ingested.files,
            aliases: dedup(options.aliases),
            metadata: options.metadata,
        };
        latest.insert(name, record.clone());
        drop(latest);
        shared.send(Msg::Artifact(Box::new(record.clone())));
        Ok(record)
    }

    fn change_meta(&self, change: impl FnOnce(&mut RunMeta) + Send + 'static) {
        self.shared.send(Msg::Meta(Box::new(change)));
    }

    /// Replace the whole config.
    pub fn set_config(&self, config: Map<String, Value>) {
        self.change_meta(move |m| m.config = config);
    }

    /// Add or overwrite config entries.
    pub fn update_config(&self, entries: Map<String, Value>) {
        self.change_meta(move |m| m.config.extend(entries));
    }

    /// Replace the pinned summary values.
    pub fn set_summary(&self, summary: Map<String, Value>) {
        self.change_meta(move |m| m.summary = summary);
    }

    /// Pin values as results of the run, such as the best validation score.
    pub fn update_summary(&self, entries: Map<String, Value>) {
        self.change_meta(move |m| m.summary.extend(entries));
    }

    pub fn set_tags(&self, tags: Vec<String>) {
        self.change_meta(move |m| m.tags = dedup(tags));
    }

    pub fn set_notes(&self, notes: impl Into<String>) {
        let notes = notes.into();
        self.change_meta(move |m| m.notes = notes);
    }

    /// Wait until everything logged so far is on disk.
    pub fn flush(&self) -> Result<()> {
        let shared = &self.shared;
        if shared.active() {
            let (ack, done) = mpsc::sync_channel(1);
            if shared.tx.send(Msg::Flush(ack)).is_ok() {
                let _ = done.recv();
            }
        }
        shared.background_error()
    }

    /// End the run successfully. Returns an error if any data could not be
    /// written. Calling it again does nothing.
    pub fn finish(&self) -> Result<()> {
        self.shared.finish(Status::Finished, None)
    }

    /// End the run as failed, recording why.
    pub fn fail(&self, error: impl Into<String>) -> Result<()> {
        self.shared.finish(Status::Failed, Some(error.into()))
    }

    /// End the run with a specific final status.
    pub fn finish_with(&self, status: Status, error: Option<String>) -> Result<()> {
        if matches!(status, Status::Running | Status::Crashed) {
            return Err(Error::invalid(format!(
                "a run cannot be ended as '{status}'"
            )));
        }
        self.shared.finish(status, error)
    }

    /// Make this handle inert without ending the run.
    ///
    /// The child side of a `fork` is detected and handled automatically;
    /// this is for the cases that are not a plain fork, and for bindings
    /// that want to be explicit.
    pub fn detach(&self) {
        self.shared.detached.store(true, Ordering::SeqCst);
    }
}

fn collect<K, I>(values: I) -> Vec<(String, f64)>
where
    K: Into<String>,
    I: IntoIterator<Item = (K, f64)>,
{
    values.into_iter().map(|(k, v)| (k.into(), v)).collect()
}

// ---------------------------------------------------------------------------
// The writer thread
// ---------------------------------------------------------------------------

struct JsonlFile {
    path: PathBuf,
    out: Option<BufWriter<File>>,
    /// Length of the file once everything buffered is flushed.
    len: u64,
}

impl JsonlFile {
    fn new(path: PathBuf) -> JsonlFile {
        JsonlFile {
            path,
            out: None,
            len: 0,
        }
    }

    fn open(&mut self) -> io::Result<&mut BufWriter<File>> {
        if self.out.is_none() {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(&self.path)?;
            self.len = file.metadata()?.len();
            if self.len > 0 {
                // A previous process may have died mid-line. End that line so
                // the next record does not get glued onto the wreckage.
                let mut last = [0u8; 1];
                file.seek(SeekFrom::End(-1))?;
                file.read_exact(&mut last)?;
                if last[0] != b'\n' {
                    file.write_all(b"\n")?;
                    self.len += 1;
                }
            }
            self.out = Some(BufWriter::with_capacity(64 * 1024, file));
        }
        Ok(self.out.as_mut().expect("opened above"))
    }

    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.open()?.write_all(line)?;
        self.len += line.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.out {
            Some(out) => out.flush(),
            None => Ok(()),
        }
    }
}

struct Writer {
    dir: PathBuf,
    metrics: JsonlFile,
    system: JsonlFile,
    events: JsonlFile,
    tensors: JsonlFile,
    artifacts: JsonlFile,
    summary: Summary,
    buf: Vec<u8>,
    dirty: bool,
    failed: bool,
    last_flush: Instant,
    last_beat: Instant,
    flush_interval: Duration,
    heartbeat_interval: Duration,
    error: Arc<Mutex<Option<String>>>,
}

impl Writer {
    fn open(
        dir: PathBuf,
        summary: Summary,
        flush_interval: Duration,
        heartbeat_interval: Duration,
        error: Arc<Mutex<Option<String>>>,
    ) -> Result<Writer> {
        let mut writer = Writer {
            metrics: JsonlFile::new(dir.join(METRICS_FILE)),
            system: JsonlFile::new(dir.join(SYSTEM_FILE)),
            events: JsonlFile::new(dir.join(EVENTS_FILE)),
            tensors: JsonlFile::new(dir.join(TENSORS_FILE)),
            artifacts: JsonlFile::new(dir.join(ARTIFACTS_FILE)),
            dir,
            summary,
            buf: Vec::with_capacity(256),
            dirty: false,
            failed: false,
            last_flush: Instant::now(),
            last_beat: Instant::now(),
            flush_interval,
            heartbeat_interval,
            error,
        };
        // The metrics file is opened right away: the digest's byte count
        // must describe the real file from the first moment.
        writer
            .metrics
            .open()
            .map_err(|e| Error::io(writer.dir.join(METRICS_FILE), e))?;
        writer
            .write_summary()
            .map_err(|e| Error::io(&writer.dir, e))?;
        Ok(writer)
    }

    fn fail(&mut self, what: &Path, e: impl std::fmt::Display) {
        if self.failed {
            return;
        }
        self.failed = true;
        let msg = format!("{}: {e}", what.display());
        eprintln!("ounce: cannot write {msg}; nothing further will be recorded for this run");
        lock(&self.error).get_or_insert(msg);
    }

    fn append<T: Serialize>(&mut self, which: fn(&mut Writer) -> &mut JsonlFile, record: &T) {
        self.buf.clear();
        if let Err(e) = serde_json::to_writer(&mut self.buf, record) {
            let path = which(self).path.clone();
            return self.fail(&path, e);
        }
        self.buf.push(b'\n');
        let line = std::mem::take(&mut self.buf);
        let file = which(self);
        if let Err(e) = file.append(&line) {
            let path = file.path.clone();
            self.fail(&path, e);
        }
        self.buf = line;
        self.dirty = true;
    }

    fn scalars(
        &mut self,
        which: fn(&mut Writer) -> &mut JsonlFile,
        step: u64,
        t: f64,
        values: &[(String, f64)],
    ) -> bool {
        self.buf.clear();
        write_scalar_line(&mut self.buf, step, t, values);
        let line = std::mem::take(&mut self.buf);
        let file = which(self);
        let result = file.append(&line);
        let path = file.path.clone();
        self.buf = line;
        self.dirty = true;
        match result {
            Ok(()) => true,
            Err(e) => {
                self.fail(&path, e);
                false
            }
        }
    }

    fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::Flush(ack) => {
                self.flush();
                let _ = ack.send(());
                return;
            }
            // Metadata lives in its own file; keep it current even when the
            // data files have failed.
            Msg::Meta(change) => {
                if let Err(e) = update_meta(&self.dir, change) {
                    let dir = self.dir.clone();
                    self.fail(&dir, e);
                }
                return;
            }
            _ if self.failed => return,
            _ => {}
        }
        match msg {
            Msg::Scalars { step, t, values } => {
                if self.scalars(|w| &mut w.metrics, step, t, &values) {
                    for (name, v) in &values {
                        self.summary.record(step, name, *v);
                    }
                    self.summary.step = Some(step);
                    self.summary.records += 1;
                }
            }
            Msg::System { step, t, values } => {
                self.scalars(|w| &mut w.system, step, t, &values);
            }
            Msg::Event(event) => self.append(|w| &mut w.events, &event),
            Msg::Tensor(tensor) => self.append(|w| &mut w.tensors, &*tensor),
            Msg::Artifact(artifact) => self.append(|w| &mut w.artifacts, &*artifact),
            Msg::Meta(_) | Msg::Flush(_) | Msg::Finish { .. } => {}
        }
    }

    fn write_summary(&mut self) -> io::Result<()> {
        self.summary.metrics_len = self.metrics.len;
        self.summary.heartbeat = now();
        let bytes = serde_json::to_vec(&self.summary).map_err(io::Error::other)?;
        write_atomic(&self.dir.join(SUMMARY_FILE), &bytes)
    }

    /// Push everything to disk and refresh the digest and heartbeat.
    fn flush(&mut self) {
        let files: [fn(&mut Writer) -> &mut JsonlFile; 5] = [
            |w| &mut w.metrics,
            |w| &mut w.system,
            |w| &mut w.events,
            |w| &mut w.tensors,
            |w| &mut w.artifacts,
        ];
        for which in files {
            let file = which(self);
            if let Err(e) = file.flush() {
                let path = file.path.clone();
                self.fail(&path, e);
            }
        }
        if let Err(e) = self.write_summary() {
            let path = self.dir.join(SUMMARY_FILE);
            self.fail(&path, e);
        }
        self.dirty = false;
        self.last_flush = Instant::now();
        self.last_beat = self.last_flush;
    }

    fn tick(&mut self) {
        let now = Instant::now();
        let flush_due = self.dirty && now.duration_since(self.last_flush) >= self.flush_interval;
        let beat_due = now.duration_since(self.last_beat) >= self.heartbeat_interval;
        if flush_due || beat_due {
            self.flush();
        }
    }

    /// How long the thread may sleep before it has something to do.
    fn idle_time(&self) -> Duration {
        let (since, interval) = if self.dirty {
            (self.last_flush, self.flush_interval)
        } else {
            (self.last_beat, self.heartbeat_interval)
        };
        interval
            .saturating_sub(since.elapsed())
            .max(Duration::from_millis(1))
    }

    fn finish(&mut self, status: Status, error: Option<String>) {
        self.flush();
        let ended = now();
        let result = update_meta(&self.dir, |m| {
            m.runtime += (ended - m.started).max(0.0);
            m.status = status;
            m.ended = Some(ended);
            m.error = error;
        });
        if let Err(e) = result {
            let dir = self.dir.clone();
            self.fail(&dir, e);
        }
    }
}

fn worker(rx: Receiver<Msg>, mut writer: Writer) {
    loop {
        match rx.recv_timeout(writer.idle_time()) {
            Ok(Msg::Finish { status, error, ack }) => {
                writer.finish(status, error);
                let _ = ack.send(());
                return;
            }
            Ok(msg) => writer.handle(msg),
            Err(RecvTimeoutError::Timeout) => {}
            // Every handle is gone without a goodbye.
            Err(RecvTimeoutError::Disconnected) => {
                writer.finish(Status::Finished, None);
                return;
            }
        }
        writer.tick();
    }
}
