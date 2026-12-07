//! `meta.json`: who a run is, how it was started and how it ended.

use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::util::write_atomic;

pub(crate) const META_FILE: &str = "meta.json";

/// Version of the on-disk layout. Bumped only for incompatible changes.
pub const FORMAT_VERSION: u32 = 1;

/// Where a run is in its life.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    /// The process is alive and logging.
    Running,
    /// Ended normally.
    Finished,
    /// Ended with an error.
    Failed,
    /// Stopped by the user (Ctrl-C).
    Interrupted,
    /// Ended early, and in good order, because `ounce stop` asked it to.
    Stopped,
    /// The process vanished without saying goodbye. Never stored: it is what
    /// a reader concludes when a "running" run has no live process behind it.
    Crashed,
}

impl Status {
    /// The status as it is written in `meta.json`: `running`, `finished` and so on.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Finished => "finished",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
            Self::Stopped => "stopped",
            Self::Crashed => "crashed",
        }
    }

    /// Whether the run is still going.
    pub fn is_active(self) -> bool {
        self == Self::Running
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Status {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "running" => Ok(Self::Running),
            "finished" | "done" => Ok(Self::Finished),
            "failed" => Ok(Self::Failed),
            "interrupted" | "killed" => Ok(Self::Interrupted),
            "stopped" => Ok(Self::Stopped),
            "crashed" => Ok(Self::Crashed),
            other => Err(format!(
                "unknown status '{other}' (expected running, finished, failed, interrupted, stopped or crashed)"
            )),
        }
    }
}

/// The source revision a run was started from.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct GitInfo {
    /// The full hash of the commit that was checked out.
    pub commit: String,
    /// The branch that was checked out; empty on a detached head.
    #[serde(default)]
    pub branch: String,
    /// Tracked files had uncommitted changes.
    #[serde(default)]
    pub dirty: bool,
    /// The top directory of the working tree.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub root: String,
    /// Where the repository is cloned from, without any credentials.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub remote: String,
    /// The uncommitted changes were saved next to the run, as `code.diff`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub patch: bool,
    /// Why they were not, when they were not.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub patch_note: String,
    /// Files git was not tracking. Their contents are not recorded.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub untracked: Vec<String>,
}

/// What `ounce stop` leaves for a run to find.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct StopRequest {
    /// When it was asked (Unix seconds).
    pub t: f64,
    /// Why, in the words of whoever asked. May be empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Contents of `meta.json`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RunMeta {
    /// The version of the on-disk format the run was written with.
    pub format: u32,
    /// The run's unique id, which is also the name of its directory.
    pub id: String,
    /// A readable name, chosen by the user or generated.
    pub name: String,
    /// The project the run belongs to.
    pub project: String,
    /// How the run stands, or how it ended. A stored `running` can be stale:
    /// [`crate::RunInfo::status`] is the one to ask.
    pub status: Status,
    /// When the run was first created (Unix seconds).
    pub created: f64,
    /// When the current stretch of work began; later than `created` after a
    /// resume.
    #[serde(default)]
    pub started: f64,
    /// When the run was closed (Unix seconds). Absent while it is going.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended: Option<f64>,
    /// Seconds of work in stretches that have ended.
    #[serde(default)]
    pub runtime: f64,
    /// Hyperparameters and settings.
    #[serde(default)]
    pub config: Map<String, Value>,
    /// Values the user pinned as the run's results.
    #[serde(default)]
    pub summary: Map<String, Value>,
    /// Labels to filter by.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Free-form notes.
    #[serde(default)]
    pub notes: String,
    /// The machine the run is written on.
    #[serde(default)]
    pub host: String,
    /// The process writing the run.
    #[serde(default)]
    pub pid: u32,
    /// The directory the program was started in.
    #[serde(default)]
    pub cwd: String,
    /// The command line the program was started with.
    #[serde(default)]
    pub command: Vec<String>,
    /// The state of the code, when it was in a git repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git: Option<GitInfo>,
    /// Interpreter and library versions, or anything else worth recording
    /// about the environment.
    #[serde(default)]
    pub env: Map<String, Value>,
    /// Why the run failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// How many times the run was resumed.
    #[serde(default)]
    pub resumes: u32,
    /// The step the run is meant to reach, for progress and time remaining.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u64>,
}

impl RunMeta {
    /// Read the `meta.json` of the run in `dir`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read, does not parse, or was written in a
    /// newer format than this build understands.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join(META_FILE);
        let bytes = fs::read(&path).map_err(|e| Error::io(&path, e))?;
        let meta: Self = serde_json::from_slice(&bytes).map_err(|e| Error::json(&path, e))?;
        if meta.format > FORMAT_VERSION {
            return Err(Error::invalid(format!(
                "{} was written by a newer ounce (format {}, this build reads up to {})",
                path.display(),
                meta.format,
                FORMAT_VERSION
            )));
        }
        Ok(meta)
    }

    /// Write `meta.json` into `dir`, replacing it atomically.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be written.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let path = dir.join(META_FILE);
        let mut bytes = serde_json::to_vec_pretty(self).map_err(|e| Error::json(&path, e))?;
        bytes.push(b'\n');
        write_atomic(&path, &bytes).map_err(|e| Error::io(&path, e))
    }
}

/// Read `meta.json`, change it, write it back atomically.
///
/// Both the training process and the command line go through here, each time
/// starting from what is on disk, so an edit from one is not undone by the
/// other's next write.
///
/// # Errors
///
/// Fails when `meta.json` cannot be read, or cannot be written back.
pub fn update_meta(dir: &Path, change: impl FnOnce(&mut RunMeta)) -> Result<RunMeta> {
    let mut meta = RunMeta::load(dir)?;
    change(&mut meta);
    meta.save(dir)?;
    Ok(meta)
}

/// Flatten nested JSON into `a.b.c` keys with scalar values, in key order.
/// Arrays are kept whole: `layers = [64, 64]` reads better than three rows.
pub fn flatten(value: &Map<String, Value>) -> Vec<(String, Value)> {
    fn walk(prefix: &str, value: &Value, out: &mut Vec<(String, Value)>) {
        match value {
            Value::Object(map) if !map.is_empty() => {
                for (k, v) in map {
                    let key = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    walk(&key, v, out);
                }
            }
            other => out.push((prefix.to_owned(), other.clone())),
        }
    }
    let mut out = Vec::new();
    for (k, v) in value {
        walk(k, v, &mut out);
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn status_parses_and_prints() {
        for s in [
            Status::Running,
            Status::Finished,
            Status::Failed,
            Status::Interrupted,
            Status::Stopped,
            Status::Crashed,
        ] {
            assert_eq!(s.as_str().parse::<Status>().unwrap(), s);
        }
        assert!("paused".parse::<Status>().is_err());
        assert_eq!(
            serde_json::to_string(&Status::Failed).unwrap(),
            "\"failed\""
        );
    }

    #[test]
    fn old_files_without_newer_fields_still_load() {
        let minimal = json!({
            "format": 1, "id": "abc", "name": "n", "project": "p",
            "status": "finished", "created": 1.0
        });
        let meta: RunMeta = serde_json::from_value(minimal).unwrap();
        assert_eq!(meta.tags, Vec::<String>::new());
        assert_eq!(meta.runtime, 0.0);
        assert!(meta.git.is_none());
    }

    #[test]
    fn flatten_uses_dotted_keys_and_keeps_arrays() {
        let config = json!({
            "lr": 0.001,
            "model": {"layers": [64, 64], "act": "relu", "norm": {"eps": 1e-5}},
            "empty": {}
        });
        let flat = flatten(config.as_object().unwrap());
        let keys: Vec<&str> = flat.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            keys,
            ["empty", "lr", "model.act", "model.layers", "model.norm.eps"]
        );
        assert_eq!(flat[3].1, json!([64, 64]));
    }
}
