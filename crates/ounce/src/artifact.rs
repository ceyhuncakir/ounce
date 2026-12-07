//! Artifacts: files and directories attached to a run, stored by content.
//!
//! Each distinct file is kept once under `objects/`, named by its SHA-256, no
//! matter how many runs or versions refer to it. On filesystems that can
//! share blocks between files (btrfs, XFS, APFS) the copy costs no extra
//! space until the original changes.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::record::{ArtifactFile, ArtifactRecord};
use crate::store::Store;
use crate::util::random_id;

/// How to attach an artifact.
#[derive(Clone, Debug)]
#[must_use = "options do nothing until they are passed to `Run::log_artifact`"]
pub struct ArtifactOptions {
    /// Artifact name; defaults to the file or directory name.
    pub name: Option<String>,
    /// Free-form category such as `model`, `dataset` or `plot`.
    pub kind: String,
    /// Extra names for this version, such as `best`.
    pub aliases: Vec<String>,
    /// Anything worth keeping with this version, such as its validation score.
    pub metadata: Value,
    /// Copy the contents into the store. When false only the path, size and
    /// hash are recorded, which is enough to detect later changes.
    pub store: bool,
    /// The step this version belongs to; defaults to the run's current step.
    pub step: Option<u64>,
}

impl Default for ArtifactOptions {
    fn default() -> Self {
        Self {
            name: None,
            kind: "file".to_owned(),
            aliases: Vec::new(),
            metadata: Value::Null,
            store: true,
            step: None,
        }
    }
}

impl ArtifactOptions {
    /// Options for an artifact with this name.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::default()
        }
    }

    /// Set the category.
    pub fn kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = kind.into();
        self
    }

    /// Add an extra name for this version, such as `best`.
    pub fn alias(mut self, alias: impl Into<String>) -> Self {
        self.aliases.push(alias.into());
        self
    }

    /// Attach metadata to this version.
    pub fn metadata(mut self, metadata: Value) -> Self {
        self.metadata = metadata;
        self
    }

    /// Record the hash only, without copying the contents.
    pub fn reference_only(mut self) -> Self {
        self.store = false;
        self
    }

    /// Say which step this version belongs to.
    pub fn step(mut self, step: u64) -> Self {
        self.step = Some(step);
        self
    }
}

/// The outcome of hashing (and optionally storing) a file or directory.
pub(crate) struct Ingested {
    pub files: Vec<ArtifactFile>,
    pub digest: String,
    pub size: u64,
    pub is_dir: bool,
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// SHA-256 of a file's contents as lowercase hex, and its length.
///
/// # Errors
///
/// Fails when the file cannot be opened or read.
pub fn hash_file(path: &Path) -> io::Result<(String, u64)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        size += n as u64;
    }
    Ok((hex(&hasher.finalize()), size))
}

/// Files below `root`, as (relative path with `/`, absolute path), sorted.
fn walk(root: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    fn visit(dir: &Path, rel: &str, out: &mut Vec<(String, PathBuf)>) -> io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            let path = entry.path();
            // Descend into real directories only, so a symlink cycle cannot
            // trap the walk; symlinks to files are followed.
            if entry.file_type()?.is_dir() {
                visit(&path, &rel, out)?;
            } else if path.is_file() {
                out.push((rel, path));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    visit(root, "", &mut out)?;
    out.sort();
    Ok(out)
}

/// Hash one file and, if asked, put its contents into the object store.
fn ingest_file(store: &Store, source: &Path, keep: bool) -> Result<(String, u64)> {
    if !keep {
        return hash_file(source).map_err(|e| Error::io(source, e));
    }
    let objects = store.objects_dir();
    fs::create_dir_all(&objects).map_err(|e| Error::io(&objects, e))?;
    // Copy first and hash the private copy: the result is consistent even if
    // the source is being rewritten while we read it.
    let tmp = objects.join(format!(".incoming-{}", random_id(12)));
    let finish = || -> Result<(String, u64)> {
        fs::copy(source, &tmp).map_err(|e| Error::io(source, e))?;
        let (sha, size) = hash_file(&tmp).map_err(|e| Error::io(&tmp, e))?;
        let target = store.object_path(&sha);
        if target.is_file() {
            fs::remove_file(&tmp).map_err(|e| Error::io(&tmp, e))?;
        } else {
            let shard = target.parent().expect("object paths have a parent");
            fs::create_dir_all(shard).map_err(|e| Error::io(shard, e))?;
            fs::rename(&tmp, &target).map_err(|e| Error::io(&target, e))?;
        }
        Ok((sha, size))
    };
    let result = finish();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub(crate) fn ingest(store: &Store, source: &Path, keep: bool) -> Result<Ingested> {
    let meta = fs::metadata(source).map_err(|e| Error::io(source, e))?;
    let is_dir = meta.is_dir();
    let listing = if is_dir {
        let files = walk(source).map_err(|e| Error::io(source, e))?;
        if files.is_empty() {
            return Err(Error::invalid(format!(
                "{} holds no files to attach",
                source.display()
            )));
        }
        files
    } else {
        let name = source
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .ok_or_else(|| Error::invalid(format!("{} has no file name", source.display())))?;
        vec![(name, source.to_path_buf())]
    };

    let mut files = Vec::with_capacity(listing.len());
    let mut digest = Sha256::new();
    let mut total = 0u64;
    for (rel, path) in listing {
        let (sha256, size) = ingest_file(store, &path, keep)?;
        digest.update(rel.as_bytes());
        digest.update([0]);
        digest.update(sha256.as_bytes());
        digest.update(b"\n");
        total += size;
        files.push(ArtifactFile {
            path: rel,
            sha256,
            size,
        });
    }
    Ok(Ingested {
        files,
        digest: hex(&digest.finalize()),
        size: total,
        is_dir,
    })
}

/// Pick a version from a run's artifact records.
///
/// `spec` is `name`, `name:latest`, `name:v3`, `name:3` or `name:<alias>`.
/// Without a version the newest wins; an alias refers to the newest version
/// that carries it.
///
/// # Errors
///
/// Fails when no artifact has that name, or the name has no such version or
/// alias.
pub fn select<'a>(records: &'a [ArtifactRecord], spec: &str) -> Result<&'a ArtifactRecord> {
    let (name, version) = match spec.rsplit_once(':') {
        Some((name, version)) if !name.is_empty() => (name, Some(version)),
        _ => (spec, None),
    };
    let mut versions: Vec<&ArtifactRecord> = records.iter().filter(|r| r.name == name).collect();
    if versions.is_empty() {
        let mut names: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        return Err(Error::invalid(if names.is_empty() {
            format!("no artifact named '{name}': this run has no artifacts")
        } else {
            format!(
                "no artifact named '{name}' (this run has: {})",
                names.join(", ")
            )
        }));
    }
    versions.sort_by_key(|r| r.version);
    let found = match version {
        None | Some("latest") => versions.last().copied(),
        Some(v) => match v.strip_prefix('v').unwrap_or(v).parse::<u32>() {
            Ok(number) => versions.iter().find(|r| r.version == number).copied(),
            Err(_) => versions
                .iter()
                .rev()
                .find(|r| r.aliases.iter().any(|a| a == v))
                .copied(),
        },
    };
    found.ok_or_else(|| {
        Error::invalid(format!(
            "artifact '{name}' has no version '{}' (versions: v0..v{})",
            version.unwrap_or("latest"),
            versions.last().map_or(0, |r| r.version)
        ))
    })
}

/// A stored path must stay inside the directory it is restored to.
fn safe_relative(path: &str) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// Copy an artifact's files out of the store, verifying every hash.
///
/// A single-file artifact goes to `dest`, or into `dest` under its own name
/// when `dest` is an existing directory. A directory artifact is recreated
/// below `dest`. Existing files are only replaced when `overwrite` is set.
/// Returns the paths written.
///
/// # Errors
///
/// Fails when the record lists a path that would land outside `dest`, when a
/// file is in the way and `overwrite` is not set, and when an object is
/// missing from the store, cannot be copied, or no longer matches its hash.
pub fn restore(
    store: &Store,
    record: &ArtifactRecord,
    dest: &Path,
    overwrite: bool,
) -> Result<Vec<PathBuf>> {
    let mut plan: Vec<(&ArtifactFile, PathBuf, PathBuf)> = Vec::new();
    for file in &record.files {
        if !safe_relative(&file.path) {
            return Err(Error::invalid(format!(
                "artifact lists an unsafe path '{}'",
                file.path
            )));
        }
        // A lone file may be given its final name; anything else lands
        // inside `dest` under its recorded path.
        let target = if record.is_dir || dest.is_dir() {
            dest.join(&file.path)
        } else {
            dest.to_path_buf()
        };
        let source = if record.stored {
            store.object_path(&file.sha256)
        } else if record.is_dir {
            Path::new(&record.source).join(&file.path)
        } else {
            PathBuf::from(&record.source)
        };
        if !overwrite && target.exists() {
            return Err(Error::invalid(format!(
                "{} already exists (use --force to replace it)",
                target.display()
            )));
        }
        plan.push((file, source, target));
    }

    let mut written = Vec::with_capacity(plan.len());
    for (file, source, target) in plan {
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
        }
        fs::copy(&source, &target).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound && !record.stored {
                Error::invalid(format!(
                    "{} is gone: this artifact was recorded by reference and its contents were never stored",
                    source.display()
                ))
            } else {
                Error::io(&source, e)
            }
        })?;
        let (sha, _) = hash_file(&target).map_err(|e| Error::io(&target, e))?;
        if sha != file.sha256 {
            let _ = fs::remove_file(&target);
            return Err(Error::invalid(format!(
                "{} no longer matches the recorded contents (expected sha256 {}, found {})",
                source.display(),
                file.sha256,
                sha
            )));
        }
        written.push(target);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(name: &str, version: u32, aliases: &[&str]) -> ArtifactRecord {
        ArtifactRecord {
            t: 0.0,
            s: None,
            name: name.into(),
            version,
            kind: "model".into(),
            source: String::new(),
            is_dir: false,
            digest: String::new(),
            size: 0,
            stored: true,
            files: Vec::new(),
            aliases: aliases.iter().map(ToString::to_string).collect(),
            metadata: Value::Null,
        }
    }

    #[test]
    fn sha256_matches_known_vectors() {
        let dir = std::env::temp_dir().join(format!("ounce-hash-{}", random_id(8)));
        fs::create_dir_all(&dir).unwrap();
        let empty = dir.join("empty");
        fs::write(&empty, b"").unwrap();
        assert_eq!(
            hash_file(&empty).unwrap(),
            (
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
                0
            )
        );
        let abc = dir.join("abc");
        fs::write(&abc, b"abc").unwrap();
        assert_eq!(
            hash_file(&abc).unwrap().0,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn select_understands_versions_and_aliases() {
        let records = vec![
            record("model", 0, &["best"]),
            record("data", 0, &[]),
            record("model", 1, &[]),
            record("model", 2, &["best"]),
            record("model", 3, &[]),
        ];
        assert_eq!(select(&records, "model").unwrap().version, 3);
        assert_eq!(select(&records, "model:latest").unwrap().version, 3);
        assert_eq!(select(&records, "model:v1").unwrap().version, 1);
        assert_eq!(select(&records, "model:1").unwrap().version, 1);
        assert_eq!(select(&records, "model:best").unwrap().version, 2);
        assert_eq!(select(&records, "data").unwrap().version, 0);
        let missing = select(&records, "weights").unwrap_err().to_string();
        assert!(missing.contains("data, model"), "{missing}");
        assert!(select(&records, "model:v9").is_err());
        assert!(select(&records, "model:worst").is_err());
        assert!(
            select(&[], "model")
                .unwrap_err()
                .to_string()
                .contains("no artifacts")
        );
    }

    #[test]
    fn unsafe_paths_are_rejected() {
        assert!(safe_relative("model.pt"));
        assert!(safe_relative("ckpt/epoch-1/model.pt"));
        assert!(!safe_relative("../model.pt"));
        assert!(!safe_relative("/etc/passwd"));
        assert!(!safe_relative("a/../../b"));
        assert!(!safe_relative(""));
    }
}
