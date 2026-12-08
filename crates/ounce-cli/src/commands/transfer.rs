//! `ounce export` and `ounce import`: runs as an archive, and runs brought
//! into a store from an archive or from a copy of a store elsewhere.
//!
//! An archive is a tar file laid out as a store is: `runs/<id>/...` and
//! `objects/<aa>/<sha256>`. Any tar program lists and unpacks it, and a tar
//! of a store's own directories is one.
//!
//! What is imported was written somewhere else, perhaps by someone else, so
//! nothing in it is used for a path before it has been checked, and nothing
//! becomes visible in the store before it is whole.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use ounce::{ArtifactRecord, RunInfo, RunMeta, STORE_DIR, Status, Store};
use serde_json::Value;

use crate::cli::{ExportArgs, ImportArgs};
use crate::commands::share::extras;
use crate::peer::{self, DIGESTS, Extras, GROWING, ONCE};
use crate::{Ctx, fmt};

/// The SHA-256 of every stored artifact file of a run, as its records name
/// them. A name that is not a hash is left out: it could not be a file in
/// the object store.
fn objects_of(run: &RunInfo) -> Vec<String> {
    let records: Vec<ArtifactRecord> = ounce::read_jsonl(&run.artifacts_path()).unwrap_or_default();
    records
        .into_iter()
        .filter(|record| record.stored)
        .flat_map(|record| record.files)
        .map(|file| file.sha256)
        .filter(|sha| peer::is_sha256(sha))
        .collect()
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

// ---------------------------------------------------------------------------
// export
// ---------------------------------------------------------------------------

pub fn export(ctx: &mut Ctx<'_>, args: &ExportArgs) -> Result<()> {
    let store = ctx.store()?;
    let all = store.runs()?;
    let mut chosen: Vec<&RunInfo> = Vec::new();
    let mut running: Vec<&str> = Vec::new();
    if args.runs.is_empty() {
        for run in &all {
            if run.status_at(ctx.now) == Status::Running {
                running.push(&run.meta.name);
            } else {
                chosen.push(run);
            }
        }
        if chosen.is_empty() {
            bail!("no run has ended yet in {}", store.root().display());
        }
    } else {
        for reference in &args.runs {
            let run = &all[ounce::pick(&all, reference)?];
            if run.status_at(ctx.now) == Status::Running {
                bail!(
                    "{} ({}) is still running, and an archive of it would show a run that \
                     crashed. Wait for it to end, or let the other side follow it with \
                     `ounce share`",
                    run.meta.name,
                    run.meta.id
                );
            }
            if !chosen.iter().any(|r| r.meta.id == run.meta.id) {
                chosen.push(run);
            }
        }
    }

    let extras = extras(&args.with);
    let written = match &args.output {
        Some(path) => {
            let file =
                File::create(path).with_context(|| format!("cannot write {}", path.display()))?;
            let mut out = BufWriter::new(file);
            let written = write_archive(&mut out, &store, &chosen, extras, args.artifacts)?;
            out.flush()?;
            written
        }
        None => {
            if io::stdout().is_terminal() {
                bail!("an archive is not for reading: name a file with -o FILE, or pipe it");
            }
            write_archive(&mut *ctx.out, &store, &chosen, extras, args.artifacts)?
        }
    };
    ctx.out.flush()?;

    // Standard output may be the archive: what there is to say goes beside it.
    eprintln!(
        "{} run{} exported{}, {}",
        chosen.len(),
        plural(chosen.len()),
        args.output
            .as_ref()
            .map(|path| format!(" to {}", path.display()))
            .unwrap_or_default(),
        fmt::bytes(written.bytes)
    );
    let left_out = extras.left_out();
    if !left_out.is_empty() {
        eprintln!(
            "{}",
            ctx.style.dim(&format!(
                "not in it: {} (--with adds them)",
                left_out.join(", ")
            ))
        );
    }
    if written.objects_missing > 0 {
        eprintln!(
            "the contents of {} artifact file{} are not in this store, and so not in the archive",
            written.objects_missing,
            plural(written.objects_missing)
        );
    }
    if !running.is_empty() {
        eprintln!("left out, still running: {}", running.join(", "));
    }
    Ok(())
}

#[derive(Default)]
struct Written {
    bytes: u64,
    objects_missing: usize,
}

fn append(
    archive: &mut tar::Builder<&mut dyn Write>,
    path: &str,
    len: u64,
    mtime: u64,
    data: impl Read,
) -> Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_size(len);
    header.set_mode(0o644);
    header.set_mtime(mtime);
    archive
        .append_data(&mut header, path, data)
        .with_context(|| format!("cannot write {path} into the archive"))
}

fn write_archive(
    out: &mut dyn Write,
    store: &Store,
    runs: &[&RunInfo],
    extras: Extras,
    artifacts: bool,
) -> Result<Written> {
    let mut written = Written::default();
    let mut archive = tar::Builder::new(out);
    let mut objects: BTreeSet<String> = BTreeSet::new();
    for run in runs {
        // The metadata last, as everywhere: whoever unpacks this in order
        // has a run's data before the file that makes it a run.
        for name in GROWING.iter().chain(&ONCE).chain(&DIGESTS) {
            if !extras.allows(name) {
                continue;
            }
            let path = run.dir.join(name);
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let mtime = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_secs());
            let inside = format!("runs/{}/{name}", run.meta.id);
            if GROWING.contains(name) {
                // Without the line a run that crashed may have left half
                // written.
                let mut file = File::open(&path)?;
                let len = peer::complete(&mut file, 0, meta.len())?;
                file.seek(SeekFrom::Start(0))?;
                append(&mut archive, &inside, len, mtime, file.take(len))?;
                written.bytes += len;
            } else {
                let mut bytes = fs::read(&path)?;
                if *name == "meta.json" {
                    bytes = extras.meta(&bytes)?;
                }
                append(&mut archive, &inside, bytes.len() as u64, mtime, &bytes[..])?;
                written.bytes += bytes.len() as u64;
            }
        }
        if artifacts {
            for sha in objects_of(run) {
                if objects.contains(&sha) {
                    continue;
                }
                let path = store.object_path(&sha);
                let Ok(file) = File::open(&path) else {
                    written.objects_missing += 1;
                    continue;
                };
                let len = file.metadata()?.len();
                let inside = format!("objects/{}/{sha}", &sha[..2]);
                append(&mut archive, &inside, len, 0, file.take(len))?;
                written.bytes += len;
                objects.insert(sha);
            }
        }
    }
    archive.finish()?;
    Ok(written)
}

// ---------------------------------------------------------------------------
// import
// ---------------------------------------------------------------------------

/// Where what is being imported waits until it is whole: inside the store
/// it is for, so that moving it into place is one rename.
struct Staging {
    dir: PathBuf,
}

impl Staging {
    fn new(dest: &Store) -> Result<Self> {
        let dir = dest
            .root()
            .join(format!(".incoming-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("runs"))
            .with_context(|| format!("cannot create {}", dir.display()))?;
        Ok(Self { dir })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

pub fn import(ctx: &mut Ctx<'_>, args: &ImportArgs) -> Result<()> {
    // From an archive into the store this command was pointed at; from a
    // store elsewhere into the one found from here.
    let from_archive = args.archive.is_some();
    let dest = if from_archive {
        Store::find_or_create(ctx.dir.as_deref())?
    } else if ctx.link.is_some() {
        Store::find_or_create(None)?
    } else {
        bail!(
            "what to import? Name an archive made by `ounce export`, or a store elsewhere \
             with --remote"
        );
    };
    if let Some(mirror) = dest.mirror() {
        bail!(
            "{} is a copy of {}, kept as that is: import into a store of your own",
            dest.root().display(),
            mirror.source
        );
    }

    let staging = Staging::new(&dest)?;
    let staged = Store::at(&staging.dir);
    let mut ignored = 0usize;
    // Where the contents of artifacts are looked for.
    let objects_from;
    let mut left_running: Vec<String> = Vec::new();
    if let Some(archive) = &args.archive {
        ignored = if archive.as_os_str() == "-" {
            unpack(io::stdin().lock(), &staging.dir)?
        } else {
            let file = File::open(archive)
                .with_context(|| format!("cannot read {}", archive.display()))?;
            unpack(file, &staging.dir)?
        };
        objects_from = staged.clone();
    } else {
        // The copy that --remote just brought up to date.
        let source = ctx.store()?;
        let all = source.runs()?;
        let chosen = choose(&all, &args.runs, ctx.now, &mut left_running)?;
        for run in chosen {
            let into = staged.runs_dir().join(&run.meta.id);
            fs::create_dir_all(&into)?;
            for name in GROWING.iter().chain(&ONCE).chain(&DIGESTS) {
                let from = run.dir.join(name);
                if from.is_file() {
                    fs::copy(&from, into.join(name))
                        .with_context(|| format!("cannot copy {}", from.display()))?;
                }
            }
        }
        objects_from = source;
    }

    // Everything waiting is looked at before anything is moved: either all
    // of it can come in, or nothing does.
    let waiting = staged.runs()?;
    let unreadable = fs::read_dir(staged.runs_dir())
        .map_or(0, Iterator::count)
        .saturating_sub(waiting.len());
    let chosen = if from_archive {
        choose(&waiting, &args.runs, ctx.now, &mut left_running)?
    } else {
        waiting.iter().collect()
    };
    if chosen.is_empty() && left_running.is_empty() {
        bail!(
            "{}",
            if from_archive {
                "there are no runs in that archive"
            } else {
                "there are no runs to import"
            }
        );
    }
    if let Some(id) = &args.rename {
        if chosen.len() != 1 {
            bail!("--as names one run: choose it with -r RUN");
        }
        if !ounce::valid_ident(id) {
            bail!(
                "a run id may only contain letters, digits, '.', '_' and '-' (at most 64), \
                 not start with '.' or '-'; '{id}' does not fit"
            );
        }
    }
    // The runs to bring in, each with the id it gets here, and the ones
    // that are here already.
    let mut plan: Vec<(&RunInfo, String)> = Vec::new();
    let mut already: Vec<&RunInfo> = Vec::new();
    for run in chosen {
        // What a directory is called is what the store will know the run
        // by: the two have to agree.
        if run.dir.file_name().and_then(|name| name.to_str()) != Some(run.meta.id.as_str()) {
            bail!(
                "the run in {} says its id is {}: the archive was not made by ounce, or was \
                 changed since",
                run.dir.display(),
                run.meta.id
            );
        }
        let id = args.rename.clone().unwrap_or_else(|| run.meta.id.clone());
        let target = dest.runs_dir().join(&id);
        if target.exists() {
            let same = args.rename.is_none()
                && RunMeta::load(&target).is_ok_and(|ours| {
                    ours.created == run.meta.created && ours.host == run.meta.host
                });
            if same {
                already.push(run);
                continue;
            }
            bail!(
                "{} already has a different run with the id {id}. To import {} beside it: \
                 ounce import ... -r {} --as ANOTHER-ID",
                dest.root().display(),
                run.meta.name,
                run.meta.id
            );
        }
        plan.push((run, id));
    }

    let mut objects_missing = 0usize;
    // A run that is here already may have come without the contents of its
    // artifacts, and find them in what is imported now.
    let mut objects_added = 0usize;
    for run in &already {
        let (added, _) = bring_objects(run, &objects_from, &dest)?;
        objects_added += added;
    }
    for (run, id) in &plan {
        // The contents of its artifacts first, so that the run is whole the
        // moment it appears.
        let (_, missing) = bring_objects(run, &objects_from, &dest)?;
        objects_missing += missing;
        if *id != run.meta.id {
            rename_in_meta(&run.dir, id)?;
        }
        fs::create_dir_all(dest.runs_dir())?;
        let target = dest.runs_dir().join(id);
        fs::rename(&run.dir, &target)
            .with_context(|| format!("cannot create {}", target.display()))?;
        writeln!(
            ctx.out,
            "imported {} ({id}){}",
            run.meta.name,
            run.last_step()
                .map(|step| format!(", at step {}", fmt::count(step)))
                .unwrap_or_default()
        )?;
    }

    if !already.is_empty() {
        let names: Vec<&str> = already.iter().map(|run| run.meta.name.as_str()).collect();
        writeln!(
            ctx.out,
            "already here: {}{}",
            names.join(", "),
            if objects_added > 0 {
                format!(
                    " (the contents of {objects_added} artifact file{} were added)",
                    plural(objects_added)
                )
            } else {
                String::new()
            }
        )?;
    }
    if !left_running.is_empty() {
        writeln!(
            ctx.out,
            "left out, still running: {}",
            left_running.join(", ")
        )?;
    }
    if objects_missing > 0 {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(&format!(
                "without the contents of {objects_missing} artifact file{}: {}",
                plural(objects_missing),
                if from_archive {
                    "they are not in the archive (ounce export --artifacts puts them there)"
                } else {
                    "import with --artifacts to bring them"
                }
            ))
        )?;
    }
    if unreadable + ignored > 0 {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(&format!(
                "passed over: {} that {} not part of a run",
                match (unreadable, ignored) {
                    (0, files) => format!("{files} file{}", plural(files)),
                    (runs, 0) => format!("{runs} director{}", if runs == 1 { "y" } else { "ies" }),
                    (runs, files) => format!(
                        "{runs} director{} and {files} file{}",
                        if runs == 1 { "y" } else { "ies" },
                        plural(files)
                    ),
                },
                if unreadable + ignored == 1 {
                    "is"
                } else {
                    "are"
                }
            ))
        )?;
    }
    if !plan.is_empty() {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(&format!("into {}", dest.root().display()))
        )?;
    }
    Ok(())
}

/// Copy into `dest` the contents of the artifacts of `run` that it lacks and
/// `from` has, each checked against its hash first. Says how many were
/// copied, and how many `from` does not have either.
fn bring_objects(run: &RunInfo, from: &Store, dest: &Store) -> Result<(usize, usize)> {
    let (mut added, mut missing) = (0, 0);
    for sha in objects_of(run) {
        let target = dest.object_path(&sha);
        if target.is_file() {
            continue;
        }
        let source = from.object_path(&sha);
        if !source.is_file() {
            missing += 1;
            continue;
        }
        let (arrived, _) = ounce::hash_file(&source)?;
        if arrived != sha {
            bail!(
                "an artifact file of {} is damaged: it should hash to {sha}, and hashes to \
                 {arrived}. Nothing of that run was imported",
                run.meta.name
            );
        }
        if let Some(shard) = target.parent() {
            fs::create_dir_all(shard)?;
        }
        let tmp =
            dest.objects_dir()
                .join(format!(".incoming-{}-{}", std::process::id(), &sha[..12]));
        fs::copy(&source, &tmp)
            .and_then(|_| fs::rename(&tmp, &target))
            .inspect_err(|_| {
                let _ = fs::remove_file(&tmp);
            })
            .with_context(|| format!("cannot write {}", target.display()))?;
        added += 1;
    }
    Ok((added, missing))
}

/// The runs asked for, or all of them; never one that is still running,
/// which only its own machine can go on writing.
fn choose<'a>(
    runs: &'a [RunInfo],
    asked: &[String],
    now: f64,
    left_running: &mut Vec<String>,
) -> Result<Vec<&'a RunInfo>> {
    let mut chosen: Vec<&RunInfo> = Vec::new();
    if asked.is_empty() {
        for run in runs {
            if run.status_at(now) == Status::Running {
                left_running.push(run.meta.name.clone());
            } else {
                chosen.push(run);
            }
        }
        return Ok(chosen);
    }
    for reference in asked {
        let run = &runs[ounce::pick(runs, reference)?];
        if run.status_at(now) == Status::Running {
            bail!(
                "{} ({}) is still running: import it when it has ended",
                run.meta.name,
                run.meta.id
            );
        }
        if !chosen.iter().any(|r| r.meta.id == run.meta.id) {
            chosen.push(run);
        }
    }
    Ok(chosen)
}

/// Give the run waiting in `dir` another id, leaving the rest of its
/// metadata as it was written.
fn rename_in_meta(dir: &Path, id: &str) -> Result<()> {
    let path = dir.join("meta.json");
    let mut meta: Value = serde_json::from_slice(&fs::read(&path)?)?;
    if let Some(fields) = meta.as_object_mut() {
        fields.insert("id".to_owned(), Value::from(id));
    }
    let mut bytes = serde_json::to_vec_pretty(&meta)?;
    bytes.push(b'\n');
    fs::write(&path, bytes)?;
    Ok(())
}

/// Where in the staging directory a file of an archive belongs, if it is
/// one that a store has: a file of a run, or the contents of an artifact.
/// Nothing of the name in the archive is used but what was recognised.
fn place(path: &Path) -> Option<PathBuf> {
    let mut parts: Vec<&str> = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_str()?),
            Component::CurDir => {}
            // Up, or from the root: not a place inside a store.
            _ => return None,
        }
    }
    // A tar of the store's directory itself has its name in front.
    if parts.first() == Some(&STORE_DIR) {
        parts.remove(0);
    }
    match parts.as_slice() {
        ["runs", id, name] if ounce::valid_ident(id) => {
            Some(Path::new("runs").join(id).join(peer::known(name)?))
        }
        ["objects", shard, sha] if peer::is_sha256(sha) && sha.get(..2) == Some(*shard) => {
            Some(Path::new("objects").join(shard).join(sha))
        }
        _ => None,
    }
}

/// Unpack what of an archive belongs in a store into `staging`, and say how
/// many files were passed over.
fn unpack(input: impl Read, staging: &Path) -> Result<usize> {
    let mut input = BufReader::new(input);
    let start = input.fill_buf()?;
    let compressed = [
        &[0x1f, 0x8b][..],
        &[0x28, 0xb5, 0x2f, 0xfd],
        &[0xfd, b'7', b'z', b'X', b'Z'],
        b"BZh",
    ];
    if compressed.iter().any(|magic| start.starts_with(magic)) {
        bail!(
            "that archive is compressed: unpack it on the way in, as in \
             `gunzip -c FILE | ounce import -`"
        );
    }
    let mut ignored = 0;
    let mut archive = tar::Archive::new(input);
    let unreadable = "that is not an archive ounce can read";
    for entry in archive.entries().context(unreadable)? {
        let mut entry = entry.context(unreadable)?;
        let kind = entry.header().entry_type();
        if kind.is_dir() {
            continue;
        }
        // Links, devices and the like are nothing a store has.
        let placed = if kind.is_file() {
            place(&entry.path().context(unreadable)?)
        } else {
            None
        };
        let Some(placed) = placed else {
            ignored += 1;
            continue;
        };
        let target = staging.join(placed);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file =
            File::create(&target).with_context(|| format!("cannot write {}", target.display()))?;
        io::copy(&mut entry, &mut file).context(unreadable)?;
    }
    Ok(ignored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_a_store_has_finds_a_place() {
        let sha = "ab".repeat(32);
        let placed = |path: &str| place(Path::new(path));
        assert_eq!(
            placed("runs/a0gapl5f/metrics.jsonl"),
            Some(PathBuf::from("runs/a0gapl5f/metrics.jsonl"))
        );
        assert_eq!(
            placed("./runs/job-17/meta.json"),
            Some(PathBuf::from("runs/job-17/meta.json"))
        );
        assert_eq!(
            placed(".ounce/runs/job-17/code.diff"),
            Some(PathBuf::from("runs/job-17/code.diff"))
        );
        assert_eq!(
            placed(&format!("objects/ab/{sha}")),
            Some(PathBuf::from(format!("objects/ab/{sha}")))
        );
        for odd in [
            "runs/a0gapl5f/stop.json",
            "runs/a0gapl5f/.meta.json.1.tmp",
            "runs/a0gapl5f/sub/metrics.jsonl",
            "runs/../meta.json",
            "runs/a0gapl5f/../../../etc/passwd",
            "../runs/a0gapl5f/meta.json",
            "/runs/a0gapl5f/meta.json",
            "/etc/passwd",
            "runs/.hidden/meta.json",
            "runs/a b/meta.json",
            "mirror.json",
            ".gitignore",
            "runs",
            "",
            &format!("objects/cd/{sha}"),
            &format!("objects/ab/{}", "AB".repeat(32)),
            "objects/ab/short",
            &format!("objects/{sha}"),
        ] {
            assert_eq!(placed(odd), None, "{odd:?}");
        }
    }
}
