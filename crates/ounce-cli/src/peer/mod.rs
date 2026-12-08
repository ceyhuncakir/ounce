//! Reading a store through a pipe to another `ounce`.
//!
//! One side has the runs and only answers; the other asks, and keeps a copy
//! (see [`ounce::Mirror`]). What carries the conversation is not this
//! module's business: `dumbpipe` between two machines, ssh, or a pair of
//! pipes in a test. Whoever provides the pipe provides the encryption.
//!
//! The conversation is requests and replies, each one JSON object on a line.
//! A reply that carries a file says how many bytes follow it. The asking
//! side says where its copy of a growing file ends, so that only the rest is
//! sent, and it can ask again at any time: nothing is remembered on the
//! answering side, which makes a dropped connection cost nothing.
//!
//! The answering side reads what a stranger sent, and the asking side writes
//! files a stranger named. Neither makes a path out of anything it was told
//! without checking it first.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use ounce::{ArtifactRecord, Status, Store};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The version of the conversation this build speaks.
pub const PROTOCOL: u32 = 1;

/// The environment variable that names the program to run in place of
/// `dumbpipe`: one installed somewhere else, or a test's stand-in.
pub const ENV_PIPE: &str = "OUNCE_PIPE";

/// The files of a run that only ever grow, a line at a time.
pub const GROWING: [&str; 6] = [
    "metrics.jsonl",
    "system.jsonl",
    "events.jsonl",
    "tensors.jsonl",
    "artifacts.jsonl",
    "output.jsonl",
];
/// The small files that describe a run and are replaced whole. The digest
/// comes first and the metadata last: a run is not seen until its metadata
/// is there, and a digest must not speak of lines that are not.
pub const DIGESTS: [&str; 2] = ["summary.json", "meta.json"];
/// The files written once, when a run starts.
pub const ONCE: [&str; 2] = ["code.diff", "requirements.txt"];

/// How much of the end of its copy the asking side vouches for.
const TAIL: u64 = 4096;
/// The longest request the answering side reads.
const MAX_REQUEST: u64 = 64 * 1024;
/// The longest reply line the asking side reads: a list of very many runs.
const MAX_REPLY: u64 = 256 * 1024 * 1024;
/// The largest file taken whole into memory.
const MAX_WHOLE: u64 = 64 * 1024 * 1024;
/// How many requests are sent before their replies are read. Small enough
/// that they fit in any pipe's buffer, so neither side waits on the other.
const BATCH: usize = 16;
/// How long to wait for the first answer: the pipe has to be set up first.
const CONNECT: Duration = Duration::from_secs(45);
/// How long to wait for any later piece of an answer.
const PATIENCE: Duration = Duration::from_secs(60);

/// What may leave this machine besides the metrics, the settings and the
/// events of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extras {
    /// The uncommitted changes and the installed packages.
    pub code: bool,
    /// What the program printed.
    pub output: bool,
    /// The command line the program was started with.
    pub command: bool,
}

impl Extras {
    /// Everything.
    pub const ALL: Self = Self {
        code: true,
        output: true,
        command: true,
    };

    /// Whether the file of this name, in a run's directory, may be given
    /// out. No name outside the format is.
    pub fn allows(self, name: &str) -> bool {
        match name {
            "output.jsonl" => self.output,
            "code.diff" | "requirements.txt" => self.code,
            _ => GROWING.contains(&name) || DIGESTS.contains(&name),
        }
    }

    /// A run's `meta.json` as it may be given out: without the command line,
    /// and without a promise of a patch that is not coming, unless those are
    /// shared.
    ///
    /// # Errors
    ///
    /// Fails when `bytes` are not JSON.
    pub fn meta(self, bytes: &[u8]) -> Result<Vec<u8>> {
        if self.code && self.command {
            return Ok(bytes.to_vec());
        }
        let mut meta: Value = serde_json::from_slice(bytes)?;
        if let Some(fields) = meta.as_object_mut() {
            if !self.command && fields.contains_key("command") {
                fields.insert("command".to_owned(), Value::Array(Vec::new()));
            }
            if !self.code
                && let Some(git) = fields.get_mut("git").and_then(Value::as_object_mut)
            {
                if git.remove("patch") == Some(Value::Bool(true)) {
                    git.insert(
                        "patch_note".to_owned(),
                        Value::from("the uncommitted changes were not shared"),
                    );
                }
                git.remove("untracked");
            }
        }
        let mut out = serde_json::to_vec_pretty(&meta)?;
        out.push(b'\n');
        Ok(out)
    }

    /// What is held back, in words for a person.
    pub fn left_out(self) -> Vec<&'static str> {
        [
            (self.output, "what the program printed"),
            (self.code, "the code changes and the package list"),
            (self.command, "the command line"),
        ]
        .into_iter()
        .filter_map(|(shared, what)| (!shared).then_some(what))
        .collect()
    }
}

/// Whether `text` is a SHA-256 as ounce writes one: 64 lowercase hex digits.
pub fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A short mark of some bytes (FNV-1a), to tell whether two copies of them
/// are the same. Against accidents, not against an adversary: the pipe is
/// what keeps those out.
pub fn fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// When a file was last written, in nanoseconds since 1970.
fn mtime_of(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_nanos() as u64)
}

/// Whether a copy stamped `ours` was made from the file stamped `theirs`.
/// A file system may keep a coarser time than it was given, so the stamp
/// may come back rounded down to what the common ones keep.
fn same_time(ours: u64, theirs: u64) -> bool {
    [1, 100, 1_000, 1_000_000, 1_000_000_000, 2_000_000_000]
        .into_iter()
        .any(|unit| ours == theirs / unit * unit)
}

/// Where the last complete line ends in `file`, looking at the bytes from
/// `from` up to `len` only. Without a line end there, that is `from`.
///
/// # Errors
///
/// Fails when the file cannot be read, or is shorter than `len`.
pub fn complete(file: &mut File, from: u64, len: u64) -> io::Result<u64> {
    let mut buf = [0u8; 8192];
    let mut end = len;
    while end > from {
        let start = end.saturating_sub(buf.len() as u64).max(from);
        let chunk = &mut buf[..(end - start) as usize];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(chunk)?;
        if let Some(at) = chunk.iter().rposition(|byte| *byte == b'\n') {
            return Ok(start + at as u64 + 1);
        }
        end = start;
    }
    Ok(from)
}

/// Replace `path` with `bytes`, so that a reader sees the old file or the
/// new one, and stamp it with the time the original was written.
fn replace(path: &Path, bytes: &[u8], mtime: Option<u64>) -> io::Result<()> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let written = (|| {
        let mut file = File::create(&tmp)?;
        file.write_all(bytes)?;
        if let Some(nanos) = mtime {
            file.set_modified(UNIX_EPOCH + Duration::from_nanos(nanos))?;
        }
        drop(file);
        fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

/// Read one line of at most `limit` bytes. `None` at the end of the input.
fn read_line(input: &mut impl BufRead, limit: u64) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    input.take(limit).read_until(b'\n', &mut line)?;
    if line.is_empty() {
        return Ok(None);
    }
    if line.last() != Some(&b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            if line.len() as u64 >= limit {
                "a line longer than this ounce reads"
            } else {
                "the connection ended in the middle of a line"
            },
        ));
    }
    Ok(Some(line))
}

/// What the asking side says. One of `hello`, `list`, `get`, `object` and
/// `stop` is set; the rest go with it.
#[derive(Serialize, Deserialize, Debug, Default, Clone)]
struct Request {
    /// The version the asking side speaks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hello: Option<u32>,
    /// Which runs are there, and how long their files are.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    list: bool,
    /// A file, as `RUN/FILE`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    get: Option<String>,
    /// With `get`, for a file that grows: where the copy ends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    from: Option<u64>,
    /// The mark of the last `tail` bytes of the copy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    check: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tail: Option<u64>,
    /// The contents of an artifact file, by SHA-256.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    object: Option<String>,
    /// With `object`: a run whose artifacts name it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run: Option<String>,
    /// A run to ask to stop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stop: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

/// What the answering side says back.
#[derive(Serialize, Deserialize, Debug, Default)]
struct Reply {
    /// Why the request was refused. Nothing follows such a reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// To `hello`: the version the answering side speaks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hello: Option<u32>,
    /// To `hello`: whether runs may be asked to stop.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    may_stop: bool,
    /// To `hello`: whether the contents of artifacts are given out.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    objects: bool,
    /// To `list`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runs: Option<Vec<Listed>>,
    /// How many bytes follow this line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    len: Option<u64>,
    /// Where in the file those bytes begin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    from: Option<u64>,
    /// When the file was written, in nanoseconds since 1970.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime: Option<u64>,
    /// The file, or its run, is not there (any more).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    gone: bool,
    /// Done, with nothing to send back.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    ok: bool,
}

/// One run in the answer to `list`.
#[derive(Serialize, Deserialize, Debug, Clone)]
struct Listed {
    id: String,
    /// When the run was created: what tells it from another of the same id.
    created: f64,
    files: Vec<ListedFile>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct ListedFile {
    name: String,
    len: u64,
    #[serde(default)]
    mtime: u64,
    /// The mark of the contents, for the small files that describe a run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sum: Option<String>,
}

// ---------------------------------------------------------------------------
// The answering side
// ---------------------------------------------------------------------------

/// What one machine lets another read.
#[derive(Debug, Clone)]
pub struct Share {
    pub store: Store,
    /// The ids of the runs given out. `None` gives out every run, the ones
    /// started later too.
    pub only: Option<BTreeSet<String>>,
    pub extras: Extras,
    /// Whether the contents of artifacts are given out.
    pub artifacts: bool,
    /// Whether the other side may ask a run to stop.
    pub allow_stop: bool,
}

impl Share {
    fn shares(&self, id: &str) -> bool {
        ounce::valid_ident(id) && self.only.as_ref().is_none_or(|only| only.contains(id))
    }

    /// The directory of a run that is given out, if it is there.
    fn dir(&self, id: &str) -> Option<PathBuf> {
        if !self.shares(id) {
            return None;
        }
        let dir = self.store.runs_dir().join(id);
        dir.join("meta.json").is_file().then_some(dir)
    }

    fn listing(&self) -> Result<Vec<Listed>> {
        let mut listed = Vec::new();
        for run in self.store.runs()? {
            if !self.shares(&run.meta.id) {
                continue;
            }
            let mut files = Vec::new();
            for name in DIGESTS.iter().chain(&GROWING).chain(&ONCE) {
                if !self.extras.allows(name) {
                    continue;
                }
                let path = run.dir.join(name);
                let Ok(meta) = fs::metadata(&path) else {
                    continue;
                };
                let mut file = ListedFile {
                    name: (*name).to_owned(),
                    len: meta.len(),
                    mtime: mtime_of(&meta),
                    sum: None,
                };
                if DIGESTS.contains(name) {
                    // Small, and the ones every look at a run depends on:
                    // compared by what is in them, not by when they were
                    // written.
                    let Ok(bytes) = self.whole(&path, name) else {
                        continue;
                    };
                    file.len = bytes.len() as u64;
                    file.sum = Some(fingerprint(&bytes));
                }
                files.push(file);
            }
            listed.push(Listed {
                id: run.meta.id,
                created: run.meta.created,
                files,
            });
        }
        Ok(listed)
    }

    /// A file that is sent whole, as it may be given out.
    fn whole(&self, path: &Path, name: &str) -> Result<Vec<u8>> {
        let bytes = fs::read(path)?;
        if name == "meta.json" {
            return self.extras.meta(&bytes);
        }
        Ok(bytes)
    }
}

fn send(output: &mut impl Write, reply: &Reply) -> Result<()> {
    serde_json::to_writer(&mut *output, reply)?;
    output.write_all(b"\n")?;
    Ok(())
}

fn refuse(output: &mut impl Write, why: impl Into<String>) -> Result<()> {
    send(
        output,
        &Reply {
            error: Some(why.into()),
            ..Reply::default()
        },
    )
}

fn gone(output: &mut impl Write) -> Result<()> {
    send(
        output,
        &Reply {
            gone: true,
            ..Reply::default()
        },
    )
}

/// Send exactly `len` bytes of `file`, from where it stands.
fn send_bytes(output: &mut impl Write, file: &mut File, len: u64) -> Result<()> {
    let sent = io::copy(&mut file.take(len), output)?;
    if sent != len {
        // The reply promised more than there turned out to be; nothing said
        // after this would be understood.
        bail!("a file became shorter while it was being sent");
    }
    Ok(())
}

/// Answer requests from `input` on `output` until the other side hangs up.
///
/// # Errors
///
/// Fails when the connection breaks, or when a reply could not be finished
/// as it was begun. A request that cannot be granted is refused in a reply,
/// and is not an error here.
pub fn serve(share: &Share, input: impl Read, mut output: impl Write) -> Result<()> {
    let mut input = BufReader::new(input);
    loop {
        let line = match read_line(&mut input, MAX_REQUEST) {
            Ok(Some(line)) => line,
            Ok(None) => return Ok(()),
            // The other side went away in the middle of a word.
            Err(e) if e.kind() == io::ErrorKind::InvalidData => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        match serde_json::from_slice::<Request>(&line) {
            Ok(request) => answer(share, &request, &mut output)?,
            Err(_) => refuse(&mut output, "that is not a request ounce understands")?,
        }
        output.flush()?;
    }
}

fn answer(share: &Share, request: &Request, output: &mut impl Write) -> Result<()> {
    if request.hello.is_some() {
        // Whatever version was asked for, say ours: the asking side decides
        // whether it can go on.
        return send(
            output,
            &Reply {
                hello: Some(PROTOCOL),
                may_stop: share.allow_stop,
                objects: share.artifacts,
                ..Reply::default()
            },
        );
    }
    if request.list {
        return match share.listing() {
            Ok(runs) => send(
                output,
                &Reply {
                    runs: Some(runs),
                    ..Reply::default()
                },
            ),
            Err(e) => refuse(output, format!("the runs cannot be listed: {e:#}")),
        };
    }
    if let Some(target) = &request.get {
        return answer_get(share, target, request, output);
    }
    if let Some(sha) = &request.object {
        return answer_object(share, sha, request.run.as_deref(), output);
    }
    if let Some(id) = &request.stop {
        return answer_stop(share, id, request.reason.as_deref().unwrap_or(""), output);
    }
    refuse(output, "this ounce does not know that request")
}

fn answer_get(
    share: &Share,
    target: &str,
    request: &Request,
    output: &mut impl Write,
) -> Result<()> {
    let Some((id, name)) = target.split_once('/') else {
        return refuse(output, "a file is asked for as RUN/FILE");
    };
    // Only names of the format, and of those only the ones given out: this
    // is also what keeps `..` and its like from ever becoming a path.
    if !share.extras.allows(name) {
        return refuse(output, format!("{name} is not shared"));
    }
    let Some(dir) = share.dir(id) else {
        return gone(output);
    };
    let path = dir.join(name);
    if !GROWING.contains(&name) {
        let Ok(meta) = fs::metadata(&path) else {
            return gone(output);
        };
        if meta.len() > MAX_WHOLE {
            return refuse(output, format!("{name} is too large to send"));
        }
        let bytes = match share.whole(&path, name) {
            Ok(bytes) => bytes,
            Err(e) => return refuse(output, format!("{name} cannot be read: {e:#}")),
        };
        send(
            output,
            &Reply {
                len: Some(bytes.len() as u64),
                mtime: Some(mtime_of(&meta)),
                ..Reply::default()
            },
        )?;
        output.write_all(&bytes)?;
        return Ok(());
    }

    let Ok(mut file) = File::open(&path) else {
        return gone(output);
    };
    let len = file.metadata()?.len();
    let from = request.from.unwrap_or(0);
    // Go on from where the copy ends only if it is a copy of this file: a
    // run deleted and started again under the same id is another file.
    let same = from <= len
        && match (&request.check, request.tail) {
            (Some(check), Some(tail)) if tail <= from && tail <= TAIL => {
                let mut end = vec![0u8; tail as usize];
                file.seek(SeekFrom::Start(from - tail))?;
                file.read_exact(&mut end)?;
                fingerprint(&end) == *check
            }
            (None, _) => true,
            _ => false,
        };
    let start = if same { from } else { 0 };
    // Never a line that is still being written.
    let end = complete(&mut file, start, len)?;
    send(
        output,
        &Reply {
            from: Some(start),
            len: Some(end - start),
            ..Reply::default()
        },
    )?;
    file.seek(SeekFrom::Start(start))?;
    send_bytes(output, &mut file, end - start)
}

fn answer_object(
    share: &Share,
    sha: &str,
    run: Option<&str>,
    output: &mut impl Write,
) -> Result<()> {
    if !share.artifacts {
        return refuse(output, "the contents of artifacts are not shared");
    }
    if !is_sha256(sha) {
        return refuse(output, "an object is asked for by its SHA-256");
    }
    // Only what a shared run points at: the store holds the files of every
    // run, the ones not given out too.
    let Some(dir) = run.and_then(|id| share.dir(id)) else {
        return gone(output);
    };
    let records: Vec<ArtifactRecord> =
        ounce::read_jsonl(&dir.join("artifacts.jsonl")).unwrap_or_default();
    let named = records
        .iter()
        .filter(|record| record.stored)
        .flat_map(|record| &record.files)
        .any(|file| file.sha256 == sha);
    if !named {
        return refuse(output, "that run has no such object");
    }
    let Ok(mut file) = File::open(share.store.object_path(sha)) else {
        return gone(output);
    };
    let len = file.metadata()?.len();
    send(
        output,
        &Reply {
            len: Some(len),
            ..Reply::default()
        },
    )?;
    send_bytes(output, &mut file, len)
}

fn answer_stop(share: &Share, id: &str, reason: &str, output: &mut impl Write) -> Result<()> {
    if !share.allow_stop {
        return refuse(
            output,
            "runs cannot be stopped through this share (it was not started with --allow-stop)",
        );
    }
    if share.dir(id).is_none() {
        return gone(output);
    }
    let run = match share.store.run(id) {
        Ok(run) => run,
        Err(e) => return refuse(output, format!("{e}")),
    };
    if run.status() != Status::Running {
        return refuse(output, format!("{} is not running", run.meta.name));
    }
    match run.request_stop(reason) {
        Ok(()) => send(
            output,
            &Reply {
                ok: true,
                ..Reply::default()
            },
        ),
        Err(e) => refuse(output, format!("{e}")),
    }
}

// ---------------------------------------------------------------------------
// The asking side
// ---------------------------------------------------------------------------

/// Reads what another thread reads for it, and gives up when nothing has
/// come for too long: a pipe to another machine can go quiet without ever
/// closing.
struct Patient {
    chunks: Receiver<io::Result<Vec<u8>>>,
    current: Vec<u8>,
    at: usize,
    patience: Duration,
}

impl Patient {
    fn new(mut source: impl Read + Send + 'static) -> Self {
        // A few chunks ahead at most: a slow disk here holds the sender back
        // instead of filling memory.
        let (tx, chunks) = mpsc::sync_channel(8);
        std::thread::spawn(move || {
            loop {
                let mut chunk = vec![0u8; 64 * 1024];
                match source.read(&mut chunk) {
                    Ok(0) => return,
                    Ok(n) => {
                        chunk.truncate(n);
                        if tx.send(Ok(chunk)).is_err() {
                            return;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            }
        });
        Self {
            chunks,
            current: Vec::new(),
            at: 0,
            patience: CONNECT,
        }
    }
}

impl Read for Patient {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.at == self.current.len() {
            match self.chunks.recv_timeout(self.patience) {
                Ok(Ok(chunk)) => {
                    self.current = chunk;
                    self.at = 0;
                }
                Ok(Err(e)) => return Err(e),
                Err(RecvTimeoutError::Disconnected) => return Ok(0),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "no answer from the other machine in {} seconds",
                            self.patience.as_secs()
                        ),
                    ));
                }
            }
        }
        let n = buf.len().min(self.current.len() - self.at);
        buf[..n].copy_from_slice(&self.current[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// The program that carries the conversation, and what it said for itself.
struct Pipe {
    child: Child,
    said: Arc<Mutex<Vec<u8>>>,
}

/// A piece of a run that the copy lacks.
enum Want {
    /// A file that is replaced whole.
    Whole { name: &'static str },
    /// The rest of a file that grows, from where the copy ends.
    More { name: &'static str, from: u64 },
}

/// The asking end of a conversation.
pub struct Client {
    replies: BufReader<Patient>,
    requests: Box<dyn Write + Send>,
    pipe: Option<Pipe>,
    may_stop: bool,
    objects: bool,
    /// Something went wrong in the conversation: see [`Client::give_up`].
    broken: bool,
}

impl Drop for Client {
    fn drop(&mut self) {
        // Hang up: the end of its input is what tells the pipe, and through
        // it the other side, that nothing more will be asked.
        self.requests = Box::new(io::sink());
        let Some(mut pipe) = self.pipe.take() else {
            return;
        };
        if self.broken {
            // Nothing left to end well, and a command that goes on (the
            // dashboard, a follower) must not collect dead programs.
            let _ = pipe.child.kill();
            let _ = pipe.child.wait();
        }
        // Otherwise it is left to say goodbye by itself, which takes it
        // about a second that the command need not wait for. Cut off
        // instead, it would leave the other side counting a reader that is
        // gone.
    }
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("may_stop", &self.may_stop)
            .field("objects", &self.objects)
            .finish_non_exhaustive()
    }
}

/// The name of one of the format's files, as this build spells it: what the
/// other side called a file is never used for a path.
pub fn known(name: &str) -> Option<&'static str> {
    DIGESTS
        .iter()
        .chain(&GROWING)
        .chain(&ONCE)
        .find(|known| **known == name)
        .copied()
}

impl Client {
    /// Start the conversation over a pipe that is already there.
    ///
    /// # Errors
    ///
    /// Fails when the other end does not answer as an `ounce` of this
    /// version would.
    #[cfg(test)]
    pub fn over(
        replies: impl Read + Send + 'static,
        requests: impl Write + Send + 'static,
    ) -> Result<Self> {
        let mut client = Self {
            replies: BufReader::new(Patient::new(replies)),
            requests: Box::new(requests),
            pipe: None,
            may_stop: false,
            objects: false,
            broken: false,
        };
        client.greet()?;
        Ok(client)
    }

    /// Reach the machine that printed `ticket`, through `dumbpipe`.
    ///
    /// # Errors
    ///
    /// Fails when `dumbpipe` is not installed, when the other machine cannot
    /// be reached, and when what answers is not an `ounce` of this version.
    pub fn dial(ticket: &str) -> Result<Self> {
        // It becomes an argument of another program: nothing that could be
        // taken for an option, or for two arguments.
        if ticket.is_empty()
            || ticket.starts_with('-')
            || ticket.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            bail!("that is not a ticket: it is the one word that `ounce share` printed");
        }
        let program = std::env::var_os(ENV_PIPE)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "dumbpipe".into());
        let mut child = Command::new(&program)
            .arg("connect")
            .arg(ticket)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| match e.kind() {
                io::ErrorKind::NotFound => anyhow!(
                    "dumbpipe is needed to read runs shared from another machine, and is not \
                     installed (cargo install dumbpipe)"
                ),
                _ => anyhow::Error::new(e).context("cannot run dumbpipe"),
            })?;
        let (Some(stdin), Some(stdout), Some(mut stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            bail!("cannot talk to dumbpipe");
        };
        let said = Arc::new(Mutex::new(Vec::new()));
        let heard = Arc::clone(&said);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 1024];
            while let Ok(n @ 1..) = stderr.read(&mut chunk) {
                let mut said = heard.lock().unwrap_or_else(PoisonError::into_inner);
                said.extend_from_slice(&chunk[..n]);
                // The end of it is what explains a failure.
                let extra = said.len().saturating_sub(4096);
                said.drain(..extra);
            }
        });
        let mut client = Self {
            replies: BufReader::new(Patient::new(stdout)),
            requests: Box::new(stdin),
            pipe: Some(Pipe { child, said }),
            may_stop: false,
            objects: false,
            broken: false,
        };
        if let Err(e) = client.greet() {
            client.broken = true;
            // What the pipe printed says more than "it ended".
            let said = client.said();
            if said.is_empty() {
                return Err(e);
            }
            bail!("{e:#} (dumbpipe said: {said})");
        }
        Ok(client)
    }

    /// End a conversation in which something went wrong. Whatever came
    /// next on it could not be trusted to answer what was asked, so the
    /// program carrying it is stopped rather than let finish.
    pub fn give_up(mut self) {
        self.broken = true;
    }

    /// What the program carrying the conversation printed about itself,
    /// without the lines that are not for people.
    pub fn said(&self) -> String {
        let Some(pipe) = &self.pipe else {
            return String::new();
        };
        let said = pipe.said.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&said)
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("using secret key"))
            .collect::<Vec<_>>()
            .join("; ")
    }

    fn greet(&mut self) -> Result<()> {
        let hello = self
            .ask(&Request {
                hello: Some(PROTOCOL),
                ..Request::default()
            })
            .context("the other machine did not answer")?;
        match hello.hello {
            Some(PROTOCOL) => {}
            Some(theirs) => bail!(
                "the other machine speaks version {theirs} of ounce's sharing, and this ounce \
                 version {PROTOCOL}: the older of the two needs an upgrade"
            ),
            None => bail!("what answered is not ounce"),
        }
        self.may_stop = hello.may_stop;
        self.objects = hello.objects;
        self.replies.get_mut().patience = PATIENCE;
        Ok(())
    }

    fn write(&mut self, request: &Request) -> Result<()> {
        serde_json::to_writer(&mut self.requests, request)?;
        self.requests.write_all(b"\n")?;
        Ok(())
    }

    fn reply(&mut self) -> Result<Reply> {
        let Some(line) = read_line(&mut self.replies, MAX_REPLY)? else {
            bail!("the connection ended");
        };
        let reply: Reply =
            serde_json::from_slice(&line).context("the other machine's answer is not ounce's")?;
        if let Some(error) = reply.error {
            bail!("{error}");
        }
        Ok(reply)
    }

    fn ask(&mut self, request: &Request) -> Result<Reply> {
        self.write(request)?;
        self.requests.flush()?;
        self.reply()
    }

    /// Bring the copy of the other machine's runs in `mirror` up to date,
    /// with the contents of their artifacts if `artifacts` says so.
    ///
    /// # Errors
    ///
    /// Fails when the connection breaks, when the other side refuses or
    /// sends something this side will not write, and when the copy cannot be
    /// written. The copy stays readable: what arrived, arrived whole.
    pub fn sync(&mut self, mirror: &Path, artifacts: bool) -> Result<()> {
        let runs = mirror.join("runs");
        fs::create_dir_all(&runs).with_context(|| format!("cannot create {}", runs.display()))?;
        let listing = self
            .ask(&Request {
                list: true,
                ..Request::default()
            })?
            .runs
            .context("the other machine did not list its runs")?;
        if let Some(odd) = listing.iter().find(|run| !ounce::valid_ident(&run.id)) {
            bail!(
                "the other machine named a run {:?}, which no run can be called",
                odd.id
            );
        }
        // Runs deleted over there, or no longer shared, go here too.
        if let Ok(entries) = fs::read_dir(&runs) {
            for entry in entries.filter_map(std::result::Result::ok) {
                let name = entry.file_name();
                if !listing.iter().any(|run| *run.id == *name) && entry.path().is_dir() {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
        }

        let mut plans: Vec<(PathBuf, &Listed, Vec<Want>)> = Vec::new();
        for run in &listing {
            let dir = runs.join(&run.id);
            // The same id, made at another time: another run.
            if created(&dir).is_some_and(|ours| ours != run.created) {
                fs::remove_dir_all(&dir)
                    .with_context(|| format!("cannot replace {}", dir.display()))?;
            }
            // A file that is no longer there, or no longer shared, goes
            // from the copy too. Not the two that make it a run: those
            // go with the run.
            for name in GROWING.iter().chain(&ONCE) {
                if !run.files.iter().any(|file| file.name == *name) {
                    let _ = fs::remove_file(dir.join(name));
                }
            }
            let wants = plan(&dir, run);
            if !wants.is_empty() {
                plans.push((dir, run, wants));
            }
        }
        // Several runs to a round trip, their replies read in the order the
        // requests were written.
        let mut next = 0;
        while next < plans.len() {
            let mut end = next;
            let mut requests = 0;
            while end < plans.len() && (end == next || requests + plans[end].2.len() <= BATCH) {
                requests += plans[end].2.len();
                end += 1;
            }
            for (dir, run, wants) in &plans[next..end] {
                for want in wants {
                    let request = request_for(dir, &run.id, want)?;
                    self.write(&request)?;
                }
            }
            self.requests.flush()?;
            for (dir, _, wants) in &plans[next..end] {
                self.receive(dir, wants)?;
            }
            next = end;
        }
        if artifacts {
            self.fetch_objects(mirror, &listing)?;
        }
        Ok(())
    }

    /// Read the replies to one run's requests, and write what they carry.
    fn receive(&mut self, dir: &Path, wants: &[Want]) -> Result<()> {
        fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        // The files that describe the run were read first and are written
        // last: whatever they speak of has arrived by then.
        let mut described: Vec<(&'static str, Vec<u8>)> = Vec::new();
        for want in wants {
            let reply = self.reply()?;
            if reply.gone {
                continue;
            }
            let len = reply
                .len
                .context("the other machine sent a file without its length")?;
            match *want {
                Want::Whole { name } => {
                    if len > MAX_WHOLE {
                        bail!("the other machine sent a {name} too large to be one");
                    }
                    let mut bytes = vec![0u8; len as usize];
                    self.replies
                        .read_exact(&mut bytes)
                        .with_context(|| format!("the connection ended in the middle of {name}"))?;
                    if DIGESTS.contains(&name) {
                        described.push((name, bytes));
                    } else {
                        let path = dir.join(name);
                        replace(&path, &bytes, reply.mtime)
                            .with_context(|| format!("cannot write {}", path.display()))?;
                    }
                }
                Want::More { name, from } => {
                    let start = reply.from.unwrap_or(0);
                    if start != from && start != 0 {
                        bail!(
                            "the other machine answered from a place in {name} it was not asked about"
                        );
                    }
                    let path = dir.join(name);
                    // Written at its place, not appended: two commands that
                    // bring the same copy up to date at once write the same
                    // bytes to the same places.
                    let mut file = OpenOptions::new()
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(&path)
                        .with_context(|| format!("cannot write {}", path.display()))?;
                    file.seek(SeekFrom::Start(start))?;
                    let copied = io::copy(&mut (&mut self.replies).take(len), &mut file)
                        .with_context(|| format!("while receiving {name}"))?;
                    if copied != len {
                        bail!("the connection ended in the middle of {name}");
                    }
                    if start == 0 {
                        // Begun (again) from the start: whatever was here
                        // before was another file, and may have been longer.
                        file.set_len(len)?;
                    }
                }
            }
        }
        described.sort_by_key(|(name, _)| *name == "meta.json");
        for (name, bytes) in described {
            let path = dir.join(name);
            replace(&path, &bytes, None)
                .with_context(|| format!("cannot write {}", path.display()))?;
        }
        Ok(())
    }

    /// Fetch the artifact contents that the copied runs name and the copy
    /// lacks, checking each against its hash before keeping it.
    fn fetch_objects(&mut self, mirror: &Path, listing: &[Listed]) -> Result<()> {
        if !self.objects {
            bail!(
                "the contents of artifacts are not shared: the other side has to start with \
                 `ounce share --artifacts`"
            );
        }
        let store = Store::at(mirror);
        for run in listing {
            let path = store.runs_dir().join(&run.id).join("artifacts.jsonl");
            let records: Vec<ArtifactRecord> = ounce::read_jsonl(&path).unwrap_or_default();
            let files = records
                .iter()
                .filter(|record| record.stored)
                .flat_map(|record| &record.files);
            for file in files {
                if !is_sha256(&file.sha256) {
                    bail!(
                        "an artifact of run {} names its contents {:?}, which is not a SHA-256",
                        run.id,
                        file.sha256
                    );
                }
                let target = store.object_path(&file.sha256);
                if !target.is_file() {
                    self.fetch_object(&store, &run.id, &file.sha256, &target)?;
                }
            }
        }
        Ok(())
    }

    fn fetch_object(&mut self, store: &Store, run: &str, sha: &str, target: &Path) -> Result<()> {
        let reply = self.ask(&Request {
            object: Some(sha.to_owned()),
            run: Some(run.to_owned()),
            ..Request::default()
        })?;
        if reply.gone {
            // Deleted over there; `ounce get` will say what is missing.
            return Ok(());
        }
        let len = reply
            .len
            .context("the other machine sent an object without its length")?;
        let objects = store.objects_dir();
        fs::create_dir_all(&objects)?;
        let tmp = objects.join(format!(".incoming-{}-{}", std::process::id(), &sha[..12]));
        let received = (|| -> Result<()> {
            let mut file = File::create(&tmp)?;
            let copied = io::copy(&mut (&mut self.replies).take(len), &mut file)?;
            drop(file);
            if copied != len {
                bail!("the connection ended in the middle of an artifact");
            }
            let (arrived, _) = ounce::hash_file(&tmp)?;
            if arrived != sha {
                bail!("an artifact arrived damaged: asked for {sha}, received {arrived}");
            }
            if let Some(shard) = target.parent() {
                fs::create_dir_all(shard)?;
            }
            fs::rename(&tmp, target)?;
            Ok(())
        })();
        if received.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        received
    }

    /// Ask a run on the other machine to stop.
    ///
    /// # Errors
    ///
    /// Fails when the share does not allow it, when the run is not running
    /// (any more), and when the connection breaks.
    pub fn stop(&mut self, id: &str, reason: &str) -> Result<()> {
        if !self.may_stop {
            bail!(
                "runs cannot be stopped through this share: the other side has to start with \
                 `ounce share --allow-stop`"
            );
        }
        let reply = self.ask(&Request {
            stop: Some(id.to_owned()),
            reason: Some(reason.to_owned()),
            ..Request::default()
        })?;
        if reply.gone {
            bail!("that run is not there any more");
        }
        Ok(())
    }
}

/// When the run copied into `dir` was created, if there is a copy.
fn created(dir: &Path) -> Option<f64> {
    let bytes = fs::read(dir.join("meta.json")).ok()?;
    let meta: Value = serde_json::from_slice(&bytes).ok()?;
    meta.get("created")?.as_f64()
}

/// What of a run the copy in `dir` lacks. The files that describe the run
/// come first: they are read before the data they speak of.
fn plan(dir: &Path, run: &Listed) -> Vec<Want> {
    let mut wants = Vec::new();
    for name in DIGESTS.iter().chain(&GROWING).chain(&ONCE) {
        // A name this build does not know is one for a later version.
        let Some(listed) = run.files.iter().find(|file| file.name == *name) else {
            continue;
        };
        let Some(name) = known(&listed.name) else {
            continue;
        };
        let path = dir.join(name);
        if GROWING.contains(&name) {
            let ours = fs::metadata(&path).map_or(0, |meta| meta.len());
            if ours < listed.len {
                wants.push(Want::More { name, from: ours });
            } else if ours > listed.len {
                // Longer than the original: not a copy of it.
                wants.push(Want::More { name, from: 0 });
            }
        } else if let Some(sum) = &listed.sum {
            if fs::read(&path).map_or(true, |ours| fingerprint(&ours) != *sum) {
                wants.push(Want::Whole { name });
            }
        } else {
            let same = fs::metadata(&path).is_ok_and(|ours| {
                ours.len() == listed.len && same_time(mtime_of(&ours), listed.mtime)
            });
            if !same {
                wants.push(Want::Whole { name });
            }
        }
    }
    wants
}

/// The request that asks for `want` of the run `id`, whose copy is in `dir`.
fn request_for(dir: &Path, id: &str, want: &Want) -> Result<Request> {
    let mut request = Request::default();
    match *want {
        Want::Whole { name } => request.get = Some(format!("{id}/{name}")),
        Want::More { name, from } => {
            request.get = Some(format!("{id}/{name}"));
            request.from = Some(from);
            if from > 0 {
                // Vouch for the end of the copy, so that the rest is only
                // sent if it is the rest of this.
                let tail = from.min(TAIL);
                let path = dir.join(name);
                let mut file =
                    File::open(&path).with_context(|| format!("cannot read {}", path.display()))?;
                let mut end = vec![0u8; tail as usize];
                file.seek(SeekFrom::Start(from - tail))?;
                file.read_exact(&mut end)?;
                request.check = Some(fingerprint(&end));
                request.tail = Some(tail);
            }
        }
    }
    Ok(request)
}

#[cfg(test)]
mod tests;
