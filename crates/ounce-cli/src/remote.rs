//! Reading a store that lives on another machine.
//!
//! Nothing runs over there except `rsync`. A store is plain files, most of
//! them only ever appended to, so keeping a local copy up to date costs
//! little: each sync sends what was added since the last one. Every command
//! then reads the copy exactly as it would read a local store.
//!
//! The copy is marked as one (see [`ounce::Mirror`]), so that runs in it are
//! judged as of the last sync and nothing is edited there by mistake.
//!
//! A store can also be one that somebody shares with `ounce share`, named by
//! the ticket that command printed: `peer:TICKET`. Then there is no path to
//! read and no rsync; the copy is kept up to date by asking the `ounce` on
//! the other side for what it lacks (see [`crate::peer`]).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use ounce::{Mirror, STORE_DIR, Store};

use crate::peer;

/// The environment variable that names a remote store for every command.
pub const ENV_REMOTE: &str = "OUNCE_REMOTE";
/// The environment variable that replaces the `ssh` command used to reach
/// it: for another port, a jump host, or a test.
pub const ENV_SSH: &str = "OUNCE_SSH";
/// What a store shared with `ounce share` is written with, before its
/// ticket.
pub const PEER: &str = "peer:";

/// A store somewhere else, and where its copy is kept here.
#[derive(Clone, Debug)]
pub struct Remote {
    /// As the user wrote it: `host:path`, a path, or `peer:TICKET`.
    spec: String,
    /// The machine to reach over ssh; `None` for a path on this one (a
    /// network mount, say).
    host: Option<String>,
    /// The store directory over there, ending in `.ounce`.
    path: String,
    /// The local copy.
    mirror: PathBuf,
    /// Set for a store that is shared rather than read where it lies.
    peer: Option<Peer>,
}

/// A store that another `ounce` hands out, and the conversation with it.
#[derive(Clone, Debug)]
struct Peer {
    /// What `ounce share` printed over there: whoever holds it may read.
    ticket: String,
    /// Kept open from one sync to the next, and shared by every copy of
    /// the [`Remote`], since setting it up takes longer than a sync does.
    client: Arc<Mutex<Option<peer::Client>>>,
}

/// A store's source as it is shown and written down. A ticket is long, and
/// it is a key: its beginning is enough to recognise it by.
pub fn brief(source: &str) -> String {
    match source.strip_prefix(PEER) {
        Some(ticket) if ticket.chars().count() > 16 => {
            let start: String = ticket.chars().take(12).collect();
            format!("{PEER}{start}...")
        }
        _ => source.to_owned(),
    }
}

/// Whether rsync's complaint is that the store's own directory is not there,
/// as opposed to a file inside it having gone since it was listed.
///
/// The two rsyncs in use say it differently. GNU rsync:
/// `change_dir "/data/.ounce/runs" failed: No such file or directory (2)`.
/// The one macOS ships: `error: /data/.ounce/runs/: (l)stat: No such file or
/// directory`.
fn store_is_missing(said: &str, store: &str) -> bool {
    let runs = format!("{}/runs", store.trim_end_matches('/'));
    said.lines()
        .filter(|line| line.contains("No such file or directory"))
        .any(|line| {
            line.contains("change_dir")
                || line.match_indices(&runs).any(|(at, _)| {
                    // The directory itself, not something below it.
                    let after = line[at + runs.len()..].trim_start_matches('/');
                    !after.starts_with(|c: char| c.is_alphanumeric() || c == '.' || c == '_')
                })
        })
}

/// What a sync should bring along.
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncOptions {
    /// Also copy the contents of artifacts, which can be large.
    pub artifacts: bool,
    /// Never ask for a password: for syncs while the dashboard has the
    /// screen.
    pub unattended: bool,
}

/// Where copies of remote stores are kept: `$XDG_CACHE_HOME/ounce`, or
/// `~/.cache/ounce`.
pub fn cache_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|home| PathBuf::from(home).join(".cache"))
        })
        .unwrap_or_else(std::env::temp_dir);
    base.join("ounce")
}

/// A stable, readable directory name for a spec: `gpu_work_proj-1a2b3c4d`.
fn slug(spec: &str) -> String {
    let readable: String = spec
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let readable = readable.trim_matches('_');
    // FNV-1a: two specs that read alike must not share a copy.
    let hash = spec.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    let kept: String = readable.chars().take(48).collect();
    format!("{kept}-{:08x}", hash as u32)
}

impl Remote {
    /// Understand `host:path`, `user@host:path` or a plain path. The path
    /// may name the `.ounce` directory or the directory around it.
    ///
    /// # Errors
    ///
    /// Fails when nothing is given, or a colon has no host in front of it.
    pub fn parse(spec: &str, cache: &Path) -> Result<Self> {
        let spec = spec.trim();
        if spec.is_empty() {
            bail!("a remote store is written host:path, or as a path");
        }
        if let Some(ticket) = spec.strip_prefix(PEER) {
            let ticket = ticket.trim();
            if ticket.is_empty() {
                bail!("{PEER} is followed by the ticket that `ounce share` printed");
            }
            return Ok(Self {
                spec: format!("{PEER}{ticket}"),
                host: None,
                path: String::new(),
                // Not the ticket itself: a directory name is seen by more
                // eyes than a key should be.
                mirror: cache
                    .join("remotes")
                    .join(format!("peer-{}", peer::fingerprint(ticket.as_bytes()))),
                peer: Some(Peer {
                    ticket: ticket.to_owned(),
                    client: Arc::default(),
                }),
            });
        }
        // As rsync and scp read it: a colon before any slash names a host.
        let (host, path) = match (spec.find(':'), spec.find('/')) {
            (Some(colon), slash) if slash.is_none_or(|slash| colon < slash) => {
                let (host, path) = (&spec[..colon], &spec[colon + 1..]);
                if host.is_empty() || host.starts_with('-') {
                    bail!("'{spec}' does not name a host before the colon");
                }
                (Some(host.to_owned()), path)
            }
            _ => (None, spec),
        };
        let path = path.trim_end_matches('/');
        let path = match (path, host.is_some()) {
            // Nothing after the colon: the home directory over there.
            ("", true) => STORE_DIR.to_owned(),
            ("", false) => format!("/{STORE_DIR}"),
            (path, _) if path == STORE_DIR || path.ends_with(&format!("/{STORE_DIR}")) => {
                path.to_owned()
            }
            (path, _) => format!("{path}/{STORE_DIR}"),
        };
        // The same store written two ways should be one copy.
        let canonical = match &host {
            Some(host) => format!("{host}:{path}"),
            None => path.clone(),
        };
        Ok(Self {
            spec: spec.to_owned(),
            host,
            mirror: cache.join("remotes").join(slug(&canonical)),
            path,
            peer: None,
        })
    }

    /// As the user wrote it.
    pub fn spec(&self) -> &str {
        &self.spec
    }

    /// As it is shown: see [`brief`].
    pub fn shown(&self) -> String {
        brief(&self.spec)
    }

    /// The local copy: a store like any other.
    pub fn mirror(&self) -> &Path {
        &self.mirror
    }

    /// What rsync is told to read from, for a path under the store.
    fn source(&self, below: &str) -> String {
        match &self.host {
            Some(host) => format!("{host}:{}/{below}", self.path),
            None => format!("{}/{below}", self.path),
        }
    }

    /// The remote-shell command for rsync, when there is a host to reach.
    fn shell(&self, unattended: bool) -> Option<String> {
        self.host.as_ref()?;
        if let Some(own) = std::env::var(ENV_SSH).ok().filter(|v| !v.trim().is_empty()) {
            return Some(own);
        }
        // One connection, reused: the first sync logs in, the rest ride
        // along, which makes each of them a fraction of a second.
        let sockets = self.mirror.parent().unwrap_or(&self.mirror).join("ssh");
        let _ = fs::create_dir_all(&sockets);
        let mut command = format!(
            "ssh -o ControlMaster=auto -o ControlPersist=120 -o 'ControlPath={}/%C'",
            sockets.display()
        );
        if unattended {
            command.push_str(" -o BatchMode=yes");
        }
        Some(command)
    }

    fn rsync(&self, unattended: bool, args: &[&str]) -> Result<()> {
        let mut command = Command::new("rsync");
        command.args(["--archive", "--timeout=60"]);
        if let Some(shell) = self.shell(unattended) {
            command.args(["--compress", "--rsh", &shell]);
        }
        let output = command
            .args(args)
            .stdin(if unattended {
                Stdio::null()
            } else {
                Stdio::inherit()
            })
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => anyhow::anyhow!(
                    "rsync is needed to read a store on another machine, and is not installed"
                ),
                _ => anyhow::Error::new(e).context("cannot run rsync"),
            })?;
        // 24: files vanished while they were being sent, which a store that
        // is being written to does all the time.
        if output.status.success() || output.status.code() == Some(24) {
            return Ok(());
        }
        let said = String::from_utf8_lossy(&output.stderr);
        if store_is_missing(&said, &self.path) {
            bail!("there is no ounce store at {}", self.spec);
        }
        // The lines that say what went wrong, not rsync's closing summary.
        let reason: Vec<&str> = said
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("rsync error:"))
            .collect();
        bail!(
            "cannot reach {}: {}",
            self.spec,
            if reason.is_empty() {
                format!("rsync ended with {}", output.status)
            } else {
                reason.join("; ")
            }
        );
    }

    /// Bring the local copy up to date.
    ///
    /// # Errors
    ///
    /// Fails when `rsync` is missing, the other machine cannot be reached,
    /// there is no store at that path, or the copy cannot be written. For a
    /// shared store: when `dumbpipe` is missing, when nobody is sharing
    /// under that ticket (any more), or when something asked for is not
    /// shared.
    pub fn sync(&self, options: SyncOptions) -> Result<Store> {
        if let Some(peer) = &self.peer {
            return self.sync_through(peer, options);
        }
        let runs = self.mirror.join("runs");
        fs::create_dir_all(&runs).with_context(|| format!("cannot create {}", runs.display()))?;
        let runs = format!("{}/", runs.display());

        // The data files first. They only grow, so they are extended in
        // place: a reader here sees a file that is a little short, never one
        // that is missing.
        self.rsync(
            options.unattended,
            &[
                "--inplace",
                "--include=*/",
                "--include=*.jsonl",
                "--exclude=*",
                &self.source("runs/"),
                &runs,
            ],
        )?;
        // Then everything that is replaced whole: metadata, digests, the
        // saved state of the code. Each arrives complete or not at all, and
        // after the data it describes, so a digest never speaks of lines
        // that are not here yet. Runs deleted over there go here too.
        self.rsync(
            options.unattended,
            &[
                "--delete",
                "--exclude=*.jsonl",
                "--exclude=.*.tmp",
                &self.source("runs/"),
                &runs,
            ],
        )?;
        // What is left of a deleted run is its data files, which the second
        // pass was told not to touch.
        if let Ok(entries) = fs::read_dir(self.mirror.join("runs")) {
            for entry in entries.filter_map(std::result::Result::ok) {
                let dir = entry.path();
                if dir.is_dir() && !dir.join("meta.json").exists() {
                    let _ = fs::remove_dir_all(&dir);
                }
            }
        }
        if options.artifacts {
            let objects = self.mirror.join("objects");
            fs::create_dir_all(&objects)?;
            self.rsync(
                options.unattended,
                &[&self.source("objects/"), &format!("{}/", objects.display())],
            )?;
        }
        let store = Store::at(&self.mirror);
        store.set_mirror(&Mirror {
            source: self.spec.clone(),
            synced: ounce::now(),
        })?;
        Ok(store)
    }

    /// Bring the copy of a shared store up to date, by asking for what it
    /// lacks.
    fn sync_through(&self, peer: &Peer, options: SyncOptions) -> Result<Store> {
        let mut held = peer.client.lock().unwrap_or_else(PoisonError::into_inner);
        // A conversation kept from last time may have gone dead since, and
        // only trying tells: then once more, with a new one.
        let mut tries = if held.is_some() { 2 } else { 1 };
        let asked = loop {
            tries -= 1;
            // Nothing later than this moment will be known about the runs.
            let asked = ounce::now();
            let result = match &mut *held {
                Some(client) => client.sync(&self.mirror, options.artifacts),
                None => peer::Client::dial(&peer.ticket)
                    .with_context(|| format!("cannot reach {}", self.shown()))
                    .and_then(|client| {
                        held.insert(client)
                            .sync(&self.mirror, options.artifacts)
                            .with_context(|| self.shown())
                    }),
            };
            match result {
                Ok(()) => break asked,
                Err(e) => {
                    // Whatever went wrong, what follows on this connection
                    // could not be trusted to be an answer to what is asked.
                    if let Some(client) = held.take() {
                        client.give_up();
                    }
                    if tries == 0 {
                        return Err(e);
                    }
                }
            }
        };
        let store = Store::at(&self.mirror);
        store.set_mirror(&Mirror {
            source: self.shown(),
            synced: asked,
        })?;
        Ok(store)
    }

    /// Ask a run over there to stop: the one thing ever done to the
    /// original.
    ///
    /// # Errors
    ///
    /// Fails when the request cannot be delivered, and for a shared store
    /// when the share does not allow stopping runs.
    pub fn stop(&self, run_id: &str, reason: &str) -> Result<()> {
        if let Some(peer) = &self.peer {
            let mut held = peer.client.lock().unwrap_or_else(PoisonError::into_inner);
            let client = match &mut *held {
                Some(client) => client,
                None => held.insert(
                    peer::Client::dial(&peer.ticket)
                        .with_context(|| format!("cannot reach {}", self.shown()))?,
                ),
            };
            let asked = client.stop(run_id, reason);
            if asked.is_err()
                && let Some(client) = held.take()
            {
                client.give_up();
            }
            return asked;
        }
        let request = ounce::StopRequest {
            t: ounce::now(),
            reason: reason.to_owned(),
        };
        self.send_to_run(run_id, "stop.json", &serde_json::to_vec(&request)?)
    }

    /// Put a small file into a run's directory over there.
    fn send_to_run(&self, run_id: &str, name: &str, bytes: &[u8]) -> Result<()> {
        let staging = self
            .mirror
            .join(format!(".{name}.{}.out", std::process::id()));
        fs::write(&staging, bytes)?;
        let result = self.rsync(
            false,
            &[
                &staging.to_string_lossy(),
                &self.source(&format!("runs/{run_id}/{name}")),
            ],
        );
        let _ = fs::remove_file(&staging);
        result
    }
}

/// A remote store in use by a command, synced again whenever the command
/// wants fresher data and enough time has passed.
#[derive(Debug)]
pub struct Link {
    pub remote: Remote,
    last: Instant,
}

impl Link {
    /// How long a sync is taken to be fresh enough.
    const FRESH: std::time::Duration = std::time::Duration::from_secs(2);

    pub fn new(remote: Remote) -> Self {
        Self {
            remote,
            last: Instant::now(),
        }
    }

    /// Sync again, unless that was done a moment ago.
    ///
    /// # Errors
    ///
    /// Fails as [`Remote::sync`] does.
    pub fn refresh(&mut self) -> Result<()> {
        if self.last.elapsed() >= Self::FRESH {
            self.remote.sync(SyncOptions::default())?;
            self.last = Instant::now();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(spec: &str) -> (Option<String>, String) {
        let remote = Remote::parse(spec, Path::new("/cache")).unwrap();
        (remote.host, remote.path)
    }

    #[test]
    fn a_colon_before_any_slash_names_a_host() {
        let host = |name: &str| Some(name.to_owned());
        assert_eq!(
            parsed("gpu:work/proj"),
            (host("gpu"), "work/proj/.ounce".into())
        );
        assert_eq!(
            parsed("me@gpu.example.com:/srv/runs/"),
            (host("me@gpu.example.com"), "/srv/runs/.ounce".into())
        );
        // The store itself can be named, with or without a slash after it.
        assert_eq!(
            parsed("gpu:proj/.ounce"),
            (host("gpu"), "proj/.ounce".into())
        );
        assert_eq!(
            parsed("gpu:proj/.ounce/"),
            (host("gpu"), "proj/.ounce".into())
        );
        assert_eq!(parsed("gpu:.ounce"), (host("gpu"), ".ounce".into()));
        // Nothing after the colon: the home directory.
        assert_eq!(parsed("gpu:"), (host("gpu"), ".ounce".into()));
        assert_eq!(parsed("gpu:~/proj"), (host("gpu"), "~/proj/.ounce".into()));
        // Paths on this machine.
        assert_eq!(
            parsed("/mnt/box/proj"),
            (None, "/mnt/box/proj/.ounce".into())
        );
        assert_eq!(parsed("../other"), (None, "../other/.ounce".into()));
        assert_eq!(parsed("./odd:name"), (None, "./odd:name/.ounce".into()));
        assert_eq!(parsed("/"), (None, "/.ounce".into()));
        for bad in ["", "   ", ":path", "-oProxyCommand=x:path"] {
            assert!(Remote::parse(bad, Path::new("/cache")).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_missing_store_is_recognised_whichever_rsync_says_so() {
        // GNU rsync, as on Linux.
        let gnu = "rsync: [sender] change_dir \"/no/such/place/.ounce/runs\" failed: \
                   No such file or directory (2)\nrsync error: some files/attrs were not \
                   transferred (see previous errors) (code 23) at main.c(1338) [Receiver=3.4.1]";
        assert!(store_is_missing(gnu, "/no/such/place/.ounce"));
        // The rsync that macOS ships.
        let mac = "rsync(10706): error: /no/such/place/.ounce/runs/: (l)stat: No such file or \
                   directory\nrsync(10705): warning: receiver has empty file list: exiting";
        assert!(store_is_missing(mac, "/no/such/place/.ounce"));
        // A path given relative to the home directory comes back absolute.
        let relative =
            "rsync(1): error: /home/me/work/.ounce/runs/: (l)stat: No such file or directory";
        assert!(store_is_missing(relative, "work/.ounce"));

        // A file inside the store that went away is not a missing store.
        let inside = "rsync(1): error: /data/.ounce/runs/abc123/meta.json: (l)stat: No such file \
                      or directory";
        assert!(!store_is_missing(inside, "/data/.ounce"));
        let sibling = "rsync(1): error: /data/.ounce/runs.old/: (l)stat: No such file or directory";
        assert!(!store_is_missing(sibling, "/data/.ounce"));
        // Nor is any other failure.
        assert!(!store_is_missing(
            "ssh: connect to host gpu port 22: Connection refused",
            "/data/.ounce"
        ));
        assert!(!store_is_missing("", "/data/.ounce"));
    }

    #[test]
    fn each_store_gets_its_own_readable_copy() {
        let at = |spec: &str| {
            Remote::parse(spec, Path::new("/cache"))
                .unwrap()
                .mirror
                .to_string_lossy()
                .into_owned()
        };
        let copy = at("gpu:work/proj");
        assert!(
            copy.starts_with("/cache/remotes/gpu_work_proj_.ounce-"),
            "{copy}"
        );
        // The same store, however it is written.
        assert_eq!(at("gpu:work/proj/"), copy);
        assert_eq!(at("gpu:work/proj/.ounce"), copy);
        assert_eq!(at("  gpu:work/proj  "), copy);
        // Different stores, even when their names flatten to the same text.
        assert_ne!(at("gpu:work_proj"), at("gpu:work/proj"));
        assert_ne!(at("gpu2:work/proj"), copy);
        assert_ne!(at("/work/proj"), copy);
        // A long path still makes a short directory name.
        let long = at(&format!("gpu:{}", "deep/".repeat(60)));
        assert!(long.len() < 100, "{long}");
    }

    #[test]
    fn a_shared_store_is_named_by_its_ticket() {
        let ticket = "endpointaaeaqbd5mwvs7hxzq3dnyjf2uexample";
        let remote = Remote::parse(&format!("  peer:{ticket} "), Path::new("/cache")).unwrap();
        assert!(remote.peer.is_some() && remote.host.is_none());
        assert_eq!(remote.spec(), format!("peer:{ticket}"));
        // A ticket is a key: where it is shown or written down, only its
        // beginning is.
        assert_eq!(remote.shown(), "peer:endpointaaea...");
        let copy = remote.mirror().to_string_lossy().into_owned();
        assert!(copy.starts_with("/cache/remotes/peer-"), "{copy}");
        assert!(!copy.contains("endpoint"), "{copy}");
        let at = |spec: &str| Remote::parse(spec, Path::new("/cache")).unwrap().mirror;
        assert_eq!(at(&format!("peer:{ticket}")), remote.mirror);
        assert_ne!(at(&format!("peer:{ticket}x")), remote.mirror);
        // A ticket may look like a path or a host and stays a ticket.
        assert!(
            Remote::parse("peer:gpu:work/proj", Path::new("/cache"))
                .unwrap()
                .peer
                .is_some()
        );
        for bad in ["peer:", "peer:   "] {
            assert!(Remote::parse(bad, Path::new("/cache")).is_err(), "{bad:?}");
        }

        assert_eq!(brief("gpu-box:work/mnist"), "gpu-box:work/mnist");
        assert_eq!(brief("peer:short"), "peer:short");
        assert_eq!(
            brief("/mnt/peer:a-very-long-directory-name"),
            "/mnt/peer:a-very-long-directory-name"
        );
    }

    #[test]
    fn the_sources_given_to_rsync() {
        let remote = Remote::parse("gpu:work/proj", Path::new("/cache")).unwrap();
        assert_eq!(remote.source("runs/"), "gpu:work/proj/.ounce/runs/");
        assert_eq!(remote.spec(), "gpu:work/proj");
        let local = Remote::parse("/mnt/box/proj", Path::new("/cache")).unwrap();
        assert_eq!(local.source("objects/"), "/mnt/box/proj/.ounce/objects/");
        assert_eq!(local.shell(false), None, "a path needs no ssh");
    }
}
