//! `ounce share`: let another machine read runs, without either side being
//! able to log into the other.
//!
//! The reading is done by the conversation in [`crate::peer`]; this command
//! provides the pipe for it. By default that is `dumbpipe`, which connects
//! two machines directly where it can and through a relay where it cannot,
//! encrypted from end to end either way, and prints a ticket that says how
//! to reach it. With `--stdio` the pipe is whatever started this command.

use std::collections::BTreeSet;
use std::io;

use anyhow::Result;

use crate::Ctx;
use crate::cli::{Extra, ShareArgs};
use crate::peer::{self, Extras, Share};

/// What `--with` asked for.
pub(crate) fn extras(with: &[Extra]) -> Extras {
    if with.contains(&Extra::All) {
        return Extras::ALL;
    }
    let has = |extra| with.contains(&extra);
    Extras {
        code: has(Extra::Code),
        output: has(Extra::Output),
        command: has(Extra::Command),
    }
}

pub fn share(ctx: &mut Ctx<'_>, args: &ShareArgs) -> Result<()> {
    let store = ctx.store()?;
    let mut names = Vec::new();
    let only = if args.runs.is_empty() {
        None
    } else {
        let mut ids = BTreeSet::new();
        for reference in &args.runs {
            let run = store.resolve(reference)?;
            if ids.insert(run.meta.id) {
                names.push(run.meta.name);
            }
        }
        Some(ids)
    };
    let share = Share {
        store,
        only,
        extras: extras(&args.with),
        artifacts: args.artifacts,
        allow_stop: args.allow_stop,
    };
    if args.stdio {
        // Nothing but the conversation may go to standard output.
        return peer::serve(&share, io::stdin().lock(), &mut ctx.out);
    }
    through_dumbpipe(ctx, share, &names)
}

/// The word that reaches a `dumbpipe` which is listening, from a line of
/// what it prints then: the last word of a line that shows how to connect.
#[cfg(any(unix, test))]
fn ticket_in(line: &str) -> Option<&str> {
    let how = line.trim().strip_prefix("dumbpipe connect")?;
    how.split_whitespace()
        .next_back()
        .filter(|word| !word.starts_with('-') && !word.contains('/'))
}

#[cfg(not(unix))]
fn through_dumbpipe(_: &mut Ctx<'_>, _: Share, _: &[String]) -> Result<()> {
    anyhow::bail!(
        "sharing through dumbpipe is not there on this system yet; `ounce share --stdio` \
         speaks on standard input and output, for a pipe of your own such as ssh"
    )
}

#[cfg(unix)]
fn through_dumbpipe(ctx: &mut Ctx<'_>, share: Share, names: &[String]) -> Result<()> {
    unix::through_dumbpipe(ctx, share, names)
}

#[cfg(unix)]
mod unix {
    use std::fs;
    use std::io::{BufRead, BufReader};
    use std::os::unix::fs::DirBuilderExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;
    use std::process::{Child, Command, Stdio};
    use std::sync::Arc;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result, anyhow, bail};

    use super::ticket_in;
    use crate::peer::{self, Share};
    use crate::remote::PEER;
    use crate::{Ctx, fmt};

    /// How long `dumbpipe` gets to say how it can be reached.
    const READY: Duration = Duration::from_secs(30);
    /// The longest path a socket can have on the systems ounce runs on,
    /// with a little to spare.
    const SOCKET_PATH: usize = 100;

    /// A directory of this process's own, for the socket that `dumbpipe`
    /// hands its connections to: nobody else on the machine can reach into
    /// it, and so nobody gets at the runs without the ticket.
    struct Room {
        dir: PathBuf,
    }

    impl Room {
        const PREFIX: &'static str = "ounce-share-";

        fn new() -> Result<Self> {
            let base = std::env::temp_dir();
            // A command ended with Ctrl-C leaves its room behind: clear out
            // those whose process is gone.
            if let Ok(entries) = fs::read_dir(&base) {
                for entry in entries.filter_map(std::result::Result::ok) {
                    let name = entry.file_name();
                    let owner = name
                        .to_str()
                        .and_then(|name| name.strip_prefix(Self::PREFIX))
                        .and_then(|pid| pid.parse::<u32>().ok());
                    if owner.is_some_and(|pid| !ounce::pid_alive(pid)) {
                        let _ = fs::remove_dir_all(entry.path());
                    }
                }
            }
            let dir = base.join(format!("{}{}", Self::PREFIX, std::process::id()));
            // Made here and now, or not used: a directory that was already
            // there could be anybody's.
            fs::DirBuilder::new()
                .mode(0o700)
                .create(&dir)
                .with_context(|| format!("cannot create {}", dir.display()))?;
            let room = Self { dir };
            if room.socket().as_os_str().len() > SOCKET_PATH {
                bail!(
                    "{} is too long a path for a socket: set TMPDIR to a shorter directory",
                    room.socket().display()
                );
            }
            Ok(room)
        }

        fn socket(&self) -> PathBuf {
            self.dir.join("socket")
        }
    }

    impl Drop for Room {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    /// `dumbpipe`, ended when this command is.
    struct Pipe(Child);

    impl Drop for Pipe {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    pub(super) fn through_dumbpipe(
        ctx: &mut Ctx<'_>,
        share: Share,
        names: &[String],
    ) -> Result<()> {
        let room = Room::new()?;
        let listener = UnixListener::bind(room.socket())
            .with_context(|| format!("cannot listen on {}", room.socket().display()))?;
        // Looked at in turns with `dumbpipe` itself, which may end.
        listener.set_nonblocking(true)?;

        let program = std::env::var_os(peer::ENV_PIPE)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "dumbpipe".into());
        let mut child = Command::new(&program)
            .arg("listen-unix")
            .arg("--socket-path")
            .arg(room.socket())
            // A key of its own making, new each time: a ticket from an
            // earlier share must not open this one.
            .env_remove("IROH_SECRET")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => anyhow!(
                    "dumbpipe is needed to share runs with another machine, and is not \
                     installed (cargo install dumbpipe)"
                ),
                _ => anyhow::Error::new(e).context("cannot run dumbpipe"),
            })?;
        let stderr = child.stderr.take();
        let mut pipe = Pipe(child);
        let (heard, lines) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            let Some(stderr) = stderr else { return };
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { return };
                if heard.send(line).is_err() {
                    return;
                }
            }
        });

        // What it said that was not the ticket: the explanation, if it
        // fails. Never the key it says it made for itself.
        let mut said: Vec<String> = Vec::new();
        let mut note = |line: String| {
            if !line.trim().is_empty() && !line.starts_with("using secret key") {
                said.push(line.trim().to_owned());
                let extra = said.len().saturating_sub(5);
                said.drain(..extra);
            }
        };
        let deadline = Instant::now() + READY;
        let ticket = loop {
            match lines.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(line) => match ticket_in(&line) {
                    Some(ticket) => break ticket.to_owned(),
                    None => note(line),
                },
                Err(RecvTimeoutError::Timeout) => bail!(
                    "dumbpipe did not say how to reach it within {} seconds{}",
                    READY.as_secs(),
                    explained(&said)
                ),
                Err(RecvTimeoutError::Disconnected) => {
                    bail!("dumbpipe ended before it was ready{}", explained(&said))
                }
            }
        };

        let what = if names.is_empty() {
            "every run, and those started from now on".to_owned()
        } else {
            names.join(", ")
        };
        writeln!(
            ctx.out,
            "sharing {what}, from {}",
            share.store.root().display()
        )?;
        let left_out = share.extras.left_out();
        if !left_out.is_empty() {
            writeln!(
                ctx.out,
                "{}",
                ctx.style.dim(&format!(
                    "not shared: {} (--with adds them)",
                    left_out.join(", ")
                ))
            )?;
        }
        if share.artifacts {
            writeln!(ctx.out, "the contents of artifacts are shared")?;
        }
        if share.allow_stop {
            writeln!(ctx.out, "the other side may ask these runs to stop")?;
        }
        writeln!(ctx.out, "\non the other machine:\n")?;
        writeln!(ctx.out, "  ounce --remote {PEER}{ticket} ui\n")?;
        writeln!(
            ctx.out,
            "{}",
            ctx.style
                .dim("whoever has that line can read these runs, until this is ended with Ctrl-C")
        )?;
        ctx.out.flush()?;

        let share = Arc::new(share);
        let (left, leaving) = mpsc::channel::<()>();
        let mut reading = 0usize;
        loop {
            let mut idle = true;
            match listener.accept() {
                Ok((stream, _)) => {
                    idle = false;
                    reading += 1;
                    report(ctx, "connected", reading)?;
                    let (share, left) = (Arc::clone(&share), left.clone());
                    std::thread::spawn(move || {
                        let _ = answer(&share, &stream);
                        let _ = left.send(());
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(anyhow::Error::new(e).context("cannot accept a connection")),
            }
            while leaving.try_recv().is_ok() {
                idle = false;
                reading = reading.saturating_sub(1);
                report(ctx, "disconnected", reading)?;
            }
            while let Ok(line) = lines.try_recv() {
                note(line);
            }
            if let Some(status) = pipe.0.try_wait()? {
                bail!("dumbpipe ended ({status}){}", explained(&said));
            }
            if idle {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    fn answer(share: &Share, stream: &UnixStream) -> Result<()> {
        // A socket taken from a listener that does not wait may not wait
        // either, depending on the system.
        stream.set_nonblocking(false)?;
        peer::serve(share, stream.try_clone()?, stream)
    }

    fn report(ctx: &mut Ctx<'_>, what: &str, reading: usize) -> Result<()> {
        writeln!(
            ctx.out,
            "{}  {what} ({reading} reading now)",
            fmt::clock(ounce::now())
        )?;
        ctx.out.flush()?;
        Ok(())
    }

    fn explained(said: &[String]) -> String {
        if said.is_empty() {
            String::new()
        } else {
            format!(": {}", said.join("; "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ticket_is_found_in_what_dumbpipe_prints() {
        // As dumbpipe 0.40 prints it for `listen-unix`.
        let printed = "using secret key 0123abcd\n\
            Forwarding incoming requests to '/tmp/ounce-share-1/socket'.\n\
            To connect, use e.g.:\n\
            dumbpipe connect-unix --socket-path /path/to/client.sock endpointabc123\n\
            dumbpipe connect-tcp --addr 127.0.0.1:8080 endpointabc123\n";
        let found: Vec<&str> = printed.lines().filter_map(ticket_in).collect();
        assert_eq!(found, ["endpointabc123", "endpointabc123"]);
        // And for `listen`, should a later version word it that way.
        assert_eq!(
            ticket_in("dumbpipe connect endpointxyz"),
            Some("endpointxyz")
        );
        for other in [
            "",
            "Listening. To connect, use:",
            "dumbpipe connect-unix --socket-path /path/to/client.sock",
            "dumbpipe connect --verbose",
            "Warning: Failed to connect to the home relay",
        ] {
            assert_eq!(ticket_in(other), None, "{other:?}");
        }
    }

    #[test]
    fn with_names_what_else_is_shared() {
        assert_eq!(extras(&[]), Extras::default());
        assert_eq!(extras(&[Extra::All]), Extras::ALL);
        let some = extras(&[Extra::Code, Extra::Command]);
        assert!(some.code && some.command && !some.output);
    }
}
