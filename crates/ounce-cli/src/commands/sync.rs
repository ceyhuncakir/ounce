//! `ounce sync`: bring the local copy of a store on another machine up to
//! date, once or on repeat.

use std::time::Duration;

use anyhow::{Result, bail};
use ounce::Status;

use crate::Ctx;
use crate::cli::SyncArgs;
use crate::remote::{ENV_REMOTE, Remote, SyncOptions, cache_dir};

pub fn sync(ctx: &mut Ctx<'_>, args: &SyncArgs, flag: Option<&str>) -> Result<()> {
    let from_env = std::env::var(ENV_REMOTE).ok();
    let Some(spec) = args
        .from
        .as_deref()
        .or(flag)
        .or(from_env.as_deref())
        .filter(|spec| !spec.trim().is_empty())
    else {
        bail!("which store? Give it as host:path, or set {ENV_REMOTE}");
    };
    let remote = Remote::parse(spec, &cache_dir())?;
    let options = SyncOptions {
        artifacts: args.artifacts,
        unattended: false,
    };
    let every = match args.watch {
        Some(seconds) if seconds.is_finite() && seconds > 0.0 => {
            Some(Duration::from_secs_f64(seconds.clamp(0.2, 86_400.0)))
        }
        Some(_) => bail!("--watch takes a positive number of seconds"),
        None => None,
    };
    let mut first = true;
    loop {
        let store = remote.sync(SyncOptions {
            // Once the first sync has logged in, the rest must not stop to
            // ask for anything.
            unattended: !first,
            ..options
        })?;
        let runs = store.runs()?;
        let running = runs
            .iter()
            .filter(|r| r.status() == Status::Running)
            .count();
        let summary = format!(
            "{} run{} from {}{}",
            runs.len(),
            if runs.len() == 1 { "" } else { "s" },
            remote.shown(),
            if running > 0 {
                format!(", {running} running")
            } else {
                String::new()
            }
        );
        if first {
            writeln!(ctx.out, "{summary}")?;
            writeln!(
                ctx.out,
                "{}",
                ctx.style.dim(&format!(
                    "copied to {}; read them with: ounce --remote {} ls",
                    remote.mirror().display(),
                    remote.spec()
                ))
            )?;
        } else {
            writeln!(ctx.out, "{}  {summary}", crate::fmt::clock(ounce::now()))?;
        }
        ctx.out.flush()?;
        first = false;
        match every {
            Some(pause) => std::thread::sleep(pause),
            None => return Ok(()),
        }
    }
}
