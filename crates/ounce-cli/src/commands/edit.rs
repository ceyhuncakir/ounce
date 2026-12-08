//! Commands that change the store: tag, note, rename, rm, gc and stop. Plus
//! the two small ones that only print: path and completions.

use std::io::{self, BufRead, Write};
use std::time::Duration;

use anyhow::{Result, bail};
use clap::CommandFactory;
use ounce::{RunInfo, Status, update_meta};

use crate::Ctx;
use crate::cli::{
    Cli, CompletionsArgs, GcArgs, NoteArgs, PathArgs, RenameArgs, RmArgs, StopArgs, TagArgs,
};
use crate::commands::status_paint;
use crate::fmt;

pub fn tag(ctx: &mut Ctx<'_>, args: &TagArgs) -> Result<()> {
    let run = ctx.own_store("tag the run")?.resolve(&args.run)?;
    for tag in &args.tags {
        if tag.trim().is_empty() || tag.contains(',') || tag.chars().any(char::is_control) {
            bail!("'{tag}' cannot be a tag: tags are short words without commas");
        }
    }
    let meta = update_meta(&run.dir, |meta| {
        if args.remove {
            meta.tags.retain(|t| !args.tags.contains(t));
        } else {
            for tag in &args.tags {
                if !meta.tags.contains(tag) {
                    meta.tags.push(tag.clone());
                }
            }
        }
    })?;
    writeln!(
        ctx.out,
        "{}: {}",
        meta.name,
        if meta.tags.is_empty() {
            "no tags".to_owned()
        } else {
            meta.tags.join(", ")
        }
    )?;
    Ok(())
}

pub fn note(ctx: &mut Ctx<'_>, args: &NoteArgs) -> Result<()> {
    let run = ctx.own_store("set the notes")?.resolve(&args.run)?;
    let meta = update_meta(&run.dir, |meta| {
        args.text.trim().clone_into(&mut meta.notes);
    })?;
    writeln!(
        ctx.out,
        "{}: {}",
        meta.name,
        if meta.notes.is_empty() {
            "notes cleared"
        } else {
            "notes saved"
        }
    )?;
    Ok(())
}

pub fn rename(ctx: &mut Ctx<'_>, args: &RenameArgs) -> Result<()> {
    let name = args.name.trim();
    if name.is_empty() || name.chars().any(char::is_control) {
        bail!("a run name must be visible text on one line");
    }
    let run = ctx.own_store("rename the run")?.resolve(&args.run)?;
    update_meta(&run.dir, |meta| name.clone_into(&mut meta.name))?;
    writeln!(ctx.out, "{} is now {name}", run.meta.name)?;
    Ok(())
}

pub fn rm(ctx: &mut Ctx<'_>, args: &RmArgs) -> Result<()> {
    let store = ctx.own_store("delete runs")?;
    let all = store.runs()?;
    let mut doomed: Vec<&RunInfo> = Vec::new();
    for reference in &args.runs {
        let run = &all[ounce::pick(&all, reference)?];
        if !doomed.iter().any(|r| r.meta.id == run.meta.id) {
            doomed.push(run);
        }
    }
    let running: Vec<&str> = doomed
        .iter()
        .filter(|r| r.status_at(ctx.now) == Status::Running)
        .map(|r| r.meta.name.as_str())
        .collect();
    if !running.is_empty() && !args.force {
        bail!(
            "{} still running ({}); stop it first, or pass --force",
            if running.len() == 1 {
                "a run is"
            } else {
                "some runs are"
            },
            running.join(", ")
        );
    }

    if !args.yes {
        if !ctx.interactive {
            bail!("refusing to delete without --yes when there is no one to ask");
        }
        ctx.out.flush()?;
        eprintln!("about to delete:");
        for run in &doomed {
            eprintln!(
                "  {}  {}  {}  {} steps",
                run.meta.id,
                run.meta.name,
                run.status_at(ctx.now),
                run.last_step().map_or_else(|| "0".into(), fmt::count)
            );
        }
        eprint!(
            "delete {} run{}? [y/N] ",
            doomed.len(),
            if doomed.len() == 1 { "" } else { "s" }
        );
        io::stderr().flush()?;
        let mut answer = String::new();
        io::stdin().lock().read_line(&mut answer)?;
        if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
            writeln!(ctx.out, "nothing deleted")?;
            return Ok(());
        }
    }

    for run in &doomed {
        store.remove(&run.meta.id)?;
    }
    // Free the artifact contents nothing points at any more. Recent objects
    // stay: another run may be attaching them right now.
    let freed = store.gc(Duration::from_secs(60))?;
    let mut message = format!(
        "deleted {} run{}",
        doomed.len(),
        if doomed.len() == 1 { "" } else { "s" }
    );
    if freed.objects > 0 {
        message.push_str(&format!(", freed {}", fmt::bytes(freed.bytes)));
    }
    writeln!(ctx.out, "{message}")?;
    Ok(())
}

pub fn gc(ctx: &mut Ctx<'_>, args: &GcArgs) -> Result<()> {
    let freed = ctx
        .own_store("collect garbage")?
        .gc(Duration::from_secs(args.grace))?;
    writeln!(
        ctx.out,
        "removed {} unreferenced object{}, freed {}",
        freed.objects,
        if freed.objects == 1 { "" } else { "s" },
        fmt::bytes(freed.bytes)
    )?;
    Ok(())
}

pub fn path(ctx: &mut Ctx<'_>, args: &PathArgs) -> Result<()> {
    let store = ctx.store()?;
    let path = match &args.run {
        Some(reference) => store.resolve(reference)?.dir,
        None => store.root().to_path_buf(),
    };
    writeln!(ctx.out, "{}", path.display())?;
    Ok(())
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every command has the same signature, so that they can be dispatched alike"
)]
pub fn completions(ctx: &mut Ctx<'_>, args: &CompletionsArgs) -> Result<()> {
    clap_complete::generate(args.shell, &mut Cli::command(), "ounce", &mut ctx.out);
    Ok(())
}

/// Ask runs to stop. Nothing is killed: a run ends when its program next
/// asks `run.should_stop()` and acts on the answer.
pub fn stop(ctx: &mut Ctx<'_>, args: &StopArgs) -> Result<()> {
    let store = ctx.store()?;
    let mut runs: Vec<RunInfo> = Vec::new();
    for reference in &args.runs {
        let run = store.resolve(reference)?;
        let status = run.status_at(ctx.now);
        if status != Status::Running {
            bail!(
                "{} ({}) is not running: it {}",
                run.meta.name,
                run.meta.id,
                match status {
                    Status::Crashed => "crashed".to_owned(),
                    Status::Interrupted => "was interrupted".to_owned(),
                    Status::Stopped => "was stopped".to_owned(),
                    other => other.to_string(),
                }
            );
        }
        if !runs.iter().any(|r| r.meta.id == run.meta.id) {
            runs.push(run);
        }
    }
    let reason = args.reason.as_deref().unwrap_or("").trim();
    for run in &runs {
        match (store.mirror(), &ctx.link) {
            (None, _) => run.request_stop(reason)?,
            // The run is on another machine: the request has to get there.
            // It is the one thing ever written to the original.
            (Some(_), Some(link)) => link.remote.stop(&run.meta.id, reason)?,
            // Of a shared store only the start of its ticket was kept.
            (Some(mirror), None) if mirror.source.starts_with(crate::remote::PEER) => bail!(
                "this is a copy of {}; to stop a run there, give its ticket again: \
                 ounce --remote {}TICKET stop {}",
                mirror.source,
                crate::remote::PEER,
                run.meta.id
            ),
            (Some(mirror), None) => bail!(
                "this is a copy of {src}; to stop a run there: ounce --remote {src} stop {}",
                run.meta.id,
                src = mirror.source
            ),
        }
        writeln!(ctx.out, "asked {} ({}) to stop", run.meta.name, run.meta.id)?;
    }
    if !args.wait {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(
                "a run stops when its program next calls run.should_stop(); \
                 --wait waits for that"
            )
        )?;
        return Ok(());
    }

    ctx.out.flush()?;
    let deadline = std::time::Instant::now() + Duration::from_secs(args.timeout);
    let mut waiting: Vec<RunInfo> = runs;
    loop {
        ctx.refresh()?;
        let mut still = Vec::new();
        for run in waiting {
            let fresh = store.run(&run.meta.id)?;
            match fresh.status() {
                Status::Running => still.push(fresh),
                status => {
                    let step = fresh
                        .last_step()
                        .map(|s| format!(" at step {}", fmt::count(s)))
                        .unwrap_or_default();
                    writeln!(
                        ctx.out,
                        "{} {}{step}",
                        fresh.meta.name,
                        ctx.style.paint(status.as_str(), status_paint(status))
                    )?;
                    ctx.out.flush()?;
                }
            }
        }
        waiting = still;
        if waiting.is_empty() {
            return Ok(());
        }
        if std::time::Instant::now() >= deadline {
            let names: Vec<&str> = waiting.iter().map(|r| r.meta.name.as_str()).collect();
            bail!(
                "still running after {}: {} (a program that never calls run.should_stop() \
                 does not stop)",
                fmt::duration(args.timeout as f64),
                names.join(", ")
            );
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}
