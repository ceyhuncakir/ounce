//! Commands that change the store: tag, note, rename, rm, gc. Plus the two
//! small ones that only print: path and completions.

use std::io::{self, BufRead, Write};
use std::time::Duration;

use anyhow::{Result, bail};
use clap::CommandFactory;
use ounce::{RunInfo, Status, update_meta};

use crate::Ctx;
use crate::cli::{Cli, CompletionsArgs, GcArgs, NoteArgs, PathArgs, RenameArgs, RmArgs, TagArgs};
use crate::fmt;

pub fn tag(ctx: &mut Ctx<'_>, args: &TagArgs) -> Result<()> {
    let run = ctx.store()?.resolve(&args.run)?;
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
    let run = ctx.store()?.resolve(&args.run)?;
    let meta = update_meta(&run.dir, |meta| meta.notes = args.text.trim().to_owned())?;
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
    let run = ctx.store()?.resolve(&args.run)?;
    update_meta(&run.dir, |meta| meta.name = name.to_owned())?;
    writeln!(ctx.out, "{} is now {name}", run.meta.name)?;
    Ok(())
}

pub fn rm(ctx: &mut Ctx<'_>, args: &RmArgs) -> Result<()> {
    let store = ctx.store()?;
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
                run.last_step()
                    .map(fmt::count)
                    .unwrap_or_else(|| "0".into())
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
    let freed = ctx.store()?.gc(Duration::from_secs(args.grace))?;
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

pub fn completions(ctx: &mut Ctx<'_>, args: &CompletionsArgs) -> Result<()> {
    clap_complete::generate(args.shell, &mut Cli::command(), "ounce", &mut ctx.out);
    Ok(())
}
