//! `ounce artifacts` and `ounce get`.

use anyhow::Result;

use crate::Ctx;
use crate::cli::{ArtifactsArgs, GetArgs};
use crate::fmt;
use crate::style::{Align, Cell, Paint, Table};

pub fn artifacts(ctx: &mut Ctx<'_>, args: &ArtifactsArgs) -> Result<()> {
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let records = run.artifacts()?;
    if args.json {
        for record in &records {
            writeln!(ctx.out, "{}", serde_json::to_string(record)?)?;
        }
        return Ok(());
    }
    if records.is_empty() {
        writeln!(
            ctx.out,
            "{}",
            ctx.style
                .dim("no artifacts in this run (attach files with run.log_artifact(path))")
        )?;
        return Ok(());
    }
    let mut table = Table::new()
        .column("NAME", Align::Left)
        .column("VERSION", Align::Left)
        .column("KIND", Align::Left)
        .column("SIZE", Align::Right)
        .column("FILES", Align::Right)
        .column("STEP", Align::Right)
        .column("LOGGED", Align::Left)
        .column("ALIASES", Align::Left)
        .column("SHA256", Align::Left)
        .column("", Align::Left);
    for record in &records {
        // For one file its own hash is what `sha256sum` prints; a directory
        // has only the combined digest.
        let hash = match record.files.as_slice() {
            [file] if !record.is_dir => &file.sha256,
            _ => &record.digest,
        };
        table.row(vec![
            Cell::new(&record.name),
            Cell::new(format!("v{}", record.version)),
            Cell::painted(&record.kind, Paint::DIM),
            Cell::new(fmt::bytes(record.size)),
            Cell::new(fmt::count(record.files.len() as u64)),
            Cell::new(record.s.map(fmt::count).unwrap_or_else(|| "-".into())),
            Cell::new(fmt::ago(ctx.now, record.t)),
            Cell::painted(record.aliases.join(","), Paint::CYAN),
            Cell::painted(&hash[..hash.len().min(12)], Paint::DIM),
            Cell::painted(
                if record.stored { "" } else { "reference only" },
                Paint::YELLOW,
            ),
        ]);
    }
    write!(ctx.out, "{}", table.render(&ctx.style))?;
    Ok(())
}

pub fn get(ctx: &mut Ctx<'_>, args: &GetArgs) -> Result<()> {
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let store = ctx.store()?;
    let records = run.artifacts()?;
    let record = ounce::select(&records, &args.artifact)?;
    // A directory artifact dropped into an existing directory gets a folder
    // of its own instead of spilling its files there.
    let dest = if record.is_dir && args.output.is_dir() {
        args.output.join(&record.name)
    } else {
        args.output.clone()
    };
    let written = ounce::restore(&store, record, &dest, args.force)?;
    for path in &written {
        writeln!(ctx.out, "{}", path.display())?;
    }
    ctx.out.flush()?;
    eprintln!(
        "{}",
        ctx.style.dim(&format!(
            "{} v{} from {}: {} file{}, {}, hashes verified",
            record.name,
            record.version,
            run.meta.name,
            written.len(),
            if written.len() == 1 { "" } else { "s" },
            fmt::bytes(record.size)
        ))
    );
    Ok(())
}
