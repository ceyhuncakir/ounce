//! `ounce show`: everything about one run on one screen.

use anyhow::Result;
use ounce::{RunInfo, Status, flatten};
use serde_json::{Value, json};

use super::list::run_json;
use super::status_paint;
use crate::Ctx;
use crate::chart::sparkline;
use crate::cli::ShowArgs;
use crate::fmt;
use crate::style::{Align, Cell, Paint, Table};

/// Write `key  value` lines with the keys padded to a common width.
fn pairs(ctx: &mut Ctx<'_>, rows: &[(String, String)]) -> Result<()> {
    let key_width = rows
        .iter()
        .map(|(k, _)| crate::style::width(k))
        .max()
        .unwrap_or(0);
    for (key, value) in rows {
        let pad = " ".repeat(key_width - crate::style::width(key));
        writeln!(ctx.out, "  {}{pad}  {value}", ctx.style.dim(key))?;
    }
    Ok(())
}

fn heading(ctx: &mut Ctx<'_>, title: &str) -> Result<()> {
    writeln!(ctx.out, "\n{}", ctx.style.bold(title))?;
    Ok(())
}

pub fn show(ctx: &mut Ctx<'_>, args: &ShowArgs) -> Result<()> {
    let glyphs = ctx.glyphs();
    let run = ctx.run_or_latest(args.run.as_deref())?;
    if args.json {
        return show_json(ctx, &run);
    }
    let status = run.status_at(ctx.now);
    let meta = &run.meta;

    writeln!(
        ctx.out,
        "{}  {}  {}",
        ctx.style.bold(&meta.name),
        ctx.style.dim(&meta.id),
        ctx.style
            .paint(status.as_str(), status_paint(status).bold())
    )?;
    let mut rows = vec![
        ("project".to_owned(), meta.project.clone()),
        (
            "started".to_owned(),
            format!(
                "{} ({})",
                fmt::datetime(meta.created),
                fmt::ago(ctx.now, meta.created)
            ),
        ),
    ];
    if let Some(ended) = meta.ended {
        rows.push(("ended".to_owned(), fmt::datetime(ended)));
    }
    rows.push(("runtime".to_owned(), fmt::duration(run.runtime_at(ctx.now))));
    rows.push((
        "step".to_owned(),
        match run.last_step() {
            Some(step) => format!(
                "{} ({} log calls)",
                fmt::count(step),
                fmt::count(run.summary.records)
            ),
            None => "nothing logged yet".to_owned(),
        },
    ));
    if let (Some(share), Some(total)) = (run.progress(), meta.total_steps) {
        rows.push((
            "progress".to_owned(),
            format!("{} of {} steps", fmt::percent(share), fmt::count(total)),
        ));
    }
    if let Some(rate) = run.rate_at(ctx.now) {
        rows.push(("speed".to_owned(), fmt::rate(rate)));
    }
    if let Some(left) = run.eta_at(ctx.now) {
        rows.push((
            "left".to_owned(),
            format!(
                "{} (done around {})",
                ctx.style.paint(&fmt::duration(left), Paint::GREEN),
                fmt::clock(ctx.now + left)
            ),
        ));
    }
    if let (Status::Running, Some(request)) = (status, run.stop_request()) {
        let mut text = format!("asked to stop {}", fmt::ago(ctx.now, request.t));
        if !request.reason.is_empty() {
            text.push_str(&format!(": {}", request.reason));
        }
        rows.push(("stop".to_owned(), ctx.style.paint(&text, Paint::YELLOW)));
    }
    if !meta.host.is_empty() {
        rows.push((
            "host".to_owned(),
            format!("{} (pid {})", meta.host, meta.pid),
        ));
    }
    if !meta.command.is_empty() {
        rows.push((
            "command".to_owned(),
            glyphs.truncate(
                &meta.command.join(" "),
                ctx.width.saturating_sub(14).max(20),
            ),
        ));
    }
    if let Some(git) = &meta.git {
        let short = &git.commit[..git.commit.len().min(10)];
        let mut text = short.to_owned();
        if !git.branch.is_empty() {
            text.push_str(&format!(" on {}", git.branch));
        }
        if git.dirty {
            let what = if git.patch {
                "(uncommitted changes, saved)"
            } else {
                "(uncommitted changes)"
            };
            text.push_str(&format!(" {}", ctx.style.paint(what, Paint::YELLOW)));
        }
        rows.push(("git".to_owned(), text));
    }
    if !meta.tags.is_empty() {
        rows.push((
            "tags".to_owned(),
            ctx.style.paint(&meta.tags.join(", "), Paint::CYAN),
        ));
    }
    if meta.resumes > 0 {
        rows.push((
            "resumed".to_owned(),
            format!(
                "{} time{}",
                meta.resumes,
                if meta.resumes == 1 { "" } else { "s" }
            ),
        ));
    }
    if !meta.notes.is_empty() {
        rows.push(("notes".to_owned(), meta.notes.replace('\n', " ")));
    }
    if let Some(error) = &meta.error {
        rows.push((
            "error".to_owned(),
            ctx.style.paint(&error.replace('\n', " "), Paint::RED),
        ));
    }
    rows.push(("dir".to_owned(), run.dir.display().to_string()));
    pairs(ctx, &rows)?;

    let env = flatten(&meta.env);
    if !env.is_empty() {
        heading(ctx, "environment")?;
        let rows: Vec<_> = env
            .iter()
            .map(|(k, v)| (k.clone(), fmt::value(v)))
            .collect();
        pairs(ctx, &rows)?;
    }

    let config = flatten(&meta.config);
    if !config.is_empty() {
        heading(ctx, "config")?;
        let rows: Vec<_> = config
            .iter()
            .map(|(k, v)| (k.clone(), fmt::value(v)))
            .collect();
        pairs(ctx, &rows)?;
    }

    let pinned = flatten(&meta.summary);
    if !pinned.is_empty() {
        heading(ctx, "summary")?;
        let rows: Vec<_> = pinned
            .iter()
            .map(|(k, v)| (k.clone(), fmt::value(v)))
            .collect();
        pairs(ctx, &rows)?;
    }

    if !run.summary.metrics.is_empty() {
        heading(ctx, "metrics")?;
        let scalars = run.scalars()?;
        let mut table = Table::new()
            .column("  NAME", Align::Left)
            .column("LAST", Align::Right)
            .column("MIN", Align::Right)
            .column("@STEP", Align::Right)
            .column("MAX", Align::Right)
            .column("@STEP", Align::Right)
            .column("MEAN", Align::Right)
            .column("COUNT", Align::Right)
            .column("TREND", Align::Left);
        for (name, m) in &run.summary.metrics {
            let number = |v: Option<f64>| v.map(fmt::num).unwrap_or_else(|| "-".into());
            let last = if m.last.0.is_finite() {
                Cell::new(fmt::num(m.last.0))
            } else {
                Cell::painted(fmt::num(m.last.0), Paint::RED)
            };
            let count = if m.nonfinite > 0 {
                Cell::painted(
                    format!(
                        "{} ({} nan/inf)",
                        fmt::count(m.total()),
                        fmt::count(m.nonfinite)
                    ),
                    Paint::RED,
                )
            } else {
                Cell::new(fmt::count(m.total()))
            };
            let trend = scalars
                .get(name)
                .map(|s| sparkline(&s.values, 24, glyphs))
                .unwrap_or_default();
            table.row(vec![
                Cell::new(format!("  {}", glyphs.truncate(name, 40))),
                last,
                Cell::new(number(m.min())),
                Cell::painted(
                    if m.count > 0 {
                        fmt::count(m.min_step)
                    } else {
                        "-".into()
                    },
                    Paint::DIM,
                ),
                Cell::new(number(m.max())),
                Cell::painted(
                    if m.count > 0 {
                        fmt::count(m.max_step)
                    } else {
                        "-".into()
                    },
                    Paint::DIM,
                ),
                Cell::new(number(m.mean())),
                count,
                Cell::painted(trend, Paint::CYAN),
            ]);
        }
        write!(ctx.out, "{}", table.render(&ctx.style))?;
    }

    let tensors = run.tensors()?;
    if !tensors.is_empty() {
        let mut names: Vec<(&str, &str)> = tensors
            .iter()
            .map(|t| (t.name.as_str(), t.kind.as_str()))
            .collect();
        names.sort_unstable();
        names.dedup();
        let mut steps: Vec<u64> = tensors.iter().map(|t| t.s).collect();
        steps.sort_unstable();
        steps.dedup();
        heading(ctx, "weights")?;
        writeln!(
            ctx.out,
            "  {} tensors tracked over {} snapshots {}",
            names.len(),
            steps.len(),
            ctx.style.dim("(ounce weights for details)")
        )?;
    }

    let artifacts = run.artifacts()?;
    if !artifacts.is_empty() {
        heading(ctx, "artifacts")?;
        let mut latest: Vec<&ounce::ArtifactRecord> = Vec::new();
        for record in &artifacts {
            match latest.iter_mut().find(|r| r.name == record.name) {
                Some(slot) if slot.version <= record.version => *slot = record,
                Some(_) => {}
                None => latest.push(record),
            }
        }
        let mut table = Table::new()
            .column("  NAME", Align::Left)
            .column("LATEST", Align::Left)
            .column("KIND", Align::Left)
            .column("SIZE", Align::Right)
            .column("FILES", Align::Right);
        for record in latest {
            table.row(vec![
                Cell::new(format!("  {}", record.name)),
                Cell::new(format!("v{}", record.version)),
                Cell::new(&record.kind),
                Cell::new(fmt::bytes(record.size)),
                Cell::new(fmt::count(record.files.len() as u64)),
            ]);
        }
        write!(ctx.out, "{}", table.render(&ctx.style))?;
    }

    let events = run.events()?;
    if !events.is_empty() {
        let shown = 5.min(events.len());
        heading(
            ctx,
            &if events.len() > shown {
                format!("events (last {shown} of {})", events.len())
            } else {
                "events".to_owned()
            },
        )?;
        for event in &events[events.len() - shown..] {
            writeln!(ctx.out, "  {}", super::stream::event_line(ctx, event))?;
        }
    }

    let output = run.output()?;
    if !output.is_empty() {
        let shown = 5.min(output.len());
        heading(
            ctx,
            &if output.len() > shown {
                format!(
                    "output (last {shown} of {} lines; ounce logs for all)",
                    fmt::count(output.len() as u64)
                )
            } else {
                "output".to_owned()
            },
        )?;
        for record in &output[output.len() - shown..] {
            let line = super::stream::output_line(ctx, record, false);
            // Indented like the rest, and never wider than the terminal.
            let line = if ctx.style.color {
                line
            } else {
                glyphs.truncate(&line, ctx.width.saturating_sub(2).max(20))
            };
            writeln!(ctx.out, "  {line}")?;
        }
    }
    Ok(())
}

fn show_json(ctx: &mut Ctx<'_>, run: &RunInfo) -> Result<()> {
    let mut value = run_json(run, ctx.now);
    let object = value
        .as_object_mut()
        .expect("a run serialises to an object");
    let meta = &run.meta;
    object.insert("host".into(), json!(meta.host));
    object.insert("pid".into(), json!(meta.pid));
    object.insert("cwd".into(), json!(meta.cwd));
    object.insert("command".into(), json!(meta.command));
    object.insert("git".into(), serde_json::to_value(&meta.git)?);
    object.insert("env".into(), Value::Object(meta.env.clone()));
    object.insert("error".into(), json!(meta.error));
    object.insert("resumes".into(), json!(meta.resumes));
    object.insert("artifacts".into(), serde_json::to_value(run.artifacts()?)?);
    object.insert("events".into(), json!(run.events()?.len()));
    object.insert("output_lines".into(), json!(run.output()?.len()));
    object.insert(
        "stop_requested".into(),
        serde_json::to_value(run.stop_request())?,
    );
    writeln!(ctx.out, "{}", serde_json::to_string_pretty(&value)?)?;
    Ok(())
}
