//! `ounce weights`: how the distributions of weights and gradients look, now
//! or over time.

use anyhow::{Result, bail};
use ounce::TensorRecord;

use crate::Ctx;
use crate::chart::bars;
use crate::cli::WeightsArgs;
use crate::fmt;
use crate::glyphs::Glyphs;
use crate::series;
use crate::style::{Align, Cell, Paint, Table};

const HIST_WIDTH: usize = 20;

fn number(v: f64) -> Cell {
    if v.is_finite() {
        Cell::new(fmt::num(v))
    } else {
        Cell::painted("-", Paint::DIM)
    }
}

fn histogram(record: &TensorRecord, lo: f64, hi: f64, glyphs: &Glyphs) -> Cell {
    // Empty bins on the right are blanks: leave them off the end of the line.
    let drawn = bars(&record.stats.hist.rebin(lo, hi, HIST_WIDTH), glyphs);
    Cell::painted(drawn.trim_end(), Paint::CYAN)
}

/// What is wrong with a tensor, if anything.
fn problems(record: &TensorRecord) -> Cell {
    let stats = &record.stats;
    let mut notes = Vec::new();
    if stats.nan > 0 {
        notes.push(format!("{} nan", fmt::count(stats.nan)));
    }
    if stats.inf > 0 {
        notes.push(format!("{} inf", fmt::count(stats.inf)));
    }
    if stats.n > 0 && stats.zeros == stats.n {
        notes.push("all zero".to_owned());
    }
    Cell::painted(notes.join(", "), Paint::RED)
}

pub fn weights(ctx: &mut Ctx<'_>, args: &WeightsArgs) -> Result<()> {
    let glyphs = ctx.glyphs();
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let mut tensors = run.tensors()?;
    if tensors.is_empty() {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(
                "no weight statistics in this run (record them with run.log_weights(model) or run.watch(model))"
            )
        )?;
        return Ok(());
    }
    if let Some(kind) = &args.kind {
        tensors.retain(|t| &t.kind == kind);
    }
    if let Some(step) = args.step {
        tensors.retain(|t| t.s <= step);
    }
    // Names in the order they were first logged: the order of the model's layers.
    let mut names: Vec<&str> = Vec::new();
    for tensor in &tensors {
        if !names.contains(&tensor.name.as_str()) {
            names.push(&tensor.name);
        }
    }
    let chosen: Vec<String> = series::select(&names, &args.metrics)
        .into_iter()
        .map(str::to_owned)
        .collect();
    if chosen.is_empty() {
        bail!(
            "no tensor matches the given filters (recorded: {})",
            if names.is_empty() {
                "none".to_owned()
            } else {
                names.join(", ")
            }
        );
    }
    tensors.retain(|t| chosen.contains(&t.name));

    // One group per tensor and kind, in first-seen order.
    let mut groups: Vec<Vec<&TensorRecord>> = Vec::new();
    for tensor in &tensors {
        match groups
            .iter_mut()
            .find(|g| g[0].name == tensor.name && g[0].kind == tensor.kind)
        {
            Some(group) => group.push(tensor),
            None => groups.push(vec![tensor]),
        }
    }
    for group in &mut groups {
        group.sort_by_key(|t| t.s);
    }

    let rows: Vec<&TensorRecord> = if args.history {
        groups.iter().flatten().copied().collect()
    } else {
        groups.iter().filter_map(|g| g.last().copied()).collect()
    };

    if args.json {
        for record in rows {
            writeln!(ctx.out, "{}", serde_json::to_string(record)?)?;
        }
        return Ok(());
    }

    let mut table = Table::new()
        .column("NAME", Align::Left)
        .column("KIND", Align::Left)
        .column(if args.history { "STEP" } else { "SHAPE" }, Align::Right);
    if !args.history {
        table.add_column("PARAMS", Align::Right);
    }
    for header in ["MEAN", "STD", "MIN", "MAX", "NORM"] {
        table.add_column(header, Align::Right);
    }
    table.add_column("ZEROS", Align::Right);
    table.add_column("DISTRIBUTION", Align::Left);
    table.add_column("", Align::Left);

    for group in &groups {
        // In a history every row of a tensor shares one value axis, so the
        // bars can be compared from step to step.
        let finite = |v: f64| v.is_finite().then_some(v);
        let lo = group
            .iter()
            .filter_map(|t| finite(t.stats.hist.lo.0))
            .fold(f64::INFINITY, f64::min);
        let hi = group
            .iter()
            .filter_map(|t| finite(t.stats.hist.hi.0))
            .fold(f64::NEG_INFINITY, f64::max);
        let shown: Vec<&TensorRecord> = if args.history {
            group.clone()
        } else {
            group.last().copied().into_iter().collect()
        };
        for record in shown {
            let stats = &record.stats;
            let mut cells = vec![
                Cell::new(glyphs.truncate(&record.name, 36)),
                Cell::painted(
                    &record.kind,
                    if record.kind == "grad" {
                        Paint::MAGENTA
                    } else {
                        Paint::DIM
                    },
                ),
            ];
            if args.history {
                cells.push(Cell::new(fmt::count(record.s)));
            } else {
                cells.push(Cell::painted(
                    fmt::shape(&record.shape, glyphs.times),
                    Paint::DIM,
                ));
                cells.push(Cell::new(fmt::compact(stats.n as f64)));
            }
            cells.extend([
                number(stats.mean.0),
                number(stats.std.0),
                number(stats.min.0),
                number(stats.max.0),
                number(stats.norm.0),
            ]);
            let zeros = if stats.n > 0 {
                100.0 * stats.zeros as f64 / stats.n as f64
            } else {
                0.0
            };
            cells.push(Cell::painted(
                format!("{zeros:.0}%"),
                if zeros >= 50.0 {
                    Paint::YELLOW
                } else {
                    Paint::DIM
                },
            ));
            let (lo, hi) = if args.history {
                (lo, hi)
            } else {
                (stats.hist.lo.0, stats.hist.hi.0)
            };
            cells.push(if hi > lo {
                histogram(record, lo, hi, glyphs)
            } else {
                Cell::painted("(single value)", Paint::DIM)
            });
            cells.push(problems(record));
            table.row(cells);
        }
    }

    if !args.history {
        let step = rows.iter().map(|r| r.s).max().unwrap_or(0);
        let total: u64 = groups
            .iter()
            .filter_map(|g| g.last())
            .filter(|t| t.kind != "grad")
            .map(|t| t.stats.n)
            .sum();
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(&format!(
                "{name}{sep}step {}{sep}{} parameters",
                fmt::count(step),
                fmt::compact(total as f64),
                name = run.meta.name,
                sep = glyphs.sep,
            ))
        )?;
    }
    write!(ctx.out, "{}", table.render(&ctx.style))?;
    let snapshots = groups.iter().map(|g| g.len()).max().unwrap_or(0);
    if !args.history && snapshots > 1 {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(&format!(
                "{snapshots} snapshots recorded (--history to see them, --step N for one)"
            ))
        )?;
    }
    Ok(())
}
