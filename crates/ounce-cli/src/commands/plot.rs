//! `ounce plot`: line charts printed straight into the terminal.

use anyhow::{Result, bail};
use ounce::{RunInfo, Scalars};

use crate::Ctx;
use crate::chart::{self, Chart, Line, XAxis};
use crate::cli::{PlotArgs, XChoice};
use crate::fmt;
use crate::series;
use crate::style::{Paint, truncate};

/// ANSI foreground code of a palette colour, for legends printed as text.
fn legend_paint(index: usize) -> Paint {
    const CODES: [u8; 8] = [36, 35, 33, 32, 94, 91, 92, 95];
    Paint::code(CODES[index % CODES.len()])
}

pub fn plot(ctx: &mut Ctx<'_>, args: &PlotArgs) -> Result<()> {
    if !(0.0..1.0).contains(&args.smooth) {
        bail!("--smooth must be at least 0 and below 1");
    }
    let store = ctx.store()?;
    let all = store.runs()?;
    if all.is_empty() {
        bail!("no runs yet in {}", store.root().display());
    }
    let runs: Vec<RunInfo> = if args.runs.is_empty() {
        vec![all[0].clone()]
    } else {
        let mut picked: Vec<RunInfo> = Vec::new();
        for reference in &args.runs {
            let run = &all[ounce::pick(&all, reference)?];
            if !picked.iter().any(|r| r.meta.id == run.meta.id) {
                picked.push(run.clone());
            }
        }
        picked
    };

    let data: Vec<Scalars> = runs
        .iter()
        .map(|run| {
            if args.system {
                run.system()
            } else {
                run.scalars()
            }
        })
        .collect::<ounce::Result<_>>()?;
    let mut names: Vec<&str> = data.iter().flat_map(|d| d.names()).collect();
    names.sort_unstable();
    names.dedup();
    if names.is_empty() {
        bail!(
            "{} logged yet",
            if args.system {
                "no system samples"
            } else {
                "no metrics"
            }
        );
    }
    let chosen = series::select(&names, &args.metrics);
    if chosen.is_empty() {
        bail!(
            "no metric matches {:?} (logged: {})",
            args.metrics.join(","),
            names.join(", ")
        );
    }

    // System load has no meaningful step; show it against time.
    let axis = match (args.x, args.system) {
        (XChoice::Time, _) | (_, true) => XAxis::Time,
        (XChoice::Step, false) => XAxis::Step,
    };
    let width = args
        .width
        .map(usize::from)
        .unwrap_or(ctx.width)
        .clamp(30, 200) as u16;
    let height = args.height.clamp(5, 100);

    for (i, name) in chosen.iter().take(args.max_charts).enumerate() {
        if i > 0 {
            writeln!(ctx.out)?;
        }
        let mut title = ctx.style.bold(name);
        let mut notes = Vec::new();
        if args.smooth > 0.0 {
            notes.push(format!("smoothed {}", args.smooth));
        }
        if args.log {
            notes.push("log scale".to_owned());
        }
        if axis == XAxis::Time {
            notes.push("against time".to_owned());
        }
        if !notes.is_empty() {
            title.push_str(&ctx.style.dim(&format!("  {}", notes.join(", "))));
        }
        writeln!(ctx.out, "{title}")?;

        let mut lines: Vec<Line> = Vec::new();
        let mut legend: Vec<String> = Vec::new();
        for (index, (run, scalars)) in runs.iter().zip(&data).enumerate() {
            let Some(series) = scalars.get(name) else {
                continue;
            };
            let raw = series::points(series, axis, run.meta.created);
            if args.smooth > 0.0 {
                let mut smoothed = raw.clone();
                series::smooth(&mut smoothed, args.smooth);
                lines.push(Line {
                    color: chart::color(index),
                    faint: true,
                    points: raw,
                });
                lines.push(Line {
                    color: chart::color(index),
                    faint: false,
                    points: smoothed,
                });
            } else {
                lines.push(Line {
                    color: chart::color(index),
                    faint: false,
                    points: raw,
                });
            }

            let finite: Vec<f64> = series
                .values
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            let bad = series.len() - finite.len();
            let mut entry = format!(
                "  {} {}  {}",
                ctx.style.paint("●", legend_paint(index)),
                truncate(&run.meta.name, 28),
                ctx.style.dim(&run.meta.id),
            );
            if let Some(last) = series.last() {
                let min = finite.iter().copied().fold(f64::INFINITY, f64::min);
                let max = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                entry.push_str(&format!("  last {}", fmt::num(last)));
                if !finite.is_empty() {
                    entry.push_str(&format!("  min {}  max {}", fmt::num(min), fmt::num(max)));
                }
            }
            entry.push_str(
                &ctx.style
                    .dim(&format!("  {} points", fmt::count(series.len() as u64))),
            );
            if bad > 0 {
                entry.push_str(&format!(
                    "  {}",
                    ctx.style.paint(&format!("{bad} nan/inf"), Paint::RED)
                ));
            }
            legend.push(entry);
        }

        let chart = Chart {
            lines: &lines,
            x_axis: axis,
            log_y: args.log,
        };
        write!(
            ctx.out,
            "{}",
            chart::chart_to_text(&chart, width, height, ctx.style.color)
        )?;
        for entry in legend {
            writeln!(ctx.out, "{entry}")?;
        }
    }
    if chosen.len() > args.max_charts {
        writeln!(
            ctx.out,
            "\n{}",
            ctx.style.dim(&format!(
                "{} more metrics not drawn (choose with -m, or raise --max-charts): {}",
                chosen.len() - args.max_charts,
                chosen[args.max_charts..].join(", ")
            ))
        )?;
    }
    Ok(())
}
