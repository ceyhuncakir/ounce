//! `ounce plot`: line charts printed straight into the terminal.

use anyhow::{Result, bail};
use ounce::{RunInfo, Scalars};

use crate::Ctx;
use crate::chart::{self, Chart, Line, XAxis};
use crate::cli::{PlotArgs, XChoice};
use crate::fmt;
use crate::series;
use crate::style::{Paint, width};

/// ANSI foreground code of a palette colour, for legends printed as text.
fn legend_paint(index: usize) -> Paint {
    const CODES: [u8; 8] = [36, 35, 33, 32, 94, 91, 92, 95];
    Paint::code(CODES[index % CODES.len()])
}

/// One line of the legend under a chart, before its columns are aligned.
struct Entry {
    swatch: String,
    name: String,
    id: String,
    /// Label and value: last, min, max.
    stats: Vec<(&'static str, String)>,
    points: String,
    bad: usize,
}

fn pad_right(text: &str, to: usize) -> String {
    format!("{text}{}", " ".repeat(to.saturating_sub(width(text))))
}

fn pad_left(text: &str, to: usize) -> String {
    format!("{}{text}", " ".repeat(to.saturating_sub(width(text))))
}

/// The legend as text, every column as wide as its widest entry.
fn legend(ctx: &Ctx<'_>, entries: &[Entry]) -> String {
    let widest = |of: &dyn Fn(&Entry) -> usize| entries.iter().map(of).max().unwrap_or(0);
    let name_width = widest(&|e| width(&e.name));
    let points_width = widest(&|e| width(&e.points));
    let stat_width = |i: usize| widest(&|e| e.stats.get(i).map_or(0, |(_, v)| width(v)));
    let mut out = String::new();
    for entry in entries {
        let mut line = format!(
            "  {}  {}  {}",
            entry.swatch,
            pad_right(&entry.name, name_width),
            ctx.style.dim(&entry.id)
        );
        for i in 0..3 {
            match entry.stats.get(i) {
                Some((label, value)) => line.push_str(&format!(
                    "   {} {}",
                    ctx.style.dim(label),
                    pad_left(value, stat_width(i))
                )),
                // A series of nothing but nan has no extremes.
                None if stat_width(i) > 0 => {
                    line.push_str(&" ".repeat(3 + 3 + 1 + stat_width(i)));
                }
                None => {}
            }
        }
        line.push_str(
            &ctx.style
                .dim(&format!("   {}", pad_left(&entry.points, points_width))),
        );
        if entry.bad > 0 {
            line.push_str(&format!(
                "   {}",
                ctx.style.paint(
                    &format!("{} nan/inf", fmt::count(entry.bad as u64)),
                    Paint::RED
                )
            ));
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

pub fn plot(ctx: &mut Ctx<'_>, args: &PlotArgs) -> Result<()> {
    if !(0.0..1.0).contains(&args.smooth) {
        bail!("--smooth must be at least 0 and below 1");
    }
    let glyphs = ctx.glyphs();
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
    let chart_width = args
        .width
        .map(usize::from)
        .unwrap_or(ctx.width)
        .clamp(30, 200) as u16;
    let height = args.height.clamp(5, 100);
    let color = ctx.style.color;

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

        // Without colour, lines are told apart by a marker drawn on them.
        let drawn = runs
            .iter()
            .zip(&data)
            .filter(|(_, scalars)| scalars.get(name).is_some())
            .count();
        let marked = !color && drawn > 1;

        let mut lines: Vec<Line> = Vec::new();
        let mut entries: Vec<Entry> = Vec::new();
        for (index, (run, scalars)) in runs.iter().zip(&data).enumerate() {
            let Some(series) = scalars.get(name) else {
                continue;
            };
            let marker = marked.then(|| glyphs.markers[index % glyphs.markers.len()]);
            let raw = series::points(series, axis, run.meta.created);
            if args.smooth > 0.0 {
                let mut smoothed = raw.clone();
                series::smooth(&mut smoothed, args.smooth);
                // The raw data stays visible behind the smoothed line, where
                // there is colour to keep it in the background.
                if color && ctx.look.is_fine() {
                    lines.push(Line::new(chart::color(index), raw).faint());
                }
                lines.push(Line::new(chart::color(index), smoothed).marked(marker));
            } else {
                lines.push(Line::new(chart::color(index), raw).marked(marker));
            }

            let finite: Vec<f64> = series
                .values
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            let swatch: String = [
                glyphs.swatch,
                marker.unwrap_or(glyphs.swatch),
                glyphs.swatch,
            ]
            .iter()
            .collect();
            let mut stats = Vec::new();
            if let Some(last) = series.last() {
                stats.push(("last", fmt::num(last)));
                if !finite.is_empty() {
                    let min = finite.iter().copied().fold(f64::INFINITY, f64::min);
                    let max = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    stats.push(("min", fmt::num(min)));
                    stats.push(("max", fmt::num(max)));
                }
            }
            entries.push(Entry {
                swatch: ctx.style.paint(&swatch, legend_paint(index)),
                name: glyphs.truncate(&run.meta.name, 28),
                id: run.meta.id.clone(),
                stats,
                points: format!(
                    "{} point{}",
                    fmt::count(series.len() as u64),
                    if series.len() == 1 { "" } else { "s" }
                ),
                bad: series.len() - finite.len(),
            });
        }

        let chart = Chart {
            lines: &lines,
            x_axis: axis,
            log_y: args.log,
            look: ctx.look,
            grid: color,
        };
        write!(
            ctx.out,
            "{}",
            chart::chart_to_text(&chart, chart_width, height, color)
        )?;
        write!(ctx.out, "{}", legend(ctx, &entries))?;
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
