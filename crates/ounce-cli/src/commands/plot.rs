//! `ounce plot`: charts printed straight into the terminal.
//!
//! Usually a line per run against the step. Also: a line per group of runs
//! with the range they span, any metric against any other, and a point per
//! run against one of its settings.

use anyhow::{Result, bail};
use ounce::{RunInfo, Scalars, flatten};
use serde_json::Value;

use super::list::grouping_of;
use crate::Ctx;
use crate::chart::{self, Chart, Line, XAxis};
use crate::cli::PlotArgs;
use crate::fmt;
use crate::groups::{self, Group, Grouping};
use crate::series;
use crate::style::{Paint, width};

/// ANSI foreground code of a palette colour, for legends printed as text.
fn legend_paint(index: usize) -> Paint {
    const CODES: [u8; 8] = [36, 35, 33, 32, 94, 91, 92, 95];
    Paint::code(CODES[index % CODES.len()])
}

/// What the horizontal axis shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum XKind {
    Step,
    Time,
    /// Another metric of the same run, read off at the same steps.
    Metric(String),
    /// A setting of the runs: one point per run.
    Config(String),
}

/// Understand what was asked for as the horizontal axis. `metrics` and
/// `config_keys` are what the runs have.
pub(crate) fn resolve_x(text: &str, metrics: &[&str], config_keys: &[String]) -> Result<XKind> {
    let text = text.trim();
    let metric = |name: &str| -> Result<XKind> {
        match series::select(metrics, &[name.to_owned()]).as_slice() {
            [one] => Ok(XKind::Metric(one.to_string())),
            [] => bail!(
                "no metric is called '{name}' (logged: {})",
                metrics.join(", ")
            ),
            many => bail!(
                "'{name}' matches several metrics ({}); name one exactly",
                many.join(", ")
            ),
        }
    };
    let config = |key: &str| -> Result<XKind> {
        if config_keys.iter().any(|k| k == key) {
            Ok(XKind::Config(key.to_owned()))
        } else {
            bail!(
                "no run has '{key}' in its config (keys: {})",
                config_keys.join(", ")
            )
        }
    };
    if let Some(name) = text.strip_prefix("metric:") {
        return metric(name);
    }
    if let Some(key) = text.strip_prefix("config:") {
        return config(key);
    }
    match text {
        "" | "step" => Ok(XKind::Step),
        "time" => Ok(XKind::Time),
        // A bare word: a metric of exactly that name, then a config key of
        // exactly that name, then a metric it picks out.
        word if metrics.contains(&word) => Ok(XKind::Metric(word.to_owned())),
        word if config_keys.iter().any(|k| k == word) => Ok(XKind::Config(word.to_owned())),
        word => metric(word).map_err(|_| {
            anyhow::anyhow!(
                "'{word}' is not step, time, a logged metric ({}) or a config key ({})",
                metrics.join(", "),
                config_keys.join(", ")
            )
        }),
    }
}

/// A run's value for a config key, by dotted name.
pub(crate) fn setting(run: &RunInfo, key: &str) -> Option<Value> {
    flatten(&run.meta.config)
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .filter(|v| !v.is_null())
}

/// A horizontal axis for the values of one setting across runs. Numbers go
/// on a number line; anything else gets a position of its own, by name.
pub(crate) struct SettingAxis {
    /// The names of the positions 0, 1, 2 ...; empty for a number line.
    pub categories: Vec<String>,
}

impl SettingAxis {
    pub(crate) fn new(values: &[Value]) -> Self {
        let mut categories: Vec<String> = Vec::new();
        if !values.iter().all(Value::is_number) {
            categories = values.iter().map(fmt::value).collect();
            categories.sort();
            categories.dedup();
        }
        Self { categories }
    }

    /// Where a value goes along the axis.
    pub(crate) fn place(&self, value: &Value) -> f64 {
        if self.categories.is_empty() {
            value.as_f64().unwrap_or(f64::NAN)
        } else {
            let text = fmt::value(value);
            self.categories
                .iter()
                .position(|c| *c == text)
                .map_or(f64::NAN, |at| at as f64)
        }
    }
}

/// One line of the legend under a chart, before its columns are aligned.
struct Entry {
    swatch: String,
    name: String,
    /// The run's id; empty for a group.
    id: String,
    /// Label and value, such as last, min and max.
    stats: Vec<(&'static str, String)>,
    /// How much lies behind the line: its points, or its runs.
    size: String,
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
    let id_width = widest(&|e| width(&e.id));
    let size_width = widest(&|e| width(&e.size));
    let columns = widest(&|e| e.stats.len());
    let stat_width = |i: usize| widest(&|e| e.stats.get(i).map_or(0, |(_, v)| width(v)));
    let label_width = |i: usize| widest(&|e| e.stats.get(i).map_or(0, |(l, _)| width(l)));
    let mut out = String::new();
    for entry in entries {
        let mut line = format!("  {}  {}", entry.swatch, pad_right(&entry.name, name_width));
        if id_width > 0 {
            line.push_str(&format!(
                "  {}",
                ctx.style.dim(&pad_right(&entry.id, id_width))
            ));
        }
        for i in 0..columns {
            match entry.stats.get(i) {
                Some((label, value)) => line.push_str(&format!(
                    "   {} {}",
                    ctx.style.dim(&pad_right(label, label_width(i))),
                    pad_left(value, stat_width(i))
                )),
                // A series of nothing but nan has no extremes.
                None => line.push_str(&" ".repeat(3 + label_width(i) + 1 + stat_width(i))),
            }
        }
        line.push_str(
            &ctx.style
                .dim(&format!("   {}", pad_left(&entry.size, size_width))),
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

fn plural(n: usize, what: &str) -> String {
    format!(
        "{} {what}{}",
        fmt::count(n as u64),
        if n == 1 { "" } else { "s" }
    )
}

/// Last, lowest and highest of the finite values among `values`.
fn extremes(values: impl IntoIterator<Item = f64>) -> Vec<(&'static str, String)> {
    let all: Vec<f64> = values.into_iter().collect();
    let mut stats = Vec::new();
    if let Some(last) = all.last() {
        stats.push(("last", fmt::num(*last)));
        if let Some(spread) = groups::spread(all.iter().copied()) {
            stats.push(("min", fmt::num(spread.min)));
            stats.push(("max", fmt::num(spread.max)));
        }
    }
    stats
}

/// The stretch of the horizontal axis asked for with `--from` and `--to`. It
/// is shown as asked, also where the data stops short of it or has nothing
/// in it at all.
fn stretch(args: &PlotArgs, lines: &[Line]) -> Option<(f64, f64)> {
    let (lo, hi) = match (args.from, args.to) {
        (None, None) => return None,
        // With no data to go by, a stretch one unit wide at the end given.
        (from, to) => chart::x_extent(lines).unwrap_or_else(|| {
            (
                from.or_else(|| to.map(|to| to - 1.0)).unwrap_or(0.0),
                to.or_else(|| from.map(|from| from + 1.0)).unwrap_or(1.0),
            )
        }),
    };
    Some((args.from.unwrap_or(lo), args.to.unwrap_or(hi)))
}

/// The runs a plot is about: the ones named; or, when the question is about
/// many runs (a filter, groups, a point per run), every run that passes the
/// filters; or else just the newest.
fn runs_to_plot(args: &PlotArgs, all: Vec<RunInfo>, about_many: bool) -> Result<Vec<RunInfo>> {
    if !args.runs.is_empty() {
        let mut picked: Vec<RunInfo> = Vec::new();
        for reference in &args.runs {
            let run = &all[ounce::pick(&all, reference)?];
            if !picked.iter().any(|r| r.meta.id == run.meta.id) {
                picked.push(run.clone());
            }
        }
        return Ok(picked);
    }
    if !about_many && args.project.is_none() && args.tag.is_empty() {
        return Ok(all.into_iter().take(1).collect());
    }
    let matching: Vec<RunInfo> = all
        .into_iter()
        .filter(|run| {
            args.project
                .as_ref()
                .is_none_or(|project| &run.meta.project == project)
                && args.tag.iter().all(|tag| run.meta.tags.contains(tag))
        })
        .collect();
    if matching.is_empty() {
        bail!("no run matches the project and tags given");
    }
    Ok(matching)
}

pub fn plot(ctx: &mut Ctx<'_>, args: &PlotArgs) -> Result<()> {
    if !(0.0..1.0).contains(&args.smooth) {
        bail!("--smooth must be at least 0 and below 1");
    }
    if let (Some(from), Some(to)) = (args.from, args.to)
        && from.partial_cmp(&to) != Some(std::cmp::Ordering::Less)
    {
        bail!("--from must be less than --to");
    }
    let store = ctx.store()?;
    let all = store.runs()?;
    if all.is_empty() {
        bail!("no runs yet in {}", store.root().display());
    }
    let grouping = grouping_of(&args.group_by, &args.across);

    // What the horizontal axis is depends on what the runs have.
    let x = if args.system {
        match args.x.trim() {
            "" | "step" | "time" => XKind::Time,
            other => bail!("system load is drawn against time, not against '{other}'"),
        }
    } else {
        let mut metrics: Vec<&str> = all
            .iter()
            .flat_map(|run| run.summary.metrics.keys().map(String::as_str))
            .collect();
        metrics.sort_unstable();
        metrics.dedup();
        let mut keys: Vec<String> = all
            .iter()
            .flat_map(|run| flatten(&run.meta.config).into_iter().map(|(key, _)| key))
            .collect();
        keys.sort();
        keys.dedup();
        resolve_x(&args.x, &metrics, &keys)?
    };
    let about_many = grouping.is_some() || matches!(x, XKind::Config(_));
    let runs = runs_to_plot(args, all, about_many)?;

    if let XKind::Config(key) = &x {
        return plot_against_setting(ctx, args, &runs, key, grouping.as_ref());
    }
    plot_curves(ctx, args, &runs, &x, grouping.as_ref())
}

/// Lines: each run's metric against the step, the time, or another metric.
fn plot_curves(
    ctx: &mut Ctx<'_>,
    args: &PlotArgs,
    runs: &[RunInfo],
    x: &XKind,
    grouping: Option<&Grouping>,
) -> Result<()> {
    let glyphs = ctx.glyphs();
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
    let mut names: Vec<&str> = data.iter().flat_map(Scalars::names).collect();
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
    let mut chosen = series::select(&names, &args.metrics);
    // A metric against itself is a diagonal: leave it out unless asked for.
    if let (XKind::Metric(against), true) = (x, args.metrics.is_empty()) {
        chosen.retain(|name| name != against);
    }
    if chosen.is_empty() {
        bail!(
            "no metric matches {:?} (logged: {})",
            args.metrics.join(","),
            names.join(", ")
        );
    }

    let axis = match x {
        XKind::Step => XAxis::Step,
        XKind::Time => XAxis::Time,
        XKind::Metric(_) | XKind::Config(_) => XAxis::Value,
    };
    let chart_width = args.width.map_or(ctx.width, usize::from).clamp(30, 200) as u16;
    let height = args.height.clamp(5, 100);
    let color = ctx.style.color;
    let found = grouping.map(|grouping| groups::group(runs, grouping));

    for (i, name) in chosen.iter().take(args.max_charts).enumerate() {
        if i > 0 {
            writeln!(ctx.out)?;
        }
        // Each run's curve: its points placed along the horizontal axis,
        // raw and (when asked for) smoothed, cut to the stretch asked for.
        struct Curve {
            raw: Vec<(f64, f64)>,
            smooth: Vec<(f64, f64)>,
            /// Values that are not numbers, in the whole series.
            bad: usize,
        }
        let cut = |points: Vec<(f64, f64)>| -> Vec<(f64, f64)> {
            if args.from.is_none() && args.to.is_none() {
                return points;
            }
            let (from, to) = (
                args.from.unwrap_or(f64::NEG_INFINITY),
                args.to.unwrap_or(f64::INFINITY),
            );
            if series::is_ordered(&points) {
                series::window(&points, from, to)
            } else {
                points
                    .into_iter()
                    .filter(|p| (from..=to).contains(&p.0))
                    .collect()
            }
        };
        let curves: Vec<Option<Curve>> = runs
            .iter()
            .zip(&data)
            .map(|(run, scalars)| {
                let series = scalars.get(name)?;
                let by_place = |by_step: Vec<(f64, f64)>| -> Option<Vec<(f64, f64)>> {
                    Some(match x {
                        XKind::Metric(other) => series::against(&by_step, scalars.get(other)?),
                        _ => by_step,
                    })
                };
                // Smoothing follows the order things were logged in, so it
                // comes before the points are moved along another axis.
                let raw = series::points(series, axis, run.meta.created);
                let mut smoothed = raw.clone();
                if args.smooth > 0.0 {
                    series::smooth(&mut smoothed, args.smooth);
                }
                Some(Curve {
                    raw: cut(by_place(raw)?),
                    smooth: cut(by_place(smoothed)?),
                    bad: series.values.iter().filter(|v| !v.is_finite()).count(),
                })
            })
            .collect();
        // Joined into a line only where that makes a curve.
        let joined = curves
            .iter()
            .flatten()
            .all(|curve| series::is_ordered(&curve.raw));

        let mut title = ctx.style.bold(name);
        let mut notes = Vec::new();
        if let Some(found) = &found {
            notes.push(if found.iter().any(|g| g.runs.len() > 1) {
                "mean of each group, and the range its runs span".to_owned()
            } else {
                "one run per group".to_owned()
            });
        }
        if args.smooth > 0.0 {
            notes.push(format!("smoothed {}", args.smooth));
        }
        if args.log {
            notes.push("log scale".to_owned());
        }
        match x {
            XKind::Time => notes.push("against time".to_owned()),
            XKind::Metric(other) => notes.push(format!("against {other}")),
            _ => {}
        }
        if args.from.is_some() || args.to.is_some() {
            let edge = |x: Option<f64>| x.map_or_else(|| "the end".into(), fmt::num);
            notes.push(format!(
                "from {} to {}",
                args.from.map_or_else(|| "the start".into(), fmt::num),
                edge(args.to)
            ));
        }
        if !notes.is_empty() {
            title.push_str(&ctx.style.dim(&format!("  {}", notes.join(", "))));
        }
        writeln!(ctx.out, "{title}")?;

        let mut lines: Vec<Line> = Vec::new();
        let mut entries: Vec<Entry> = Vec::new();
        let swatch = |index: usize, marker: Option<char>| -> String {
            let text: String = [
                glyphs.swatch,
                marker.unwrap_or(glyphs.swatch),
                glyphs.swatch,
            ]
            .iter()
            .collect();
            ctx.style.paint(&text, legend_paint(index))
        };

        match &found {
            // A line per group: the mean of its runs, and behind it the
            // range from the lowest of them to the highest.
            Some(found) => {
                if !joined {
                    bail!(
                        "runs cannot be averaged against {}: it does not only go up",
                        match x {
                            XKind::Metric(other) => other.as_str(),
                            _ => "this axis",
                        }
                    );
                }
                let members = |group: &Group<'_>| -> Vec<&Curve> {
                    group
                        .runs
                        .iter()
                        .filter_map(|member| {
                            let at = runs.iter().position(|r| r.meta.id == member.meta.id)?;
                            curves[at].as_ref()
                        })
                        .collect()
                };
                let drawn = found.iter().filter(|g| !members(g).is_empty()).count();
                // Without colour, lines are told apart by a marker.
                let marked = !color && drawn > 1;
                for (index, group) in found.iter().enumerate() {
                    let members = members(group);
                    if members.is_empty() {
                        continue;
                    }
                    let marker = marked.then(|| glyphs.markers[index % glyphs.markers.len()]);
                    let smooth: Vec<Vec<(f64, f64)>> =
                        members.iter().map(|c| c.smooth.clone()).collect();
                    let band = groups::band(&smooth);
                    let mean: Vec<(f64, f64)> = band.iter().map(|&(x, m, ..)| (x, m)).collect();
                    let mut line = Line::new(chart::color(index), mean).marked(marker);
                    // The range needs colour to stay in the background of
                    // the fine styles; the stroke styles dot it in.
                    if members.len() > 1 && (color || !ctx.look.is_fine()) {
                        line = line
                            .with_band(band.iter().map(|&(x, _, lo, hi)| (x, lo, hi)).collect());
                    }
                    lines.push(line);

                    let mut stats = Vec::new();
                    let last =
                        groups::spread(members.iter().filter_map(|c| c.smooth.last().map(|p| p.1)));
                    if let Some(last) = last {
                        stats.push(("last", groups::mean_and_spread(&last, glyphs.plus_minus)));
                    }
                    if let Some(of_mean) = groups::spread(band.iter().map(|b| b.1)) {
                        stats.push(("min", fmt::num(of_mean.min)));
                        stats.push(("max", fmt::num(of_mean.max)));
                    }
                    entries.push(Entry {
                        swatch: swatch(index, marker),
                        name: glyphs.truncate(&group.label(), 44),
                        id: String::new(),
                        stats,
                        size: plural(members.len(), "run"),
                        bad: members.iter().map(|c| c.bad).sum(),
                    });
                }
            }
            None => {
                let drawn = curves.iter().flatten().count();
                let marked = !color && drawn > 1;
                for (index, (run, curve)) in runs.iter().zip(&curves).enumerate() {
                    let Some(curve) = curve else { continue };
                    let marker = marked.then(|| glyphs.markers[index % glyphs.markers.len()]);
                    let tint = chart::color(index);
                    if joined {
                        // The raw data stays visible behind a smoothed line,
                        // where there is colour to keep it in the background.
                        if args.smooth > 0.0 && color && ctx.look.is_fine() {
                            lines.push(Line::new(tint, curve.raw.clone()).faint());
                        }
                        lines.push(Line::new(tint, curve.smooth.clone()).marked(marker));
                    } else {
                        lines.push(
                            Line::new(tint, curve.smooth.clone())
                                .marked(marker)
                                .scattered(),
                        );
                    }
                    entries.push(Entry {
                        swatch: swatch(index, marker),
                        name: glyphs.truncate(&run.meta.name, 28),
                        id: run.meta.id.clone(),
                        stats: extremes(curve.raw.iter().map(|p| p.1)),
                        size: plural(curve.raw.len(), "point"),
                        bad: curve.bad,
                    });
                }
            }
        }

        // A stretch asked for is shown as asked, also where the data stops
        // short of it.
        let x_range = stretch(args, &lines);
        let chart = Chart {
            x_axis: axis,
            log_y: args.log,
            log_x: args.log_x,
            grid: color,
            x_range,
            ..Chart::new(&lines, ctx.look)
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

/// Points: one per run, its result against one of its settings. Shows at a
/// glance which learning rate, or which optimizer, did best.
fn plot_against_setting(
    ctx: &mut Ctx<'_>,
    args: &PlotArgs,
    runs: &[RunInfo],
    key: &str,
    grouping: Option<&Grouping>,
) -> Result<()> {
    let glyphs = ctx.glyphs();
    if args.smooth > 0.0 {
        bail!("there is nothing to smooth in one point per run");
    }
    let setting = |run: &RunInfo| setting(run, key);
    let having: Vec<(&RunInfo, Value)> = runs
        .iter()
        .filter_map(|run| Some((run, setting(run)?)))
        .collect();
    if having.is_empty() {
        bail!("none of these runs has '{key}' in its config");
    }
    let values: Vec<Value> = having.iter().map(|(_, v)| v.clone()).collect();
    let axis = SettingAxis::new(&values);
    let (numeric, categories) = (axis.categories.is_empty(), &axis.categories);
    let place = |value: &Value| axis.place(value);
    if args.log_x && !numeric {
        bail!("'{key}' is not a number in every run: it cannot go on a log axis");
    }

    let mut names: Vec<&str> = having
        .iter()
        .flat_map(|(run, _)| run.summary.metrics.keys().map(String::as_str))
        .collect();
    names.sort_unstable();
    names.dedup();
    let chosen = series::select(&names, &args.metrics);
    if chosen.is_empty() {
        bail!(
            "no metric matches {:?} (logged: {})",
            args.metrics.join(","),
            names.join(", ")
        );
    }
    let chart_width = args.width.map_or(ctx.width, usize::from).clamp(30, 200) as u16;
    let height = args.height.clamp(5, 100);
    let color = ctx.style.color;
    let in_range =
        |x: f64| args.from.is_none_or(|from| x >= from) && args.to.is_none_or(|to| x <= to);
    // Groups colour the points; without any, they are all of one kind.
    let owned: Vec<RunInfo> = having.iter().map(|(run, _)| (*run).clone()).collect();
    let found: Vec<Group<'_>> = match grouping {
        Some(grouping) => groups::group(&owned, grouping),
        None => vec![Group {
            key: Vec::new(),
            runs: owned.iter().collect(),
        }],
    };

    for (i, name) in chosen.iter().take(args.max_charts).enumerate() {
        if i > 0 {
            writeln!(ctx.out)?;
        }
        let mut title = ctx.style.bold(name);
        let mut notes = vec![format!("last value of each run against {key}")];
        if args.log {
            notes.push("log scale".to_owned());
        }
        title.push_str(&ctx.style.dim(&format!("  {}", notes.join(", "))));
        writeln!(ctx.out, "{title}")?;

        let marked = !color && found.len() > 1;
        let mut lines: Vec<Line> = Vec::new();
        let mut entries: Vec<Entry> = Vec::new();
        // The runs that did lowest and highest, named under the chart.
        let mut ends: Vec<(f64, String)> = Vec::new();
        for (index, group) in found.iter().enumerate() {
            let points: Vec<(f64, f64, &RunInfo)> = group
                .runs
                .iter()
                .filter_map(|run| {
                    let y = run.summary.metrics.get(*name)?.last.0;
                    let x = place(&setting(run)?);
                    (x.is_finite() && in_range(x)).then_some((x, y, *run))
                })
                .collect();
            if points.is_empty() {
                continue;
            }
            let marker = marked.then(|| glyphs.markers[index % glyphs.markers.len()]);
            lines.push(
                Line::new(
                    chart::color(index),
                    points.iter().map(|&(x, y, _)| (x, y)).collect(),
                )
                .marked(marker)
                .scattered(),
            );
            let finite: Vec<&(f64, f64, &RunInfo)> =
                points.iter().filter(|p| p.1.is_finite()).collect();
            let mut stats = Vec::new();
            let by_value =
                |a: &&&(f64, f64, &RunInfo), b: &&&(f64, f64, &RunInfo)| a.1.total_cmp(&b.1);
            if let (Some(low), Some(high)) = (
                finite.iter().min_by(by_value),
                finite.iter().max_by(by_value),
            ) {
                let at = |p: &(f64, f64, &RunInfo)| {
                    format!(
                        "{} at {}",
                        fmt::num(p.1),
                        setting(p.2).map(|v| fmt::value(&v)).unwrap_or_default()
                    )
                };
                stats.push(("lowest", at(low)));
                stats.push(("highest", at(high)));
                ends.push((low.1, low.2.meta.name.clone()));
                ends.push((high.1, high.2.meta.name.clone()));
            }
            let point: String = marker.unwrap_or(glyphs.markers[0]).to_string();
            entries.push(Entry {
                swatch: ctx.style.paint(&format!(" {point} "), legend_paint(index)),
                name: glyphs.truncate(
                    &if grouping.is_some() {
                        group.label()
                    } else {
                        "all runs".to_owned()
                    },
                    44,
                ),
                id: String::new(),
                stats,
                size: plural(points.len(), "run"),
                bad: points.len() - finite.len(),
            });
        }
        let x_range = stretch(args, &lines);
        let chart = Chart {
            x_axis: XAxis::Value,
            log_y: args.log,
            log_x: args.log_x,
            grid: color,
            x_range,
            x_names: categories,
            ..Chart::new(&lines, ctx.look)
        };
        write!(
            ctx.out,
            "{}",
            chart::chart_to_text(&chart, chart_width, height, color)
        )?;
        write!(ctx.out, "{}", legend(ctx, &entries))?;
        let (lowest, highest) = (
            ends.iter().min_by(|a, b| a.0.total_cmp(&b.0)),
            ends.iter().max_by(|a, b| a.0.total_cmp(&b.0)),
        );
        if let (Some(lowest), Some(highest)) = (lowest, highest) {
            writeln!(
                ctx.out,
                "{}",
                ctx.style.dim(&format!(
                    "  lowest: {}{}highest: {}",
                    lowest.1, glyphs.sep, highest.1
                ))
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_is_shown_as_asked_even_without_data() {
        let asked = |from, to| PlotArgs {
            from,
            to,
            ..PlotArgs::default()
        };
        let line = Line::new(ratatui::style::Color::Cyan, vec![(10.0, 1.0), (50.0, 2.0)]);
        // Nothing asked: the chart decides.
        assert_eq!(
            stretch(&asked(None, None), std::slice::from_ref(&line)),
            None
        );
        // One end asked: the data gives the other.
        assert_eq!(
            stretch(&asked(Some(20.0), None), std::slice::from_ref(&line)),
            Some((20.0, 50.0))
        );
        assert_eq!(
            stretch(&asked(None, Some(30.0)), std::slice::from_ref(&line)),
            Some((10.0, 30.0))
        );
        // No data at all: one unit wide, at the end that was given.
        assert_eq!(stretch(&asked(Some(3.0), None), &[]), Some((3.0, 4.0)));
        assert_eq!(stretch(&asked(None, Some(10.0)), &[]), Some((9.0, 10.0)));
        assert_eq!(stretch(&asked(Some(2.0), Some(8.0)), &[]), Some((2.0, 8.0)));
    }

    #[test]
    fn the_horizontal_axis_is_what_the_word_names() {
        let metrics = ["epoch", "train/loss", "val/loss", "lr"];
        let keys = [
            "batch_size".to_owned(),
            "lr".to_owned(),
            "model.depth".to_owned(),
        ];
        let resolve = |text: &str| resolve_x(text, &metrics, &keys);
        assert_eq!(resolve("step").unwrap(), XKind::Step);
        assert_eq!(resolve("").unwrap(), XKind::Step);
        assert_eq!(resolve("time").unwrap(), XKind::Time);
        assert_eq!(resolve("epoch").unwrap(), XKind::Metric("epoch".into()));
        assert_eq!(
            resolve("batch_size").unwrap(),
            XKind::Config("batch_size".into())
        );
        assert_eq!(
            resolve("model.depth").unwrap(),
            XKind::Config("model.depth".into())
        );
        // Both a metric and a setting: the metric, unless told otherwise.
        assert_eq!(resolve("lr").unwrap(), XKind::Metric("lr".into()));
        assert_eq!(resolve("config:lr").unwrap(), XKind::Config("lr".into()));
        assert_eq!(resolve("metric:lr").unwrap(), XKind::Metric("lr".into()));
        // A word that picks out one metric.
        assert_eq!(
            resolve("train").unwrap(),
            XKind::Metric("train/loss".into())
        );
        let unclear = resolve("loss").unwrap_err().to_string();
        assert!(unclear.contains("is not step, time"), "{unclear}");
        let several = resolve("metric:loss").unwrap_err().to_string();
        assert!(several.contains("matches several metrics"), "{several}");
        assert!(resolve("config:nope").is_err());
        assert!(resolve("nothing-like-it").is_err());
    }
}
