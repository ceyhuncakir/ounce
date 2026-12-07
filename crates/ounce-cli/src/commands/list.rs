//! `ounce ls` and `ounce compare`.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use anyhow::{Result, bail};
use ounce::{RunInfo, flatten};
use serde_json::{Map, Value, json};

use super::{aggregate, filter_runs, metric_names, status_paint};
use crate::Ctx;
use crate::cli::{Agg, CompareArgs, LsArgs};
use crate::fmt;
use crate::groups::{self, Group, Grouping, Spread};
use crate::series;
use crate::style::{Align, Cell, Column, Paint, Table};

fn split_keys(keys: &[String]) -> Vec<&str> {
    keys.iter()
        .flat_map(|k| k.split(','))
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .collect()
}

fn config_value(run: &RunInfo, key: &str) -> Option<Value> {
    flatten(&run.meta.config)
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
}

/// How much a metric deserves one of the few columns in a listing, lowest
/// first: losses, then scores, then anything else, then bookkeeping such as
/// the learning rate or the epoch counter.
fn interest(name: &str) -> u8 {
    let name = name.to_lowercase();
    let last = name.rsplit(['/', '.']).next().unwrap_or(&name);
    const BOOKKEEPING: [&str; 9] = [
        "lr",
        "learning_rate",
        "epoch",
        "step",
        "global_step",
        "time",
        "eta",
        "grad_norm",
        "throughput",
    ];
    const SCORES: [&str; 20] = [
        "acc",
        "f1",
        "auc",
        "score",
        "reward",
        "return",
        "error",
        "perplexity",
        "ppl",
        "bleu",
        "rouge",
        "iou",
        "map",
        "psnr",
        "mse",
        "mae",
        "rmse",
        "precision",
        "recall",
        "wer",
    ];
    if BOOKKEEPING.contains(&last) || last.starts_with("lr_") {
        3
    } else if name.contains("loss") {
        0
    } else if SCORES.iter().any(|word| last.contains(word)) {
        1
    } else {
        2
    }
}

fn metric_value(run: &RunInfo, name: &str, agg: Agg) -> Option<f64> {
    run.summary
        .metrics
        .get(name)
        .and_then(|m| aggregate(m, agg))
}

/// Order values with missing ones last, whichever way the rest is sorted.
fn compare_present<T>(
    a: Option<T>,
    b: Option<T>,
    reverse: bool,
    cmp: impl Fn(&T, &T) -> Ordering,
) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => {
            let order = cmp(&a, &b);
            if reverse { order.reverse() } else { order }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn sort_runs(
    runs: &mut [RunInfo],
    key: Option<&str>,
    reverse: bool,
    agg: Agg,
    now: f64,
) -> Result<()> {
    let by_text = |runs: &mut [RunInfo], text: &dyn Fn(&RunInfo) -> String| {
        runs.sort_by(|a, b| {
            let order = text(a).to_lowercase().cmp(&text(b).to_lowercase());
            if reverse { order.reverse() } else { order }
        });
    };
    let by_number = |runs: &mut [RunInfo], number: &dyn Fn(&RunInfo) -> Option<f64>| {
        runs.sort_by(|a, b| compare_present(number(a), number(b), reverse, |x, y| x.total_cmp(y)));
    };
    match key.unwrap_or("created") {
        // Runs arrive newest first; that is the natural order for "created".
        "created" | "started" => {
            if reverse {
                runs.reverse();
            }
        }
        "name" => by_text(runs, &|r| r.meta.name.clone()),
        "project" => by_text(runs, &|r| r.meta.project.clone()),
        "status" | "state" => by_text(runs, &|r| r.status_at(now).to_string()),
        "runtime" => by_number(runs, &|r| Some(r.runtime_at(now))),
        "step" => by_number(runs, &|r| r.last_step().map(|s| s as f64)),
        key => {
            let names = metric_names(runs);
            let chosen = series::select(&names, &[key.to_owned()]);
            let metric = match chosen.as_slice() {
                [one] => one.to_string(),
                [] => bail!(
                    "cannot sort by '{key}': not a field (created, name, project, status, runtime, step) or a logged metric"
                ),
                many => bail!(
                    "'{key}' matches several metrics ({}); name one exactly",
                    many.join(", ")
                ),
            };
            by_number(runs, &|r| metric_value(r, &metric, agg));
        }
    }
    Ok(())
}

pub(crate) fn run_json(run: &RunInfo, now: f64) -> Value {
    let metrics: Map<String, Value> = run
        .summary
        .metrics
        .iter()
        .map(|(name, m)| {
            (
                name.clone(),
                json!({
                    "last": m.last, "last_step": m.last_step,
                    "min": m.min(), "min_step": m.min_step,
                    "max": m.max(), "max_step": m.max_step,
                    "mean": m.mean(), "count": m.total(), "nonfinite": m.nonfinite,
                }),
            )
        })
        .collect();
    json!({
        "id": run.meta.id,
        "name": run.meta.name,
        "project": run.meta.project,
        "status": run.status_at(now).as_str(),
        "created": run.meta.created,
        "ended": run.meta.ended,
        "runtime": run.runtime_at(now),
        "step": run.last_step(),
        "total_steps": run.meta.total_steps,
        "progress": run.progress(),
        "steps_per_second": run.rate_at(now),
        "eta": run.eta_at(now),
        "tags": run.meta.tags,
        "notes": run.meta.notes,
        "config": run.meta.config,
        "summary": run.meta.summary,
        "metrics": metrics,
        "dir": run.dir,
    })
}

/// The grouping asked for on the command line, if any.
pub(crate) fn grouping_of(group_by: &[String], across: &[String]) -> Option<Grouping> {
    let keys = |given: &[String]| -> Vec<String> {
        split_keys(given).into_iter().map(str::to_owned).collect()
    };
    if !group_by.is_empty() {
        Some(Grouping::By(keys(group_by)))
    } else if !across.is_empty() {
        Some(Grouping::Across(keys(across)))
    } else {
        None
    }
}

/// What the runs of a group are doing, in a few words: `finished`, or
/// `3 finished, 1 running`.
fn states(group: &Group<'_>, now: f64) -> String {
    let mut counts: Vec<(ounce::Status, usize)> = Vec::new();
    for run in &group.runs {
        let status = run.status_at(now);
        match counts.iter_mut().find(|(s, _)| *s == status) {
            Some((_, n)) => *n += 1,
            None => counts.push((status, 1)),
        }
    }
    match counts.as_slice() {
        [(only, _)] => only.to_string(),
        several => several
            .iter()
            .map(|(status, n)| format!("{n} {status}"))
            .collect::<Vec<_>>()
            .join(", "),
    }
}

/// `ounce ls --group-by` and `--across`: one row per group of runs.
fn ls_groups(
    ctx: &mut Ctx<'_>,
    args: &LsArgs,
    runs: &[RunInfo],
    grouping: &Grouping,
) -> Result<()> {
    let glyphs = ctx.glyphs();
    let mut found = groups::group(runs, grouping);
    let names = metric_names(runs);
    let of = |group: &Group<'_>, name: &str| -> Option<Spread> {
        groups::spread(
            group
                .runs
                .iter()
                .filter_map(|run| metric_value(run, name, args.agg)),
        )
    };

    // Sorted by what sets the groups apart, unless a metric is named: then
    // by the group's mean of it, smallest first.
    if let Some(key) = &args.sort {
        let chosen = series::select(&names, std::slice::from_ref(key));
        let metric = match chosen.as_slice() {
            [one] => *one,
            [] => bail!("groups are sorted by a logged metric; '{key}' is not one"),
            many => bail!(
                "'{key}' matches several metrics ({}); name one exactly",
                many.join(", ")
            ),
        };
        found.sort_by(|a, b| {
            compare_present(
                of(a, metric).map(|s| s.mean),
                of(b, metric).map(|s| s.mean),
                args.reverse,
                |x, y| x.total_cmp(y),
            )
        });
    } else if args.reverse {
        found.reverse();
    }
    let matched = found.len();
    if !args.all {
        found.truncate(args.limit);
    }

    if args.json {
        let list: Vec<Value> = found
            .iter()
            .map(|group| {
                let metrics: Map<String, Value> = names
                    .iter()
                    .filter_map(|name| {
                        let s = of(group, name)?;
                        Some((
                            name.to_string(),
                            json!({"mean": s.mean, "std": s.std, "min": s.min, "max": s.max, "runs": s.n}),
                        ))
                    })
                    .collect();
                json!({
                    "group": group.key.iter().cloned().collect::<Map<String, Value>>(),
                    "runs": group.runs.iter().map(|r| r.meta.id.clone()).collect::<Vec<_>>(),
                    "metrics": metrics,
                })
            })
            .collect();
        writeln!(ctx.out, "{}", serde_json::to_string_pretty(&list)?)?;
        return Ok(());
    }

    let cells = |f: &dyn Fn(&Group<'_>) -> Cell| -> Vec<Cell> { found.iter().map(f).collect() };
    let mut columns: Vec<Column> = Vec::new();
    for (index, (key, _)) in found[0].key.iter().enumerate() {
        columns.push(Column::new(
            key.clone(),
            Align::Left,
            cells(&|g| match &g.key[index].1 {
                Value::Null => Cell::painted("-", Paint::DIM),
                value => Cell::new(glyphs.truncate(&fmt::value(value), 24)),
            }),
        ));
    }
    columns.push(Column::new(
        "RUNS",
        Align::Right,
        cells(&|g| Cell::new(fmt::count(g.runs.len() as u64))),
    ));
    columns.push(Column::new(
        "STATE",
        Align::Left,
        cells(&|g| {
            let text = states(g, ctx.now);
            let paint = match g.runs.iter().map(|r| r.status_at(ctx.now)).max_by_key(|s| {
                // The colour of the state most worth noticing.
                match s {
                    ounce::Status::Failed | ounce::Status::Crashed => 3,
                    ounce::Status::Running => 2,
                    ounce::Status::Interrupted | ounce::Status::Stopped => 1,
                    ounce::Status::Finished => 0,
                }
            }) {
                Some(status) => status_paint(status),
                None => Paint::PLAIN,
            };
            Cell::painted(glyphs.truncate(&text, 32), paint)
        }),
    ));

    let explicit = !args.metrics.is_empty();
    let chosen: Vec<&str> = if explicit {
        let chosen = series::select(&names, &args.metrics);
        if chosen.is_empty() {
            bail!(
                "no metric matches {:?} (logged: {})",
                args.metrics.join(","),
                names.join(", ")
            );
        }
        chosen
    } else {
        let mut ranked: Vec<(u8, &str)> =
            names.iter().map(|name| (interest(name), *name)).collect();
        ranked.sort();
        ranked.into_iter().map(|(_, name)| name).collect()
    };
    let mut used: usize = columns.iter().map(|c| c.width() + 2).sum();
    let mut hidden = 0;
    let mut full = false;
    for name in chosen {
        let column = Column::new(
            name,
            Align::Right,
            cells(&|g| match of(g, name) {
                Some(spread) => Cell::new(groups::mean_and_spread(&spread, glyphs.plus_minus)),
                None => Cell::painted("-", Paint::DIM),
            }),
        );
        let needed = column.width() + 2;
        if explicit || (!full && used + needed <= ctx.width + 2) {
            used += needed;
            columns.push(column);
        } else {
            full = true;
            hidden += 1;
        }
    }
    write!(
        ctx.out,
        "{}",
        Table::from_columns(columns).render(&ctx.style)
    )?;

    let mut notes = vec![format!(
        "mean {}spread of the {} value across each group's runs",
        glyphs.plus_minus,
        format!("{:?}", args.agg).to_lowercase()
    )];
    if matched > found.len() {
        notes.push(format!(
            "{} of {matched} groups shown (-a for all)",
            found.len()
        ));
    }
    if hidden > 0 {
        notes.push(format!(
            "{hidden} more metric{} (-m to choose)",
            if hidden == 1 { "" } else { "s" }
        ));
    }
    writeln!(ctx.out, "{}", ctx.style.dim(&notes.join(glyphs.sep)))?;
    Ok(())
}

pub fn ls(ctx: &mut Ctx<'_>, args: &LsArgs) -> Result<()> {
    let glyphs = ctx.glyphs();
    let store = ctx.store()?;
    let all = store.runs()?;
    let total = all.len();
    let mut runs = filter_runs(all, &args.filter, ctx.now)?;
    if let (Some(grouping), false) = (grouping_of(&args.group_by, &args.across), runs.is_empty()) {
        return ls_groups(ctx, args, &runs, &grouping);
    }
    sort_runs(
        &mut runs,
        args.sort.as_deref(),
        args.reverse,
        args.agg,
        ctx.now,
    )?;
    let matched = runs.len();
    if !args.all {
        runs.truncate(args.limit);
    }

    if args.json {
        let list: Vec<Value> = runs.iter().map(|r| run_json(r, ctx.now)).collect();
        writeln!(ctx.out, "{}", serde_json::to_string_pretty(&list)?)?;
        return Ok(());
    }
    if runs.is_empty() {
        let message = if total == 0 {
            format!("no runs yet in {}", store.root().display())
        } else {
            format!("none of the {total} runs match")
        };
        writeln!(ctx.out, "{}", ctx.style.dim(&message))?;
        return Ok(());
    }

    let cells = |f: &dyn Fn(&RunInfo) -> Cell| -> Vec<Cell> { runs.iter().map(f).collect() };
    let mut columns = vec![
        Column::new(
            "ID",
            Align::Left,
            cells(&|r| Cell::painted(&r.meta.id, Paint::DIM)),
        ),
        Column::new(
            "NAME",
            Align::Left,
            cells(&|r| Cell::new(glyphs.truncate(&r.meta.name, 28))),
        ),
    ];
    // The project is only worth a column when the listed runs differ in it.
    if runs.iter().any(|r| r.meta.project != runs[0].meta.project) {
        columns.push(Column::new(
            "PROJECT",
            Align::Left,
            cells(&|r| Cell::new(glyphs.truncate(&r.meta.project, 20))),
        ));
    }
    columns.push(Column::new(
        "STATE",
        Align::Left,
        cells(&|r| {
            let status = r.status_at(ctx.now);
            Cell::painted(status.as_str(), status_paint(status))
        }),
    ));
    columns.push(Column::new(
        "STARTED",
        Align::Left,
        cells(&|r| Cell::new(fmt::ago(ctx.now, r.meta.created))),
    ));
    columns.push(Column::new(
        "RUNTIME",
        Align::Right,
        cells(&|r| Cell::new(fmt::duration(r.runtime_at(ctx.now)))),
    ));
    columns.push(Column::new(
        "STEP",
        Align::Right,
        cells(&|r| Cell::new(r.last_step().map(fmt::count).unwrap_or_else(|| "-".into()))),
    ));
    // How far along, for runs that said how far they mean to go; and how
    // long the ones still going have left.
    if runs.iter().any(|r| r.progress().is_some()) {
        columns.push(Column::new(
            "DONE",
            Align::Right,
            cells(&|r| match r.progress() {
                Some(share) => Cell::new(fmt::percent(share)),
                None => Cell::painted("-", Paint::DIM),
            }),
        ));
    }
    if runs.iter().any(|r| r.eta_at(ctx.now).is_some()) {
        columns.push(Column::new(
            "LEFT",
            Align::Right,
            cells(&|r| match r.eta_at(ctx.now) {
                Some(seconds) => Cell::painted(fmt::duration(seconds), Paint::GREEN),
                None => Cell::painted("-", Paint::DIM),
            }),
        ));
    }

    for key in split_keys(&args.config) {
        columns.push(Column::new(
            key,
            Align::Right,
            cells(&|r| match config_value(r, key) {
                Some(v) => Cell::new(glyphs.truncate(&fmt::value(&v), 24)),
                None => Cell::painted("-", Paint::DIM),
            }),
        ));
    }

    // Metric columns: the ones asked for, or as many of the most widely
    // logged ones as the terminal has room for.
    let names = metric_names(&runs);
    let explicit = !args.metrics.is_empty();
    let chosen: Vec<&str> = if explicit {
        let chosen = series::select(&names, &args.metrics);
        if chosen.is_empty() {
            bail!(
                "no metric matches {:?} (logged: {})",
                args.metrics.join(","),
                names.join(", ")
            );
        }
        chosen
    } else {
        let mut ranked: Vec<(u8, usize, &str)> = names
            .iter()
            .map(|name| {
                let spread = runs
                    .iter()
                    .filter(|r| r.summary.metrics.contains_key(*name))
                    .count();
                (interest(name), spread, *name)
            })
            .collect();
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(b.2)));
        ranked.into_iter().map(|(_, _, name)| name).collect()
    };
    let mut used: usize = columns.iter().map(|c| c.width() + 2).sum();
    let mut hidden = 0;
    // Once a column does not fit, the less interesting ones after it are
    // left out too, rather than letting a narrow one jump the queue.
    let mut full = false;
    for name in chosen {
        let column = Column::new(
            name,
            Align::Right,
            cells(&|r| match metric_value(r, name, args.agg) {
                Some(v) if v.is_finite() => Cell::new(fmt::num(v)),
                Some(v) => Cell::painted(fmt::num(v), Paint::RED),
                None => Cell::painted("-", Paint::DIM),
            }),
        );
        let needed = column.width() + 2;
        if explicit || (!full && used + needed <= ctx.width + 2) {
            used += needed;
            columns.push(column);
        } else {
            full = true;
            hidden += 1;
        }
    }
    if runs.iter().any(|r| !r.meta.tags.is_empty()) {
        let column = Column::new(
            "TAGS",
            Align::Left,
            cells(&|r| Cell::painted(glyphs.truncate(&r.meta.tags.join(","), 24), Paint::CYAN)),
        );
        if used + column.width() <= ctx.width {
            columns.push(column);
        }
    }

    write!(
        ctx.out,
        "{}",
        Table::from_columns(columns).render(&ctx.style)
    )?;
    let mut notes = Vec::new();
    if let Some(mirror) = store.mirror() {
        notes.push(format!(
            "copy of {}, synced {}",
            mirror.source,
            fmt::ago(ctx.now, mirror.synced)
        ));
    }
    if matched > runs.len() {
        notes.push(format!(
            "{} of {matched} runs shown (-a for all)",
            runs.len()
        ));
    }
    if hidden > 0 {
        notes.push(format!(
            "{hidden} more metric{} (-m to choose)",
            if hidden == 1 { "" } else { "s" }
        ));
    }
    if args.agg != Agg::Last {
        notes.push(format!(
            "metric columns show the {}",
            format!("{:?}", args.agg).to_lowercase()
        ));
    }
    if !notes.is_empty() {
        writeln!(ctx.out, "{}", ctx.style.dim(&notes.join(glyphs.sep)))?;
    }
    Ok(())
}

pub fn compare(ctx: &mut Ctx<'_>, args: &CompareArgs) -> Result<()> {
    let glyphs = ctx.glyphs();
    let store = ctx.store()?;
    let all = store.runs()?;
    let runs: Vec<RunInfo> = if args.runs.is_empty() {
        if all.len() < 2 {
            bail!(
                "comparing needs at least two runs; this store has {}",
                all.len()
            );
        }
        all.into_iter().take(2).collect()
    } else {
        if args.runs.len() < 2 {
            bail!("give at least two runs to compare");
        }
        let mut picked = Vec::new();
        for reference in &args.runs {
            picked.push(all[ounce::pick(&all, reference)?].clone());
        }
        picked
    };

    let mut table = Table::new().column("", Align::Left);
    for run in &runs {
        table.add_column(glyphs.truncate(&run.meta.name, 24), Align::Right);
    }
    let row = |label: &str, paint: Paint, values: Vec<Cell>| -> Vec<Cell> {
        let mut cells = vec![Cell::painted(label, paint)];
        cells.extend(values);
        cells
    };
    let section = |title: &str| -> Vec<Cell> {
        let mut cells = vec![Cell::painted(title, Paint::BOLD)];
        cells.extend(runs.iter().map(|_| Cell::new("")));
        cells
    };
    let each = |f: &dyn Fn(&RunInfo) -> Cell| -> Vec<Cell> { runs.iter().map(f).collect() };

    table.row(row(
        "id",
        Paint::DIM,
        each(&|r| Cell::painted(&r.meta.id, Paint::DIM)),
    ));
    table.row(row(
        "project",
        Paint::DIM,
        each(&|r| Cell::new(&r.meta.project)),
    ));
    table.row(row(
        "state",
        Paint::DIM,
        each(&|r| {
            let status = r.status_at(ctx.now);
            Cell::painted(status.as_str(), status_paint(status))
        }),
    ));
    table.row(row(
        "started",
        Paint::DIM,
        each(&|r| Cell::new(fmt::ago(ctx.now, r.meta.created))),
    ));
    table.row(row(
        "runtime",
        Paint::DIM,
        each(&|r| Cell::new(fmt::duration(r.runtime_at(ctx.now)))),
    ));
    table.row(row(
        "step",
        Paint::DIM,
        each(&|r| Cell::new(r.last_step().map(fmt::count).unwrap_or_else(|| "-".into()))),
    ));

    // Config: by default only what sets the runs apart.
    let configs: Vec<BTreeMap<String, Value>> = runs
        .iter()
        .map(|r| flatten(&r.meta.config).into_iter().collect())
        .collect();
    let mut keys: Vec<&String> = configs.iter().flat_map(|c| c.keys()).collect();
    keys.sort_unstable();
    keys.dedup();
    let differs = |key: &String| configs.iter().any(|c| c.get(key) != configs[0].get(key));
    let shown: Vec<&String> = keys
        .iter()
        .copied()
        .filter(|k| args.all || differs(k))
        .collect();
    let same = keys.len() - keys.iter().filter(|k| differs(k)).count();
    if !keys.is_empty() {
        table.row(section(""));
        table.row(section(if args.all {
            "config"
        } else {
            "config (differences)"
        }));
        for key in &shown {
            let paint = if differs(key) {
                Paint::PLAIN
            } else {
                Paint::DIM
            };
            table.row(row(
                key,
                Paint::DIM,
                configs
                    .iter()
                    .map(|c| match c.get(*key) {
                        Some(v) => Cell::painted(glyphs.truncate(&fmt::value(v), 24), paint),
                        None => Cell::painted("-", Paint::DIM),
                    })
                    .collect(),
            ));
        }
        if shown.is_empty() {
            table.row(row("(identical)", Paint::DIM, each(&|_| Cell::new(""))));
        }
    }

    let names = metric_names(&runs);
    let chosen = series::select(&names, &args.metrics);
    if !args.metrics.is_empty() && chosen.is_empty() {
        bail!(
            "no metric matches {:?} (logged: {})",
            args.metrics.join(","),
            names.join(", ")
        );
    }
    if !chosen.is_empty() {
        table.row(section(""));
        table.row(section(&format!(
            "metrics ({})",
            format!("{:?}", args.agg).to_lowercase()
        )));
        for name in chosen {
            table.row(row(
                name,
                Paint::DIM,
                each(&|r| match metric_value(r, name, args.agg) {
                    Some(v) if v.is_finite() => Cell::new(fmt::num(v)),
                    Some(v) => Cell::painted(fmt::num(v), Paint::RED),
                    None => Cell::painted("-", Paint::DIM),
                }),
            ));
        }
    }

    // Pinned summary values, when any run has them.
    let mut pinned: Vec<&String> = runs.iter().flat_map(|r| r.meta.summary.keys()).collect();
    pinned.sort_unstable();
    pinned.dedup();
    if !pinned.is_empty() {
        table.row(section(""));
        table.row(section("summary"));
        for key in pinned {
            table.row(row(
                key,
                Paint::DIM,
                each(&|r| match r.meta.summary.get(key) {
                    Some(v) => Cell::new(glyphs.truncate(&fmt::value(v), 24)),
                    None => Cell::painted("-", Paint::DIM),
                }),
            ));
        }
    }

    write!(ctx.out, "{}", table.render(&ctx.style))?;
    if !args.all && same > 0 {
        writeln!(
            ctx.out,
            "{}",
            ctx.style.dim(&format!(
                "{same} config values are the same in every run (-a to show)"
            ))
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listings_put_losses_and_scores_before_bookkeeping() {
        let mut names = vec![
            "epoch",
            "grad_norm",
            "lr",
            "train/acc",
            "train/loss",
            "val/acc",
            "val/loss",
            "tokens",
            "lr_head",
            "eval/f1",
            "Loss",
        ];
        names.sort_by_key(|name| (interest(name), *name));
        assert_eq!(
            names,
            [
                "Loss",
                "train/loss",
                "val/loss",
                "eval/f1",
                "train/acc",
                "val/acc",
                "tokens",
                "epoch",
                "grad_norm",
                "lr",
                "lr_head"
            ]
        );
    }

    #[test]
    fn missing_values_sort_last_in_both_directions() {
        let cmp = |a: Option<f64>, b: Option<f64>, reverse| {
            compare_present(a, b, reverse, |x, y| x.total_cmp(y))
        };
        assert_eq!(cmp(Some(1.0), Some(2.0), false), Ordering::Less);
        assert_eq!(cmp(Some(1.0), Some(2.0), true), Ordering::Greater);
        assert_eq!(cmp(Some(1.0), None, false), Ordering::Less);
        assert_eq!(cmp(Some(1.0), None, true), Ordering::Less);
        assert_eq!(cmp(None, Some(1.0), true), Ordering::Greater);
        assert_eq!(cmp(None, None, false), Ordering::Equal);
    }
}
