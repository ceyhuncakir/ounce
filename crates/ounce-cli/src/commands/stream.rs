//! `ounce history`, `ounce events` and `ounce logs`: the raw record of a
//! run, optionally followed live.

use std::thread;
use std::time::Duration;

use anyhow::{Result, bail};
use ounce::{
    EventRecord, Level, Num, OutputRecord, RunInfo, Status, Tail, for_each_scalar_line, parse_jsonl,
};
use serde_json::json;

use crate::Ctx;
use crate::cli::{EventsArgs, HistoryArgs, LogsArgs};
use crate::fmt;
use crate::series;
use crate::style::Paint;

const POLL: Duration = Duration::from_millis(250);

struct Record {
    step: u64,
    t: f64,
    values: Vec<(String, f64)>,
}

fn parse_records(bytes: &[u8]) -> Vec<Record> {
    let mut records = Vec::new();
    for_each_scalar_line(bytes, |step, t, values| {
        records.push(Record {
            step,
            t,
            values: values.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        });
    });
    records
}

/// Keeps only the metrics the user asked for, learning new names as they
/// appear in a followed run.
struct Selector {
    patterns: Vec<String>,
    seen: Vec<String>,
    chosen: Vec<String>,
}

impl Selector {
    fn new(patterns: &[String]) -> Selector {
        Selector {
            patterns: patterns.to_vec(),
            seen: Vec::new(),
            chosen: Vec::new(),
        }
    }

    fn learn(&mut self, records: &[Record]) {
        let mut grew = false;
        for (name, _) in records.iter().flat_map(|r| &r.values) {
            if !self.seen.iter().any(|n| n == name) {
                self.seen.push(name.clone());
                grew = true;
            }
        }
        if grew {
            self.seen.sort_unstable();
            let names: Vec<&str> = self.seen.iter().map(String::as_str).collect();
            self.chosen = series::select(&names, &self.patterns)
                .into_iter()
                .map(str::to_owned)
                .collect();
        }
    }

    fn apply(&self, records: Vec<Record>) -> Vec<Record> {
        if self.patterns.is_empty() {
            return records;
        }
        records
            .into_iter()
            .filter_map(|mut r| {
                r.values
                    .retain(|(name, _)| self.chosen.iter().any(|c| c == name));
                (!r.values.is_empty()).then_some(r)
            })
            .collect()
    }
}

/// A value at full precision, in a form other tools parse.
fn exact(v: f64) -> String {
    if v.is_nan() {
        "nan".to_owned()
    } else if v.is_infinite() {
        if v > 0.0 { "inf" } else { "-inf" }.to_owned()
    } else if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{v:.0}")
    } else {
        format!("{v:?}")
    }
}

fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

fn write_csv(ctx: &mut Ctx<'_>, records: &[Record], columns: &[String]) -> Result<()> {
    let header: Vec<String> = ["step", "time"]
        .into_iter()
        .map(str::to_owned)
        .chain(columns.iter().map(|c| csv_field(c)))
        .collect();
    writeln!(ctx.out, "{}", header.join(","))?;
    // Calls that share a step (train metrics, then validation) become one row.
    let mut start = 0;
    while start < records.len() {
        let step = records[start].step;
        let end = start
            + records[start..]
                .iter()
                .take_while(|r| r.step == step)
                .count();
        let mut row = vec![step.to_string(), format!("{:.3}", records[end - 1].t)];
        for column in columns {
            let value = records[start..end]
                .iter()
                .rev()
                .find_map(|r| r.values.iter().rev().find(|(name, _)| name == column))
                .map(|(_, v)| exact(*v))
                .unwrap_or_default();
            row.push(value);
        }
        writeln!(ctx.out, "{}", row.join(","))?;
        start = end;
    }
    Ok(())
}

fn write_records(ctx: &mut Ctx<'_>, records: &[Record], as_json: bool) -> Result<()> {
    for record in records {
        if as_json {
            let metrics: serde_json::Map<String, serde_json::Value> = record
                .values
                .iter()
                .map(|(name, v)| (name.clone(), json!(Num(*v))))
                .collect();
            writeln!(
                ctx.out,
                "{}",
                json!({"step": record.step, "time": record.t, "metrics": metrics})
            )?;
        } else {
            let values: Vec<String> = record
                .values
                .iter()
                .map(|(name, v)| {
                    let paint = if v.is_finite() {
                        Paint::PLAIN
                    } else {
                        Paint::RED
                    };
                    format!(
                        "{}{}",
                        ctx.style.dim(&format!("{name}=")),
                        ctx.style.paint(&fmt::num(*v), paint)
                    )
                })
                .collect();
            writeln!(
                ctx.out,
                "{:>8}  {}  {}",
                ctx.style.bold(&record.step.to_string()),
                ctx.style.dim(&fmt::clock(record.t)),
                values.join("  ")
            )?;
        }
    }
    Ok(())
}

/// Whether the run could still produce more data. Looks afresh, and for a
/// run on another machine brings the local copy up to date first.
fn still_running(ctx: &mut Ctx<'_>, run: &RunInfo) -> Result<bool> {
    ctx.refresh()?;
    Ok(ctx
        .store()?
        .run(&run.meta.id)
        .is_ok_and(|fresh| fresh.status() == Status::Running))
}

pub fn history(ctx: &mut Ctx<'_>, args: &HistoryArgs) -> Result<()> {
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let path = if args.system {
        run.system_path()
    } else {
        run.metrics_path()
    };
    let mut tail = Tail::new(&path);
    let mut selector = Selector::new(&args.metrics);

    let records = parse_records(&tail.read()?.bytes);
    selector.learn(&records);
    if !args.metrics.is_empty()
        && selector.chosen.is_empty()
        && !(args.follow && selector.seen.is_empty())
    {
        bail!(
            "no metric matches {:?} (logged: {})",
            args.metrics.join(","),
            selector.seen.join(", ")
        );
    }
    let mut records = selector.apply(records);
    if !args.all && !args.csv && records.len() > args.lines {
        records.drain(..records.len() - args.lines);
    }

    if args.csv {
        let columns = if args.metrics.is_empty() {
            selector.seen.clone()
        } else {
            selector.chosen.clone()
        };
        return write_csv(ctx, &records, &columns);
    }
    if records.is_empty() && !args.follow {
        writeln!(ctx.out, "{}", ctx.style.dim("nothing logged yet"))?;
        return Ok(());
    }
    write_records(ctx, &records, args.json)?;

    if args.follow {
        loop {
            ctx.out.flush()?;
            let running = still_running(ctx, &run)?;
            let chunk = tail.read()?;
            let new = parse_records(&chunk.bytes);
            selector.learn(&new);
            let new = selector.apply(new);
            write_records(ctx, &new, args.json)?;
            if !running {
                break;
            }
            thread::sleep(POLL);
        }
    }
    Ok(())
}

fn level_paint(level: Level) -> Paint {
    match level {
        Level::Debug => Paint::DIM,
        Level::Info => Paint::BLUE,
        Level::Warn => Paint::YELLOW,
        Level::Error => Paint::RED,
    }
}

/// One event as a line of text.
pub(crate) fn event_line(ctx: &Ctx<'_>, event: &EventRecord) -> String {
    let mut line = format!(
        "{}  {}  {}",
        ctx.style.dim(&fmt::clock(event.t)),
        ctx.style.paint(
            &format!("{:<5}", event.level.as_str()),
            level_paint(event.level)
        ),
        event.msg.replace('\n', " ")
    );
    let mut extra: Vec<String> = Vec::new();
    let own_step = event
        .data
        .as_object()
        .is_some_and(|fields| fields.contains_key("step"));
    if let (Some(step), false) = (event.s, own_step) {
        extra.push(format!("step={step}"));
    }
    if let Some(fields) = event.data.as_object() {
        extra.extend(fields.iter().map(|(k, v)| format!("{k}={}", fmt::value(v))));
    } else if !event.data.is_null() {
        extra.push(fmt::value(&event.data));
    }
    if !extra.is_empty() {
        line.push_str(&format!("  {}", ctx.style.dim(&extra.join(" "))));
    }
    line
}

fn write_events(ctx: &mut Ctx<'_>, events: &[EventRecord], as_json: bool) -> Result<()> {
    for event in events {
        if as_json {
            writeln!(ctx.out, "{}", serde_json::to_string(event)?)?;
        } else {
            let line = event_line(ctx, event);
            writeln!(ctx.out, "{line}")?;
        }
    }
    Ok(())
}

pub fn events(ctx: &mut Ctx<'_>, args: &EventsArgs) -> Result<()> {
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let minimum: Level = match &args.level {
        Some(text) => text.parse().map_err(anyhow::Error::msg)?,
        None => Level::Debug,
    };
    let mut tail = Tail::new(run.events_path());
    let wanted = |events: Vec<EventRecord>| -> Vec<EventRecord> {
        events.into_iter().filter(|e| e.level >= minimum).collect()
    };

    let mut events = wanted(parse_jsonl(&tail.read()?.bytes));
    if !args.all && events.len() > args.lines {
        events.drain(..events.len() - args.lines);
    }
    if events.is_empty() && !args.follow {
        writeln!(ctx.out, "{}", ctx.style.dim("no events"))?;
        return Ok(());
    }
    write_events(ctx, &events, args.json)?;

    if args.follow {
        loop {
            ctx.out.flush()?;
            let running = still_running(ctx, &run)?;
            let new = wanted(parse_jsonl(&tail.read()?.bytes));
            write_events(ctx, &new, args.json)?;
            if !running {
                break;
            }
            thread::sleep(POLL);
        }
    }
    Ok(())
}

/// One printed line as it should appear now.
pub(crate) fn output_line(ctx: &Ctx<'_>, record: &OutputRecord, with_time: bool) -> String {
    // The program's own colours are kept where colour is wanted. Each line
    // is closed off, so that an unfinished escape cannot bleed into the next.
    let text = if ctx.style.color {
        if record.text.contains('\x1b') {
            format!("{}\x1b[0m", record.text)
        } else {
            record.text.clone()
        }
    } else {
        fmt::strip_escapes(&record.text)
    };
    if with_time {
        format!("{}  {text}", ctx.style.dim(&fmt::clock(record.t)))
    } else {
        text
    }
}

fn write_output(ctx: &mut Ctx<'_>, records: &[OutputRecord], args: &LogsArgs) -> Result<()> {
    for record in records {
        if args.json {
            writeln!(ctx.out, "{}", serde_json::to_string(record)?)?;
        } else {
            let line = output_line(ctx, record, args.time);
            writeln!(ctx.out, "{line}")?;
        }
    }
    Ok(())
}

pub fn logs(ctx: &mut Ctx<'_>, args: &LogsArgs) -> Result<()> {
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let mut tail = Tail::new(run.output_path());
    let wanted = |records: Vec<OutputRecord>| -> Vec<OutputRecord> {
        records
            .into_iter()
            .filter(|r| (!args.stderr || r.err) && (!args.stdout || !r.err))
            .collect()
    };

    let mut records = wanted(parse_jsonl(&tail.read()?.bytes));
    if !args.all && records.len() > args.lines {
        records.drain(..records.len() - args.lines);
    }
    if records.is_empty() && !args.follow {
        let message = if run.output_path().exists() {
            "nothing printed"
        } else {
            "no output recorded for this run"
        };
        writeln!(ctx.out, "{}", ctx.style.dim(message))?;
        return Ok(());
    }
    write_output(ctx, &records, args)?;

    if args.follow {
        loop {
            ctx.out.flush()?;
            let running = still_running(ctx, &run)?;
            let new = wanted(parse_jsonl(&tail.read()?.bytes));
            write_output(ctx, &new, args)?;
            if !running {
                break;
            }
            thread::sleep(POLL);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_values_survive_a_round_trip_through_text() {
        for v in [0.1, 1.0 / 3.0, 1e-300, 1.5e300, -2.5, 12345678.9, 0.0] {
            assert_eq!(exact(v).parse::<f64>().unwrap(), v, "{}", exact(v));
        }
        assert_eq!(exact(3.0), "3");
        assert_eq!(exact(-0.5), "-0.5");
        assert_eq!(exact(f64::NAN), "nan");
        assert_eq!(exact(f64::NEG_INFINITY), "-inf");
        assert!(exact(1e300).len() < 10);
    }

    #[test]
    fn csv_fields_are_quoted_only_when_needed() {
        assert_eq!(csv_field("train/loss"), "train/loss");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    }

    #[test]
    fn the_selector_learns_names_as_they_arrive() {
        let record = |names: &[&str]| Record {
            step: 0,
            t: 0.0,
            values: names.iter().map(|n| (n.to_string(), 1.0)).collect(),
        };
        let mut selector = Selector::new(&["loss".to_owned()]);
        let first = vec![record(&["train/loss", "lr"])];
        selector.learn(&first);
        assert_eq!(selector.chosen, ["train/loss"]);
        let kept = selector.apply(first);
        assert_eq!(kept[0].values.len(), 1);
        // A later metric that also matches is picked up.
        let later = vec![record(&["val/loss"]), record(&["lr"])];
        selector.learn(&later);
        assert_eq!(selector.chosen, ["train/loss", "val/loss"]);
        assert_eq!(selector.apply(later).len(), 1);
        // Without patterns everything passes.
        let all = Selector::new(&[]);
        assert_eq!(all.apply(vec![record(&["x"])]).len(), 1);
    }
}
