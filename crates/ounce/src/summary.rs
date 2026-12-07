//! A running digest of a run's metrics, kept next to the data so that listing
//! hundreds of runs never has to re-read their full history.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::record::{Num, Tail, for_each_scalar_line};

pub(crate) const SUMMARY_FILE: &str = "summary.json";
pub(crate) const METRICS_FILE: &str = "metrics.jsonl";

/// Latest value and extremes of one metric.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct MetricSummary {
    /// The most recent value.
    pub last: Num,
    /// The step it was logged at.
    pub last_step: u64,
    /// The smallest finite value.
    pub min: Num,
    /// The step of the smallest value.
    pub min_step: u64,
    /// The largest finite value.
    pub max: Num,
    /// The step of the largest value.
    pub max_step: u64,
    /// Sum of the finite values, for the mean.
    pub sum: f64,
    /// Number of finite values.
    pub count: u64,
    /// Number of NaN or infinite values.
    #[serde(default)]
    pub nonfinite: u64,
}

impl Default for MetricSummary {
    fn default() -> Self {
        Self {
            last: Num(f64::NAN),
            last_step: 0,
            min: Num(f64::INFINITY),
            min_step: 0,
            max: Num(f64::NEG_INFINITY),
            max_step: 0,
            sum: 0.0,
            count: 0,
            nonfinite: 0,
        }
    }
}

impl MetricSummary {
    /// Take in one more value, logged at `step`.
    pub fn update(&mut self, step: u64, v: f64) {
        self.last = Num(v);
        self.last_step = step;
        if v.is_finite() {
            self.count += 1;
            self.sum += v;
            if v < self.min.0 {
                self.min = Num(v);
                self.min_step = step;
            }
            if v > self.max.0 {
                self.max = Num(v);
                self.max_step = step;
            }
        } else {
            self.nonfinite += 1;
        }
    }

    /// Mean of the finite values, if there were any.
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }

    /// Smallest finite value, if there was one.
    pub fn min(&self) -> Option<f64> {
        (self.count > 0).then_some(self.min.0)
    }

    /// Largest finite value, if there was one.
    pub fn max(&self) -> Option<f64> {
        (self.count > 0).then_some(self.max.0)
    }

    /// Total number of values logged, finite or not.
    pub fn total(&self) -> u64 {
        self.count + self.nonfinite
    }
}

/// The step a run had reached at one moment: Unix seconds, then the step.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Mark(pub f64, pub u64);

/// A few such moments: enough to tell how fast a run is going without
/// reading its history.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Pace {
    /// The first log call of the current stretch of work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first: Option<Mark>,
    /// The start of the window before the current one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    older: Option<Mark>,
    /// The start of the current window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    newer: Option<Mark>,
    /// The most recent log call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<Mark>,
}

impl Pace {
    /// Seconds per window. "Lately" means the last one to two of these.
    const WINDOW: f64 = 30.0;

    pub(crate) fn tick(&mut self, step: u64, t: f64) {
        let mark = Mark(t, step);
        match self.newer {
            None => {
                self.first = Some(mark);
                self.newer = Some(mark);
            }
            Some(Mark(since, _)) if t - since >= Self::WINDOW => {
                self.older = self.newer;
                self.newer = Some(mark);
            }
            Some(_) => {}
        }
        self.last = Some(mark);
    }

    fn rate(from: Mark, to: Mark) -> Option<f64> {
        let (seconds, steps) = (to.0 - from.0, to.1 as f64 - from.1 as f64);
        (seconds > 0.0 && steps > 0.0).then(|| steps / seconds)
    }

    /// Steps per second lately. `None` until two log calls lie apart in
    /// both time and step.
    pub fn recent(&self) -> Option<f64> {
        Self::rate(self.older.or(self.first)?, self.last?)
    }

    /// Steps per second over the whole stretch of work.
    pub fn overall(&self) -> Option<f64> {
        Self::rate(self.first?, self.last?)
    }
}

/// The digest written to `summary.json`.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Summary {
    /// How many bytes of `metrics.jsonl` this digest accounts for. It is
    /// trusted only while it equals the file's length; when the file is longer
    /// (the writer died before its last update) the remainder is re-read.
    #[serde(default)]
    pub metrics_len: u64,
    /// When the writing process last proved it was alive (Unix seconds).
    #[serde(default)]
    pub heartbeat: f64,
    /// Step of the most recent log call.
    #[serde(default)]
    pub step: Option<u64>,
    /// Number of log calls.
    #[serde(default)]
    pub records: u64,
    /// The digest of each metric, by name.
    #[serde(default)]
    pub metrics: BTreeMap<String, MetricSummary>,
    /// How fast the run has been going.
    #[serde(default)]
    pub pace: Pace,
}

impl Summary {
    pub(crate) fn record(&mut self, step: u64, name: &str, v: f64) {
        if let Some(m) = self.metrics.get_mut(name) {
            m.update(step, v);
        } else {
            let mut m = MetricSummary::default();
            m.update(step, v);
            self.metrics.insert(name.to_owned(), m);
        }
    }

    /// Fold complete scalar lines into the digest.
    pub(crate) fn absorb(&mut self, bytes: &[u8]) {
        let mut records = 0;
        let mut last_step = self.step;
        let metrics = &mut self.metrics;
        let pace = &mut self.pace;
        for_each_scalar_line(bytes, |step, t, values| {
            records += 1;
            last_step = Some(step);
            pace.tick(step, t);
            for (name, v) in values {
                if let Some(m) = metrics.get_mut(name.as_ref()) {
                    m.update(step, *v);
                } else {
                    let mut m = MetricSummary::default();
                    m.update(step, *v);
                    metrics.insert(name.to_string(), m);
                }
            }
        });
        self.records += records;
        self.step = last_step;
    }

    /// The digest of the run in `dir`, exact as of this moment.
    ///
    /// Reads `summary.json` and then catches up with whatever `metrics.jsonl`
    /// holds beyond it. Never writes: any number of readers can call this
    /// while the run is being written.
    ///
    /// # Errors
    ///
    /// Fails when `summary.json` or `metrics.jsonl` exists but cannot be read.
    pub fn load(dir: &Path) -> io::Result<Self> {
        let cached: Option<Self> = match fs::read(dir.join(SUMMARY_FILE)) {
            Ok(bytes) => serde_json::from_slice(&bytes).ok(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        let metrics_path = dir.join(METRICS_FILE);
        let len = match fs::metadata(&metrics_path) {
            Ok(m) => m.len(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
            Err(e) => return Err(e),
        };
        let mut summary = match cached {
            Some(s) if s.metrics_len <= len => s,
            // No digest, or one that describes more data than exists: rebuild.
            Some(s) => Self {
                heartbeat: s.heartbeat,
                ..Self::default()
            },
            None => Self::default(),
        };
        if summary.metrics_len < len {
            let mut tail = Tail::from_offset(&metrics_path, summary.metrics_len);
            let chunk = tail.read()?;
            summary.metrics_len += chunk.bytes.len() as u64;
            summary.absorb(&chunk.bytes);
        }
        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::write_scalar_line;

    fn lines(records: &[(u64, &[(&str, f64)])]) -> Vec<u8> {
        let mut buf = Vec::new();
        for (step, values) in records {
            let owned: Vec<(String, f64)> =
                values.iter().map(|(k, v)| (k.to_string(), *v)).collect();
            write_scalar_line(&mut buf, *step, 1.0, &owned);
        }
        buf
    }

    #[test]
    fn tracks_last_extremes_mean_and_non_finite() {
        let mut m = MetricSummary::default();
        assert_eq!((m.min(), m.max(), m.mean()), (None, None, None));
        for (step, v) in [(0, 3.0), (1, 1.0), (2, f64::NAN), (3, 5.0), (4, 2.0)] {
            m.update(step, v);
        }
        assert_eq!(m.last.0, 2.0);
        assert_eq!(m.last_step, 4);
        assert_eq!((m.min(), m.min_step), (Some(1.0), 1));
        assert_eq!((m.max(), m.max_step), (Some(5.0), 3));
        assert_eq!(m.mean(), Some(11.0 / 4.0));
        assert_eq!((m.count, m.nonfinite, m.total()), (4, 1, 5));
    }

    #[test]
    fn an_all_nan_metric_serialises_and_reports_no_extremes() {
        let mut m = MetricSummary::default();
        m.update(0, f64::NAN);
        let text = serde_json::to_string(&m).unwrap();
        let back: MetricSummary = serde_json::from_str(&text).unwrap();
        assert!(back.last.0.is_nan());
        assert_eq!(back.min(), None);
        assert_eq!(back.nonfinite, 1);
    }

    #[test]
    fn pace_tells_recent_speed_from_overall_speed() {
        let mut pace = Pace::default();
        assert_eq!((pace.recent(), pace.overall()), (None, None));
        pace.tick(0, 1000.0);
        assert_eq!(pace.recent(), None, "one moment is not a speed");
        // Ten steps a second for a minute and a half ...
        for i in 1..=900u64 {
            pace.tick(i, 1000.0 + i as f64 / 10.0);
        }
        assert!((pace.recent().unwrap() - 10.0).abs() < 1e-9);
        assert!((pace.overall().unwrap() - 10.0).abs() < 1e-9);
        // ... then one a second.
        for i in 1..=120u64 {
            pace.tick(900 + i, 1090.0 + i as f64);
        }
        let (recent, overall) = (pace.recent().unwrap(), pace.overall().unwrap());
        assert!((recent - 1.0).abs() < 1e-9, "recent {recent}");
        assert!(overall > 4.0 && overall < 5.0, "overall {overall}");
        // "Lately" never reaches back further than two windows.
        let Mark(from, _) = pace.older.unwrap();
        let Mark(to, _) = pace.last.unwrap();
        assert!(to - from <= 2.0 * Pace::WINDOW + 1.0, "{} s", to - from);
        // Steps that do not advance, or go backwards, are no speed at all.
        let mut stuck = Pace::default();
        stuck.tick(5, 0.0);
        stuck.tick(5, 10.0);
        assert_eq!(stuck.recent(), None);
        stuck.tick(3, 20.0);
        assert_eq!(stuck.overall(), None);
        // It survives a round trip through the digest file.
        let text = serde_json::to_string(&pace).unwrap();
        assert_eq!(serde_json::from_str::<Pace>(&text).unwrap(), pace);
        assert_eq!(serde_json::to_string(&Pace::default()).unwrap(), "{}");
    }

    #[test]
    fn load_catches_up_with_data_written_after_the_digest() {
        let dir = std::env::temp_dir().join(format!("ounce-sum-{}", crate::util::random_id(8)));
        fs::create_dir_all(&dir).unwrap();

        // No files at all.
        assert_eq!(Summary::load(&dir).unwrap(), Summary::default());

        // Data but no digest: full scan.
        let first = lines(&[(0, &[("loss", 2.0)]), (1, &[("loss", 1.0), ("acc", 0.5)])]);
        fs::write(dir.join(METRICS_FILE), &first).unwrap();
        let full = Summary::load(&dir).unwrap();
        assert_eq!(full.metrics_len, first.len() as u64);
        assert_eq!(full.records, 2);
        assert_eq!(full.step, Some(1));
        assert_eq!(full.metrics["loss"].min(), Some(1.0));

        // A digest that covers the first part, then more data plus a torn line.
        fs::write(dir.join(SUMMARY_FILE), serde_json::to_vec(&full).unwrap()).unwrap();
        let mut all = first;
        all.extend(lines(&[(2, &[("loss", 0.25)])]));
        let complete_len = all.len() as u64;
        all.extend_from_slice(b"{\"s\":3,\"t\":1.0,\"m\":{\"lo");
        fs::write(dir.join(METRICS_FILE), &all).unwrap();
        let caught_up = Summary::load(&dir).unwrap();
        assert_eq!(caught_up.metrics_len, complete_len);
        assert_eq!(caught_up.records, 3);
        assert_eq!(caught_up.step, Some(2));
        assert_eq!(caught_up.metrics["loss"].last.0, 0.25);
        assert_eq!(caught_up.metrics["loss"].count, 3);
        assert_eq!(caught_up.metrics["acc"].count, 1);

        // A digest claiming more data than exists is thrown away.
        let mut lying = caught_up;
        lying.metrics_len = 1_000_000;
        lying.records = 999;
        fs::write(dir.join(SUMMARY_FILE), serde_json::to_vec(&lying).unwrap()).unwrap();
        let rebuilt = Summary::load(&dir).unwrap();
        assert_eq!(rebuilt.records, 3);
        assert_eq!(rebuilt.metrics_len, complete_len);

        fs::remove_dir_all(&dir).unwrap();
    }
}
