//! Runs that belong together: the same settings tried with several seeds,
//! or every run that shares a learning rate.
//!
//! One run says little when the seed alone moves the result. A group says
//! how its runs did on average and how far apart they ended up.

use std::cmp::Ordering;

use ounce::{RunInfo, flatten};
use serde_json::Value;

use crate::fmt;

/// How runs are put into groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Grouping {
    /// Runs with the same values of these config keys.
    By(Vec<String>),
    /// Runs that agree on everything in their config except these keys:
    /// `Across(["seed"])` groups the repeats of each experiment.
    Across(Vec<String>),
}

/// Settings by name, in column order.
type Key = Vec<(String, Value)>;

/// One group of runs.
#[derive(Clone, Debug)]
pub struct Group<'a> {
    /// The settings that set this group apart.
    pub key: Key,
    pub runs: Vec<&'a RunInfo>,
}

impl Group<'_> {
    /// `lr=0.001 optimizer=adam`, or `all runs` when nothing sets the group
    /// apart.
    pub fn label(&self) -> String {
        if self.key.is_empty() {
            return "all runs".to_owned();
        }
        self.key
            .iter()
            .map(|(key, value)| format!("{key}={}", fmt::value(value)))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// A config key that is one of `keys`, or lies inside one (`model.depth`
/// inside `model`).
fn covered(key: &str, keys: &[String]) -> bool {
    keys.iter().any(|k| {
        key == k
            || key
                .strip_prefix(k.as_str())
                .is_some_and(|rest| rest.starts_with('.'))
    })
}

/// A run's value for a key: from its config, by dotted name; failing that,
/// `project` and `name` mean what they say.
fn lookup(run: &RunInfo, flat: &[(String, Value)], key: &str) -> Value {
    if let Some((_, value)) = flat.iter().find(|(k, _)| k == key) {
        return value.clone();
    }
    if let Some(value) = run.meta.config.get(key) {
        return value.clone(); // a whole nested section
    }
    match key {
        "project" => Value::String(run.meta.project.clone()),
        "name" => Value::String(run.meta.name.clone()),
        _ => Value::Null,
    }
}

/// Order values the way a person would sort a column: numbers by size,
/// everything else as text, with missing values last.
fn compare(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Null, _) => Ordering::Greater,
        (_, Value::Null) => Ordering::Less,
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            _ => fmt::value(a).cmp(&fmt::value(b)),
        },
    }
}

/// Put `runs` into groups, ordered by what sets them apart.
pub fn group<'a>(runs: &'a [RunInfo], grouping: &Grouping) -> Vec<Group<'a>> {
    let configs: Vec<Vec<(String, Value)>> =
        runs.iter().map(|run| flatten(&run.meta.config)).collect();
    // What each run is grouped on.
    let signatures: Vec<Vec<(String, Value)>> = match grouping {
        Grouping::By(keys) => runs
            .iter()
            .zip(&configs)
            .map(|(run, flat)| {
                keys.iter()
                    .map(|key| (key.clone(), lookup(run, flat, key)))
                    .collect()
            })
            .collect(),
        Grouping::Across(keys) => configs
            .iter()
            .map(|flat| {
                flat.iter()
                    .filter(|(key, _)| !covered(key, keys))
                    .cloned()
                    .collect()
            })
            .collect(),
    };

    let mut groups: Vec<(Key, Vec<&RunInfo>)> = Vec::new();
    for (run, signature) in runs.iter().zip(signatures) {
        match groups.iter_mut().find(|(key, _)| *key == signature) {
            Some((_, members)) => members.push(run),
            None => groups.push((signature, vec![run])),
        }
    }

    // Grouped "across" a key, the whole remaining config is the signature;
    // what is worth showing is the part that differs between groups.
    if let Grouping::Across(_) = grouping {
        let mut names: Vec<String> = groups
            .iter()
            .flat_map(|(key, _)| key.iter().map(|(name, _)| name.clone()))
            .collect();
        names.sort();
        names.dedup();
        let value_of = |key: &[(String, Value)], name: &str| {
            key.iter()
                .find(|(k, _)| k == name)
                .map_or(Value::Null, |(_, v)| v.clone())
        };
        let differing: Vec<String> = names
            .into_iter()
            .filter(|name| {
                let first = value_of(&groups[0].0, name);
                groups.iter().any(|(key, _)| value_of(key, name) != first)
            })
            .collect();
        for (key, _) in &mut groups {
            *key = differing
                .iter()
                .map(|name| (name.clone(), value_of(key, name)))
                .collect();
        }
    }

    groups.sort_by(|(a, _), (b, _)| {
        a.iter()
            .zip(b)
            .map(|((_, x), (_, y))| compare(x, y))
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    });
    groups
        .into_iter()
        .map(|(key, runs)| Group { key, runs })
        .collect()
}

/// How a set of numbers is spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub mean: f64,
    /// Sample standard deviation; zero for a single value.
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub n: usize,
}

/// The spread of the finite values among `values`.
pub fn spread(values: impl IntoIterator<Item = f64>) -> Option<Spread> {
    let finite: Vec<f64> = values.into_iter().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return None;
    }
    let mean = finite.iter().sum::<f64>() / n as f64;
    let squares: f64 = finite.iter().map(|v| (v - mean).powi(2)).sum();
    Some(Spread {
        mean,
        std: if n > 1 {
            (squares / (n - 1) as f64).sqrt()
        } else {
            0.0
        },
        min: finite.iter().copied().fold(f64::INFINITY, f64::min),
        max: finite.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        n,
    })
}

/// `0.0321 ±0.0012`, or just the value when there is only one. `plus_minus`
/// is the sign between the two.
pub fn mean_and_spread(spread: &Spread, plus_minus: &str) -> String {
    if spread.n > 1 {
        format!(
            "{} {plus_minus}{}",
            fmt::num(spread.mean),
            fmt::num(spread.std)
        )
    } else {
        fmt::num(spread.mean)
    }
}

/// A point of a band: where, the mean there, and the lowest and highest
/// curve there.
pub type BandPoint = (f64, f64, f64, f64);

/// At most this many places are looked at across a band.
const GRID: usize = 1000;

/// The value of a curve at `x`, on the straight line between its points.
/// `None` outside the curve: a run that stopped early has no opinion on
/// what came after.
fn value_at(curve: &[(f64, f64)], x: f64) -> Option<f64> {
    let (first, last) = (curve.first()?, curve.last()?);
    if x < first.0 || x > last.0 {
        return None;
    }
    let after = curve.partition_point(|(px, _)| *px < x);
    let (bx, by) = curve[after.min(curve.len() - 1)];
    if after == 0 || bx == x {
        return Some(by);
    }
    let (ax, ay) = curve[after - 1];
    Some(ay + (by - ay) * (x - ax) / (bx - ax))
}

/// The mean of several curves and the range they span. Each curve must be
/// ordered by `x`; they need not share their `x` values or their length.
pub fn band(curves: &[Vec<(f64, f64)>]) -> Vec<BandPoint> {
    let curves: Vec<Vec<(f64, f64)>> = curves
        .iter()
        .map(|curve| {
            curve
                .iter()
                .copied()
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .collect::<Vec<_>>()
        })
        .filter(|curve| !curve.is_empty())
        .collect();
    let total: usize = curves.iter().map(Vec::len).sum();
    let lo = curves.iter().map(|c| c[0].0).fold(f64::INFINITY, f64::min);
    let hi = curves
        .iter()
        .map(|c| c[c.len() - 1].0)
        .fold(f64::NEG_INFINITY, f64::max);
    if total == 0 {
        return Vec::new();
    }
    // Where to look: at every logged position when there are few, at evenly
    // spaced ones otherwise.
    let mut places: Vec<f64> = if total <= 4 * GRID {
        let mut all: Vec<f64> = curves.iter().flatten().map(|(x, _)| *x).collect();
        all.sort_by(f64::total_cmp);
        all.dedup();
        all
    } else {
        Vec::new()
    };
    if places.is_empty() || places.len() > GRID {
        places = (0..GRID)
            .map(|i| lo + (hi - lo) * i as f64 / (GRID - 1) as f64)
            .collect();
    }
    places
        .into_iter()
        .filter_map(|x| {
            let here = spread(curves.iter().filter_map(|curve| value_at(curve, x)))?;
            Some((x, here.mean, here.min, here.max))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ounce::{RunMeta, Status, Summary};
    use serde_json::json;

    #[expect(
        clippy::needless_pass_by_value,
        reason = "a `json!` literal reads best handed over whole"
    )]
    fn run(name: &str, config: Value) -> RunInfo {
        let meta: RunMeta = serde_json::from_value(json!({
            "format": 1, "id": name, "name": name, "project": "p",
            "status": "finished", "created": 1.0, "config": config,
        }))
        .unwrap();
        assert_eq!(meta.status, Status::Finished);
        RunInfo {
            dir: name.into(),
            meta,
            summary: Summary::default(),
            as_of: None,
        }
    }

    fn names(group: &Group<'_>) -> Vec<String> {
        group.runs.iter().map(|r| r.meta.name.clone()).collect()
    }

    fn six() -> Vec<RunInfo> {
        vec![
            run("a1", json!({"lr": 0.1, "opt": {"name": "sgd"}, "seed": 1})),
            run(
                "b1",
                json!({"lr": 0.01, "opt": {"name": "adam"}, "seed": 1}),
            ),
            run("a2", json!({"lr": 0.1, "opt": {"name": "sgd"}, "seed": 2})),
            run(
                "b2",
                json!({"lr": 0.01, "opt": {"name": "adam"}, "seed": 2}),
            ),
            run("c1", json!({"lr": 0.01, "opt": {"name": "sgd"}, "seed": 1})),
            run("odd", json!({"batch": 8})),
        ]
    }

    #[test]
    fn runs_are_grouped_by_the_keys_named() {
        let runs = six();
        let groups = group(&runs, &Grouping::By(vec!["lr".into()]));
        let seen: Vec<(String, Vec<String>)> =
            groups.iter().map(|g| (g.label(), names(g))).collect();
        assert_eq!(
            seen,
            [
                (
                    "lr=0.01".to_owned(),
                    vec!["b1".to_owned(), "b2".into(), "c1".into()]
                ),
                ("lr=0.1".to_owned(), vec!["a1".to_owned(), "a2".into()]),
                // A run without the key is a group of its own, at the end.
                ("lr=-".to_owned(), vec!["odd".to_owned()]),
            ]
        );
        // Two keys, one of them nested.
        let groups = group(&runs, &Grouping::By(vec!["opt.name".into(), "lr".into()]));
        let labels: Vec<String> = groups.iter().map(Group::label).collect();
        assert_eq!(
            labels,
            [
                "opt.name=adam lr=0.01",
                "opt.name=sgd lr=0.01",
                "opt.name=sgd lr=0.1",
                "opt.name=- lr=-"
            ]
        );
        // Not only config: the project too.
        let groups = group(&runs, &Grouping::By(vec!["project".into()]));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].label(), "project=p");
        assert_eq!(groups[0].runs.len(), 6);
    }

    #[test]
    fn across_a_key_groups_the_repeats_of_each_experiment() {
        let runs = six();
        let groups = group(&runs, &Grouping::Across(vec!["seed".into()]));
        let seen: Vec<(String, Vec<String>)> =
            groups.iter().map(|g| (g.label(), names(g))).collect();
        // Named by what differs between the groups, and by nothing else.
        assert_eq!(
            seen,
            [
                ("batch=8 lr=- opt.name=-".to_owned(), vec!["odd".to_owned()]),
                (
                    "batch=- lr=0.01 opt.name=adam".to_owned(),
                    vec!["b1".to_owned(), "b2".into()]
                ),
                (
                    "batch=- lr=0.01 opt.name=sgd".to_owned(),
                    vec!["c1".to_owned()]
                ),
                (
                    "batch=- lr=0.1 opt.name=sgd".to_owned(),
                    vec!["a1".to_owned(), "a2".into()]
                ),
            ]
        );
        // A whole section can be left out of the comparison.
        let groups = group(
            &runs[..5],
            &Grouping::Across(vec!["seed".into(), "opt".into()]),
        );
        let labels: Vec<String> = groups.iter().map(Group::label).collect();
        assert_eq!(labels, ["lr=0.01", "lr=0.1"]);
        // Runs that differ in nothing else are one group, with no name.
        let groups = group(&runs[..1], &Grouping::Across(vec!["seed".into()]));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].label(), "all runs");
        assert!(group(&[], &Grouping::Across(vec![])).is_empty());
    }

    #[test]
    fn spread_of_values() {
        let s = spread([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).unwrap();
        assert_eq!((s.mean, s.min, s.max, s.n), (5.0, 2.0, 9.0, 8));
        assert!((s.std - 2.138_089_935).abs() < 1e-8);
        assert_eq!(mean_and_spread(&s, "±"), "5 ±2.138");
        assert_eq!(mean_and_spread(&s, "+-"), "5 +-2.138");
        let one = spread([3.5]).unwrap();
        assert_eq!((one.std, one.n), (0.0, 1));
        assert_eq!(mean_and_spread(&one, "±"), "3.5");
        // What is not a number does not count.
        let some = spread([1.0, f64::NAN, 3.0, f64::INFINITY]).unwrap();
        assert_eq!((some.mean, some.n), (2.0, 2));
        assert_eq!(spread([f64::NAN]), None);
        assert_eq!(spread([]), None);
    }

    #[test]
    fn a_band_is_the_mean_and_range_of_curves() {
        let a = vec![(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)];
        let b = vec![(0.0, 3.0), (1.0, 4.0), (2.0, 5.0)];
        assert_eq!(
            band(&[a.clone(), b]),
            [
                (0.0, 2.0, 1.0, 3.0),
                (1.0, 3.0, 2.0, 4.0),
                (2.0, 4.0, 3.0, 5.0)
            ]
        );
        // Logged at different steps: each is read off where the other has a
        // point.
        let sparse = vec![(0.0, 0.0), (2.0, 4.0)];
        assert_eq!(
            band(&[a.clone(), sparse]),
            [
                (0.0, 0.5, 0.0, 1.0),
                (1.0, 2.0, 2.0, 2.0),
                (2.0, 3.5, 3.0, 4.0)
            ]
        );
        // A run that ended early takes no part after its end.
        let short = vec![(0.0, 5.0), (1.0, 6.0)];
        let both = band(&[a.clone(), short]);
        assert_eq!(both[0], (0.0, 3.0, 1.0, 5.0));
        assert_eq!(both[2], (2.0, 3.0, 3.0, 3.0));
        // Holes and nonsense in one curve do not spoil the rest.
        let holed = vec![
            (0.0, f64::NAN),
            (1.0, 2.0),
            (f64::INFINITY, 1.0),
            (2.0, 3.0),
        ];
        assert_eq!(band(&[holed]), [(1.0, 2.0, 2.0, 2.0), (2.0, 3.0, 3.0, 3.0)]);
        assert!(band(&[]).is_empty());
        assert!(band(&[vec![], vec![(0.0, f64::NAN)]]).is_empty());
        // One curve is its own band.
        assert_eq!(band(std::slice::from_ref(&a))[1], (1.0, 2.0, 2.0, 2.0));
    }

    #[test]
    fn long_curves_are_looked_at_in_a_thousand_places() {
        let curve = |shift: f64| -> Vec<(f64, f64)> {
            (0..100_000)
                .map(|i| (f64::from(i), f64::from(i) + shift))
                .collect()
        };
        let started = std::time::Instant::now();
        let points = band(&[curve(0.0), curve(10.0), curve(20.0)]);
        assert!(started.elapsed().as_secs_f64() < 2.0);
        assert_eq!(points.len(), GRID);
        assert_eq!(points[0], (0.0, 10.0, 0.0, 20.0));
        let (x, mean, lo, hi) = points[GRID - 1];
        assert_eq!(x, 99_999.0);
        assert!((mean - 100_009.0).abs() < 1e-6 && (hi - lo - 20.0).abs() < 1e-6);
    }
}
