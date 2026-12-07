//! Preparing logged series for display: choosing an x axis, smoothing, and
//! selecting metrics by pattern.

use ounce::Series;

use crate::chart::XAxis;

/// The points of a series against the chosen axis, ordered by x.
///
/// `start` is the run's start time; with [`XAxis::Time`] the x values are
/// seconds since then.
pub fn points(series: &Series, axis: XAxis, start: f64) -> Vec<(f64, f64)> {
    let mut points: Vec<(f64, f64)> = match axis {
        // Against anything else, points are first put in step order and
        // then given their place by `against`.
        XAxis::Step | XAxis::Value => series
            .steps
            .iter()
            .zip(&series.values)
            .map(|(s, v)| (*s as f64, *v))
            .collect(),
        XAxis::Time => series
            .times
            .iter()
            .zip(&series.values)
            .map(|(t, v)| ((t - start).max(0.0), *v))
            .collect(),
    };
    // Steps normally only go up; when they do not (a resume that went back,
    // two loops logging to one metric) order them so the line is a function.
    if points.windows(2).any(|w| w[0].0 > w[1].0) {
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    points
}

/// Pair the points of one metric with the values another metric had at the
/// same steps.
///
/// `by_step` holds `(step, y)` ordered by step. The result holds `(x, y)` in
/// the same order, `x` being the value of the other metric at the latest
/// step not after the point's own. Points from before the other metric was
/// first logged, and ones where it was not a number, are left out.
pub fn against(by_step: &[(f64, f64)], other: &Series) -> Vec<(f64, f64)> {
    let mut known: Vec<(f64, f64)> = other
        .steps
        .iter()
        .zip(&other.values)
        .map(|(step, value)| (*step as f64, *value))
        .collect();
    if known.windows(2).any(|w| w[0].0 > w[1].0) {
        known.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    let mut next = 0;
    let mut current: Option<f64> = None;
    by_step
        .iter()
        .filter_map(|&(step, y)| {
            while next < known.len() && known[next].0 <= step {
                current = Some(known[next].1);
                next += 1;
            }
            current.filter(|x| x.is_finite()).map(|x| (x, y))
        })
        .collect()
}

/// Whether points are in order along the horizontal axis, so that joining
/// them makes a curve rather than a scribble.
pub fn is_ordered(points: &[(f64, f64)]) -> bool {
    points.windows(2).all(|w| w[0].0 <= w[1].0)
}

/// The part of a curve between `from` and `to`, with a point exactly on each
/// edge where the curve crosses it, so that what is drawn reaches the sides
/// of the chart. `points` must be ordered by `x`.
pub fn window(points: &[(f64, f64)], from: f64, to: f64) -> Vec<(f64, f64)> {
    let on_edge = |a: (f64, f64), b: (f64, f64), x: f64| -> (f64, f64) {
        if b.0 == a.0 {
            (x, b.1)
        } else {
            (x, a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0))
        }
    };
    let mut out = Vec::new();
    for (i, &point) in points.iter().enumerate() {
        let before = i.checked_sub(1).map(|j| points[j]);
        if (from..=to).contains(&point.0) {
            // Coming in from the left of the stretch.
            if let Some(previous) = before.filter(|p| p.0 < from && point.0 > from) {
                out.push(on_edge(previous, point, from));
            }
            out.push(point);
        } else if point.0 > to {
            if let Some(previous) = before.filter(|p| p.0 < to) {
                // Straight across, when the stretch holds no point at all.
                if previous.0 < from {
                    out.push(on_edge(previous, point, from));
                }
                out.push(on_edge(previous, point, to));
            }
            break;
        }
    }
    out
}

/// The point of a curve nearest to `x`. `points` must be ordered by `x`.
pub fn nearest(points: &[(f64, f64)], x: f64) -> Option<(f64, f64)> {
    let after = points.partition_point(|p| p.0 < x);
    let candidates = [
        after.checked_sub(1),
        (after < points.len()).then_some(after),
    ];
    candidates
        .into_iter()
        .flatten()
        .map(|i| points[i])
        .min_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs()))
}

/// Exponential moving average with start-up bias correction, the smoothing
/// TensorBoard made familiar. `weight` in `[0, 1)`: 0 leaves the data as is.
/// Non-finite values pass through and do not disturb the average.
pub fn ema(values: &[f64], weight: f64) -> Vec<f64> {
    let weight = weight.clamp(0.0, 0.999_999);
    if weight == 0.0 {
        return values.to_vec();
    }
    let mut average = 0.0;
    let mut correction = 1.0;
    values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                return v;
            }
            average = average * weight + (1.0 - weight) * v;
            correction *= weight;
            average / (1.0 - correction)
        })
        .collect()
}

/// Smooth the y values of points in place.
pub fn smooth(points: &mut [(f64, f64)], weight: f64) {
    let values: Vec<f64> = points.iter().map(|p| p.1).collect();
    for (point, v) in points.iter_mut().zip(ema(&values, weight)) {
        point.1 = v;
    }
}

/// Shell-style match: `*` is any run of characters, `?` any single one.
pub fn glob(pattern: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pattern.chars().collect(), text.chars().collect());
    let (mut pi, mut ti) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ti));
            pi += 1;
        } else if let Some((star_p, star_t)) = star {
            pi = star_p + 1;
            ti = star_t + 1;
            star = Some((star_p, star_t + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

/// Whether `name` is selected by one pattern.
///
/// A pattern with `*` or `?` must match the whole name. A plain word selects
/// the metric of exactly that name if `exact_exists`, and otherwise every
/// name containing it: `loss` finds `train/loss` and `val/loss`.
fn selects(pattern: &str, name: &str, exact_exists: bool) -> bool {
    if pattern.contains(['*', '?']) {
        glob(pattern, name)
    } else if exact_exists {
        pattern == name
    } else {
        name.to_lowercase().contains(&pattern.to_lowercase())
    }
}

/// The metric names chosen by `patterns` (all of them when there are no
/// patterns), in the order of `names`. Each pattern may hold several
/// comma-separated alternatives.
pub fn select<'a>(names: &[&'a str], patterns: &[String]) -> Vec<&'a str> {
    let patterns: Vec<&str> = patterns
        .iter()
        .flat_map(|p| p.split(','))
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if patterns.is_empty() {
        return names.to_vec();
    }
    let exact: Vec<bool> = patterns.iter().map(|p| names.contains(p)).collect();
    names
        .iter()
        .copied()
        .filter(|name| {
            patterns
                .iter()
                .zip(&exact)
                .any(|(pattern, exact)| selects(pattern, name, *exact))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(steps: &[u64], times: &[f64], values: &[f64]) -> Series {
        Series {
            steps: steps.to_vec(),
            times: times.to_vec(),
            values: values.to_vec(),
        }
    }

    #[test]
    fn points_follow_the_axis_and_come_out_ordered() {
        let s = series(&[0, 1, 2], &[100.0, 101.5, 103.0], &[3.0, 2.0, 1.0]);
        assert_eq!(
            points(&s, XAxis::Step, 100.0),
            [(0.0, 3.0), (1.0, 2.0), (2.0, 1.0)]
        );
        assert_eq!(
            points(&s, XAxis::Time, 100.0),
            [(0.0, 3.0), (1.5, 2.0), (3.0, 1.0)]
        );
        let unordered = series(&[5, 6, 2, 3], &[0.0; 4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            points(&unordered, XAxis::Step, 0.0),
            [(2.0, 3.0), (3.0, 4.0), (5.0, 1.0), (6.0, 2.0)]
        );
    }

    #[test]
    fn one_metric_against_another() {
        // The loss at every step; the epoch logged at the start of each.
        let loss: Vec<(f64, f64)> = (0..6)
            .map(|s| (f64::from(s), 10.0 - f64::from(s)))
            .collect();
        let epoch = series(&[0, 2, 4], &[0.0; 3], &[1.0, 2.0, 3.0]);
        assert_eq!(
            against(&loss, &epoch),
            [
                (1.0, 10.0),
                (1.0, 9.0),
                (2.0, 8.0),
                (2.0, 7.0),
                (3.0, 6.0),
                (3.0, 5.0)
            ]
        );
        // Nothing is known of the other metric before its first value.
        let late = series(&[3], &[0.0], &[7.0]);
        assert_eq!(against(&loss, &late), [(7.0, 7.0), (7.0, 6.0), (7.0, 5.0)]);
        // A value that is not a number places nothing.
        let holed = series(&[0, 2, 4], &[0.0; 3], &[1.0, f64::NAN, 3.0]);
        assert_eq!(against(&loss, &holed).len(), 4);
        // Logged out of order: the steps decide, not the order in the file.
        let shuffled = series(&[4, 0, 2], &[0.0; 3], &[3.0, 1.0, 2.0]);
        assert_eq!(against(&loss, &shuffled), against(&loss, &epoch));
        assert!(against(&loss, &series(&[], &[], &[])).is_empty());
        assert!(against(&[], &epoch).is_empty());

        assert!(is_ordered(&against(&loss, &epoch)));
        assert!(!is_ordered(&[(1.0, 0.0), (0.5, 0.0)]));
        assert!(is_ordered(&[]));
    }

    #[test]
    fn a_window_reaches_exactly_to_its_edges() {
        let line: Vec<(f64, f64)> = (0..=10)
            .map(|i| (f64::from(i) * 10.0, f64::from(i)))
            .collect();
        assert_eq!(
            window(&line, 25.0, 55.0),
            [
                (25.0, 2.5),
                (30.0, 3.0),
                (40.0, 4.0),
                (50.0, 5.0),
                (55.0, 5.5)
            ]
        );
        // Edges that fall on points add nothing.
        assert_eq!(
            window(&line, 20.0, 40.0),
            [(20.0, 2.0), (30.0, 3.0), (40.0, 4.0)]
        );
        // Wider than the curve: all of it, and nothing made up beyond it.
        assert_eq!(window(&line, -50.0, 500.0), line);
        // Between two points: the stretch of the line that passes through.
        assert_eq!(window(&line, 41.0, 44.0), [(41.0, 4.1), (44.0, 4.4)]);
        // Wholly outside.
        assert!(window(&line, 200.0, 300.0).is_empty());
        assert!(window(&line, -9.0, -1.0).is_empty());
        assert!(window(&[], 0.0, 1.0).is_empty());
        assert_eq!(window(&[(5.0, 1.0)], 0.0, 10.0), [(5.0, 1.0)]);
    }

    #[test]
    fn the_nearest_point_to_a_place() {
        let line = [(0.0, 5.0), (10.0, 6.0), (20.0, 7.0)];
        assert_eq!(nearest(&line, 9.0), Some((10.0, 6.0)));
        assert_eq!(nearest(&line, 4.0), Some((0.0, 5.0)));
        assert_eq!(nearest(&line, 10.0), Some((10.0, 6.0)));
        assert_eq!(nearest(&line, -100.0), Some((0.0, 5.0)));
        assert_eq!(nearest(&line, 1e9), Some((20.0, 7.0)));
        assert_eq!(nearest(&[], 1.0), None);
    }

    #[test]
    fn ema_is_unbiased_at_the_start_and_ignores_non_finite_values() {
        assert_eq!(ema(&[1.0, 2.0, 3.0], 0.0), [1.0, 2.0, 3.0]);
        // A constant stays constant from the first point on.
        for v in ema(&[4.0; 20], 0.9) {
            assert!((v - 4.0).abs() < 1e-12, "{v}");
        }
        // Hand-computed: weights 0.5.
        let out = ema(&[1.0, 3.0], 0.5);
        assert_eq!(out[0], 1.0);
        assert!((out[1] - (0.5 * 0.5 * 1.0 + 0.5 * 3.0) / 0.75).abs() < 1e-12);
        // NaN passes through and the average carries on around it.
        let out = ema(&[2.0, f64::NAN, 2.0], 0.9);
        assert!(out[1].is_nan());
        assert!((out[2] - 2.0).abs() < 1e-12);
        // Smoothing reduces the swing of a noisy signal.
        let noisy: Vec<f64> = (0..200)
            .map(|i| if i % 2 == 0 { 0.0 } else { 1.0 })
            .collect();
        let smoothed = ema(&noisy, 0.9);
        let swing = |v: &[f64]| {
            v[100..].iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - v[100..].iter().copied().fold(f64::INFINITY, f64::min)
        };
        assert!(swing(&smoothed) < 0.2 * swing(&noisy));
        let mut pts = vec![(0.0, 1.0), (1.0, 3.0)];
        smooth(&mut pts, 0.5);
        assert_eq!(pts[0], (0.0, 1.0));
        assert!(pts[1].1 < 3.0);
    }

    #[test]
    fn globs() {
        assert!(glob("train/*", "train/loss"));
        assert!(glob("*loss", "train/loss"));
        assert!(glob("*/l?ss", "val/loss"));
        assert!(glob("*", ""));
        assert!(glob("a*b*c", "a-x-b-y-c"));
        assert!(!glob("train/*", "val/loss"));
        assert!(!glob("loss", "train/loss"));
        assert!(!glob("a?c", "ac"));
        assert!(glob("grad/**/norm", "grad/fc1/norm"));
    }

    #[test]
    fn selection_prefers_exact_names_then_substrings() {
        let names = ["loss", "train/loss", "val/loss", "val/acc", "lr"];
        let pick = |patterns: &[&str]| {
            let owned: Vec<String> = patterns.iter().map(ToString::to_string).collect();
            select(&names, &owned)
        };
        assert_eq!(pick(&[]), names);
        // "loss" is a metric of its own, so it means just that one.
        assert_eq!(pick(&["loss"]), ["loss"]);
        // "acc" is not, so it finds what contains it.
        assert_eq!(pick(&["acc"]), ["val/acc"]);
        assert_eq!(pick(&["VAL"]), ["val/loss", "val/acc"]);
        assert_eq!(pick(&["val/*"]), ["val/loss", "val/acc"]);
        assert_eq!(pick(&["*loss"]), ["loss", "train/loss", "val/loss"]);
        assert_eq!(pick(&["lr,acc"]), ["val/acc", "lr"]);
        assert_eq!(pick(&["lr", "val/acc"]), ["val/acc", "lr"]);
        assert!(pick(&["nothing"]).is_empty());
    }
}
