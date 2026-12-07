//! Where the labels on a chart's axes go and what they say.

use super::XAxis;
use crate::fmt;

/// Round tick positions (multiples of 1, 2 or 5 times a power of ten)
/// covering `[lo, hi]`, at most about `max` of them. Returns the ticks and
/// the spacing between them.
pub fn linear_ticks(lo: f64, hi: f64, max: usize) -> (Vec<f64>, f64) {
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 || max == 0 {
        return (Vec::new(), 1.0);
    }
    let raw = span / max as f64;
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = magnitude
        * match raw / magnitude {
            n if n <= 1.0 => 1.0,
            n if n <= 2.0 => 2.0,
            n if n <= 5.0 => 5.0,
            _ => 10.0,
        };
    let mut ticks = Vec::new();
    let mut k = (lo / step).ceil();
    while k * step <= hi + step * 1e-9 && ticks.len() < 64 {
        ticks.push(k * step);
        k += 1.0;
    }
    (ticks, step)
}

fn tick_label(v: f64, step: f64) -> String {
    let v = if v.abs() < step * 1e-9 { 0.0 } else { v };
    if step >= 1.0 && v.abs() >= 1e5 {
        // The short form keeps three digits. Labels closer together than
        // that would all read the same, so they are written out.
        let magnitude = 10f64.powf(v.abs().log10().floor());
        if step >= magnitude * 0.01 {
            fmt::compact(v)
        } else {
            format!("{v:.0}")
        }
    } else if step < 1e-4 {
        fmt::num(v)
    } else {
        let decimals = (-step.log10().floor()).max(0.0) as usize;
        format!("{v:.decimals$}")
    }
}

/// The vertical scale of a plot: which values its top and bottom rows stand
/// for, and where the labels go.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Vertical {
    /// Value at the centre of the top row, in the chart's own space (log10
    /// on a log axis).
    pub top: f64,
    /// Value at the centre of the bottom row.
    pub bottom: f64,
    /// Row and text of each label, top first.
    pub ticks: Vec<(u16, String)>,
}

const MANTISSAS: [f64; 3] = [1.0, 2.0, 5.0];

/// A linear scale for values from `lo` to `hi` whose labels are round
/// numbers that fall exactly on rows, the same number of rows apart.
///
/// The scale is chosen to spread the data over as many of the rows as that
/// allows, never losing a value off either end.
fn snapped(lo: f64, hi: f64, rows: usize) -> Option<Vertical> {
    let span = hi - lo;
    if rows < 2 || !span.is_finite() || span <= 0.0 {
        return None;
    }
    // Rows from one label to the next: two at the least, and more on tall
    // charts so that there are never many more than ten labels.
    let closest = if rows < 3 {
        1
    } else {
        rows.div_ceil(10).max(2)
    };
    struct Fit {
        unit: f64,
        per: usize,
        step: f64,
        /// The top row stands for `top_index * unit`.
        top_index: i64,
    }
    let mut best: Option<Fit> = None;
    for per in closest..=(closest + 3).min(rows - 1).max(closest) {
        // Start at a round step that is too small and grow until it fits.
        let target = span * per as f64 / rows as f64 / 2.5;
        let mut exponent = target.log10().floor() as i32;
        let mut mantissa = 0;
        for _ in 0..8 {
            let step = MANTISSAS[mantissa] * 10f64.powi(exponent);
            let unit = step / per as f64;
            if let Some(top_index) = align(lo, hi, rows, per, unit) {
                if best.as_ref().is_none_or(|b| unit < b.unit * (1.0 - 1e-9)) {
                    best = Some(Fit {
                        unit,
                        per,
                        step,
                        top_index,
                    });
                }
                break;
            }
            mantissa += 1;
            if mantissa == MANTISSAS.len() {
                mantissa = 0;
                exponent += 1;
            }
        }
    }
    let fit = best?;
    let ticks = (0..rows as i64)
        .filter(|row| (fit.top_index - row).rem_euclid(fit.per as i64) == 0)
        .map(|row| {
            let multiple = (fit.top_index - row).div_euclid(fit.per as i64);
            (row as u16, tick_label(multiple as f64 * fit.step, fit.step))
        })
        .collect();
    Some(Vertical {
        top: fit.top_index as f64 * fit.unit,
        bottom: (fit.top_index - rows as i64 + 1) as f64 * fit.unit,
        ticks,
    })
}

/// Where to put a scale of `unit` per row so that `lo..=hi` fits: the
/// multiple of `unit` the top row stands for. Labels sit on every `per`-th
/// multiple.
fn align(lo: f64, hi: f64, rows: usize, per: usize, unit: f64) -> Option<i64> {
    // A row shows the values within half a unit of its own.
    let lowest = (hi / unit - 0.5).ceil();
    let highest = (lo / unit + rows as f64 - 0.5).floor();
    // Not `lowest > highest`: a NaN must not get through either.
    let fits = lowest <= highest && lowest.abs() <= 1e14 && highest.abs() <= 1e14;
    if !fits {
        return None;
    }
    let (lowest, highest) = (lowest as i64, highest as i64);
    let per = per as i64;
    (lowest..=highest)
        .filter(|top| {
            // At least two labels, or the scale cannot be read.
            let first = top.rem_euclid(per);
            first + per < rows as i64
        })
        .min_by_key(|top| {
            // Labels on the far side of zero from all the data look wrong:
            // a loss that is never negative should not sit above "-0.5".
            let last_row = rows as i64 - 1;
            let bottom_label =
                (top - last_row).div_euclid(per) + i64::from((top - last_row).rem_euclid(per) != 0);
            let top_label = top.div_euclid(per);
            let beyond_zero = (lo >= 0.0 && bottom_label < 0) || (hi <= 0.0 && top_label > 0);
            // Otherwise the data goes in the middle; of two equally central
            // places, the one with the empty row on top.
            let off_centre = (2 * top - lowest - highest).abs();
            (beyond_zero, off_centre, -top)
        })
}

/// The vertical scale of a plot `rows` high for data between `lo` and `hi`,
/// both in the chart's own space.
pub(super) fn vertical(lo: f64, hi: f64, rows: u16, log: bool) -> Vertical {
    let (mut lo, mut hi) = (lo, hi);
    if hi <= lo {
        // A flat line sits in the middle of some room around it.
        let pad = if log {
            0.5
        } else if lo == 0.0 {
            1.0
        } else {
            lo.abs() * 0.1
        };
        lo -= pad;
        hi += pad;
    }
    if !log && let Some(scale) = snapped(lo, hi, rows as usize) {
        return scale;
    }
    let pad = (hi - lo) * 0.05;
    let (bottom, top) = (lo - pad, hi + pad);
    let per_row = (f64::from(rows) - 1.0) / (top - bottom);
    let ticks = if log {
        log_ticks(bottom, top, (rows as usize).div_ceil(3).clamp(2, 8))
    } else {
        let (ticks, step) = linear_ticks(bottom, top, (rows as usize / 2).clamp(2, 10));
        ticks
            .into_iter()
            .map(|v| (v, tick_label(v, step)))
            .collect()
    };
    let mut placed: Vec<(u16, String)> = Vec::new();
    // Listed from the top.
    for (value, label) in ticks.into_iter().rev() {
        let row = ((top - value) * per_row).round();
        if row < 0.0 || row >= f64::from(rows) {
            continue;
        }
        if placed.last().is_none_or(|(last, _)| *last != row as u16) {
            placed.push((row as u16, label));
        }
    }
    Vertical {
        top,
        bottom,
        ticks: placed,
    }
}

/// Tick positions on a log axis (as log10) and their labels, at most about
/// `max` of them.
fn log_ticks(y0: f64, y1: f64, max: usize) -> Vec<(f64, String)> {
    // Candidates at 1, 2 and 5 times each power of ten.
    let mut fine: Vec<(f64, String)> = Vec::new();
    let mut decades: Vec<(f64, String)> = Vec::new();
    for exponent in (y0.floor() as i64)..=(y1.ceil() as i64) {
        for mantissa in MANTISSAS {
            let position = exponent as f64 + mantissa.log10();
            if position < y0 || position > y1 {
                continue;
            }
            let tick = (position, fmt::num(mantissa * 10f64.powi(exponent as i32)));
            if mantissa == 1.0 {
                decades.push(tick.clone());
            }
            fine.push(tick);
        }
    }
    if fine.len() >= 2 && fine.len() <= max {
        return fine;
    }
    if decades.len() >= 2 {
        let every = decades.len().div_ceil(max).max(1);
        return decades.into_iter().step_by(every).collect();
    }
    if fine.len() >= 2 {
        let every = fine.len().div_ceil(max).max(1);
        return fine.into_iter().step_by(every).collect();
    }
    // Less than a factor of two from top to bottom: plain round numbers.
    let (ticks, _) = linear_ticks(y0, y1, max);
    ticks
        .into_iter()
        .map(|v| (v, fmt::num(10f64.powf(v))))
        .collect()
}

/// Tick positions on the horizontal axis and their labels, for a plot `cols`
/// wide.
pub(super) fn horizontal(
    x0: f64,
    x1: f64,
    cols: u16,
    axis: XAxis,
    log: bool,
    names: &[String],
) -> Vec<(f64, String)> {
    let max = (cols as usize / 14).clamp(2, 8);
    // Categories: every one of them, at its own position.
    if !names.is_empty() {
        return names
            .iter()
            .enumerate()
            .map(|(i, name)| (i as f64, name.clone()))
            .filter(|(at, _)| (x0..=x1).contains(at))
            .collect();
    }
    if log {
        return log_ticks(x0, x1, max);
    }
    match axis {
        XAxis::Value => {
            let (ticks, step) = linear_ticks(x0, x1, max);
            ticks
                .into_iter()
                .map(|v| (v, tick_label(v, step)))
                .collect()
        }
        XAxis::Step => {
            let (ticks, _) = linear_ticks(x0, x1, max);
            ticks
                .into_iter()
                .filter(|v| *v >= 0.0)
                .map(|v| (v, fmt::compact(v)))
                .collect()
        }
        XAxis::Time => {
            let span = x1 - x0;
            if span < 2.0 * max as f64 {
                // A run measured in seconds: plain decimal ticks.
                let (ticks, step) = linear_ticks(x0, x1, max);
                return ticks
                    .into_iter()
                    .filter(|v| *v >= 0.0)
                    .map(|v| (v, format!("{}s", tick_label(v, step))))
                    .collect();
            }
            const STEPS: [f64; 19] = [
                1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0,
                7200.0, 10_800.0, 21_600.0, 43_200.0, 86_400.0, 172_800.0,
            ];
            let raw = span / max as f64;
            let step = STEPS
                .iter()
                .copied()
                .find(|s| *s >= raw)
                .unwrap_or_else(|| (raw / 86_400.0).ceil() * 86_400.0);
            let mut ticks = Vec::new();
            let mut k = (x0 / step).ceil().max(0.0);
            while k * step <= x1 && ticks.len() < 64 {
                ticks.push((k * step, fmt::axis_duration(k * step)));
                k += 1.0;
            }
            ticks
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_numbers_inside_the_range() {
        let (ticks, step) = linear_ticks(0.0, 1.0, 5);
        assert_eq!(step, 0.2);
        assert_eq!(ticks.len(), 6);
        assert!((ticks[5] - 1.0).abs() < 1e-12);
        let (ticks, step) = linear_ticks(-3.0, 47.0, 4);
        assert_eq!(step, 20.0);
        assert_eq!(ticks, vec![0.0, 20.0, 40.0]);
        let (ticks, _) = linear_ticks(0.012, 0.019, 3);
        assert!(
            ticks.iter().all(|t| (0.012..=0.019 + 1e-12).contains(t)),
            "{ticks:?}"
        );
        assert!(linear_ticks(1.0, 1.0, 5).0.is_empty());
        assert!(linear_ticks(f64::NAN, 1.0, 5).0.is_empty());
        assert_eq!(tick_label(0.5, 0.5), "0.5");
        assert_eq!(tick_label(20.0, 20.0), "20");
        assert_eq!(tick_label(1e-17, 0.2), "0.0");
        assert_eq!(tick_label(250_000.0, 50_000.0), "250k");
        assert_eq!(tick_label(1_000_000_001.0, 1.0), "1000000001");
        assert_eq!(tick_label(0.00004, 0.00002), "4e-5");
    }

    fn labels(scale: &Vertical) -> Vec<(u16, &str)> {
        scale.ticks.iter().map(|(r, l)| (*r, l.as_str())).collect()
    }

    #[test]
    fn labels_are_round_and_evenly_spaced_rows_apart() {
        // A loss falling from 2.36 to 0.03 on twelve rows.
        let scale = vertical(0.03, 2.36, 12, false);
        assert_eq!((scale.top, scale.bottom), (2.5, -0.25));
        assert_eq!(
            labels(&scale),
            [
                (0, "2.5"),
                (2, "2.0"),
                (4, "1.5"),
                (6, "1.0"),
                (8, "0.5"),
                (10, "0.0")
            ]
        );
        // An accuracy rising from 0.44 to 0.98.
        let scale = vertical(0.44, 0.98, 12, false);
        assert_eq!(
            labels(&scale),
            [
                (0, "1.0"),
                (2, "0.9"),
                (4, "0.8"),
                (6, "0.7"),
                (8, "0.6"),
                (10, "0.5")
            ]
        );
        assert!((scale.bottom - 0.45).abs() < 1e-12);
    }

    #[test]
    fn every_scale_holds_its_data_and_can_be_read() {
        let ranges = [
            (0.0, 1.0),
            (0.03, 2.36),
            (-1.0, 1.0),
            (-250.0, -3.0),
            (1e-9, 3e-9),
            (0.999, 1.001),
            (12_345.0, 987_654.0),
            (1e9, 1e9 + 1.0),
            (-0.5, 1e6),
            (5.0, 5.0),
            (0.0, 0.0),
        ];
        for (lo, hi) in ranges {
            for rows in 2..45u16 {
                let scale = vertical(lo, hi, rows, false);
                let unit = (scale.top - scale.bottom) / (f64::from(rows) - 1.0);
                assert!(unit > 0.0, "{lo}..{hi} on {rows}: {scale:?}");
                // Nothing falls off either end: every value is within half
                // a row of a row.
                let slack = unit * (0.5 + 1e-9);
                assert!(
                    hi <= scale.top + slack && lo >= scale.bottom - slack,
                    "{lo}..{hi} on {rows} rows does not fit {scale:?}"
                );
                // At least two labels, on distinct rows inside the plot.
                assert!(scale.ticks.len() >= 2, "{lo}..{hi} on {rows}: {scale:?}");
                assert!(scale.ticks.windows(2).all(|w| w[0].0 < w[1].0));
                assert!(scale.ticks.iter().all(|(row, _)| *row < rows));
                // The gaps between labels are all the same, and never zero
                // rows (two, where there is room for that).
                let gaps: Vec<u16> = scale.ticks.windows(2).map(|w| w[1].0 - w[0].0).collect();
                assert!(gaps.windows(2).all(|w| w[0] == w[1]), "{scale:?}");
                assert!(gaps[0] >= if rows < 3 { 1 } else { 2 }, "{scale:?}");
                assert!(scale.ticks.len() <= 12, "{lo}..{hi} on {rows}: {scale:?}");
                // Labels say what their rows stand for, and no two the same.
                if hi > lo {
                    let mut seen: Vec<&str> = scale.ticks.iter().map(|(_, l)| l.as_str()).collect();
                    seen.dedup();
                    assert_eq!(seen.len(), scale.ticks.len(), "{scale:?}");
                }
                for (row, label) in &scale.ticks {
                    if let Ok(value) = label.parse::<f64>() {
                        let expected = scale.top - f64::from(*row) * unit;
                        assert!(
                            (value - expected).abs() <= unit * 0.51 + expected.abs() * 1e-9,
                            "{label} on row {row} of {scale:?}"
                        );
                    }
                }
                // Data of one sign gets no labels of the other.
                if lo >= 0.0 && hi > lo {
                    assert!(
                        scale.ticks.iter().all(|(_, l)| !l.starts_with('-')),
                        "{lo}..{hi} on {rows}: {scale:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_data_uses_most_of_the_height() {
        for (lo, hi) in [(0.03, 2.36), (0.44, 0.98), (-3.0, 47.0), (0.0, 1.0)] {
            for rows in 6..40u16 {
                let scale = vertical(lo, hi, rows, false);
                let used = (hi - lo) / (scale.top - scale.bottom);
                assert!(used > 0.55, "{lo}..{hi} on {rows} rows uses {used:.2}");
            }
        }
    }

    #[test]
    fn log_scales_label_powers_of_ten() {
        let scale = vertical(-6.0, 0.0, 14, true);
        let labels: Vec<&str> = scale.ticks.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(labels, ["1", "0.01", "0.0001", "1e-6"]);
        assert!(scale.top > 0.0 && scale.bottom < -6.0);
    }
}
