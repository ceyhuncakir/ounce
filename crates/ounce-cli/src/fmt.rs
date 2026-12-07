//! Turning numbers, times and sizes into short text people can scan.

use chrono::{Local, TimeZone};
use serde_json::Value;

/// A value with about four significant digits: `0.6931`, `12.35`, `1.2e-5`.
pub fn num(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_owned();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if v == 0.0 {
        return "0".to_owned();
    }
    let a = v.abs();
    if !(1e-4..1e7).contains(&a) {
        let text = format!("{v:.2e}");
        let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
        return format!("{}e{exponent}", trim_zeros(mantissa));
    }
    let magnitude = a.log10().floor() as i32;
    let decimals = (3 - magnitude).clamp(0, 8) as usize;
    trim_zeros(&format!("{v:.decimals$}")).to_owned()
}

fn trim_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

/// An integer with thousands separators: `1,234,567`.
pub fn count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A magnitude in at most a few characters: `950`, `1.2k`, `3.4M`.
pub fn compact(v: f64) -> String {
    if !v.is_finite() {
        return num(v);
    }
    let a = v.abs();
    for (limit, suffix) in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")] {
        // A value that would round up to 1000 of a unit belongs to the next
        // one: 999,999 is "1M", not "1000k".
        if a >= limit * 0.9995 {
            let scaled = v / limit;
            let decimals = if scaled.abs() >= 100.0 {
                0
            } else if scaled.abs() >= 10.0 {
                1
            } else {
                2
            };
            return format!("{}{suffix}", trim_zeros(&format!("{scaled:.decimals$}")));
        }
    }
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        num(v)
    }
}

/// A speed: `12.5 steps/s`, or `8.2 s/step` when a step takes over a second.
pub fn rate(steps_per_second: f64) -> String {
    if !steps_per_second.is_finite() || steps_per_second <= 0.0 {
        "-".to_owned()
    } else if steps_per_second >= 1.0 {
        format!("{} steps/s", num(round_to(steps_per_second, 3)))
    } else {
        format!("{} s/step", num(round_to(1.0 / steps_per_second, 3)))
    }
}

/// Round to a number of significant digits.
fn round_to(v: f64, digits: i32) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let scale = 10f64.powi(digits - 1 - v.abs().log10().floor() as i32);
    (v * scale).round() / scale
}

/// A share of the whole: `0%`, `37%`, `100%`. Never `100%` before the end.
pub fn percent(fraction: f64) -> String {
    let shown = if fraction >= 1.0 {
        100.0
    } else {
        (fraction * 100.0).floor().clamp(0.0, 99.0)
    };
    format!("{shown:.0}%")
}

/// Text without the escape sequences terminals use for colour and cursor
/// movement.
pub fn strip_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            // Control sequence: parameters, then one final letter.
            Some('[') => {
                chars.next();
                for c in chars.by_ref() {
                    if ('\x40'..='\x7e').contains(&c) {
                        break;
                    }
                }
            }
            // Operating system command: up to a bell or a string terminator.
            Some(']') => {
                chars.next();
                while let Some(c) = chars.next() {
                    if c == '\x07' || (c == '\x1b' && chars.next_if_eq(&'\\').is_some()) {
                        break;
                    }
                }
            }
            // A two-character sequence.
            Some(_) => {
                chars.next();
            }
            None => {}
        }
    }
    out
}

/// A length of time: `45s`, `2m 03s`, `1h 05m`, `3d 4h`.
pub fn duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "-".to_owned();
    }
    if secs < 1.0 {
        return format!("{:.0}ms", secs * 1000.0);
    }
    if secs < 10.0 {
        return format!("{secs:.1}s");
    }
    let s = secs.round() as u64;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m {:02}s", s / 60, s % 60),
        3600..86_400 => format!("{}h {:02}m", s / 3600, s % 3600 / 60),
        _ => format!("{}d {}h", s / 86_400, s % 86_400 / 3600),
    }
}

/// A length of time for an axis label: `0`, `30s`, `5m`, `1h30m`, `2d`.
pub fn axis_duration(secs: f64) -> String {
    let s = secs.round() as i64;
    if s == 0 {
        return "0".to_owned();
    }
    let sign = if s < 0 { "-" } else { "" };
    let s = s.unsigned_abs();
    let (d, h, m, sec) = (s / 86_400, s % 86_400 / 3600, s % 3600 / 60, s % 60);
    let mut out = String::from(sign);
    let mut parts = 0;
    for (value, unit) in [(d, "d"), (h, "h"), (m, "m"), (sec, "s")] {
        if value > 0 && parts < 2 {
            out.push_str(&format!("{value}{unit}"));
            parts += 1;
        } else if parts > 0 {
            // Stop at the first gap: "1h" rather than "1h 5s".
            break;
        }
    }
    out
}

/// How long ago something happened: `just now`, `5m ago`, `3h ago`, or the
/// date once it is more than a week back.
pub fn ago(now: f64, t: f64) -> String {
    let secs = now - t;
    if !secs.is_finite() || t <= 0.0 {
        return "-".to_owned();
    }
    let s = secs.max(0.0) as u64;
    match s {
        0..10 => "just now".to_owned(),
        10..60 => format!("{s}s ago"),
        60..3600 => format!("{}m ago", s / 60),
        3600..86_400 => format!("{}h ago", s / 3600),
        86_400..604_800 => format!("{}d ago", s / 86_400),
        _ => date(t),
    }
}

fn local(t: f64) -> Option<chrono::DateTime<Local>> {
    if !t.is_finite() {
        return None;
    }
    let secs = t.floor();
    let nanos = ((t - secs) * 1e9) as u32;
    Local
        .timestamp_opt(secs as i64, nanos.min(999_999_999))
        .single()
}

/// Local date and time: `2026-12-06 15:30:12`.
pub fn datetime(t: f64) -> String {
    local(t)
        .map(|d| d.format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|| "-".to_owned())
}

/// Local date: `2026-12-06`.
pub fn date(t: f64) -> String {
    local(t)
        .map(|d| d.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "-".to_owned())
}

/// Local time of day: `15:30:12`.
pub fn clock(t: f64) -> String {
    local(t)
        .map(|d| d.format("%H:%M:%S").to_string())
        .unwrap_or_else(|| "-".to_owned())
}

/// A size in bytes: `512 B`, `1.5 MB`, `2.31 GB`.
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = n as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{n} B")
    } else if value >= 100.0 {
        format!("{value:.0} {}", UNITS[unit])
    } else if value >= 10.0 {
        format!("{value:.1} {}", UNITS[unit])
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// A config or summary value on one line: strings bare, numbers short,
/// everything else as compact JSON.
pub fn value(v: &Value) -> String {
    match v {
        Value::Null => "-".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::String(s) => s.clone(),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => num(f),
            _ => n.to_string(),
        },
        other => other.to_string(),
    }
}

/// A shape such as `64×3×3`, or `scalar` for none. `times` goes between
/// the dimensions.
pub fn shape(dims: &[u64], times: char) -> String {
    if dims.is_empty() {
        return "scalar".to_owned();
    }
    dims.iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(&times.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn numbers() {
        let cases = [
            (0.0, "0"),
            (1.0, "1"),
            (-1.0, "-1"),
            (0.5, "0.5"),
            (0.123_456, "0.1235"),
            (12.3456, "12.35"),
            (123.456, "123.5"),
            (1234.56, "1235"),
            (123_456.7, "123457"),
            (9.99996, "10"),
            (0.012_345_6, "0.01235"),
            (0.000_123_456, "0.0001235"),
            (0.000_012_345, "1.23e-5"),
            (1e-10, "1e-10"),
            (12_345_678.0, "1.23e7"),
            (-0.000_001, "-1e-6"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (v, expected) in cases {
            assert_eq!(num(v), expected, "{v}");
        }
    }

    #[test]
    fn counts_and_compact() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(1000), "1,000");
        assert_eq!(count(1_234_567), "1,234,567");
        assert_eq!(compact(0.0), "0");
        assert_eq!(compact(950.0), "950");
        assert_eq!(compact(1000.0), "1k");
        assert_eq!(compact(1500.0), "1.5k");
        assert_eq!(compact(12_340.0), "12.3k");
        assert_eq!(compact(123_400.0), "123k");
        assert_eq!(compact(2_500_000.0), "2.5M");
        assert_eq!(compact(999_499.0), "999k");
        assert_eq!(compact(999_999.0), "1M");
        assert_eq!(compact(999.4), "999.4");
        assert_eq!(compact(999.6), "1k");
        assert_eq!(compact(999_999_999.0), "1B");
        assert_eq!(compact(-3e9), "-3B");
        assert_eq!(compact(0.25), "0.25");
    }

    #[test]
    fn speeds_shares_and_escapes() {
        assert_eq!(rate(12.5), "12.5 steps/s");
        assert_eq!(rate(1234.567), "1230 steps/s");
        assert_eq!(rate(1.0), "1 steps/s");
        assert_eq!(rate(0.1), "10 s/step");
        assert_eq!(rate(0.0123), "81.3 s/step");
        assert_eq!(rate(0.0), "-");
        assert_eq!(rate(f64::NAN), "-");

        assert_eq!(percent(0.0), "0%");
        assert_eq!(percent(0.375), "37%");
        assert_eq!(percent(0.999), "99%");
        assert_eq!(percent(1.0), "100%");
        assert_eq!(percent(7.0), "100%");

        assert_eq!(strip_escapes("plain"), "plain");
        assert_eq!(
            strip_escapes("\x1b[1;31mred\x1b[0m and \x1b[32mgreen\x1b[m"),
            "red and green"
        );
        assert_eq!(strip_escapes("\x1b[2K\x1b[1Gline"), "line");
        assert_eq!(strip_escapes("\x1b]0;title\x07text"), "text");
        assert_eq!(
            strip_escapes("\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\"),
            "link"
        );
        assert_eq!(strip_escapes("cut \x1b"), "cut ");
        assert_eq!(strip_escapes("é ✓ \x1b[0m"), "é ✓ ");
    }

    #[test]
    fn durations() {
        assert_eq!(duration(0.25), "250ms");
        assert_eq!(duration(3.21), "3.2s");
        assert_eq!(duration(45.0), "45s");
        assert_eq!(duration(123.0), "2m 03s");
        assert_eq!(duration(3900.0), "1h 05m");
        assert_eq!(duration(100_000.0), "1d 3h");
        assert_eq!(duration(-1.0), "-");
        assert_eq!(duration(f64::NAN), "-");
        assert_eq!(axis_duration(0.0), "0");
        assert_eq!(axis_duration(30.0), "30s");
        assert_eq!(axis_duration(300.0), "5m");
        assert_eq!(axis_duration(90.0), "1m30s");
        assert_eq!(axis_duration(5400.0), "1h30m");
        assert_eq!(axis_duration(3605.0), "1h");
        assert_eq!(axis_duration(172_800.0), "2d");
    }

    #[test]
    fn relative_times() {
        let now = 1_000_000.0;
        assert_eq!(ago(now, now - 3.0), "just now");
        assert_eq!(ago(now, now - 30.0), "30s ago");
        assert_eq!(ago(now, now - 300.0), "5m ago");
        assert_eq!(ago(now, now - 7200.0), "2h ago");
        assert_eq!(ago(now, now - 200_000.0), "2d ago");
        assert_eq!(ago(now, 0.0), "-");
        // Clocks that disagree slightly must not produce nonsense.
        assert_eq!(ago(now, now + 5.0), "just now");
        assert_eq!(datetime(f64::NAN), "-");
        assert_eq!(datetime(1_765_038_000.0).len(), 19);
        assert_eq!(clock(1_765_038_000.0).len(), 8);
    }

    #[test]
    fn sizes_values_and_shapes() {
        assert_eq!(bytes(0), "0 B");
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.50 KB");
        assert_eq!(bytes(15 * 1024 * 1024), "15.0 MB");
        assert_eq!(bytes(250 * 1024 * 1024), "250 MB");
        assert_eq!(bytes(3 * 1024 * 1024 * 1024), "3.00 GB");
        assert_eq!(value(&json!("adam")), "adam");
        assert_eq!(value(&json!(64)), "64");
        assert_eq!(value(&json!(0.001)), "0.001");
        assert_eq!(value(&json!(true)), "true");
        assert_eq!(value(&json!([64, 64])), "[64,64]");
        assert_eq!(value(&json!(null)), "-");
        assert_eq!(shape(&[64, 3, 3], '×'), "64×3×3");
        assert_eq!(shape(&[64, 3, 3], 'x'), "64x3x3");
        assert_eq!(shape(&[], '×'), "scalar");
    }
}
