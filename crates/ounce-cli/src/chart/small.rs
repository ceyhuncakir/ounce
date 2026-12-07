//! The small graphics that sit inside tables: the shape of a series in one
//! row of text, histogram bars, and a heatmap of a distribution over time.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};

use super::put;
use crate::glyphs::Glyphs;

/// Average `values` into `width` buckets. Buckets with no finite value are
/// `None`.
fn buckets(values: &[f64], width: usize) -> Vec<Option<f64>> {
    if values.is_empty() || width == 0 {
        return Vec::new();
    }
    let width = width.min(values.len());
    (0..width)
        .map(|i| {
            let (from, to) = (i * values.len() / width, (i + 1) * values.len() / width);
            let finite: Vec<f64> = values[from..to.max(from + 1)]
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            (!finite.is_empty()).then(|| finite.iter().sum::<f64>() / finite.len() as f64)
        })
        .collect()
}

/// The shape of a series in one row of text: `▇▅▃▂▁▁▁`, or `'-.____` in
/// ASCII.
pub fn sparkline(values: &[f64], width: usize, glyphs: &Glyphs) -> String {
    let levels = glyphs.spark;
    let top = (levels.len() - 1) as f64;
    let buckets = buckets(values, width);
    let finite = buckets.iter().flatten();
    let (lo, hi) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(*v), hi.max(*v))
    });
    buckets
        .iter()
        .map(|bucket| match bucket {
            None => ' ',
            // A series that never moves sits in the middle.
            Some(_) if hi <= lo => levels[levels.len() / 2],
            Some(v) => levels[(((v - lo) / (hi - lo)) * top).round() as usize],
        })
        .collect()
}

/// Histogram counts as a row of bars: `▁▁▂▅█▅▂▁▁`, or `__.:#:.__` in ASCII.
/// Empty bins are blank; a bin with anything in it shows at least the
/// lowest bar.
pub fn bars(counts: &[f64], glyphs: &Glyphs) -> String {
    let levels = glyphs.bars;
    let top = (levels.len() - 1) as f64;
    let max = counts.iter().copied().fold(0.0, f64::max);
    counts
        .iter()
        .map(|&c| {
            if c <= 0.0 || max <= 0.0 {
                ' '
            } else {
                levels[((c / max) * top).round().clamp(0.0, top) as usize]
            }
        })
        .collect()
}

/// How a distribution changes over time: one column per snapshot, value
/// increasing upwards, darker where more of the values are.
///
/// `columns[i]` holds the counts of snapshot `i` from the lowest value bin
/// to the highest; every column must have `area.height` bins.
pub fn heatmap(columns: &[Vec<f64>], area: Rect, color: Color, glyphs: &Glyphs, buf: &mut Buffer) {
    let shades = glyphs.shades;
    let top = (shades.len() - 1) as f64;
    if columns.is_empty() || area.width == 0 || area.height == 0 {
        return;
    }
    let style = Style::default().fg(color);
    for x in 0..area.width {
        let column = &columns[(x as usize * columns.len()) / area.width as usize];
        let max = column.iter().copied().fold(0.0, f64::max);
        if max <= 0.0 {
            continue;
        }
        for (bin, &count) in column.iter().enumerate().take(area.height as usize) {
            if count <= 0.0 {
                continue;
            }
            // Square root keeps thin tails visible next to a tall peak.
            let level = ((count / max).sqrt() * top).round().clamp(0.0, top) as usize;
            let y = area.bottom() - 1 - bin as u16;
            put(buf, area.x + x, y, shades[level], style);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chart::buffer_to_text;
    use crate::glyphs::Look;

    #[test]
    fn sparklines_follow_the_values() {
        let blocks = Look::Line.glyphs();
        assert_eq!(
            sparkline(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 8, blocks),
            "▁▂▃▄▅▆▇█"
        );
        assert_eq!(sparkline(&[5.0, 5.0, 5.0], 3, blocks), "▅▅▅");
        assert_eq!(sparkline(&[], 10, blocks), "");
        assert_eq!(sparkline(&[1.0, 2.0], 10, blocks).chars().count(), 2);
        assert_eq!(sparkline(&[0.0, f64::NAN, 1.0], 3, blocks), "▁ █");
        let many: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        let s = sparkline(&many, 20, blocks);
        assert_eq!(s.chars().count(), 20);
        assert!(s.starts_with('▁') && s.ends_with('█'));

        let ascii = Look::Ascii.glyphs();
        assert_eq!(sparkline(&[0.0, 1.0, 2.0, 3.0], 4, ascii), "_.-'");
        assert_eq!(sparkline(&[5.0, 5.0, 5.0], 3, ascii), "---");
        let loss: Vec<f64> = (0..200).map(|i| (-(i as f64) / 30.0).exp()).collect();
        assert_eq!(sparkline(&loss, 12, ascii), "'-..________");
    }

    #[test]
    fn bars_show_every_non_empty_bin() {
        let blocks = Look::Line.glyphs();
        assert_eq!(bars(&[0.0, 1.0, 50.0, 100.0], blocks), " ▁▅█");
        assert_eq!(bars(&[0.0, 0.0], blocks), "  ");
        assert_eq!(bars(&[], blocks), "");
        let bell = [1.0, 4.0, 30.0, 70.0, 100.0, 70.0, 30.0, 4.0, 1.0];
        assert_eq!(bars(&bell, blocks), "▁▁▃▆█▆▃▁▁");
        assert_eq!(bars(&bell, Look::Ascii.glyphs()), "__.|#|.__");
    }

    #[test]
    fn heatmaps_put_low_values_at_the_bottom() {
        let area = Rect::new(0, 0, 4, 3);
        let mut buf = Buffer::empty(area);
        // Two snapshots: mass at the bottom, then mass at the top with a
        // thin tail (1% of the peak) below it.
        let columns = [vec![9.0, 0.0, 0.0], vec![0.0, 0.09, 9.0]];
        heatmap(&columns, area, Color::Cyan, Look::Line.glyphs(), &mut buf);
        let text = buffer_to_text(&buf, false);
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows, ["  ██", "  ░░", "██"]);
        // A quarter of the peak already reads as half shade: tails stay visible.
        let mut buf = Buffer::empty(area);
        let quarter = [vec![9.0, 2.25, 0.0]];
        heatmap(&quarter, area, Color::Cyan, Look::Line.glyphs(), &mut buf);
        assert_eq!(buffer_to_text(&buf, false).lines().nth(1), Some("▓▓▓▓"));
        heatmap(&[], area, Color::Cyan, Look::Line.glyphs(), &mut buf);

        let mut buf = Buffer::empty(area);
        heatmap(&columns, area, Color::Cyan, Look::Ascii.glyphs(), &mut buf);
        let text = buffer_to_text(&buf, false);
        assert_eq!(text.lines().collect::<Vec<_>>(), ["  @@", "  ..", "@@"]);
    }
}
