//! Curves drawn as one continuous stroke, a column of cells at a time.
//!
//! In the `line` style the stroke is made of box-drawing characters and
//! moves a whole row at a time:
//!
//! ```text
//! ──╮
//!   ╰─╮  ╭──
//!     ╰──╯
//! ```
//!
//! In the `ascii` style it is made of the characters people draw curves
//! with by hand, which is finer than it looks: a hyphen sits in the middle
//! of its cell and an underscore on the bottom edge, so a line can rest at
//! two heights per row, and full stops, apostrophes and slashes join them:
//!
//! ```text
//! --.
//!    \            _.-'
//!     '-.__    _.'
//!          '--'
//! ```
//!
//! Either way a column can only hold one height, so where many points fall
//! into one column the stroke runs through their mean. Points far from it
//! are not hidden: a dotted whisker reaches out to them.

use std::collections::BTreeMap;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};

use super::{Line, View, line_style, pile, put};
use crate::glyphs::Look;

/// Noise around the boundary between two heights would turn a level line
/// into a zigzag. So the stroke stays where it is until the data has either
/// gone this far past the halfway point (as a fraction of the distance
/// between heights) ...
const STICK: f64 = 0.25;

/// ... or stayed on the far side of it for this many columns in a row.
const PATIENCE: usize = 3;

/// A whisker is drawn to points at least this many rows from the stroke.
const WHISKER_FROM: usize = 2;

/// A line reduced to what one column of cells can show.
pub(super) struct Track {
    rows: usize,
    /// Height of the line at each column, in rows below the centre of the
    /// top row. `None` to the left and right of the line's data.
    mid: Vec<Option<f64>>,
    /// The highest and the lowest point that fell into each column, in the
    /// same unit.
    span: Vec<Option<(f64, f64)>>,
}

impl Track {
    pub(super) fn new(line: &Line, view: &View, cols: usize, rows: usize) -> Self {
        let mut sum = vec![0.0f64; cols];
        let mut count = vec![0u64; cols];
        let mut span: Vec<Option<(f64, f64)>> = vec![None; cols];
        let across_scale = cols.saturating_sub(1) as f64;
        let down_scale = rows.saturating_sub(1) as f64;
        for &point in &line.points {
            let Some((across, down)) = view.place(point) else {
                continue;
            };
            // Outside the stretch that is shown.
            if cols == 0 || !(-1e-9..=1.0 + 1e-9).contains(&across) {
                continue;
            }
            let col = ((across * across_scale).round().max(0.0) as usize).min(cols - 1);
            let y = down * down_scale;
            sum[col] += y;
            count[col] += 1;
            span[col] = Some(match span[col] {
                None => (y, y),
                Some((top, bottom)) => (top.min(y), bottom.max(y)),
            });
        }
        let mut mid: Vec<Option<f64>> = (0..cols)
            .map(|c| (count[c] > 0).then(|| sum[c] / count[c] as f64))
            .collect();
        // Columns the data skips lie on the straight line between their
        // neighbours.
        let mut previous: Option<(usize, f64)> = None;
        for col in 0..cols {
            let Some(here) = mid[col] else { continue };
            if let Some((from, start)) = previous {
                for (between, gap) in mid.iter_mut().enumerate().take(col).skip(from + 1) {
                    let t = (between - from) as f64 / (col - from) as f64;
                    *gap = Some(start + (here - start) * t);
                }
            }
            previous = Some((col, here));
        }
        Self { rows, mid, span }
    }

    /// The row a height falls into.
    fn row(&self, y: f64) -> usize {
        (y.round().max(0.0) as usize).min(self.rows.saturating_sub(1))
    }

    /// The stroke's height at each column, counted in `per_row` steps per
    /// row from the centre of the top row.
    fn levels(&self, per_row: usize) -> Vec<Option<usize>> {
        let top = per_row * self.rows.saturating_sub(1);
        let mut held: Option<usize> = None;
        // The height the data has been nearest to lately, when that is not
        // the held one, and for how many columns in a row.
        let mut leaning: (usize, usize) = (0, 0);
        self.mid
            .iter()
            .map(|mid| {
                let Some(y) = mid else {
                    held = None;
                    return None;
                };
                let y = y * per_row as f64;
                let nearest = (y.round().max(0.0) as usize).min(top);
                let level = match held {
                    Some(level) if level != nearest && (y - level as f64).abs() <= 0.5 + STICK => {
                        leaning = if leaning.0 == nearest {
                            (nearest, leaning.1 + 1)
                        } else {
                            (nearest, 1)
                        };
                        if leaning.1 >= PATIENCE {
                            nearest
                        } else {
                            level
                        }
                    }
                    _ => nearest,
                };
                if level == nearest {
                    leaning = (0, 0);
                }
                held = Some(level);
                held
            })
            .collect()
    }

    /// Where the markers of the `nth` of `of` marked lines go, as column
    /// and height: evenly spaced, and shifted against the other lines' so
    /// that lines running together still show which is which.
    pub(super) fn marker_cells(&self, nth: usize, of: usize) -> Vec<(usize, f64)> {
        let period = (self.mid.len() / 4).clamp(6, 24);
        let phase = (period * (2 * nth + 1) / (2 * of.max(1))) % period;
        self.mid
            .iter()
            .enumerate()
            .filter(|(col, _)| col % period == phase)
            .filter_map(|(col, mid)| mid.map(|y| (col, y)))
            .collect()
    }

    /// The fraction of the plot's height at which a `marker_cells` height
    /// lies, from 0 at the top.
    pub(super) fn down(&self, y: f64) -> f64 {
        match self.rows {
            0 | 1 => 0.0,
            rows => y / (rows - 1) as f64,
        }
    }

    /// The cells of the stroke in each column, top first. A line that is a
    /// single point is drawn as `point`.
    fn stroke(&self, look: Look, point: char) -> Vec<Vec<(usize, char)>> {
        let per_row = if look == Look::Ascii { 2 } else { 1 };
        let levels = self.levels(per_row);
        (0..levels.len())
            .map(|col| {
                let Some(from) = levels[col] else {
                    return Vec::new();
                };
                let before = col.checked_sub(1).and_then(|c| levels[c]);
                let after = levels.get(col + 1).copied().flatten();
                if before.is_none() && after.is_none() {
                    return vec![(from / per_row, point)];
                }
                // The last column has nowhere to go: the stroke ends level.
                let to = after.unwrap_or(from);
                if look == Look::Ascii {
                    ascii_cells(from, to)
                } else {
                    box_cells(from, to)
                }
            })
            .collect()
    }
}

/// One column of a box-drawing stroke that enters on the left at row `from`
/// and leaves on the right at row `to`.
fn box_cells(from: usize, to: usize) -> Vec<(usize, char)> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match to.cmp(&from) {
        Equal => vec![(from, '─')],
        // Down the screen: turn down, drop, turn right.
        Greater => std::iter::once((from, '╮'))
            .chain((from + 1..to).map(|row| (row, '│')))
            .chain([(to, '╰')])
            .collect(),
        // Up the screen, listed top first.
        Less => std::iter::once((to, '╭'))
            .chain((to + 1..from).map(|row| (row, '│')))
            .chain([(from, '╯')])
            .collect(),
    }
}

/// One column of an ASCII stroke between two half-row heights. An even
/// height `2r` is the centre of row `r`; an odd height `2r + 1` is the edge
/// under it.
fn ascii_cells(from: usize, to: usize) -> Vec<(usize, char)> {
    if from == to {
        // An underscore lies on the bottom edge of its cell, a hyphen in
        // the middle.
        let symbol = if from % 2 == 1 { '_' } else { '-' };
        return vec![(from / 2, symbol)];
    }
    let (high, low) = (from.min(to), from.max(to));
    let slash = if to > from { '\\' } else { '/' };
    let (first, last) = (high.div_ceil(2), low / 2);
    (first..=last)
        .map(|row| {
            // Which halves of this row the stroke passes through: the upper
            // from the edge above (2·row − 1) to the centre (2·row), the
            // lower from the centre to the edge below (2·row + 1).
            let upper = high < 2 * row && low >= 2 * row;
            let lower = high <= 2 * row && low > 2 * row;
            let symbol = match (upper, lower) {
                // Edge to edge. Where the stroke meets its neighbours at a
                // corner of the cell a slash joins them; in between it is
                // on its way straight down.
                (true, true) if row == first || row == last => slash,
                (true, true) => '|',
                // Centre to the edge below: `-.` on the way down, `.-` up.
                (false, _) => '.',
                // Centre to the edge above.
                (true, false) => '\'',
            };
            (row, symbol)
        })
        .collect()
}

pub(super) fn draw(lines: &[Line], view: &View, plot: Rect, look: Look, buf: &mut Buffer) {
    let glyphs = look.glyphs();
    let (cols, rows) = (plot.width as usize, plot.height as usize);
    if cols == 0 || rows == 0 {
        return;
    }
    let mut at = |col: usize, row: usize, symbol: char, style: Style| {
        put(buf, plot.x + col as u16, plot.y + row as u16, symbol, style);
    };

    struct Drawn<'a> {
        line: &'a Line,
        track: Track,
        stroke: Vec<Vec<(usize, char)>>,
    }
    let mut solid: Vec<Drawn<'_>> = Vec::new();
    // A stroke under a stroke is only clutter: faint lines are left to the
    // styles that can show them as a haze.
    for line in lines.iter().filter(|line| !line.faint && !line.scatter) {
        let track = Track::new(line, view, cols, rows);
        let stroke = track.stroke(look, line.marker.unwrap_or(glyphs.point));
        solid.push(Drawn {
            line,
            track,
            stroke,
        });
    }

    // Underneath everything, the bands: the range a group of runs spans,
    // drawn like the whiskers, in every column from its low edge to its
    // high one.
    for line in lines {
        let across_scale = (cols - 1) as f64;
        let down_scale = (rows - 1) as f64;
        let style = line_style(line).add_modifier(Modifier::DIM);
        let mut previous: Option<(usize, f64, f64)> = None; // column, low edge, high edge
        for &(x, low, high) in &line.band {
            let (Some((across, low)), Some((_, high))) =
                (view.place((x, low)), view.place((x, high)))
            else {
                continue;
            };
            let column = ((across * across_scale).round().max(0.0) as usize).min(cols - 1);
            let (low, high) = (low * down_scale, high * down_scale);
            let from = match previous {
                Some((from, ..)) if from < column => from,
                _ => column,
            };
            for col in from..=column {
                let (a, b) = match previous {
                    Some((start, a, b)) if start < column => {
                        let t = (col - start) as f64 / (column - start) as f64;
                        (a + (low - a) * t, b + (high - b) * t)
                    }
                    _ => (low, high),
                };
                let (top, bottom) = (
                    a.min(b).round().max(0.0) as usize,
                    a.max(b).round() as usize,
                );
                for row in top..=bottom.min(rows - 1) {
                    at(col, row, glyphs.whisker, style);
                }
            }
            previous = Some((column, low, high));
        }
    }

    // Whiskers before any stroke, so that no line is cut by another's.
    for drawn in &solid {
        let style = line_style(drawn.line).add_modifier(Modifier::DIM);
        for (col, cells) in drawn.stroke.iter().enumerate() {
            let (Some(&(first, _)), Some(&(last, _)), Some((top, bottom))) =
                (cells.first(), cells.last(), drawn.track.span[col])
            else {
                continue;
            };
            let (top, bottom) = (drawn.track.row(top), drawn.track.row(bottom));
            if first >= top + WHISKER_FROM {
                for row in top..first {
                    at(col, row, glyphs.whisker, style);
                }
            }
            if bottom >= last + WHISKER_FROM {
                for row in last + 1..=bottom {
                    at(col, row, glyphs.whisker, style);
                }
            }
        }
    }

    for drawn in &solid {
        for (col, cells) in drawn.stroke.iter().enumerate() {
            for &(row, symbol) in cells {
                at(col, row, symbol, line_style(drawn.line));
            }
        }
    }

    // Points that stand alone: one mark each, where it falls.
    for line in lines.iter().filter(|line| line.scatter) {
        let mut spots: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for &point in &line.points {
            let Some((across, down)) = view.place(point) else {
                continue;
            };
            if !(-1e-9..=1.0 + 1e-9).contains(&across) || !(-0.5..=1.5).contains(&down) {
                continue;
            }
            let col = ((across * (cols - 1) as f64).round().max(0.0) as usize).min(cols - 1);
            let row = ((down * (rows - 1) as f64).round().max(0.0) as usize).min(rows - 1);
            *spots.entry((col, row)).or_default() += 1;
        }
        for ((col, row), count) in spots {
            let symbol = pile(line.marker.unwrap_or(glyphs.markers[0]), count);
            at(col, row, symbol, line_style(line));
        }
    }

    // Markers last of all: where lines run together, the one on top would
    // otherwise hide whose the others are.
    let marked: Vec<&Drawn<'_>> = solid.iter().filter(|d| d.line.marker.is_some()).collect();
    for (nth, drawn) in marked.iter().enumerate() {
        let Some(marker) = drawn.line.marker else {
            continue;
        };
        for (col, y) in drawn.track.marker_cells(nth, marked.len()) {
            // On the stroke, in the cell nearest the line's own height.
            let target = drawn.track.row(y);
            let nearest = drawn.stroke[col]
                .iter()
                .min_by_key(|(row, _)| row.abs_diff(target));
            if let Some(&(row, _)) = nearest {
                at(col, row, marker, line_style(drawn.line));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(
        clippy::needless_pass_by_value,
        reason = "called with what was just computed"
    )]
    fn column(cells: Vec<(usize, char)>) -> String {
        cells.iter().map(|(_, symbol)| symbol).collect()
    }

    #[test]
    fn box_strokes_turn_at_the_rows_they_join() {
        assert_eq!(box_cells(3, 3), [(3, '─')]);
        assert_eq!(box_cells(1, 2), [(1, '╮'), (2, '╰')]);
        assert_eq!(box_cells(1, 4), [(1, '╮'), (2, '│'), (3, '│'), (4, '╰')]);
        assert_eq!(box_cells(2, 1), [(1, '╭'), (2, '╯')]);
        assert_eq!(box_cells(4, 1), [(1, '╭'), (2, '│'), (3, '│'), (4, '╯')]);
    }

    #[test]
    fn ascii_strokes_rest_on_centres_and_edges() {
        // Level: the centre of row 2, then the edge under it.
        assert_eq!(ascii_cells(4, 4), [(2, '-')]);
        assert_eq!(ascii_cells(5, 5), [(2, '_')]);
        // Half a row down and up again, inside one cell.
        assert_eq!(ascii_cells(4, 5), [(2, '.')]);
        assert_eq!(ascii_cells(5, 4), [(2, '.')]);
        assert_eq!(ascii_cells(5, 6), [(3, '\'')]);
        assert_eq!(ascii_cells(6, 5), [(3, '\'')]);
        // A whole row, centre to centre: the hand-drawn S-bend.
        assert_eq!(ascii_cells(4, 6), [(2, '.'), (3, '\'')]);
        assert_eq!(ascii_cells(6, 4), [(2, '.'), (3, '\'')]);
        // A whole row, edge to edge: a diagonal.
        assert_eq!(ascii_cells(3, 5), [(2, '\\')]);
        assert_eq!(ascii_cells(5, 3), [(2, '/')]);
    }

    #[test]
    fn steep_ascii_strokes_stand_up() {
        // From the centre of row 0 to the centre of row 4.
        assert_eq!(column(ascii_cells(0, 8)), ".|||'");
        assert_eq!(column(ascii_cells(8, 0)), ".|||'");
        // Starting on an edge, the first cell is entered at its corner.
        assert_eq!(column(ascii_cells(1, 8)), "\\||'");
        assert_eq!(column(ascii_cells(0, 7)), ".||\\");
        assert_eq!(column(ascii_cells(7, 0)), ".||/");
        assert_eq!(column(ascii_cells(1, 7)), "\\|\\");
        // Every cell from the first row to the last is filled, in order.
        for from in 0..12 {
            for to in 0..12 {
                let cells = ascii_cells(from, to);
                let rows: Vec<usize> = cells.iter().map(|(row, _)| *row).collect();
                let (high, low) = (from.min(to), from.max(to));
                let expected: Vec<usize> = if from == to {
                    vec![from / 2]
                } else {
                    (high.div_ceil(2)..=low / 2).collect()
                };
                assert_eq!(rows, expected, "{from} to {to}: {cells:?}");
                assert!(
                    cells.iter().all(|(_, s)| "-_.'|/\\".contains(*s)),
                    "{cells:?}"
                );
            }
        }
    }

    fn track(mid: &[Option<f64>], rows: usize) -> Track {
        Track {
            rows,
            mid: mid.to_vec(),
            span: vec![None; mid.len()],
        }
    }

    #[test]
    fn noise_around_a_boundary_does_not_make_a_zigzag() {
        // Hovering either side of the line between rows 2 and 3.
        let mid: Vec<Option<f64>> = [2.4, 2.6, 2.45, 2.55, 2.4, 2.6]
            .into_iter()
            .map(Some)
            .collect();
        let levels = track(&mid, 6).levels(1);
        assert!(levels.iter().all(|l| *l == Some(2)), "{levels:?}");
        // A real move still registers, and at once.
        let mid: Vec<Option<f64>> = [2.4, 2.6, 3.4, 4.0].into_iter().map(Some).collect();
        assert_eq!(
            track(&mid, 6).levels(1),
            [Some(2), Some(2), Some(3), Some(4)]
        );
        // A slow slide takes each step once, a little late: here after
        // three columns past the halfway point.
        let slide: Vec<Option<f64>> = (0..=40).map(|i| Some(f64::from(i) / 10.0)).collect();
        let levels: Vec<usize> = track(&slide, 6).levels(1).into_iter().flatten().collect();
        assert!(levels.windows(2).all(|w| w[1] >= w[0]), "{levels:?}");
        assert_eq!(levels.iter().filter(|l| **l == 1).count(), 10);
        assert_eq!((levels[6], levels[7]), (0, 1));
        // Noise that leans one way and then the other does not add up.
        let mid: Vec<Option<f64>> = [2.0, 2.6, 1.4, 2.6, 1.4, 2.6, 2.0]
            .into_iter()
            .map(Some)
            .collect();
        let levels = track(&mid, 6).levels(1);
        assert!(levels.iter().all(|l| *l == Some(2)), "{levels:?}");
        // And a line that settles just past halfway ends up where it is
        // nearest, not where it came from.
        let settle: Vec<Option<f64>> = [2.0, 2.3, 2.6, 2.6, 2.6, 2.6]
            .into_iter()
            .map(Some)
            .collect();
        assert_eq!(
            track(&settle, 6).levels(1),
            [Some(2), Some(2), Some(2), Some(2), Some(3), Some(3)]
        );
    }

    #[test]
    fn levels_stay_inside_the_plot_and_break_where_the_data_does() {
        let mid = [Some(-3.0), Some(0.2), None, Some(9.0), Some(4.6)];
        assert_eq!(
            track(&mid, 5).levels(1),
            [Some(0), Some(0), None, Some(4), Some(4)]
        );
        assert_eq!(
            track(&mid, 5).levels(2),
            [Some(0), Some(0), None, Some(8), Some(8)]
        );
    }
}
