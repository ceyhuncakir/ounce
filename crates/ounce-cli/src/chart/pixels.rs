//! Curves drawn on a grid finer than the cells.
//!
//! A braille character holds a 2×4 grid of dots, so a plot 60 cells wide
//! and 12 tall has 120×48 points to draw on. The `blocks` style uses the
//! 2×3 grid of the sextant characters instead: fewer points, but solid ones
//! that join up into a bold line.
//!
//! A line drawn through more points than there are columns shows the band
//! they cover rather than one value picked from it.

use std::collections::BTreeMap;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Modifier;

use super::curve::Track;
use super::{Line, View, line_style, pile, put};

/// The grid inside each cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Grid {
    /// 2×4 dots.
    Braille,
    /// 2×3 blocks.
    Blocks,
}

impl Grid {
    /// Points per cell, down.
    fn per_row(self) -> usize {
        match self {
            Self::Braille => 4,
            Self::Blocks => 3,
        }
    }

    /// The character showing a set of points, given as bits.
    fn symbol(self, bits: u8) -> char {
        match self {
            Self::Braille => char::from_u32(0x2800 + u32::from(bits)).unwrap_or(' '),
            Self::Blocks => sextant(bits),
        }
    }

    /// The bit of the point in row `y` and column `x` of a cell.
    fn bit(self, x: usize, y: usize) -> u8 {
        match self {
            Self::Braille => DOTS[y][x],
            Self::Blocks => BLOCKS[y][x],
        }
    }
}

/// Bit of each dot inside a braille cell, indexed by `[row][column]`.
const DOTS: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

/// Bit of each block inside a sextant cell, indexed by `[row][column]`.
const BLOCKS: [[u8; 2]; 3] = [[0x01, 0x02], [0x04, 0x08], [0x10, 0x20]];

/// The character showing a set of sextant blocks.
fn sextant(bits: u8) -> char {
    match bits {
        0 => ' ',
        // Three patterns were in Unicode long before the rest.
        0b01_01_01 => '▌',
        0b10_10_10 => '▐',
        0b11_11_11 => '█',
        bits => {
            let skipped = u32::from(bits > 0b01_01_01) + u32::from(bits > 0b10_10_10);
            char::from_u32(0x1FB00 + u32::from(bits) - 1 - skipped).unwrap_or(' ')
        }
    }
}

struct Canvas {
    cols: usize,
    rows: usize,
    grid: Grid,
    bits: Vec<u8>,
    /// The line that last drew into each cell, and whether what it drew
    /// there was its band rather than the line itself.
    owner: Vec<(usize, bool)>,
}

impl Canvas {
    fn new(cols: usize, rows: usize, grid: Grid) -> Self {
        Self {
            cols,
            rows,
            grid,
            bits: vec![0; cols * rows],
            owner: vec![(0, false); cols * rows],
        }
    }

    fn dot(&mut self, x: i64, y: i64, line: (usize, bool)) {
        let per_row = self.grid.per_row();
        if x < 0 || y < 0 || x >= (self.cols * 2) as i64 || y >= (self.rows * per_row) as i64 {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        let cell = (y / per_row) * self.cols + x / 2;
        self.bits[cell] |= self.grid.bit(x % 2, y % per_row);
        self.owner[cell] = line;
    }

    fn segment(&mut self, (x0, y0): (i64, i64), (x1, y1): (i64, i64), line: (usize, bool)) {
        let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
        let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
        let (mut x, mut y, mut err) = (x0, y0, dx + dy);
        loop {
            self.dot(x, y, line);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }
}

pub(super) fn draw(
    lines: &[Line],
    view: &View,
    plot: Rect,
    grid: Grid,
    mark: char,
    buf: &mut Buffer,
) {
    let mut canvas = Canvas::new(plot.width as usize, plot.height as usize, grid);
    let dots_x = f64::from(plot.width) * 2.0 - 1.0;
    // Heights are measured from the centre of the top row to the centre of
    // the bottom row, as the axis labels are. A cell's centre is the middle
    // of its points: between the second and third of four dots, on the
    // second of three blocks.
    let each = grid.per_row() as f64;
    let last_dot = f64::from(plot.height) * each - 1.0;
    let dot_row = |down: f64| {
        ((each - 1.0) / 2.0 + down * each * (f64::from(plot.height) - 1.0))
            .round()
            .clamp(0.0, last_dot) as i64
    };
    // Underneath everything, the bands: the range a group of runs spans.
    // Between two points of a band its edges run straight, and every dot
    // column in between is filled from edge to edge.
    for (index, line) in lines.iter().enumerate() {
        let mut previous: Option<(i64, f64, f64)> = None; // column, low edge, high edge
        for &(x, low, high) in &line.band {
            let (Some((across, low)), Some((_, high))) =
                (view.place((x, low)), view.place((x, high)))
            else {
                continue;
            };
            let column = (across * dots_x).round() as i64;
            let from = match previous {
                Some((from, ..)) if from < column => from,
                _ => column,
            };
            for at in from..=column {
                let (a, b) = match previous {
                    Some((start, a, b)) if start < column => {
                        let t = (at - start) as f64 / (column - start) as f64;
                        (a + (low - a) * t, b + (high - b) * t)
                    }
                    _ => (low, high),
                };
                canvas.segment((at, dot_row(a)), (at, dot_row(b)), (index, true));
            }
            previous = Some((column, low, high));
        }
    }

    let order = (0..lines.len())
        .filter(|&i| lines[i].faint)
        .chain((0..lines.len()).filter(|&i| !lines[i].faint));
    for index in order {
        // Points that stand alone are drawn as whole marks, further down.
        if lines[index].scatter {
            continue;
        }
        // Collapse the points that share a dot column into one vertical
        // stroke, so a million points cost no more than a thousand.
        let mut column: Option<(i64, i64, i64, i64, i64)> = None; // x, first, last, min, max
        let mut previous: Option<(i64, i64)> = None;
        let mut stroke =
            |canvas: &mut Canvas, (x, first, last, min, max): (i64, i64, i64, i64, i64)| {
                if let Some(from) = previous {
                    canvas.segment(from, (x, first), (index, false));
                }
                canvas.segment((x, min), (x, max), (index, false));
                previous = Some((x, last));
            };
        for &point in &lines[index].points {
            let Some((across, down)) = view.place(point) else {
                continue;
            };
            let x = (across * dots_x).round() as i64;
            let y = dot_row(down);
            column = Some(match column {
                Some((cx, first, _, min, max)) if cx == x => (cx, first, y, min.min(y), max.max(y)),
                Some(done) => {
                    stroke(&mut canvas, done);
                    (x, y, y, y, y)
                }
                None => (x, y, y, y, y),
            });
        }
        if let Some(done) = column {
            stroke(&mut canvas, done);
        }
    }
    for row in 0..canvas.rows {
        for col in 0..canvas.cols {
            let cell = row * canvas.cols + col;
            let bits = canvas.bits[cell];
            if bits == 0 {
                continue;
            }
            let symbol = grid.symbol(bits);
            let (index, band) = canvas.owner[cell];
            let mut style = line_style(&lines[index]);
            if band {
                style = style.add_modifier(Modifier::DIM);
            }
            put(buf, plot.x + col as u16, plot.y + row as u16, symbol, style);
        }
    }

    // Points that stand alone, one mark each: a single dot would be lost.
    for line in lines.iter().filter(|line| line.scatter) {
        let mut spots: BTreeMap<(u16, u16), usize> = BTreeMap::new();
        for &point in &line.points {
            let Some((across, down)) = view.place(point) else {
                continue;
            };
            if !(-1e-9..=1.0 + 1e-9).contains(&across) || !(-0.5..=1.5).contains(&down) {
                continue;
            }
            let col = (across * (f64::from(plot.width) - 1.0)).round().max(0.0) as u16;
            let row = (dot_row(down) / grid.per_row() as i64) as u16;
            *spots
                .entry((col.min(plot.width - 1), row.min(plot.height - 1)))
                .or_default() += 1;
        }
        for ((col, row), count) in spots {
            let symbol = pile(line.marker.unwrap_or(mark), count);
            put(buf, plot.x + col, plot.y + row, symbol, line_style(line));
        }
    }

    // Markers go on last so that nothing cuts through them.
    let marked: Vec<&Line> = lines
        .iter()
        .filter(|l| l.marker.is_some() && !l.scatter)
        .collect();
    for (nth, line) in marked.iter().enumerate() {
        let track = Track::new(line, view, plot.width as usize, plot.height as usize);
        let Some(marker) = line.marker else { continue };
        for (col, y) in track.marker_cells(nth, marked.len()) {
            let row = (dot_row(track.down(y)) / grid.per_row() as i64) as u16;
            put(
                buf,
                plot.x + col as u16,
                plot.y + row,
                marker,
                line_style(line),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_set_of_blocks_has_its_own_character() {
        assert_eq!(sextant(0), ' ');
        assert_eq!(sextant(0b00_00_01), '\u{1fb00}');
        assert_eq!(sextant(0b00_00_11), '🬂');
        assert_eq!(sextant(0b00_11_00), '🬋');
        assert_eq!(sextant(0b11_00_00), '🬭');
        assert_eq!(sextant(0b01_01_01), '▌');
        assert_eq!(sextant(0b10_10_10), '▐');
        assert_eq!(sextant(0b11_11_10), '\u{1fb3b}');
        assert_eq!(sextant(0b11_11_11), '█');
        let all: std::collections::BTreeSet<char> = (0..64).map(sextant).collect();
        assert_eq!(all.len(), 64);
        for symbol in all {
            assert_eq!(
                unicode_width::UnicodeWidthChar::width(symbol),
                Some(1),
                "{symbol:?}"
            );
        }
    }

    #[test]
    fn dots_land_in_the_cell_and_place_they_belong() {
        // The four corners of a canvas two cells wide and two tall.
        for (grid, per_row, corners) in [
            (Grid::Braille, 4, ["⠁", "⠈", "⡀", "⢀"]),
            (Grid::Blocks, 3, ["🬀", "🬁", "🬏", "🬞"]),
        ] {
            let last = 2 * per_row as i64 - 1;
            for ((x, y), expected) in [(0, 0), (3, 0), (0, last), (3, last)]
                .into_iter()
                .zip(corners)
            {
                let mut canvas = Canvas::new(2, 2, grid);
                canvas.dot(x, y, (0, false));
                let cell = (y as usize / per_row) * 2 + x as usize / 2;
                assert_eq!(
                    grid.symbol(canvas.bits[cell]).to_string(),
                    expected,
                    "{grid:?} at {x},{y}"
                );
                assert_eq!(canvas.bits.iter().filter(|b| **b != 0).count(), 1);
            }
            // Outside the canvas nothing is drawn, and nothing panics.
            let mut canvas = Canvas::new(2, 2, grid);
            for (x, y) in [(-1, 0), (0, -1), (4, 0), (0, last + 1)] {
                canvas.dot(x, y, (0, false));
            }
            assert!(canvas.bits.iter().all(|b| *b == 0));
        }
    }

    #[test]
    fn a_segment_joins_its_ends_without_gaps() {
        let mut canvas = Canvas::new(4, 2, Grid::Blocks);
        canvas.segment((0, 0), (7, 5), (0, false));
        // Every column of points from left to right has something in it.
        for x in 0..8usize {
            let column = (0..6usize)
                .any(|y| canvas.bits[(y / 3) * 4 + x / 2] & Grid::Blocks.bit(x % 2, y % 3) != 0);
            assert!(column, "column {x} is empty");
        }
    }
}
