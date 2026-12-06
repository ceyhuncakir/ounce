//! Line charts drawn with braille characters, plus the small inline
//! graphics used in tables: sparklines, histogram bars and heatmaps.
//!
//! One braille character holds a 2×4 grid of dots, so a chart that is 60
//! cells wide and 12 tall has 120×48 points of resolution.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::Widget;

use crate::fmt;
use crate::style::width;

/// Colours given to the runs on a chart, in order.
pub const PALETTE: [Color; 8] = [
    Color::Cyan,
    Color::Magenta,
    Color::Yellow,
    Color::Green,
    Color::LightBlue,
    Color::LightRed,
    Color::LightGreen,
    Color::LightMagenta,
];

pub fn color(index: usize) -> Color {
    PALETTE[index % PALETTE.len()]
}

/// One line on a chart. Points must be ordered by `x`.
#[derive(Clone, Debug)]
pub struct Line {
    pub color: Color,
    /// Drawn dimmed and underneath the others: the raw data behind a
    /// smoothed line.
    pub faint: bool,
    pub points: Vec<(f64, f64)>,
}

/// What the horizontal axis counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XAxis {
    Step,
    /// Seconds since the start of the run.
    Time,
}

/// A line chart with labelled axes.
#[derive(Clone, Debug)]
pub struct Chart<'a> {
    pub lines: &'a [Line],
    pub x_axis: XAxis,
    pub log_y: bool,
}

/// Bit of each dot inside a braille cell, indexed by `[row][column]`.
const DOTS: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

struct Canvas {
    cols: usize,
    rows: usize,
    bits: Vec<u8>,
    /// Index of the line that last drew into each cell.
    owner: Vec<usize>,
}

impl Canvas {
    fn new(cols: usize, rows: usize) -> Canvas {
        Canvas {
            cols,
            rows,
            bits: vec![0; cols * rows],
            owner: vec![0; cols * rows],
        }
    }

    fn dot(&mut self, x: i64, y: i64, line: usize) {
        if x < 0 || y < 0 || x >= (self.cols * 2) as i64 || y >= (self.rows * 4) as i64 {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        let cell = (y / 4) * self.cols + x / 2;
        self.bits[cell] |= DOTS[y % 4][x % 2];
        self.owner[cell] = line;
    }

    fn segment(&mut self, (x0, y0): (i64, i64), (x1, y1): (i64, i64), line: usize) {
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

struct Frame {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl Chart<'_> {
    fn transform(&self, y: f64) -> Option<f64> {
        if self.log_y {
            (y.is_finite() && y > 0.0).then(|| y.log10())
        } else {
            y.is_finite().then_some(y)
        }
    }

    fn frame(&self) -> Option<Frame> {
        let mut bounds: Option<Frame> = None;
        for line in self.lines {
            for &(x, y) in &line.points {
                let Some(y) = self.transform(y) else { continue };
                if !x.is_finite() {
                    continue;
                }
                bounds = Some(match bounds {
                    None => Frame {
                        x0: x,
                        x1: x,
                        y0: y,
                        y1: y,
                    },
                    Some(f) => Frame {
                        x0: f.x0.min(x),
                        x1: f.x1.max(x),
                        y0: f.y0.min(y),
                        y1: f.y1.max(y),
                    },
                });
            }
        }
        let mut f = bounds?;
        if f.y1 > f.y0 {
            let pad = (f.y1 - f.y0) * 0.05;
            f.y0 -= pad;
            f.y1 += pad;
        } else {
            // A flat line sits in the middle of some room around it.
            let pad = if self.log_y {
                0.5
            } else if f.y0 == 0.0 {
                1.0
            } else {
                f.y0.abs() * 0.1
            };
            f.y0 -= pad;
            f.y1 += pad;
        }
        if f.x1 <= f.x0 {
            f.x0 -= 0.5;
            f.x1 += 0.5;
        }
        Some(f)
    }
}

impl Widget for &Chart<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width < 6 || area.height < 2 {
            return;
        }
        let axis_style = Style::default().fg(Color::DarkGray);
        let Some(frame) = self.frame() else {
            let has_points = self.lines.iter().any(|l| !l.points.is_empty());
            let message = if self.log_y && has_points {
                "no positive values"
            } else {
                "no data"
            };
            let x = area.x + area.width.saturating_sub(message.len() as u16) / 2;
            buf.set_stringn(
                x,
                area.y + area.height / 2,
                message,
                area.width as usize,
                axis_style,
            );
            return;
        };

        let with_x_axis = area.height >= 5;
        let plot_height = area.height - if with_x_axis { 2 } else { 0 };
        let y_ticks = y_ticks(frame.y0, frame.y1, plot_height, self.log_y);
        let label_width = y_ticks.iter().map(|(_, l)| width(l)).max().unwrap_or(0) as u16;
        // Labels, a space, the axis. Without room for that, just the axis.
        let gutter = if label_width + 2 + 8 <= area.width {
            label_width + 2
        } else {
            1
        };
        let plot = Rect::new(area.x + gutter, area.y, area.width - gutter, plot_height);
        let axis_x = plot.x - 1;

        // Vertical axis and its labels.
        for y in plot.y..plot.bottom() {
            put(buf, axis_x, y, '│', axis_style);
        }
        let y_scale = (plot.height as f64 - 1.0) / (frame.y1 - frame.y0);
        for (value, label) in &y_ticks {
            let row = ((frame.y1 - value) * y_scale).round();
            if row < 0.0 || row >= plot.height as f64 {
                continue;
            }
            let y = plot.y + row as u16;
            put(buf, axis_x, y, '┤', axis_style);
            if gutter > 1 {
                let x = axis_x - 1 - width(label) as u16;
                buf.set_string(x, y, label, axis_style);
            }
        }

        // Horizontal axis and its labels.
        if with_x_axis {
            let y = plot.bottom();
            put(buf, axis_x, y, '└', axis_style);
            for x in plot.x..plot.right() {
                put(buf, x, y, '─', axis_style);
            }
            let x_scale = (plot.width as f64 - 1.0) / (frame.x1 - frame.x0);
            let mut free_from = area.x;
            for (value, label) in x_ticks(frame.x0, frame.x1, plot.width, self.x_axis) {
                let col = ((value - frame.x0) * x_scale).round();
                if col < 0.0 || col >= plot.width as f64 {
                    continue;
                }
                let x = plot.x + col as u16;
                put(buf, x, y, '┬', axis_style);
                let w = width(&label) as u16;
                let start = x
                    .saturating_sub(w / 2)
                    .max(area.x)
                    .min(area.right().saturating_sub(w));
                if start >= free_from && start + w <= area.right() {
                    buf.set_string(start, y + 1, &label, axis_style);
                    free_from = start + w + 1;
                }
            }
        }

        // The lines themselves.
        let mut canvas = Canvas::new(plot.width as usize, plot.height as usize);
        let dots_x = (plot.width as f64 * 2.0 - 1.0) / (frame.x1 - frame.x0);
        let dots_y = (plot.height as f64 * 4.0 - 1.0) / (frame.y1 - frame.y0);
        let order = (0..self.lines.len())
            .filter(|&i| self.lines[i].faint)
            .chain((0..self.lines.len()).filter(|&i| !self.lines[i].faint));
        for index in order {
            // Collapse the points that share a dot column into one vertical
            // stroke, so a million points cost no more than a thousand.
            let mut column: Option<(i64, i64, i64, i64, i64)> = None; // x, first, last, min, max
            let mut previous: Option<(i64, i64)> = None;
            let mut stroke =
                |canvas: &mut Canvas, (x, first, last, min, max): (i64, i64, i64, i64, i64)| {
                    if let Some(from) = previous {
                        canvas.segment(from, (x, first), index);
                    }
                    canvas.segment((x, min), (x, max), index);
                    previous = Some((x, last));
                };
            for &(px, py) in &self.lines[index].points {
                let Some(ty) = self.transform(py) else {
                    continue;
                };
                if !px.is_finite() {
                    continue;
                }
                let x = ((px - frame.x0) * dots_x).round() as i64;
                let y = ((frame.y1 - ty) * dots_y).round() as i64;
                column = Some(match column {
                    Some((cx, first, _, min, max)) if cx == x => {
                        (cx, first, y, min.min(y), max.max(y))
                    }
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
                let line = &self.lines[canvas.owner[cell]];
                let mut style = Style::default().fg(line.color);
                if line.faint {
                    style = style.add_modifier(Modifier::DIM);
                }
                let symbol = char::from_u32(0x2800 + bits as u32).unwrap_or(' ');
                put(buf, plot.x + col as u16, plot.y + row as u16, symbol, style);
            }
        }
    }
}

fn put(buf: &mut Buffer, x: u16, y: u16, symbol: char, style: Style) {
    if let Some(cell) = buf.cell_mut((x, y)) {
        cell.set_char(symbol).set_style(style);
    }
}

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
        fmt::compact(v)
    } else if step < 1e-4 {
        fmt::num(v)
    } else {
        let decimals = (-step.log10().floor()).max(0.0) as usize;
        format!("{v:.decimals$}")
    }
}

/// Tick positions (in the chart's own space, which is log10 for a log axis)
/// and their labels.
fn y_ticks(y0: f64, y1: f64, rows: u16, log: bool) -> Vec<(f64, String)> {
    let max = (rows as usize).div_ceil(3).clamp(2, 8);
    if log {
        // Candidates at 1, 2 and 5 times each power of ten.
        let mut fine: Vec<(f64, String)> = Vec::new();
        let mut decades: Vec<(f64, String)> = Vec::new();
        for exponent in (y0.floor() as i64)..=(y1.ceil() as i64) {
            for mantissa in [1.0f64, 2.0, 5.0] {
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
        return ticks
            .into_iter()
            .map(|v| (v, fmt::num(10f64.powf(v))))
            .collect();
    }
    let (ticks, step) = linear_ticks(y0, y1, max);
    ticks
        .into_iter()
        .map(|v| (v, tick_label(v, step)))
        .collect()
}

fn x_ticks(x0: f64, x1: f64, cols: u16, axis: XAxis) -> Vec<(f64, String)> {
    let max = (cols as usize / 14).clamp(2, 8);
    match axis {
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

const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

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

/// The shape of a series in one line of text: `▇▅▃▂▁▁▁`.
pub fn sparkline(values: &[f64], width: usize) -> String {
    let buckets = buckets(values, width);
    let finite = buckets.iter().flatten();
    let (lo, hi) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(*v), hi.max(*v))
    });
    buckets
        .iter()
        .map(|bucket| match bucket {
            None => ' ',
            Some(_) if hi <= lo => BLOCKS[3],
            Some(v) => BLOCKS[(((v - lo) / (hi - lo)) * 7.0).round() as usize],
        })
        .collect()
}

/// Histogram counts as a row of bars. Empty bins are blank; any non-empty
/// bin shows at least the lowest bar.
pub fn bars(counts: &[f64]) -> String {
    let max = counts.iter().copied().fold(0.0, f64::max);
    counts
        .iter()
        .map(|&c| {
            if c <= 0.0 || max <= 0.0 {
                ' '
            } else {
                BLOCKS[((c / max) * 7.0).ceil().clamp(0.0, 7.0) as usize]
            }
        })
        .collect()
}

/// How a distribution changes over time: one column per snapshot, value
/// increasing upwards, darker where more of the values are.
///
/// `columns[i]` holds the counts of snapshot `i` from the lowest value bin
/// to the highest; every column must have `area.height` bins.
pub fn heatmap(columns: &[Vec<f64>], area: Rect, color: Color, buf: &mut Buffer) {
    const SHADES: [char; 4] = ['░', '▒', '▓', '█'];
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
            let level = ((count / max).sqrt() * 3.0).round().clamp(0.0, 3.0) as usize;
            let y = area.bottom() - 1 - bin as u16;
            put(buf, area.x + x, y, SHADES[level], style);
        }
    }
}

fn ansi_fg(color: Color) -> Option<String> {
    let code = match color {
        Color::Reset => return None,
        Color::Black => 30,
        Color::Red => 31,
        Color::Green => 32,
        Color::Yellow => 33,
        Color::Blue => 34,
        Color::Magenta => 35,
        Color::Cyan => 36,
        Color::Gray => 37,
        Color::DarkGray => 90,
        Color::LightRed => 91,
        Color::LightGreen => 92,
        Color::LightYellow => 93,
        Color::LightBlue => 94,
        Color::LightMagenta => 95,
        Color::LightCyan => 96,
        Color::White => 97,
        Color::Indexed(i) => return Some(format!("38;5;{i}")),
        Color::Rgb(r, g, b) => return Some(format!("38;2;{r};{g};{b}")),
    };
    Some(code.to_string())
}

/// Turn a rendered buffer into lines of text for a plain terminal, with
/// colour escapes when `color` is set and without trailing blanks.
pub fn buffer_to_text(buf: &Buffer, color: bool) -> String {
    let area = *buf.area();
    let mut out = String::new();
    for y in area.y..area.bottom() {
        let mut line = String::new();
        let mut current: Option<String> = None;
        let mut blanks = String::new();
        for x in area.x..area.right() {
            let Some(cell) = buf.cell((x, y)) else {
                continue;
            };
            let symbol = cell.symbol();
            if symbol.trim().is_empty() {
                blanks.push_str(if symbol.is_empty() { " " } else { symbol });
                continue;
            }
            line.push_str(&blanks);
            blanks.clear();
            if color {
                let mut codes: Vec<String> = Vec::new();
                if cell.modifier.contains(Modifier::BOLD) {
                    codes.push("1".into());
                }
                if cell.modifier.contains(Modifier::DIM) {
                    codes.push("2".into());
                }
                codes.extend(ansi_fg(cell.fg));
                let sgr = (!codes.is_empty()).then(|| codes.join(";"));
                if sgr != current {
                    if current.is_some() {
                        line.push_str("\x1b[0m");
                    }
                    if let Some(sgr) = &sgr {
                        line.push_str(&format!("\x1b[{sgr}m"));
                    }
                    current = sgr;
                }
            }
            line.push_str(symbol);
        }
        if current.is_some() {
            line.push_str("\x1b[0m");
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// Render a chart to text, for commands that print and exit.
pub fn chart_to_text(chart: &Chart<'_>, width: u16, height: u16, color: bool) -> String {
    let area = Rect::new(0, 0, width, height);
    let mut buf = Buffer::empty(area);
    chart.render(area, &mut buf);
    buffer_to_text(&buf, color)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(points: Vec<(f64, f64)>) -> Line {
        Line {
            color: Color::Cyan,
            faint: false,
            points,
        }
    }

    fn render(lines: &[Line], width: u16, height: u16, log_y: bool, x_axis: XAxis) -> Vec<String> {
        let chart = Chart {
            lines,
            x_axis,
            log_y,
        };
        chart_to_text(&chart, width, height, false)
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn is_braille(c: char) -> bool {
        ('\u{2801}'..='\u{28ff}').contains(&c)
    }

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
        assert_eq!(tick_label(0.00004, 0.00002), "4e-5");
    }

    #[test]
    fn a_rising_line_goes_from_bottom_left_to_top_right() {
        let points: Vec<(f64, f64)> = (0..=100).map(|i| (i as f64, i as f64)).collect();
        let rows = render(&[line(points)], 40, 12, false, XAxis::Step);
        assert_eq!(rows.len(), 12);
        let plot: Vec<&String> = rows[..10].iter().collect();
        let first_col = |row: &str| row.chars().position(is_braille);
        let last_col = |row: &str| {
            row.chars()
                .collect::<Vec<_>>()
                .iter()
                .rposition(|c| is_braille(*c))
        };
        // The top row holds the right end of the line, the bottom row the left.
        let top = first_col(plot[0]).expect("top row has the end of the line");
        let bottom = last_col(plot[9]).expect("bottom row has the start of the line");
        assert!(top > bottom, "top starts at {top}, bottom ends at {bottom}");
        // Every row of the plot is crossed.
        assert!(plot.iter().all(|r| r.chars().any(is_braille)), "{rows:#?}");
        // Axes and labels.
        assert!(
            rows[10].contains('└') && rows[10].contains('┬'),
            "{}",
            rows[10]
        );
        assert!(
            rows[11].contains('0') && rows[11].contains("50"),
            "{}",
            rows[11]
        );
        assert!(rows.iter().any(|r| r.contains("100 ┤")), "{rows:#?}");
        assert!(rows.iter().all(|r| !r.ends_with(' ')));
    }

    #[test]
    fn flat_single_point_and_empty_series_render_without_panicking() {
        let flat = render(
            &[line(vec![(0.0, 0.5), (10.0, 0.5)])],
            30,
            8,
            false,
            XAxis::Step,
        );
        let with_dots: Vec<usize> = flat
            .iter()
            .enumerate()
            .filter(|(_, r)| r.chars().any(is_braille))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            with_dots.len(),
            1,
            "a flat line occupies one row: {flat:#?}"
        );
        assert!(
            (1..5).contains(&with_dots[0]),
            "and sits away from the edges"
        );

        let single = render(&[line(vec![(5.0, 2.0)])], 30, 8, false, XAxis::Step);
        assert_eq!(
            single
                .iter()
                .flat_map(|r| r.chars())
                .filter(|c| is_braille(*c))
                .count(),
            1
        );

        let empty = render(&[line(vec![])], 30, 8, false, XAxis::Step);
        assert!(empty.iter().any(|r| r.contains("no data")));
        let nans = render(
            &[line(vec![(0.0, f64::NAN), (1.0, f64::INFINITY)])],
            30,
            8,
            false,
            XAxis::Step,
        );
        assert!(nans.iter().any(|r| r.contains("no data")));
        let negative = render(
            &[line(vec![(0.0, -1.0), (1.0, 0.0)])],
            30,
            8,
            true,
            XAxis::Step,
        );
        assert!(negative.iter().any(|r| r.contains("no positive values")));

        // Too small to draw anything: nothing, and no panic.
        for (w, h) in [(0, 0), (3, 1), (5, 5), (8, 2), (200, 3)] {
            render(
                &[line(vec![(0.0, 1.0), (1.0, 2.0)])],
                w,
                h,
                false,
                XAxis::Step,
            );
        }
    }

    #[test]
    fn non_finite_points_are_skipped_and_do_not_distort_the_scale() {
        let points = vec![
            (0.0, 1.0),
            (1.0, f64::NAN),
            (2.0, f64::INFINITY),
            (3.0, 2.0),
        ];
        let rows = render(&[line(points)], 40, 10, false, XAxis::Step);
        assert!(rows.iter().any(|r| r.contains("2.0 ┤")), "{rows:#?}");
        assert!(
            rows.iter()
                .all(|r| !r.contains("inf") && !r.contains("nan"))
        );
    }

    #[test]
    fn a_log_axis_labels_powers_of_ten() {
        let points: Vec<(f64, f64)> = (0..=60)
            .map(|i| (i as f64, 10f64.powf(-(i as f64) / 10.0)))
            .collect();
        let rows = render(&[line(points)], 50, 16, true, XAxis::Step);
        let labels: String = rows.join("\n");
        for label in ["1 ┤", "0.01 ┤", "0.0001 ┤", "1e-6 ┤"] {
            assert!(labels.contains(label), "missing {label} in\n{labels}");
        }
        // Over a short range the in-between values are labelled too.
        let narrow: Vec<(f64, f64)> = (0..=40)
            .map(|i| (i as f64, 0.03 * 1.12f64.powi(i)))
            .collect();
        let labels = render(&[line(narrow)], 50, 22, true, XAxis::Step).join("\n");
        for label in ["0.05 ┤", "0.1 ┤", "0.2 ┤", "0.5 ┤", "1 ┤", "2 ┤"] {
            assert!(labels.contains(label), "missing {label} in\n{labels}");
        }
        // And a range within one factor of two still gets labels.
        let tiny: Vec<(f64, f64)> = (0..=10)
            .map(|i| (i as f64, 3.0 + i as f64 * 0.05))
            .collect();
        let labels = render(&[line(tiny)], 50, 12, true, XAxis::Step).join("\n");
        assert!(labels.matches('┤').count() >= 2, "{labels}");
    }

    #[test]
    fn a_time_axis_uses_clock_friendly_ticks() {
        let points: Vec<(f64, f64)> = (0..=7200)
            .step_by(60)
            .map(|s| (s as f64, s as f64))
            .collect();
        let rows = render(&[line(points)], 70, 10, false, XAxis::Time);
        let labels = rows.last().unwrap();
        assert!(
            labels.contains("30m") && labels.contains("1h") && labels.contains("2h"),
            "{labels}"
        );
        let short: Vec<(f64, f64)> = (0..=10).map(|i| (i as f64 / 10.0, i as f64)).collect();
        let rows = render(&[line(short)], 70, 10, false, XAxis::Time);
        assert!(
            rows.last().unwrap().contains("0.5s"),
            "{}",
            rows.last().unwrap()
        );
    }

    #[test]
    fn a_million_points_render_quickly_and_fill_the_envelope() {
        let points: Vec<(f64, f64)> = (0..1_000_000)
            .map(|i| (i as f64, if i % 2 == 0 { 0.0 } else { 1.0 }))
            .collect();
        let started = std::time::Instant::now();
        let rows = render(&[line(points)], 60, 12, false, XAxis::Step);
        assert!(
            started.elapsed().as_secs_f64() < 2.0,
            "took {:?}",
            started.elapsed()
        );
        // An oscillation denser than the screen fills the band it covers.
        let full = rows[..10].iter().filter(|r| r.contains('⣿')).count();
        assert!(full >= 8, "{rows:#?}");
    }

    #[test]
    fn later_lines_win_cells_and_faint_lines_stay_underneath() {
        let lines = [
            Line {
                color: Color::Cyan,
                faint: false,
                points: vec![(0.0, 0.0), (10.0, 0.0)],
            },
            Line {
                color: Color::Red,
                faint: true,
                points: vec![(0.0, 0.0), (10.0, 0.0)],
            },
        ];
        let chart = Chart {
            lines: &lines,
            x_axis: XAxis::Step,
            log_y: false,
        };
        let text = chart_to_text(&chart, 30, 8, true);
        assert!(
            text.contains("\x1b[36m"),
            "the solid line is on top: {text:?}"
        );
        assert!(
            !text.contains("\x1b[2;31m"),
            "the faint copy is fully covered"
        );
    }

    #[test]
    fn sparklines_and_bars() {
        assert_eq!(
            sparkline(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 8),
            "▁▂▃▄▅▆▇█"
        );
        assert_eq!(sparkline(&[5.0, 5.0, 5.0], 3), "▄▄▄");
        assert_eq!(sparkline(&[], 10), "");
        assert_eq!(sparkline(&[1.0, 2.0], 10).chars().count(), 2);
        assert_eq!(sparkline(&[0.0, f64::NAN, 1.0], 3), "▁ █");
        let many: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        let s = sparkline(&many, 20);
        assert_eq!(s.chars().count(), 20);
        assert!(s.starts_with('▁') && s.ends_with('█'));

        assert_eq!(bars(&[0.0, 1.0, 50.0, 100.0]), " ▂▅█");
        assert_eq!(bars(&[0.0, 0.0]), "  ");
        assert_eq!(bars(&[]), "");
    }

    #[test]
    fn heatmaps_put_low_values_at_the_bottom() {
        let area = Rect::new(0, 0, 4, 3);
        let mut buf = Buffer::empty(area);
        // Two snapshots: mass at the bottom, then mass at the top with a
        // thin tail (1% of the peak) below it.
        heatmap(
            &[vec![9.0, 0.0, 0.0], vec![0.0, 0.09, 9.0]],
            area,
            Color::Cyan,
            &mut buf,
        );
        let text = buffer_to_text(&buf, false);
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows, ["  ██", "  ░░", "██"]);
        // A quarter of the peak already reads as half shade: tails stay visible.
        let mut buf = Buffer::empty(area);
        heatmap(&[vec![9.0, 2.25, 0.0]], area, Color::Cyan, &mut buf);
        assert_eq!(buffer_to_text(&buf, false).lines().nth(1), Some("▓▓▓▓"));
        heatmap(&[], area, Color::Cyan, &mut buf);
    }

    #[test]
    fn buffer_text_trims_blanks_and_groups_colour_runs() {
        let area = Rect::new(0, 0, 6, 2);
        let mut buf = Buffer::empty(area);
        buf.set_string(1, 0, "ab", Style::default().fg(Color::Red));
        buf.set_string(3, 0, "c", Style::default().fg(Color::Red));
        assert_eq!(buffer_to_text(&buf, false), " abc\n\n");
        assert_eq!(buffer_to_text(&buf, true), " \x1b[31mabc\x1b[0m\n\n");
    }
}
