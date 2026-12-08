//! Charts drawn with characters.
//!
//! A [`Chart`] is a line chart with labelled axes. Its curves come in four
//! styles (see [`Look`]): solid blocks, strokes of box-drawing characters,
//! braille dots, or plain ASCII. The small graphics used inside tables —
//! sparklines, histogram bars, heatmaps — are in the `small` module.

mod curve;
mod pixels;
mod small;
mod ticks;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::Widget;

pub use self::small::{bars, heatmap, sparkline};
pub use self::ticks::linear_ticks;
use crate::glyphs::Look;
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
#[must_use]
pub struct Line {
    pub color: Color,
    /// Drawn dimmed and underneath the others: the raw data behind a
    /// smoothed line. Only the `blocks` and `braille` styles show it.
    pub faint: bool,
    /// Drawn on the line at intervals, to tell lines apart where there is
    /// no colour.
    pub marker: Option<char>,
    pub points: Vec<(f64, f64)>,
    /// A range around the line, as `(x, low, high)` ordered by `x`: where
    /// the runs behind a mean lie. Drawn as a haze behind the line.
    pub band: Vec<(f64, f64, f64)>,
    /// Draw the points one by one instead of joining them: for points in
    /// no particular order, such as one per run.
    pub scatter: bool,
}

impl Line {
    pub fn new(color: Color, points: Vec<(f64, f64)>) -> Self {
        Self {
            color,
            faint: false,
            marker: None,
            points,
            band: Vec::new(),
            scatter: false,
        }
    }

    pub fn scattered(mut self) -> Self {
        self.scatter = true;
        self
    }

    pub fn with_band(mut self, band: Vec<(f64, f64, f64)>) -> Self {
        self.band = band;
        self
    }

    pub fn faint(mut self) -> Self {
        self.faint = true;
        self
    }

    pub fn marked(mut self, marker: Option<char>) -> Self {
        self.marker = marker;
        self
    }
}

/// What the horizontal axis counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XAxis {
    Step,
    /// Seconds since the start of the run.
    Time,
    /// Plain numbers: another metric, or a setting of the runs.
    Value,
}

/// A line chart with labelled axes.
#[derive(Clone, Debug)]
pub struct Chart<'a> {
    pub lines: &'a [Line],
    pub x_axis: XAxis,
    pub log_y: bool,
    pub log_x: bool,
    pub look: Look,
    /// Draw faint guide lines across the chart at the labelled values. They
    /// need colour to stay in the background, and the ASCII style, whose
    /// curves are made of the same dashes, never draws them.
    pub grid: bool,
    /// Show this stretch of the horizontal axis rather than all the data.
    pub x_range: Option<(f64, f64)>,
    /// When the horizontal axis stands for categories at 0, 1, 2 ...: their
    /// names.
    pub x_names: &'a [String],
    /// A place on the horizontal axis to mark with a vertical line.
    pub cursor: Option<f64>,
    /// What the horizontal axis is of, such as `step`. Written on the row
    /// of its numbers: before the first of them, like the heading of a row,
    /// or, where it is too long for that, after the last if there is room.
    /// Empty for none.
    pub x_label: &'a str,
    /// Give `x_label` a row of its own under the numbers, in the middle,
    /// where it always fits: for a chart with rows to spare.
    pub x_label_apart: bool,
    /// What the vertical axis is of. Written down the side of the chart, a
    /// character to a row, where the chart is tall enough for all of it.
    /// Empty for none.
    pub y_label: &'a str,
}

impl<'a> Chart<'a> {
    /// A chart of `lines` against the step, with everything else as plain
    /// as it gets.
    pub fn new(lines: &'a [Line], look: Look) -> Self {
        Chart {
            lines,
            x_axis: XAxis::Step,
            log_y: false,
            log_x: false,
            look,
            grid: false,
            x_range: None,
            x_names: &[],
            cursor: None,
            x_label: "",
            x_label_apart: false,
            y_label: "",
        }
    }
}

/// The smallest and largest finite `x` among the points of `lines`.
pub fn x_extent(lines: &[Line]) -> Option<(f64, f64)> {
    let xs = lines.iter().flat_map(|line| {
        line.points
            .iter()
            .map(|p| p.0)
            .chain(line.band.iter().map(|b| b.0))
    });
    let (lo, hi) = xs
        .filter(|x| x.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        });
    (lo <= hi).then_some((lo, hi))
}

/// The ranges a chart shows, and how values map onto its area.
struct View {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    log_x: bool,
    log_y: bool,
}

fn scaled(value: f64, log: bool) -> Option<f64> {
    if log {
        (value.is_finite() && value > 0.0).then(|| value.log10())
    } else {
        value.is_finite().then_some(value)
    }
}

impl View {
    /// A value on the vertical axis, in the chart's own space.
    fn scale(&self, y: f64) -> Option<f64> {
        scaled(y, self.log_y)
    }

    /// How far across a value on the horizontal axis lies: 0 at the left
    /// edge, 1 at the right.
    fn across(&self, x: f64) -> Option<f64> {
        scaled(x, self.log_x).map(|x| (x - self.x0) / (self.x1 - self.x0))
    }

    /// Where a point falls: across from 0 at the left edge to 1 at the
    /// right, and down from 0 at the top edge to 1 at the bottom.
    fn place(&self, (x, y): (f64, f64)) -> Option<(f64, f64)> {
        let y = self.scale(y)?;
        Some((self.across(x)?, (self.y1 - y) / (self.y1 - self.y0)))
    }
}

impl Chart<'_> {
    /// The ranges to show on a plot `rows` high, and the labels of its
    /// vertical axis. `None` when there is nothing to draw.
    fn view(&self, rows: u16) -> Option<(View, Vec<(u16, String)>)> {
        let mut view = View {
            x0: f64::INFINITY,
            x1: f64::NEG_INFINITY,
            y0: f64::INFINITY,
            y1: f64::NEG_INFINITY,
            log_x: self.log_x,
            log_y: self.log_y,
        };
        // A stretch asked for outright is shown as asked; the vertical axis
        // then fits what lies inside it.
        let pinned = self.x_range.and_then(|(from, to)| {
            let (from, to) = (scaled(from, self.log_x)?, scaled(to, self.log_x)?);
            (from < to).then_some((from, to))
        });
        // A faint line that will not be drawn should not stretch the axes.
        let drawn = self
            .lines
            .iter()
            .filter(|line| !line.faint || self.look.is_fine());
        for line in drawn {
            let edges = line
                .band
                .iter()
                .flat_map(|&(x, low, high)| [(x, low), (x, high)]);
            for (x, y) in line.points.iter().copied().chain(edges) {
                let (Some(x), Some(y)) = (scaled(x, self.log_x), view.scale(y)) else {
                    continue;
                };
                if pinned.is_some_and(|(from, to)| x < from || x > to) {
                    continue;
                }
                view.x0 = view.x0.min(x);
                view.x1 = view.x1.max(x);
                view.y0 = view.y0.min(y);
                view.y1 = view.y1.max(y);
            }
        }
        if view.x0 > view.x1 {
            return None;
        }
        if let Some((from, to)) = pinned {
            (view.x0, view.x1) = (from, to);
        } else if !self.x_names.is_empty() {
            // Categories: room on either side of the first and the last.
            view.x0 = view.x0.min(0.0) - 0.5;
            view.x1 = view.x1.max(self.x_names.len() as f64 - 1.0) + 0.5;
        }
        let scale = ticks::vertical(view.y0, view.y1, rows, self.log_y);
        view.y0 = scale.bottom;
        view.y1 = scale.top;
        if view.x1 <= view.x0 {
            view.x0 -= 0.5;
            view.x1 += 0.5;
        }
        Some((view, scale.ticks))
    }
}

impl Widget for &Chart<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width < 6 || area.height < 2 {
            return;
        }
        let glyphs = self.look.glyphs();
        let axis_style = Style::default().fg(Color::DarkGray);
        let with_x_axis = area.height >= 5;
        let x_label_width = width(self.x_label) as u16;
        // A row of its own for what the horizontal axis is of, if asked for
        // and the chart can spare it.
        let apart = self.x_label_apart && x_label_width > 0 && area.height >= 8;
        let plot_height = area.height
            - match (with_x_axis, apart) {
                (false, _) => 0,
                (true, false) => 2,
                (true, true) => 3,
            };
        let Some((view, y_ticks)) = self.view(plot_height) else {
            let has_points = self.lines.iter().any(|l| !l.points.is_empty());
            let message = if self.x_range.is_some() {
                "nothing in this stretch"
            } else if has_points && (self.log_y || self.log_x) {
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

        let label_width = y_ticks.iter().map(|(_, l)| width(l)).max().unwrap_or(0) as u16;
        // What the axis is of goes down the side, a character to a row, if
        // the chart is tall and wide enough for the whole of it and every
        // character of it takes one cell.
        let down: Vec<char> = self.y_label.chars().collect();
        let side = if !down.is_empty()
            && down.len() <= plot_height as usize
            && width(self.y_label) == down.len()
            && label_width + 4 + 8 <= area.width
        {
            2
        } else {
            0
        };
        // A short name for the horizontal axis stands before its numbers,
        // under these labels, and is given the room for that.
        let heading = if with_x_axis && !apart && (1..=6).contains(&x_label_width) {
            x_label_width + 2
        } else {
            0
        };
        // Labels, a space, the axis. Without room for that, just the axis.
        let gutter = if label_width + 2 + 8 <= area.width {
            (label_width + 2 + side).max(heading.min(area.width.saturating_sub(8)))
        } else {
            1
        };
        let plot = Rect::new(area.x + gutter, area.y, area.width - gutter, plot_height);
        let axis_x = plot.x - 1;
        if side > 0 {
            let top = plot.y + (plot_height - down.len() as u16) / 2;
            for (row, character) in down.iter().enumerate() {
                put(buf, area.x, top + row as u16, *character, axis_style);
            }
        }

        // Vertical axis, its labels, and the guide line of each.
        for y in plot.y..plot.bottom() {
            put(buf, axis_x, y, glyphs.axis_v, axis_style);
        }
        for (row, label) in &y_ticks {
            let y = plot.y + row;
            put(buf, axis_x, y, glyphs.tick_y, axis_style);
            if gutter > 1 {
                let x = axis_x - 1 - width(label) as u16;
                buf.set_string(x, y, label, axis_style);
            }
            if let (true, Some(guide)) = (self.grid, glyphs.grid) {
                let style = axis_style.add_modifier(Modifier::DIM);
                for x in plot.x..plot.right() {
                    put(buf, x, y, guide, style);
                }
            }
        }

        // Horizontal axis and its labels.
        if with_x_axis {
            let y = plot.bottom();
            put(buf, axis_x, y, glyphs.origin, axis_style);
            for x in plot.x..plot.right() {
                put(buf, x, y, glyphs.axis_h, axis_style);
            }
            let x_scale = (f64::from(plot.width) - 1.0) / (view.x1 - view.x0);
            let mut free_from = area.x;
            // Where the first of the numbers begins.
            let mut numbers_from = area.right();
            let labels = ticks::horizontal(
                view.x0,
                view.x1,
                plot.width,
                self.x_axis,
                self.log_x,
                self.x_names,
            );
            for (value, label) in labels {
                let col = ((value - view.x0) * x_scale).round();
                if col < 0.0 || col >= f64::from(plot.width) {
                    continue;
                }
                let x = plot.x + col as u16;
                put(buf, x, y, glyphs.tick_x, axis_style);
                let w = width(&label) as u16;
                let start = x
                    .saturating_sub(w / 2)
                    .max(area.x)
                    .min(area.right().saturating_sub(w));
                if start >= free_from && start + w <= area.right() {
                    buf.set_string(start, y + 1, &label, axis_style);
                    free_from = start + w + 1;
                    numbers_from = numbers_from.min(start);
                }
            }
            // What the axis is of, where the numbers leave room for it:
            // before the first of them, like the heading of a row, or else
            // after the last. No number gives way to it.
            let w = x_label_width;
            if apart {
                let start = plot.x + plot.width.saturating_sub(w) / 2;
                buf.set_stringn(
                    start.max(area.x),
                    y + 2,
                    self.x_label,
                    area.width as usize,
                    axis_style,
                );
            } else if w > 0 {
                let after = area.right().saturating_sub(w);
                if area.x + w < numbers_from {
                    buf.set_string(area.x, y + 1, self.x_label, axis_style);
                } else if after > free_from {
                    buf.set_string(after, y + 1, self.x_label, axis_style);
                }
            }
        }

        // The cursor: a dotted line from top to bottom, behind the curves.
        if let Some(across) = self.cursor.and_then(|x| view.across(x))
            && (0.0..=1.0).contains(&across)
        {
            let x = plot.x + (across * (f64::from(plot.width) - 1.0)).round() as u16;
            for y in plot.y..plot.bottom() {
                put(buf, x, y, glyphs.whisker, axis_style);
            }
        }

        match self.look {
            Look::Blocks | Look::Braille => {
                let grid = if self.look == Look::Blocks {
                    pixels::Grid::Blocks
                } else {
                    pixels::Grid::Braille
                };
                pixels::draw(self.lines, &view, plot, grid, glyphs.markers[0], buf);
            }
            Look::Line | Look::Ascii => curve::draw(self.lines, &view, plot, self.look, buf),
        }
    }
}

/// Draw one character, replacing whatever the cell held: the style of what
/// was underneath (a dim guide line, say) must not leak into it.
fn put(buf: &mut Buffer, x: u16, y: u16, symbol: char, style: Style) {
    if let Some(cell) = buf.cell_mut((x, y)) {
        cell.modifier = Modifier::empty();
        cell.set_char(symbol).set_style(style);
    }
}

/// What to draw where `count` points fall on one spot: the mark for one,
/// their number for a few, a plus beyond nine. Three runs that ended in the
/// same place should not look like one.
fn pile(mark: char, count: usize) -> char {
    match count {
        0 | 1 => mark,
        2..=9 => char::from_digit(count as u32, 10).unwrap_or('+'),
        _ => '+',
    }
}

/// The style a line's own characters are drawn in.
fn line_style(line: &Line) -> Style {
    let style = Style::default().fg(line.color);
    if line.faint {
        style.add_modifier(Modifier::DIM)
    } else {
        style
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
mod tests;
