//! Charts drawn with characters.
//!
//! A [`Chart`] is a line chart with labelled axes. Its curves come in four
//! styles (see [`Look`]): solid blocks, strokes of box-drawing characters,
//! braille dots, or plain ASCII. The small graphics used inside tables —
//! sparklines, histogram bars, heatmaps — are in [`small`].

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
pub struct Line {
    pub color: Color,
    /// Drawn dimmed and underneath the others: the raw data behind a
    /// smoothed line. Only the `blocks` and `braille` styles show it.
    pub faint: bool,
    /// Drawn on the line at intervals, to tell lines apart where there is
    /// no colour.
    pub marker: Option<char>,
    pub points: Vec<(f64, f64)>,
}

impl Line {
    pub fn new(color: Color, points: Vec<(f64, f64)>) -> Line {
        Line {
            color,
            faint: false,
            marker: None,
            points,
        }
    }

    pub fn faint(mut self) -> Line {
        self.faint = true;
        self
    }

    pub fn marked(mut self, marker: Option<char>) -> Line {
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
}

/// A line chart with labelled axes.
#[derive(Clone, Debug)]
pub struct Chart<'a> {
    pub lines: &'a [Line],
    pub x_axis: XAxis,
    pub log_y: bool,
    pub look: Look,
    /// Draw faint guide lines across the chart at the labelled values. They
    /// need colour to stay in the background, and the ASCII style, whose
    /// curves are made of the same dashes, never draws them.
    pub grid: bool,
}

/// The ranges a chart shows, and how values map onto its area.
struct View {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    log_y: bool,
}

impl View {
    /// A value on the vertical axis, in the chart's own space.
    fn scale(&self, y: f64) -> Option<f64> {
        if self.log_y {
            (y.is_finite() && y > 0.0).then(|| y.log10())
        } else {
            y.is_finite().then_some(y)
        }
    }

    /// Where a point falls: across from 0 at the left edge to 1 at the
    /// right, and down from 0 at the top edge to 1 at the bottom.
    fn place(&self, (x, y): (f64, f64)) -> Option<(f64, f64)> {
        let y = self.scale(y)?;
        x.is_finite().then(|| {
            (
                (x - self.x0) / (self.x1 - self.x0),
                (self.y1 - y) / (self.y1 - self.y0),
            )
        })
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
            log_y: self.log_y,
        };
        // A faint line that will not be drawn should not stretch the axes.
        let drawn = self
            .lines
            .iter()
            .filter(|line| !line.faint || self.look.is_fine());
        for line in drawn {
            for &(x, y) in &line.points {
                let Some(y) = view.scale(y) else { continue };
                if !x.is_finite() {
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
        let plot_height = area.height - if with_x_axis { 2 } else { 0 };
        let Some((view, y_ticks)) = self.view(plot_height) else {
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

        let label_width = y_ticks.iter().map(|(_, l)| width(l)).max().unwrap_or(0) as u16;
        // Labels, a space, the axis. Without room for that, just the axis.
        let gutter = if label_width + 2 + 8 <= area.width {
            label_width + 2
        } else {
            1
        };
        let plot = Rect::new(area.x + gutter, area.y, area.width - gutter, plot_height);
        let axis_x = plot.x - 1;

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
            let x_scale = (plot.width as f64 - 1.0) / (view.x1 - view.x0);
            let mut free_from = area.x;
            for (value, label) in ticks::horizontal(view.x0, view.x1, plot.width, self.x_axis) {
                let col = ((value - view.x0) * x_scale).round();
                if col < 0.0 || col >= plot.width as f64 {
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
                }
            }
        }

        match self.look {
            Look::Blocks => pixels::draw(self.lines, &view, plot, pixels::Grid::Blocks, buf),
            Look::Braille => pixels::draw(self.lines, &view, plot, pixels::Grid::Braille, buf),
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
