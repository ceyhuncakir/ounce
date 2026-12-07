//! Colour and plain-text tables for the non-interactive commands.

use unicode_width::UnicodeWidthStr;

/// How a piece of text should look. Rendered as ANSI escapes when colour is
/// on, and as the bare text when it is off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Paint {
    /// ANSI foreground code (30-37, 90-97), if any.
    fg: Option<u8>,
    bold: bool,
    dim: bool,
}

impl Paint {
    pub const PLAIN: Paint = Paint::new(None);
    pub const RED: Paint = Paint::new(Some(31));
    pub const GREEN: Paint = Paint::new(Some(32));
    pub const YELLOW: Paint = Paint::new(Some(33));
    pub const BLUE: Paint = Paint::new(Some(34));
    pub const MAGENTA: Paint = Paint::new(Some(35));
    pub const CYAN: Paint = Paint::new(Some(36));
    pub const DIM: Paint = Paint {
        fg: None,
        bold: false,
        dim: true,
    };
    pub const BOLD: Paint = Paint {
        fg: None,
        bold: true,
        dim: false,
    };

    const fn new(fg: Option<u8>) -> Paint {
        Paint {
            fg,
            bold: false,
            dim: false,
        }
    }

    pub const fn bold(mut self) -> Paint {
        self.bold = true;
        self
    }

    pub const fn dim(mut self) -> Paint {
        self.dim = true;
        self
    }

    /// A foreground colour by raw ANSI code.
    pub const fn code(code: u8) -> Paint {
        Paint::new(Some(code))
    }

    fn sgr(self) -> Option<String> {
        let mut codes: Vec<String> = Vec::new();
        if self.bold {
            codes.push("1".into());
        }
        if self.dim {
            codes.push("2".into());
        }
        if let Some(fg) = self.fg {
            codes.push(fg.to_string());
        }
        (!codes.is_empty()).then(|| codes.join(";"))
    }
}

/// Whether output may carry colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Style {
    pub color: bool,
}

impl Style {
    pub fn paint(&self, text: &str, paint: Paint) -> String {
        match (self.color, paint.sgr()) {
            (true, Some(sgr)) if !text.is_empty() => format!("\x1b[{sgr}m{text}\x1b[0m"),
            _ => text.to_owned(),
        }
    }

    pub fn dim(&self, text: &str) -> String {
        self.paint(text, Paint::DIM)
    }

    pub fn bold(&self, text: &str) -> String {
        self.paint(text, Paint::BOLD)
    }
}

/// Display width of text in terminal cells.
pub fn width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Cut text to at most `max` cells, marking the cut with `mark`.
pub fn truncate_with(text: &str, max: usize, mark: char) -> String {
    if width(text) <= max {
        return text.to_owned();
    }
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = unicode_width::UnicodeWidthChar::width(c).unwrap_or(0);
        if used + w > max - 1 {
            break;
        }
        out.push(c);
        used += w;
    }
    out.push(mark);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
}

#[derive(Clone, Debug)]
pub struct Cell {
    pub text: String,
    pub paint: Paint,
}

impl Cell {
    pub fn new(text: impl Into<String>) -> Cell {
        Cell {
            text: text.into(),
            paint: Paint::PLAIN,
        }
    }

    pub fn painted(text: impl Into<String>, paint: Paint) -> Cell {
        Cell {
            text: text.into(),
            paint,
        }
    }
}

impl<T: Into<String>> From<T> for Cell {
    fn from(text: T) -> Cell {
        Cell::new(text)
    }
}

/// One column of a table, built before the table is laid out so that
/// optional columns can be dropped when the terminal is too narrow.
#[derive(Clone, Debug)]
pub struct Column {
    pub header: String,
    pub align: Align,
    pub cells: Vec<Cell>,
}

impl Column {
    pub fn new(header: impl Into<String>, align: Align, cells: Vec<Cell>) -> Column {
        Column {
            header: header.into(),
            align,
            cells,
        }
    }

    /// Cells this column needs, not counting the gap to its neighbour.
    pub fn width(&self) -> usize {
        self.cells
            .iter()
            .map(|c| width(&c.text))
            .chain([width(&self.header)])
            .max()
            .unwrap_or(0)
    }
}

/// A table with a header row, columns sized to their contents.
#[derive(Clone, Debug, Default)]
pub struct Table {
    headers: Vec<String>,
    aligns: Vec<Align>,
    rows: Vec<Vec<Cell>>,
}

impl Table {
    pub fn new() -> Table {
        Table::default()
    }

    pub fn column(mut self, header: impl Into<String>, align: Align) -> Table {
        self.headers.push(header.into());
        self.aligns.push(align);
        self
    }

    pub fn add_column(&mut self, header: impl Into<String>, align: Align) {
        self.headers.push(header.into());
        self.aligns.push(align);
    }

    pub fn row(&mut self, cells: Vec<Cell>) {
        debug_assert_eq!(cells.len(), self.headers.len());
        self.rows.push(cells);
    }

    /// Build a table from whole columns; every column must have one cell
    /// per row.
    pub fn from_columns(columns: Vec<Column>) -> Table {
        let rows = columns.iter().map(|c| c.cells.len()).max().unwrap_or(0);
        let mut table = Table::new();
        let mut cells: Vec<std::vec::IntoIter<Cell>> = Vec::with_capacity(columns.len());
        for column in columns {
            table.add_column(column.header, column.align);
            cells.push(column.cells.into_iter());
        }
        for _ in 0..rows {
            table.rows.push(
                cells
                    .iter_mut()
                    .map(|c| c.next().unwrap_or_else(|| Cell::new("")))
                    .collect(),
            );
        }
        table
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Render with two spaces between columns and no trailing whitespace.
    pub fn render(&self, style: &Style) -> String {
        let columns = self.headers.len();
        let mut widths: Vec<usize> = self.headers.iter().map(|h| width(h)).collect();
        for row in &self.rows {
            for (i, cell) in row.iter().enumerate().take(columns) {
                widths[i] = widths[i].max(width(&cell.text));
            }
        }
        let mut out = String::new();
        let mut line = |cells: &mut dyn Iterator<Item = (usize, &str, Paint)>| {
            let mut text = String::new();
            let mut pending = 0usize;
            for (i, cell, paint) in cells {
                let pad = widths[i] - width(cell);
                let (before, after) = match self.aligns[i] {
                    Align::Left => (0, pad),
                    Align::Right => (pad, 0),
                };
                if !cell.is_empty() {
                    text.push_str(&" ".repeat(pending + before));
                    text.push_str(&style.paint(cell, paint));
                    pending = after;
                } else {
                    pending += before + after;
                }
                pending += 2;
            }
            out.push_str(&text);
            out.push('\n');
        };
        line(
            &mut self
                .headers
                .iter()
                .enumerate()
                .map(|(i, h)| (i, h.as_str(), Paint::DIM)),
        );
        for row in &self.rows {
            line(
                &mut row
                    .iter()
                    .enumerate()
                    .take(columns)
                    .map(|(i, c)| (i, c.text.as_str(), c.paint)),
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: Style = Style { color: false };
    const COLOR: Style = Style { color: true };

    #[test]
    fn paint_only_adds_escapes_when_colour_is_on() {
        assert_eq!(PLAIN.paint("ok", Paint::GREEN), "ok");
        assert_eq!(COLOR.paint("ok", Paint::GREEN), "\x1b[32mok\x1b[0m");
        assert_eq!(COLOR.paint("ok", Paint::RED.bold()), "\x1b[1;31mok\x1b[0m");
        assert_eq!(COLOR.paint("ok", Paint::PLAIN), "ok");
        assert_eq!(COLOR.paint("", Paint::RED), "");
    }

    #[test]
    fn truncation_counts_cells_not_bytes() {
        assert_eq!(truncate_with("short", 10, '…'), "short");
        assert_eq!(truncate_with("a-long-run-name", 8, '…'), "a-long-…");
        assert_eq!(truncate_with("a-long-run-name", 8, '~'), "a-long-~");
        assert_eq!(width(&truncate_with("日本語のテキスト", 7, '…')), 7);
        assert_eq!(truncate_with("x", 0, '…'), "");
    }

    #[test]
    fn tables_align_and_never_end_in_spaces() {
        let mut table = Table::new()
            .column("NAME", Align::Left)
            .column("STEP", Align::Right)
            .column("NOTE", Align::Left);
        table.row(vec!["brisk-heron".into(), "1,000".into(), "".into()]);
        table.row(vec!["ox".into(), "7".into(), "ok".into()]);
        let text = table.render(&PLAIN);
        assert_eq!(
            text,
            "NAME          STEP  NOTE\n\
             brisk-heron  1,000\n\
             ox               7  ok\n"
        );
        assert!(text.lines().all(|l| !l.ends_with(' ')));
        // Colour changes the bytes, not the layout.
        let colored = table.render(&COLOR);
        assert!(colored.contains("\x1b[2mNAME\x1b[0m"));
    }

    #[test]
    fn tables_can_be_assembled_from_columns() {
        let name = Column::new("NAME", Align::Left, vec!["a".into(), "bbbbbb".into()]);
        let loss = Column::new("LOSS", Align::Right, vec!["0.5".into(), "0.25".into()]);
        assert_eq!((name.width(), loss.width()), (6, 4));
        let text = Table::from_columns(vec![name, loss]).render(&PLAIN);
        assert_eq!(text, "NAME    LOSS\na        0.5\nbbbbbb  0.25\n");
    }
}
