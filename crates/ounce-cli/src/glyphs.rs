//! The characters everything is drawn with.
//!
//! There are four drawing styles. Three use Unicode: `blocks` draws curves
//! out of solid little blocks, `line` as box-drawing strokes and `braille`
//! as dots. `ascii` uses nothing outside ASCII, for the terminals, fonts,
//! log files and e-mails that cannot show the rest.

use clap::ValueEnum;
use ratatui::symbols::border;

use crate::style::truncate_with;

/// A drawing style, chosen with `--style` or `$OUNCE_STYLE`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Look {
    /// Bold curves made of small solid blocks, three levels to a row
    #[default]
    Blocks,
    /// One thin stroke with rounded corners, moving a whole row at a time
    Line,
    /// Braille dots: the finest detail, the lightest line
    Braille,
    /// ASCII characters only: safe in any terminal, log file or e-mail
    Ascii,
}

/// The environment variable that sets the default style.
pub const ENV_STYLE: &str = "OUNCE_STYLE";

impl Look {
    /// Whether curves are drawn on a grid finer than the cells, which can
    /// show the spread of noisy data and a faint line under a solid one.
    pub fn is_fine(self) -> bool {
        matches!(self, Self::Blocks | Self::Braille)
    }

    pub const ALL: [Self; 4] = [Self::Blocks, Self::Line, Self::Braille, Self::Ascii];

    pub fn name(self) -> &'static str {
        match self {
            Self::Blocks => "blocks",
            Self::Line => "line",
            Self::Braille => "braille",
            Self::Ascii => "ascii",
        }
    }

    /// The style after this one, for the key that cycles through them.
    #[must_use]
    pub fn next(self) -> Self {
        let at = Self::ALL.iter().position(|l| *l == self).unwrap_or(0);
        Self::ALL[(at + 1) % Self::ALL.len()]
    }

    pub fn glyphs(self) -> &'static Glyphs {
        match self {
            Self::Blocks => &BLOCKS,
            Self::Line => &LINE,
            Self::Braille => &BRAILLE,
            Self::Ascii => &ASCII,
        }
    }

    /// The style to use when none was asked for on the command line:
    /// `$OUNCE_STYLE` if set, something plainer where the environment says
    /// the terminal cannot show the default, and `blocks` otherwise.
    ///
    /// `var` reads an environment variable.
    ///
    /// # Errors
    ///
    /// Fails, with a message for the user, when `$OUNCE_STYLE` names no style.
    pub fn detect(var: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        if let Some(wanted) = var(ENV_STYLE).filter(|v| !v.trim().is_empty()) {
            let wanted = wanted.trim().to_ascii_lowercase();
            return Self::ALL
                .into_iter()
                .find(|look| look.name() == wanted)
                .ok_or_else(|| {
                    format!("{ENV_STYLE} must be blocks, line, braille or ascii, not {wanted:?}")
                });
        }
        // The Linux console's fonts have little beyond ASCII and a few
        // straight lines.
        if var("TERM").is_some_and(|term| term == "linux" || term == "dumb") {
            return Ok(Self::Ascii);
        }
        // The first of these that is set decides the character set.
        let locale = ["LC_ALL", "LC_CTYPE", "LANG"]
            .into_iter()
            .find_map(|name| var(name).filter(|v| !v.is_empty()));
        if let Some(locale) = locale {
            let locale = locale.to_ascii_lowercase();
            if !locale.contains("utf-8") && !locale.contains("utf8") {
                return Ok(Self::Ascii);
            }
        }
        // The block characters date from 2020, and macOS's own Terminal
        // draws only what its fonts have. Braille they do have.
        if var("TERM_PROGRAM").is_some_and(|program| program == "Apple_Terminal") {
            return Ok(Self::Braille);
        }
        Ok(Self::default())
    }
}

/// Every character a style draws with, apart from the curves themselves.
#[derive(Debug)]
pub struct Glyphs {
    // -- chart frame ---------------------------------------------------------
    pub axis_v: char,
    pub axis_h: char,
    pub tick_y: char,
    pub tick_x: char,
    pub origin: char,
    /// Guide lines across a chart at the labelled values. `None` where a
    /// guide line would be mistaken for part of a curve.
    pub grid: Option<char>,
    /// A value far from the line that stands for its column.
    pub whisker: char,
    /// A series that is a single point.
    pub point: char,
    /// Drawn on lines to tell them apart where there is no colour.
    pub markers: [char; 8],
    /// A piece of line for legends.
    pub swatch: char,

    // -- small graphics ------------------------------------------------------
    /// Low to high, for the shape of a series in one row of text.
    pub spark: &'static [char],
    /// Short to tall, for histogram bars.
    pub bars: &'static [char],
    /// Light to dark, for heatmaps.
    pub shades: &'static [char],
    /// The done and the remaining part of a progress bar.
    pub bar_done: char,
    pub bar_left: char,

    // -- text ----------------------------------------------------------------
    pub ellipsis: char,
    /// Between facts on one line.
    pub sep: &'static str,
    /// Between the dimensions of a shape.
    pub times: char,
    /// Between a mean and the spread around it.
    pub plus_minus: &'static str,

    // -- dashboard -----------------------------------------------------------
    pub running: &'static str,
    pub finished: &'static str,
    pub failed: &'static str,
    pub crashed: &'static str,
    pub interrupted: &'static str,
    pub stopped: &'static str,
    pub idle: &'static str,
    /// Beside a run that is on the charts, in its colour.
    pub pin: &'static str,
    /// Where typing goes.
    pub caret: &'static str,
    pub key_up_down: &'static str,
    pub key_left: &'static str,
    pub key_right: &'static str,
    pub key_all_ways: &'static str,
    pub border: border::Set<'static>,
}

impl Glyphs {
    /// Cut text to at most `max` cells, marking the cut.
    pub fn truncate(&self, text: &str, max: usize) -> String {
        truncate_with(text, max, self.ellipsis)
    }
}

const EIGHTHS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

const LINE: Glyphs = Glyphs {
    axis_v: '│',
    axis_h: '─',
    tick_y: '┤',
    tick_x: '┬',
    origin: '└',
    grid: Some('┈'),
    whisker: '┊',
    point: '•',
    markers: ['●', '■', '▲', '◆', '○', '□', '△', '◇'],
    swatch: '─',
    spark: &EIGHTHS,
    bars: &EIGHTHS,
    shades: &['░', '▒', '▓', '█'],
    bar_done: '█',
    bar_left: '░',
    ellipsis: '…',
    sep: " · ",
    times: '×',
    plus_minus: "±",
    running: "●",
    finished: "✓",
    failed: "✗",
    crashed: "!",
    interrupted: "■",
    stopped: "□",
    idle: "○",
    pin: "▌",
    caret: "▏",
    key_up_down: "↑↓",
    key_left: "←",
    key_right: "→",
    key_all_ways: "←↑↓→",
    border: border::ROUNDED,
};

const BLOCKS: Glyphs = Glyphs {
    swatch: '🬋',
    ..LINE
};

const BRAILLE: Glyphs = Glyphs {
    swatch: '⠒',
    ..LINE
};

const ASCII: Glyphs = Glyphs {
    axis_v: '|',
    axis_h: '-',
    tick_y: '+',
    tick_x: '+',
    origin: '+',
    grid: None,
    whisker: ':',
    point: '*',
    markers: ['*', 'o', 'x', '#', '@', '%', '&', '$'],
    swatch: '-',
    spark: &['_', '.', '-', '\''],
    bars: &['_', '.', ':', '|', '#'],
    shades: &['.', ':', '=', '#', '@'],
    bar_done: '#',
    bar_left: '-',
    ellipsis: '~',
    sep: " | ",
    times: 'x',
    plus_minus: "+-",
    running: "*",
    finished: "v",
    failed: "x",
    crashed: "!",
    interrupted: "#",
    stopped: "=",
    idle: "o",
    pin: "|",
    caret: "_",
    key_up_down: "j k",
    key_left: "h",
    key_right: "l",
    key_all_ways: "h j k l",
    // The classic drawn box: full stops above, apostrophes below.
    border: border::Set {
        top_left: ".",
        top_right: ".",
        bottom_left: "'",
        bottom_right: "'",
        vertical_left: "|",
        vertical_right: "|",
        horizontal_top: "-",
        horizontal_bottom: "-",
    },
};

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn the_ascii_style_is_ascii_and_the_others_are_not_wider() {
        let all = |g: &Glyphs| {
            let mut text = String::new();
            text.extend([
                g.axis_v, g.axis_h, g.tick_y, g.tick_x, g.origin, g.whisker, g.point, g.swatch,
                g.ellipsis, g.times, g.bar_done, g.bar_left,
            ]);
            text.extend(g.markers);
            text.extend(g.grid);
            text.extend(g.spark.iter().chain(g.bars).chain(g.shades));
            for s in [
                g.sep,
                g.plus_minus,
                g.running,
                g.finished,
                g.failed,
                g.crashed,
                g.interrupted,
                g.stopped,
                g.idle,
                g.pin,
                g.caret,
                g.key_up_down,
                g.key_left,
                g.key_right,
                g.key_all_ways,
                g.border.top_left,
                g.border.top_right,
                g.border.bottom_left,
                g.border.bottom_right,
                g.border.vertical_left,
                g.border.vertical_right,
                g.border.horizontal_top,
                g.border.horizontal_bottom,
            ] {
                text.push_str(s);
            }
            text
        };
        assert!(all(Look::Ascii.glyphs()).is_ascii());
        for look in Look::ALL {
            // Every character takes exactly one cell, or layouts would shear.
            for c in all(look.glyphs()).chars() {
                assert_eq!(
                    unicode_width::UnicodeWidthChar::width(c),
                    Some(1),
                    "{c:?} in {}",
                    look.name()
                );
            }
        }
        assert_eq!(Look::Braille.glyphs().swatch, '⠒');
        assert_eq!(Look::Braille.glyphs().axis_v, Look::Line.glyphs().axis_v);
    }

    #[test]
    fn the_default_style_follows_the_environment() {
        assert_eq!(Look::detect(env(&[])), Ok(Look::Blocks));
        assert_eq!(
            Look::detect(env(&[("LANG", "en_US.UTF-8")])),
            Ok(Look::Blocks)
        );
        assert_eq!(Look::detect(env(&[("LANG", "C.utf8")])), Ok(Look::Blocks));
        assert_eq!(Look::detect(env(&[("LANG", "C")])), Ok(Look::Ascii));
        assert_eq!(
            Look::detect(env(&[("LANG", "en_US.UTF-8"), ("LC_ALL", "POSIX")])),
            Ok(Look::Ascii),
            "LC_ALL wins"
        );
        assert_eq!(
            Look::detect(env(&[("LANG", "en_US.UTF-8"), ("TERM", "linux")])),
            Ok(Look::Ascii)
        );
        assert_eq!(
            Look::detect(env(&[
                ("LANG", "en_US.UTF-8"),
                ("TERM_PROGRAM", "Apple_Terminal")
            ])),
            Ok(Look::Braille)
        );
        assert_eq!(
            Look::detect(env(&[("LANG", "en_US.UTF-8"), ("TERM_PROGRAM", "ghostty")])),
            Ok(Look::Blocks)
        );
        assert_eq!(
            Look::detect(env(&[("LANG", "C"), (ENV_STYLE, "Braille")])),
            Ok(Look::Braille),
            "the variable wins over the locale"
        );
        assert_eq!(
            Look::detect(env(&[(ENV_STYLE, " ")])),
            Ok(Look::Blocks),
            "blank is unset"
        );
        assert!(Look::detect(env(&[(ENV_STYLE, "fancy")])).is_err());
    }

    #[test]
    fn styles_cycle() {
        assert_eq!(Look::Blocks.next(), Look::Line);
        assert_eq!(Look::Line.next(), Look::Braille);
        assert_eq!(Look::Braille.next(), Look::Ascii);
        assert_eq!(Look::Ascii.next(), Look::Blocks);
    }
}
