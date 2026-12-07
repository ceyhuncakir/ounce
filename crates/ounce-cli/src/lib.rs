//! The `ounce` command line and terminal dashboard.
//!
//! Everything here reads the plain files written by the `ounce` library;
//! nothing talks to a server. The same entry point serves the native binary
//! and the `ounce` command installed with the Python package.

pub mod chart;
pub mod cli;
mod commands;
pub mod fmt;
pub mod glyphs;
pub mod series;
pub mod style;
mod tui;

use std::ffi::OsString;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;

use crate::cli::{Cli, ColorWhen, Command};
use crate::glyphs::{Glyphs, Look};
use crate::style::Style;

/// Where a command writes and how it should format what it writes.
pub struct Ctx<'a> {
    pub out: &'a mut dyn Write,
    pub style: Style,
    /// What charts, and everything else, are drawn with.
    pub look: Look,
    /// Terminal width in columns.
    pub width: usize,
    /// The current time, fixed for the duration of one command.
    pub now: f64,
    /// Store directory given with `--dir`.
    pub dir: Option<PathBuf>,
    /// Whether a person is there to answer a question.
    pub interactive: bool,
}

impl Ctx<'_> {
    pub fn glyphs(&self) -> &'static Glyphs {
        self.look.glyphs()
    }

    /// Cut text to at most `max` cells.
    pub fn truncate(&self, text: &str, max: usize) -> String {
        self.glyphs().truncate(text, max)
    }
}

/// Run one command. Output goes to `ctx.out`; the dashboard, which needs the
/// real terminal, is the one exception.
pub fn run(cli: &Cli, ctx: &mut Ctx<'_>) -> Result<()> {
    match &cli.command {
        Command::Ls(args) => commands::list::ls(ctx, args),
        Command::Compare(args) => commands::list::compare(ctx, args),
        Command::Show(args) => commands::show::show(ctx, args),
        Command::Plot(args) => commands::plot::plot(ctx, args),
        Command::History(args) => commands::stream::history(ctx, args),
        Command::Events(args) => commands::stream::events(ctx, args),
        Command::Logs(args) => commands::stream::logs(ctx, args),
        Command::Stop(args) => commands::edit::stop(ctx, args),
        Command::Reproduce(args) => commands::reproduce::reproduce(ctx, args),
        Command::Weights(args) => commands::weights::weights(ctx, args),
        Command::Artifacts(args) => commands::artifacts::artifacts(ctx, args),
        Command::Get(args) => commands::artifacts::get(ctx, args),
        Command::Ui(args) => tui::run(ctx, args),
        Command::Tag(args) => commands::edit::tag(ctx, args),
        Command::Note(args) => commands::edit::note(ctx, args),
        Command::Rename(args) => commands::edit::rename(ctx, args),
        Command::Rm(args) => commands::edit::rm(ctx, args),
        Command::Gc(args) => commands::edit::gc(ctx, args),
        Command::Path(args) => commands::edit::path(ctx, args),
        Command::Completions(args) => commands::edit::completions(ctx, args),
    }
}

fn terminal_width(stdout_is_terminal: bool) -> usize {
    if stdout_is_terminal
        && let Ok((columns, _)) = ratatui::crossterm::terminal::size()
        && columns > 0
    {
        return columns as usize;
    }
    std::env::var("COLUMNS")
        .ok()
        .and_then(|c| c.parse::<usize>().ok())
        .filter(|c| *c >= 20)
        .unwrap_or(100)
}

fn is_broken_pipe(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<io::Error>()
            .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
    })
}

/// Parse `args` (including the program name) and run the command against
/// the real terminal. Returns the process exit code.
pub fn main_with_args<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(e) => {
            // Help and version requests arrive here too, with exit code 0.
            let _ = e.print();
            return e.exit_code();
        }
    };
    let stdout = io::stdout();
    let is_terminal = stdout.is_terminal();
    let color = match cli.color {
        ColorWhen::Always => true,
        ColorWhen::Never => false,
        ColorWhen::Auto => {
            is_terminal
                && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
                && std::env::var("TERM").map_or(true, |term| term != "dumb")
        }
    };
    let look = match cli.style {
        Some(look) => look,
        None => match Look::detect(|name| std::env::var(name).ok()) {
            Ok(look) => look,
            Err(message) => {
                eprintln!("ounce: {message}");
                return 2;
            }
        },
    };
    let mut out = io::BufWriter::new(stdout.lock());
    let mut ctx = Ctx {
        out: &mut out,
        style: Style { color },
        look,
        width: terminal_width(is_terminal),
        now: ounce::now(),
        dir: cli.dir.clone(),
        interactive: io::stdin().is_terminal() && io::stderr().is_terminal(),
    };
    let result = run(&cli, &mut ctx).and_then(|()| out.flush().map_err(Into::into));
    match result {
        Ok(()) => 0,
        // `ounce ls | head` closing the pipe early is not a failure.
        Err(e) if is_broken_pipe(&e) => 0,
        Err(e) => {
            let _ = out.flush();
            eprintln!("ounce: {e:#}");
            1
        }
    }
}

/// Run a command with captured output, for tests and embedding. The
/// environment is not consulted: the style is the default one unless
/// `--style` says otherwise.
pub fn run_captured(args: &[&str], width: usize, color: bool) -> Result<String> {
    let cli = Cli::try_parse_from(args)?;
    let mut out: Vec<u8> = Vec::new();
    let mut ctx = Ctx {
        out: &mut out,
        style: Style { color },
        look: cli.style.unwrap_or_default(),
        width,
        now: ounce::now(),
        dir: cli.dir.clone(),
        interactive: false,
    };
    run(&cli, &mut ctx)?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}
