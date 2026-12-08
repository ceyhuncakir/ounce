//! The `ounce` command line and terminal dashboard.
//!
//! Everything here reads the plain files written by the `ounce` library;
//! nothing talks to a server. The same entry point serves the native binary
//! and the `ounce` command installed with the Python package.

// Drawing is arithmetic on screen cells: places are worked out as `f64`,
// cast to cell counts and clamped to the plot. Those casts are the point,
// and a float cast to an integer saturates rather than wraps.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod chart;
pub mod cli;
mod commands;
pub mod fmt;
pub mod glyphs;
pub mod groups;
pub mod peer;
pub mod remote;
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
    /// The store on another machine that `dir` is the local copy of.
    pub link: Option<remote::Link>,
}

impl std::fmt::Debug for Ctx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `out` is whatever the caller handed over; it has nothing to show.
        f.debug_struct("Ctx")
            .field("look", &self.look)
            .field("width", &self.width)
            .field("now", &self.now)
            .field("dir", &self.dir)
            .field("interactive", &self.interactive)
            .finish_non_exhaustive()
    }
}

impl Ctx<'_> {
    pub fn glyphs(&self) -> &'static Glyphs {
        self.look.glyphs()
    }

    /// Cut text to at most `max` cells.
    pub fn truncate(&self, text: &str, max: usize) -> String {
        self.glyphs().truncate(text, max)
    }

    /// Before looking at a store again for news: if it is a copy of one on
    /// another machine, bring the copy up to date first.
    ///
    /// # Errors
    ///
    /// Fails when the other machine cannot be reached or the copy cannot be
    /// written.
    pub fn refresh(&mut self) -> Result<()> {
        match &mut self.link {
            Some(link) => link.refresh(),
            None => Ok(()),
        }
    }

    /// Read from the store on another machine that the command line (or,
    /// failing that, `remote_default`) names: copy it over, and point this
    /// command at the copy.
    fn attach_remote(&mut self, cli: &Cli, remote_default: Option<String>) -> Result<()> {
        // `ounce sync` does its own syncing, and says what it did.
        if matches!(cli.command, Command::Sync(_)) || cli.dir.is_some() {
            return Ok(());
        }
        // An archive to import is read into a store here: one elsewhere
        // that is merely the default has no part in it.
        let from_archive = matches!(&cli.command, Command::Import(args) if args.archive.is_some());
        if from_archive {
            if cli.remote.is_some() {
                anyhow::bail!(
                    "import takes runs from an archive or from --remote, not from both at once"
                );
            }
            return Ok(());
        }
        let Some(spec) = cli.remote.clone().or(remote_default) else {
            return Ok(());
        };
        let remote = remote::Remote::parse(&spec, &remote::cache_dir())?;
        remote.sync(remote::SyncOptions {
            // Fetching an artifact needs its contents, not just its record.
            artifacts: match &cli.command {
                Command::Get(_) => true,
                Command::Import(args) => args.artifacts,
                _ => false,
            },
            unattended: false,
        })?;
        self.dir = Some(remote.mirror().to_path_buf());
        self.link = Some(remote::Link::new(remote));
        Ok(())
    }
}

/// Run one command. Output goes to `ctx.out`; the dashboard, which needs the
/// real terminal, is the one exception.
///
/// # Errors
///
/// Fails with a message meant for the user: no store, no such run, a file
/// that cannot be read, output that cannot be written.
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
        Command::Sync(args) => commands::sync::sync(ctx, args, cli.remote.as_deref()),
        Command::Share(args) => commands::share::share(ctx, args),
        Command::Export(args) => commands::transfer::export(ctx, args),
        Command::Import(args) => commands::transfer::import(ctx, args),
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
        link: None,
    };
    let remote_default = std::env::var(remote::ENV_REMOTE)
        .ok()
        .filter(|v| !v.trim().is_empty());
    let result = ctx
        .attach_remote(&cli, remote_default)
        .and_then(|()| run(&cli, &mut ctx))
        .and_then(|()| ctx.out.flush().map_err(Into::into));
    drop(ctx);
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
///
/// # Errors
///
/// Fails when the arguments do not parse, and whenever the command itself
/// fails.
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
        link: None,
    };
    ctx.attach_remote(&cli, None)?;
    run(&cli, &mut ctx)?;
    drop(ctx);
    Ok(String::from_utf8_lossy(&out).into_owned())
}
