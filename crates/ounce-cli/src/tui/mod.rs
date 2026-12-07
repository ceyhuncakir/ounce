//! The live dashboard: `ounce ui`.

mod app;
mod view;

use std::io::{self, IsTerminal};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event, KeyEventKind};

use crate::Ctx;
use crate::cli::UiArgs;
use app::App;

pub fn run(ctx: &mut Ctx<'_>, args: &UiArgs) -> Result<()> {
    if !io::stdout().is_terminal() {
        bail!(
            "the dashboard needs a terminal (when piping, use `ounce ls`, `ounce show` or `ounce plot`)"
        );
    }
    let store = ctx.store()?;
    let mut app = App::new(store, args.filter.clone())?;
    app.look = ctx.look;
    let interval = Duration::from_millis(args.interval.clamp(100, 60_000));
    // `try_init` switches to the alternate screen and installs a panic hook
    // that restores the terminal first, so a bug cannot leave it unusable.
    let mut terminal = ratatui::try_init()?;
    let result = event_loop(&mut terminal, &mut app, interval);
    ratatui::restore();
    result
}

fn event_loop(terminal: &mut DefaultTerminal, app: &mut App, interval: Duration) -> Result<()> {
    let mut last_data = Instant::now();
    let mut last_runs = Instant::now();
    // How long the last re-read of the run list took.
    let mut runs_cost = Duration::ZERO;
    let mut redraw = true;
    loop {
        if redraw {
            terminal.draw(|frame| view::draw(frame, app))?;
            redraw = false;
        }
        if event::poll(interval.saturating_sub(last_data.elapsed()))? {
            match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    app.on_key(key);
                    if app.quit {
                        return Ok(());
                    }
                    // The key may have brought another run on screen.
                    app.refresh_data();
                    redraw = true;
                }
                Event::Resize(..) => redraw = true,
                _ => {}
            }
        }
        if last_data.elapsed() >= interval {
            // Listing costs two small files per run: nothing for a few
            // dozen runs, noticeable for thousands. Keep it under about 5%
            // of the time by spacing the re-reads out as they get slower.
            if last_runs.elapsed() >= runs_cost * 20 {
                let started = Instant::now();
                app.refresh_runs()?;
                runs_cost = started.elapsed();
                last_runs = Instant::now();
            }
            app.refresh_data();
            last_data = Instant::now();
            // Redraw even without new data: ages and runtimes move on.
            redraw = true;
        }
    }
}

#[cfg(test)]
mod tests;
