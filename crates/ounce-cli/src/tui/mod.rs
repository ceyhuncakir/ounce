//! The live dashboard: `ounce ui`.

mod app;
mod custom;
mod view;

use std::io::{self, IsTerminal};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event, KeyEventKind};

use crate::Ctx;
use crate::cli::UiArgs;
use crate::remote::{Remote, SyncOptions};
use app::App;

/// Keeps the local copy of a store on another machine up to date while the
/// dashboard is open. The dashboard itself only ever reads the copy.
struct Syncing {
    /// What went wrong with the latest sync, if it failed.
    problem: Arc<Mutex<Option<String>>>,
    stop: Arc<AtomicBool>,
}

impl Syncing {
    fn start(remote: Remote, every: Duration) -> Self {
        let problem = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (shared, stopped) = (Arc::clone(&problem), Arc::clone(&stop));
        std::thread::spawn(move || {
            loop {
                // Sleep in short naps, to end promptly with the dashboard.
                let until = Instant::now() + every;
                while Instant::now() < until {
                    if stopped.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                // The screen belongs to the dashboard: nothing may prompt.
                let result = remote.sync(SyncOptions {
                    unattended: true,
                    ..SyncOptions::default()
                });
                let mut problem = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *problem = result.err().map(|e| format!("{e:#}"));
            }
        });
        Self { problem, stop }
    }
}

impl Drop for Syncing {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[expect(
    clippy::needless_pass_by_ref_mut,
    reason = "every command has the same signature, so that they can be dispatched alike"
)]
pub fn run(ctx: &mut Ctx<'_>, args: &UiArgs) -> Result<()> {
    if !io::stdout().is_terminal() {
        bail!(
            "the dashboard needs a terminal (when piping, use `ounce ls`, `ounce show` or `ounce plot`)"
        );
    }
    let store = ctx.store()?;
    let mut app = App::new(store, args.filter.clone())?;
    app.look = ctx.look;
    if !args.sync_every.is_finite() || args.sync_every <= 0.0 {
        bail!("--sync-every takes a positive number of seconds");
    }
    let syncing = ctx.link.as_ref().map(|link| {
        Syncing::start(
            link.remote.clone(),
            Duration::from_secs_f64(args.sync_every.clamp(0.5, 3600.0)),
        )
    });
    app.sync_problem = syncing.as_ref().map(|s| Arc::clone(&s.problem));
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
