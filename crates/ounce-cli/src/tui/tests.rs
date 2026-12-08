//! The dashboard, driven without a terminal: real runs on disk, keys fed to
//! the app, frames rendered into a buffer and read back as text.

use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use ounce::{ArtifactOptions, Level, Run, Status, Store};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use serde_json::json;

use super::app::{App, Focus, Input, Tab};
use super::view::render_to_text;
use crate::cli::RunFilter;
use crate::commands::plot::XKind;
use crate::glyphs::Look;

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("ounce-tui-{name}-{}-{nanos:x}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn store(&self) -> Store {
        Store::create(self.dir.join("store")).unwrap()
    }

    fn start(&self, name: &str) -> Run {
        ounce::init("proj")
            .store(self.dir.join("store"))
            .name(name)
            .capture_git(false)
            .system_interval(None)
            .flush_interval(Duration::from_millis(5))
            .config(json!({"lr": 0.001, "model": {"depth": 3}}))
            .start()
            .unwrap()
    }

    /// Three finished runs, oldest first: alpha (everything), beta (other
    /// metrics), gamma (failed with a NaN).
    fn populate(&self) {
        let alpha = self.start("alpha");
        for step in 0..60u64 {
            let x = step as f64;
            alpha.log([("loss", 2.0 / (x + 1.0)), ("acc", x / 60.0)]);
        }
        alpha.event(Level::Info, "epoch one finished");
        alpha.event_with(Level::Warn, "learning rate reduced", json!({"lr": 0.0001}));
        alpha.write_output(false, "starting epoch 1\n");
        alpha.write_output(true, "\x1b[33mlearning rate reduced\x1b[0m\n");
        for (step, scale) in [(0u64, 0.1f32), (30, 0.2), (59, 0.4)] {
            let weights: Vec<f32> = (0..500).map(|i| ((i % 21) as f32 - 10.0) * scale).collect();
            alpha.log_tensor_stats(
                "encoder.weight",
                "weight",
                vec![20, 25],
                ounce::TensorStats::from_f32(&weights, 32),
                Some(step),
            );
        }
        alpha.log_tensor("encoder.bias", "weight", &[0.0, 0.5, f32::NAN]);
        let file = self.dir.join("model.bin");
        fs::write(&file, b"weights").unwrap();
        alpha
            .log_artifact(&file, ArtifactOptions::named("checkpoint").alias("best"))
            .unwrap();
        alpha.finish().unwrap();
        std::thread::sleep(Duration::from_millis(5));

        let beta = self.start("beta");
        for step in 0..40u64 {
            beta.log([
                ("loss", 3.0 / (step as f64 + 1.0)),
                ("grad_norm", 1.0 + step as f64),
            ]);
        }
        beta.finish().unwrap();
        std::thread::sleep(Duration::from_millis(5));

        let gamma = self.start("gamma");
        gamma.log([("loss", 1.0)]);
        gamma.log([("loss", f64::NAN)]);
        gamma.fail("diverged").unwrap();
    }

    fn app(&self) -> App {
        App::new(self.store(), RunFilter::default()).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn press(app: &mut App, code: KeyCode) {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE));
    // What the event loop does after every key.
    app.refresh_data();
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        press(app, KeyCode::Char(c));
    }
}

fn screen(app: &mut App) -> String {
    render_to_text(app, 140, 40)
}

/// Whether a chart was drawn: the ticks of a vertical axis appear nowhere
/// else on the screen.
fn has_chart(text: &str) -> bool {
    text.contains('┤')
}

fn has_braille(text: &str) -> bool {
    text.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c))
}

fn has_sextants(text: &str) -> bool {
    text.chars()
        .any(|c| ('\u{1fb00}'..='\u{1fb3b}').contains(&c))
}

#[test]
fn the_first_screen_lists_runs_and_charts_the_newest() {
    let fixture = Fixture::new("first");
    fixture.populate();
    let mut app = fixture.app();
    let text = screen(&mut app);

    assert!(text.contains("Runs (3)"), "{text}");
    for name in ["alpha", "beta", "gamma"] {
        assert!(text.contains(name), "missing {name}:\n{text}");
    }
    // Newest first, and the cursor starts on it.
    assert_eq!(app.current().unwrap().meta.name, "gamma");
    let order: Vec<usize> = ["gamma", "beta", "alpha"]
        .iter()
        .map(|n| text.find(n).unwrap())
        .collect();
    assert!(order[0] < order[1] && order[1] < order[2], "{text}");
    assert!(text.contains("1 Charts") && text.contains("7 Artifacts"));
    // gamma's only metric, with its NaN shown as the latest value.
    assert!(text.contains(" loss ") && text.contains("nan"), "{text}");
    assert!(text.contains("gamma failed"), "{text}");
    assert!(text.contains("q quit"));
    assert!(text.contains("3 runs"));
    assert_eq!(text.lines().count(), 40);
}

#[test]
fn moving_and_pinning_puts_several_runs_on_one_chart() {
    let fixture = Fixture::new("pin");
    fixture.populate();
    let mut app = fixture.app();

    press(&mut app, KeyCode::Down);
    assert_eq!(app.current().unwrap().meta.name, "beta");
    let text = screen(&mut app);
    assert!(text.contains("grad_norm") && has_chart(&text), "{text}");
    assert!(text.contains("2 metrics"), "{text}");

    press(&mut app, KeyCode::Char(' '));
    assert_eq!(app.pinned.len(), 1);
    press(&mut app, KeyCode::Char('j'));
    assert_eq!(app.current().unwrap().meta.name, "alpha");
    let shown: Vec<&str> = app
        .shown()
        .iter()
        .map(|(_, r)| r.meta.name.as_str())
        .collect();
    assert_eq!(shown, ["beta", "alpha"]);
    let text = screen(&mut app);
    // The union of both runs' metrics, and both latest loss values.
    for metric in ["acc", "grad_norm", "loss"] {
        assert!(
            text.contains(&format!(" {metric} ")),
            "missing {metric}:\n{text}"
        );
    }
    assert!(
        text.contains("0.075 0.03333"),
        "both runs' last loss in the title:\n{text}"
    );

    // Unpin by pressing space on it again; `c` clears everything.
    press(&mut app, KeyCode::Up);
    press(&mut app, KeyCode::Char(' '));
    assert!(app.pinned.is_empty());
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Char('c'));
    assert!(app.pinned.is_empty());

    // The cursor cannot leave the list.
    for _ in 0..10 {
        press(&mut app, KeyCode::Down);
    }
    assert_eq!(app.current().unwrap().meta.name, "alpha");
    press(&mut app, KeyCode::Char('g'));
    assert_eq!(app.current().unwrap().meta.name, "gamma");
    press(&mut app, KeyCode::Char('G'));
    assert_eq!(app.current().unwrap().meta.name, "alpha");
}

#[test]
fn every_tab_shows_what_the_run_recorded() {
    let fixture = Fixture::new("tabs");
    fixture.populate();
    let mut app = fixture.app();
    press(&mut app, KeyCode::End);
    assert_eq!(app.current().unwrap().meta.name, "alpha");

    press(&mut app, KeyCode::Char('2'));
    assert_eq!(app.tab, Tab::Overview);
    let text = screen(&mut app);
    for needle in [
        "alpha",
        "finished",
        "project  proj",
        "config",
        "model.depth",
        "metrics",
        "TREND",
        "60",
    ] {
        assert!(text.contains(needle), "overview lacks {needle:?}:\n{text}");
    }

    press(&mut app, KeyCode::Tab);
    assert_eq!(app.tab, Tab::Events);
    let text = screen(&mut app);
    assert!(text.contains("epoch one finished"), "{text}");
    assert!(
        text.contains("warn") && text.contains("lr=0.0001"),
        "{text}"
    );

    press(&mut app, KeyCode::Char('4'));
    assert_eq!(app.tab, Tab::Output);
    let text = screen(&mut app);
    assert!(text.contains("starting epoch 1"), "{text}");
    // The program's colour codes are taken out, not shown as rubbish.
    assert!(
        text.contains("  learning rate reduced") && !text.contains("[33m"),
        "{text}"
    );

    press(&mut app, KeyCode::Char('5'));
    assert!(screen(&mut app).contains("no system samples yet"));

    press(&mut app, KeyCode::Char('6'));
    let text = screen(&mut app);
    assert!(
        text.contains("encoder.weight") && text.contains("20×25"),
        "{text}"
    );
    assert!(text.contains("distribution over 3 snapshots"), "{text}");
    assert!(
        text.contains("1 nan"),
        "the bias tensor's NaN is called out:\n{text}"
    );
    assert!(
        text.contains('█') || text.contains('▓'),
        "heatmap drawn:\n{text}"
    );
    // Select the second tensor: one snapshot, so no history to speak of.
    press(&mut app, KeyCode::Right);
    assert_eq!(app.focus, Focus::Main);
    press(&mut app, KeyCode::Down);
    assert_eq!(app.tensor, 1);
    assert!(screen(&mut app).contains("distribution over 1 snapshot"));
    press(&mut app, KeyCode::Down);
    assert_eq!(app.tensor, 1, "the selection stops at the last tensor");

    press(&mut app, KeyCode::Char('7'));
    let text = screen(&mut app);
    assert!(
        text.contains("checkpoint") && text.contains("v0") && text.contains("best"),
        "{text}"
    );

    press(&mut app, KeyCode::BackTab);
    assert_eq!(app.tab, Tab::Weights);
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.tab, Tab::Charts, "tab wraps around");

    // A run with nothing of a kind says so, and says how to get it.
    press(&mut app, KeyCode::Left);
    assert_eq!(app.focus, Focus::Runs);
    press(&mut app, KeyCode::Home);
    for (key, message) in [
        ('3', "no events"),
        ('6', "no weight statistics"),
        ('4', "no output"),
        ('7', "no artifacts"),
    ] {
        press(&mut app, KeyCode::Char(key));
        assert!(screen(&mut app).contains(message), "{message}");
    }
}

#[test]
fn chart_controls_zoom_smooth_scale_and_filter() {
    let fixture = Fixture::new("charts");
    fixture.populate();
    let mut app = fixture.app();
    press(&mut app, KeyCode::End);
    press(&mut app, KeyCode::Right);
    assert_eq!(app.focus, Focus::Main);
    let text = screen(&mut app);
    assert!(text.contains(" acc ") && text.contains(" loss "));
    assert_eq!(app.panel, 0);

    // Move to the second chart and zoom it.
    press(&mut app, KeyCode::Right);
    assert_eq!(app.panel, 1);
    press(&mut app, KeyCode::Right);
    assert_eq!(app.panel, 1, "there are only two charts");
    press(&mut app, KeyCode::Enter);
    assert!(app.zoom);
    let text = screen(&mut app);
    assert!(
        text.contains("2 of 2") && text.contains("60 points"),
        "{text}"
    );
    assert!(
        !text.contains(" acc "),
        "only the zoomed chart is drawn:\n{text}"
    );
    assert!(
        text.contains("min 0.03333") && text.contains("max 2"),
        "{text}"
    );
    // Up and down walk through the metrics while zoomed (left and right
    // are for moving along the chart).
    press(&mut app, KeyCode::Up);
    assert!(app.zoom && app.panel == 0);
    assert!(screen(&mut app).contains("1 of 2"));
    press(&mut app, KeyCode::Char(']'));
    assert_eq!(app.panel, 1);
    press(&mut app, KeyCode::Char('['));
    assert_eq!(app.panel, 0);
    press(&mut app, KeyCode::Esc);
    assert!(!app.zoom);

    // Options show up in the status line.
    press(&mut app, KeyCode::Char('s'));
    press(&mut app, KeyCode::Char('y'));
    press(&mut app, KeyCode::Char('x'));
    let text = screen(&mut app);
    assert!(
        text.contains("smooth 0.6") && text.contains("log scale") && text.contains("against time"),
        "{text}"
    );
    for _ in 0..4 {
        press(&mut app, KeyCode::Char('s'));
    }
    assert_eq!(app.smoothing(), 0.0, "smoothing cycles back to off");
    press(&mut app, KeyCode::Char('y'));
    press(&mut app, KeyCode::Char('x'));

    // Filter metrics by typing.
    press(&mut app, KeyCode::Char('/'));
    type_text(&mut app, "ac");
    let text = screen(&mut app);
    assert!(text.contains("filter metrics: ac"), "{text}");
    assert!(text.contains(" acc ") && !text.contains(" loss "), "{text}");
    // Keys typed into the filter are text, not commands.
    type_text(&mut app, "q");
    assert!(!app.quit);
    assert!(screen(&mut app).contains("nothing matches /acq"));
    press(&mut app, KeyCode::Backspace);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.metric_filter, "ac");
    assert!(app.input.is_none());
    // Escape peels back one layer at a time: filter, then focus.
    press(&mut app, KeyCode::Esc);
    assert!(app.metric_filter.is_empty());
    assert_eq!(app.focus, Focus::Main);
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.focus, Focus::Runs);

    // Leaving the leftmost chart to the left returns to the run list.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Left);
    assert_eq!(app.focus, Focus::Runs);
}

#[test]
fn runs_can_be_filtered_by_name_status_and_tag() {
    let fixture = Fixture::new("filter");
    fixture.populate();
    let tagged = fixture.start("delta");
    tagged.set_tags(vec!["sweep".into()]);
    tagged.finish().unwrap();
    let mut app = fixture.app();
    assert_eq!(app.runs().len(), 4);

    press(&mut app, KeyCode::Char('/'));
    type_text(&mut app, "failed");
    let names: Vec<&str> = app.runs().map(|r| r.meta.name.as_str()).collect();
    assert_eq!(names, ["gamma"]);
    assert!(screen(&mut app).contains("Runs (1 of 4) /failed"));
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.runs().len(), 4);

    press(&mut app, KeyCode::Char('/'));
    type_text(&mut app, "SWEEP");
    press(&mut app, KeyCode::Enter);
    let names: Vec<&str> = app.runs().map(|r| r.meta.name.as_str()).collect();
    assert_eq!(names, ["delta"], "tags match, ignoring case");
    press(&mut app, KeyCode::Char('/'));
    type_text(&mut app, "x");
    assert_eq!(app.runs().len(), 0);
    assert!(screen(&mut app).contains("no run matches the filter"));
    assert!(app.current().is_none());
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.runs().len(), 4);

    // Command-line filters narrow the list before the dashboard sees it.
    let failed = App::new(
        fixture.store(),
        RunFilter {
            status: Some("failed".into()),
            ..RunFilter::default()
        },
    )
    .unwrap();
    assert_eq!(failed.total_runs(), 1);
    assert!(
        App::new(
            fixture.store(),
            RunFilter {
                status: Some("bogus".into()),
                ..RunFilter::default()
            }
        )
        .is_err()
    );
}

#[test]
fn a_running_run_updates_live_and_the_cursor_follows_new_runs() {
    let fixture = Fixture::new("live");
    let run = fixture.start("live-one");
    for i in 0..10 {
        run.log([("loss", 10.0 - f64::from(i))]);
    }
    run.flush().unwrap();

    let mut app = fixture.app();
    assert_eq!(app.current().unwrap().status(), Status::Running);
    let text = screen(&mut app);
    assert!(
        text.contains("1 running") && text.contains("● live"),
        "{text}"
    );
    assert!(text.contains(" loss ") && text.contains(" 1"), "{text}");
    assert!(!app.refresh_data(), "nothing new yet");

    // More data arrives while the dashboard is open.
    run.log([("loss", 0.5), ("extra", 42.0)]);
    run.flush().unwrap();
    assert!(app.refresh_data());
    let text = screen(&mut app);
    assert!(text.contains(" extra ") && text.contains("0.5"), "{text}");

    // A new run starts: the cursor, resting on the newest, moves to it.
    std::thread::sleep(Duration::from_millis(5));
    let second = fixture.start("live-two");
    second.log([("loss", 7.0)]);
    second.flush().unwrap();
    app.refresh_runs().unwrap();
    app.refresh_data();
    assert_eq!(app.current().unwrap().meta.name, "live-two");
    assert!(screen(&mut app).contains("2 running"));

    // Once the user has moved down, the cursor stays with the run it is on.
    press(&mut app, KeyCode::Down);
    assert_eq!(app.current().unwrap().meta.name, "live-one");
    std::thread::sleep(Duration::from_millis(5));
    let third = fixture.start("live-three");
    app.refresh_runs().unwrap();
    assert_eq!(app.current().unwrap().meta.name, "live-one");
    assert_eq!(app.cursor, 2);

    // Finishing shows up at the next refresh.
    run.finish().unwrap();
    second.finish().unwrap();
    third.finish().unwrap();
    app.refresh_runs().unwrap();
    assert_eq!(app.current().unwrap().status(), Status::Finished);
    let text = screen(&mut app);
    assert!(
        text.contains("○ idle") && !text.contains("running"),
        "{text}"
    );

    // A deleted run disappears, pinned or not, without upsetting anything.
    press(&mut app, KeyCode::Char(' '));
    assert_eq!(app.pinned.len(), 1);
    fixture.store().remove(run.id()).unwrap();
    app.refresh_runs().unwrap();
    app.refresh_data();
    assert!(app.pinned.is_empty());
    assert_eq!(app.runs().len(), 2);
    screen(&mut app);
}

#[test]
fn an_empty_store_explains_how_to_start() {
    let fixture = Fixture::new("empty");
    let mut app = fixture.app();
    let text = screen(&mut app);
    assert!(
        text.contains("Runs (0)") && text.contains("no runs yet"),
        "{text}"
    );
    assert!(text.contains("ounce.init"), "{text}");
    assert!(text.contains("select a run"));
    // Keys do nothing harmful when there is nothing to act on.
    for code in [
        KeyCode::Down,
        KeyCode::Char(' '),
        KeyCode::Right,
        KeyCode::Enter,
        KeyCode::Char('6'),
        KeyCode::Down,
        KeyCode::Char('/'),
        KeyCode::Char('a'),
        KeyCode::Esc,
        KeyCode::Char('z'),
    ] {
        press(&mut app, code);
        screen(&mut app);
    }
    assert!(!app.quit);
}

#[test]
fn help_quit_and_small_windows() {
    let fixture = Fixture::new("misc");
    fixture.populate();
    let mut app = fixture.app();

    press(&mut app, KeyCode::Char('?'));
    let text = screen(&mut app);
    assert!(
        text.contains("Keys") && text.contains("pin a run"),
        "{text}"
    );
    // Any key closes help, and is not also acted on.
    press(&mut app, KeyCode::Char('q'));
    assert!(!app.help && !app.quit);
    press(&mut app, KeyCode::Char('q'));
    assert!(app.quit);

    let mut app = fixture.app();
    app.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(app.quit, "ctrl-c quits from anywhere");

    // Too small to be useful: say so instead of drawing garbage.
    let mut app = fixture.app();
    assert!(render_to_text(&mut app, 30, 8).contains("larger window"));

    // Narrow: one pane at a time, following the focus.
    let narrow = render_to_text(&mut app, 60, 20);
    assert!(
        narrow.contains("Runs (3)") && !narrow.contains("Charts"),
        "{narrow}"
    );
    press(&mut app, KeyCode::Right);
    let narrow = render_to_text(&mut app, 60, 20);
    assert!(
        !narrow.contains("Runs (3)") && narrow.contains("1 Charts"),
        "{narrow}"
    );
    assert!(has_chart(&narrow));
}

#[test]
fn a_run_with_a_total_shows_how_far_along_it_is() {
    let fixture = Fixture::new("progress");
    let run = ounce::init("proj")
        .store(fixture.dir.join("store"))
        .name("long-haul")
        .capture_git(false)
        .system_interval(None)
        .flush_interval(Duration::from_millis(5))
        .total_steps(400)
        .start()
        .unwrap();
    for _ in 0..100 {
        run.log([("loss", 1.0)]);
        std::thread::sleep(Duration::from_millis(2));
    }
    run.write_output(false, "still going\n");
    run.flush().unwrap();
    let mut app = fixture.app();
    // Under the charts: the share done and the time left.
    let text = screen(&mut app);
    let status = text
        .lines()
        .find(|l| l.contains("long-haul running"))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(
        status.contains("step 99 · 25% · ") && status.contains(" left"),
        "{status}"
    );

    press(&mut app, KeyCode::Char('2'));
    let text = screen(&mut app);
    // A quarter of the bar is filled.
    assert!(
        text.contains("progress  ██████░░░░░░░░░░░░░░░░░░ 25% of 400 steps"),
        "{text}"
    );
    assert!(text.contains("speed") && text.contains("steps/s"), "{text}");
    assert!(
        text.contains("left") && text.contains("(done around "),
        "{text}"
    );

    // Asked to stop: the overview says so while the run is still going.
    app.current().unwrap().request_stop("plateau").unwrap();
    let text = screen(&mut app);
    assert!(
        text.contains("asked to stop") && text.contains(": plateau"),
        "{text}"
    );

    // New output arrives in the Output tab while it is open.
    press(&mut app, KeyCode::Char('4'));
    assert!(screen(&mut app).contains("still going"));
    run.write_output(true, "one more line\n");
    run.flush().unwrap();
    app.refresh_data();
    assert!(screen(&mut app).contains("one more line"));

    app.look = Look::Ascii;
    press(&mut app, KeyCode::Char('2'));
    let text = screen(&mut app);
    assert!(
        text.contains("progress  ######------------------ 25% of 400 steps"),
        "{text}"
    );
    assert!(text.is_ascii(), "{text}");

    run.finish().unwrap();
    app.refresh_runs().unwrap();
    let text = screen(&mut app);
    assert!(
        !text.contains(" left") && !text.contains("asked to stop"),
        "{text}"
    );
    assert!(text.contains("25% of 400 steps"), "{text}");
}

/// The legend line of a run under a zoomed chart.
fn legend_of(text: &str, run: &str) -> String {
    text.lines()
        .find(|l| l.contains(&format!(" {run}  ")) && (l.contains("last ") || l.contains(" at ")))
        .unwrap_or_else(|| panic!("no legend line for {run} in\n{text}"))
        .to_owned()
}

#[test]
fn a_zoomed_chart_can_be_read_off_and_zoomed_into() {
    let fixture = Fixture::new("cursor");
    fixture.populate();
    let mut app = fixture.app();
    press(&mut app, KeyCode::End);
    assert_eq!(app.current().unwrap().meta.name, "alpha");
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    assert!(app.zoom && app.pointer.is_none());
    // alpha logged acc = step / 60 for sixty steps.
    let text = screen(&mut app);
    assert!(legend_of(&text, "alpha").contains("last 0.9833"), "{text}");
    assert_eq!(app.span, Some((0.0, 59.0)));
    assert!(!text.contains('┊'), "no cursor yet:\n{text}");

    // Coming in from the right lands on the newest point.
    press(&mut app, KeyCode::Left);
    assert_eq!(app.pointer, Some(59.0));
    let text = screen(&mut app);
    let line = legend_of(&text, "alpha");
    assert!(line.contains("0.9833  at step 59"), "{line}");
    assert!(text.contains('┊'), "the cursor is drawn:\n{text}");
    assert!(
        text.contains("cursor") && text.contains("+ - zoom"),
        "{text}"
    );

    // Ten columns at a time, back towards the start.
    let before = app.pointer.unwrap();
    press(&mut app, KeyCode::Char('H'));
    let moved = before - app.pointer.unwrap();
    assert!(moved > 2.0 && moved < 15.0, "ten columns is {moved} steps");
    app.on_key(KeyEvent::new(KeyCode::Left, KeyModifiers::SHIFT));
    assert!((before - app.pointer.unwrap() - 2.0 * moved).abs() < 1e-9);
    for _ in 0..500 {
        press(&mut app, KeyCode::Left);
    }
    assert_eq!(app.pointer, Some(0.0), "it stops at the first point");
    let line = legend_of(&screen(&mut app), "alpha");
    assert!(line.contains(" 0  at step 0"), "{line}");

    // The value read off is the logged one, exactly.
    app.pointer = Some(30.2);
    let line = legend_of(&screen(&mut app), "alpha");
    assert!(line.contains("0.5  at step 30"), "{line}");
    // Other charts are read at the same place.
    press(&mut app, KeyCode::Down);
    assert_eq!(app.panel, 1);
    app.pointer = Some(30.2);
    let line = legend_of(&screen(&mut app), "alpha");
    assert!(
        line.contains("0.06452  at step 30"),
        "loss is 2 / 31 there: {line}"
    );

    // Zooming in halves the stretch around the cursor ...
    press(&mut app, KeyCode::Char('+'));
    let (from, to) = app.window.unwrap();
    assert!(
        (to - from - 29.5).abs() < 1e-9 && from < 30.2 && to > 30.2,
        "{from}..{to}"
    );
    let text = screen(&mut app);
    assert!(text.contains("from 15 to 45"), "{text}");
    assert!(legend_of(&text, "alpha").contains("at step 30"), "{text}");
    // ... the axis shows just that stretch ...
    let axis = text
        .lines()
        .find(|l| l.contains("20") && l.contains("40"))
        .unwrap();
    assert!(!axis.contains(" 0 ") && !axis.contains("50"), "{axis}");
    // ... and walking past its edge moves it along.
    for _ in 0..200 {
        press(&mut app, KeyCode::Right);
    }
    let (from, to) = app.window.unwrap();
    assert_eq!((app.pointer, to), (Some(59.0), 59.0));
    assert!((to - from - 29.5).abs() < 1e-9);
    // Further in, then all the way out again.
    press(&mut app, KeyCode::Char('='));
    let (from, to) = app.window.unwrap();
    assert!(
        (to - from - 14.75).abs() < 1e-9 && to == 59.0,
        "{from}..{to}"
    );
    press(&mut app, KeyCode::Char('-'));
    press(&mut app, KeyCode::Char('-'));
    assert_eq!(app.window, None);
    press(&mut app, KeyCode::Char('+'));
    press(&mut app, KeyCode::Char('0'));
    assert_eq!((app.window, app.pointer), (None, None));

    // Escape backs out one thing at a time.
    press(&mut app, KeyCode::Left);
    press(&mut app, KeyCode::Char('+'));
    press(&mut app, KeyCode::Esc);
    assert!(app.pointer.is_none() && app.window.is_some() && app.zoom);
    press(&mut app, KeyCode::Esc);
    assert!(app.window.is_none() && app.zoom);
    press(&mut app, KeyCode::Esc);
    assert!(!app.zoom);
    // The stretch shown is the one asked for, even where the data stops
    // short of it: the axis and the line above the charts must agree.
    press(&mut app, KeyCode::Enter);
    app.window = Some((30.0, 90.0));
    let text = screen(&mut app);
    assert!(text.contains("from 30 to 90"), "{text}");
    let axis = text
        .lines()
        .find(|l| l.contains("40") && l.contains("60"))
        .unwrap_or_else(|| panic!("no axis in\n{text}"));
    assert!(axis.contains("80"), "the axis runs on to 90: {axis}");

    // A place along the steps means nothing along another axis: changing
    // the axis drops the cursor and the stretch.
    app.window = None;
    press(&mut app, KeyCode::Left);
    press(&mut app, KeyCode::Char('+'));
    assert!(app.pointer.is_some() && app.window.is_some());
    press(&mut app, KeyCode::Char('x'));
    assert_eq!(
        (app.x.clone(), app.pointer, app.window),
        (XKind::Time, None, None)
    );
    press(&mut app, KeyCode::Char('x'));
    press(&mut app, KeyCode::Esc);
    assert!(!app.zoom);

    // Outside a zoomed chart the arrows move between charts, as before.
    press(&mut app, KeyCode::Home);
    press(&mut app, KeyCode::Right);
    assert_eq!((app.panel, app.pointer), (1, None));
}

#[test]
fn charts_can_be_drawn_against_a_metric_or_a_setting() {
    let fixture = Fixture::new("xaxis");
    // Three runs that differ in their learning rate.
    for (name, lr) in [("slow", 0.0001), ("mid", 0.01), ("fast", 1.0)] {
        let run = ounce::init("proj")
            .store(fixture.dir.join("store"))
            .name(name)
            .capture_git(false)
            .system_interval(None)
            .config(json!({"lr": lr, "optimizer": if lr > 0.5 { "sgd" } else { "adam" }}))
            .start()
            .unwrap();
        for step in 0..40u64 {
            run.log([
                ("loss", lr + 1.0 / (step as f64 + 1.0)),
                ("epoch", (step / 10) as f64),
            ]);
        }
        run.finish().unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut app = fixture.app();
    assert_eq!(app.x, XKind::Step);

    // Against another metric.
    press(&mut app, KeyCode::Char('X'));
    assert_eq!(app.input, Some(Input::XAxis));
    let text = screen(&mut app);
    assert!(
        text.contains("draw against: ") && text.contains("esc cancels"),
        "{text}"
    );
    type_text(&mut app, "epoch");
    press(&mut app, KeyCode::Enter);
    assert_eq!((app.input, &app.x), (None, &XKind::Metric("epoch".into())));
    let text = screen(&mut app);
    assert!(text.contains("against epoch"), "{text}");
    // The horizontal axis now runs over the epochs, 0 to 3.
    assert!(
        text.lines()
            .any(|l| l.contains(" 1 ") && l.contains(" 2 ") && l.contains('3')),
        "{text}"
    );
    assert!(has_chart(&text));

    // Against a setting: one point for each listed run, not just the
    // selected one.
    press(&mut app, KeyCode::Char('X'));
    type_text(&mut app, "lr");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.x, XKind::Config("lr".into()));
    let text = screen(&mut app);
    assert!(text.contains("each run's last value against lr"), "{text}");
    assert!(text.contains(" loss  3 runs"), "{text}");
    assert_eq!(
        text.matches('●').count(),
        3 + 3,
        "a mark per run on each of the two charts:\n{text}"
    );
    // Learning rates four orders of magnitude apart: a log axis.
    assert!(text.contains("0.0001") && text.contains("0.01"), "{text}");
    // Zoomed, it names the runs at the extremes.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Right);
    assert_eq!(app.panel, 1);
    press(&mut app, KeyCode::Enter);
    let text = screen(&mut app);
    assert!(text.contains("lowest 0.0251 (slow, lr 0.0001)"), "{text}");
    assert!(text.contains("highest 1.025 (fast, lr 1)"), "{text}");
    // There is no "along" a chart of points: the cursor keys do nothing.
    press(&mut app, KeyCode::Left);
    assert_eq!(app.pointer, None);
    press(&mut app, KeyCode::Esc);

    // A setting that is not a number gets a place per name.
    press(&mut app, KeyCode::Char('X'));
    type_text(&mut app, "optimizer");
    press(&mut app, KeyCode::Enter);
    let text = screen(&mut app);
    let axis = text
        .lines()
        .find(|l| l.contains("adam"))
        .expect("names on the axis");
    assert!(
        axis.find("adam").unwrap() < axis.find("sgd").unwrap(),
        "{text}"
    );

    // Something that is neither is said, once, and changes nothing.
    press(&mut app, KeyCode::Char('X'));
    type_text(&mut app, "nonsense");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.x, XKind::Config("optimizer".into()));
    let text = screen(&mut app);
    assert!(
        text.contains("'nonsense' is not step, time, a logged metric"),
        "{text}"
    );
    press(&mut app, KeyCode::Char('j'));
    assert!(!screen(&mut app).contains("nonsense"));
    // Escape while typing changes nothing either.
    press(&mut app, KeyCode::Char('X'));
    type_text(&mut app, "epoch");
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.x, XKind::Config("optimizer".into()));

    // `x` goes back to the step, then to time and back.
    press(&mut app, KeyCode::Char('x'));
    assert_eq!(app.x, XKind::Step);
    press(&mut app, KeyCode::Char('x'));
    assert_eq!(app.x, XKind::Time);
    assert!(screen(&mut app).contains("against time"));
    press(&mut app, KeyCode::Char('x'));
    assert_eq!(app.x, XKind::Step);

    // All of it in ASCII too.
    app.look = Look::Ascii;
    for word in ["epoch", "lr", "optimizer"] {
        press(&mut app, KeyCode::Char('X'));
        type_text(&mut app, word);
        assert!(screen(&mut app).is_ascii());
        press(&mut app, KeyCode::Enter);
        let text = screen(&mut app);
        assert!(text.is_ascii(), "{word}:\n{text}");
    }
}

#[test]
fn a_copy_of_a_remote_store_says_whose_it_is_and_how_fresh() {
    let fixture = Fixture::new("mirror");
    fixture.populate();
    let store = fixture.store();
    let mut app = fixture.app();
    let header = |app: &mut App| screen(app).lines().next().unwrap().to_owned();
    assert!(
        header(&mut app).contains("/store"),
        "a local store shows its path"
    );

    store
        .set_mirror(&ounce::Mirror {
            source: "gpu:work/project".into(),
            synced: ounce::now() - 90.0,
        })
        .unwrap();
    app.refresh_runs().unwrap();
    let line = header(&mut app);
    assert!(
        line.starts_with(" ounce  gpu:work/project · synced 1m ago"),
        "{line}"
    );
    assert!(!line.contains("/store"), "{line}");

    // A sync that is failing in the background is said, not hidden.
    let problem = std::sync::Arc::new(std::sync::Mutex::new(None));
    app.sync_problem = Some(std::sync::Arc::clone(&problem));
    assert!(header(&mut app).contains("synced 1m ago"));
    *problem.lock().unwrap() = Some("cannot reach gpu:work/project: timed out".to_owned());
    let line = header(&mut app);
    assert!(
        line.contains("gpu:work/project · sync failed: cannot reach gpu:work/project: timed out"),
        "{line}"
    );
    *problem.lock().unwrap() = None;
    assert!(header(&mut app).contains("synced 1m ago"));

    // Runs in a copy are judged as of the sync: nothing here can know that
    // a run over there has since died.
    let live = fixture.start("still-going");
    live.log([("loss", 1.0)]);
    live.flush().unwrap();
    store
        .set_mirror(&ounce::Mirror {
            source: "gpu:work/project".into(),
            synced: ounce::now(),
        })
        .unwrap();
    app.refresh_runs().unwrap();
    app.now += 3600.0;
    assert!(screen(&mut app).contains("still-going running"));
    live.finish().unwrap();
}

#[test]
fn the_style_key_redraws_everything_in_the_next_style() {
    let fixture = Fixture::new("style");
    fixture.populate();
    let mut app = fixture.app();
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Down);
    assert_eq!(app.current().unwrap().meta.name, "alpha");

    // Blocks: solid curves, rounded frames.
    assert_eq!(app.look, Look::Blocks);
    let text = screen(&mut app);
    assert!(text.starts_with(" ounce "), "{text}");
    assert!(has_chart(&text) && has_sextants(&text), "{text}");
    assert!(
        text.contains("╭ Runs (3) ─") && text.contains('╰'),
        "{text}"
    );
    assert!(!has_braille(&text), "{text}");

    // Line: one stroke per run.
    press(&mut app, KeyCode::Char('d'));
    assert_eq!(app.look, Look::Line);
    let text = screen(&mut app);
    assert!(has_chart(&text) && text.contains("─╮") && text.contains("╰─"));
    assert!(!has_braille(&text) && !has_sextants(&text), "{text}");

    press(&mut app, KeyCode::Char('d'));
    assert_eq!(app.look, Look::Braille);
    let text = screen(&mut app);
    assert!(has_chart(&text) && has_braille(&text), "{text}");
    assert!(!has_sextants(&text), "{text}");

    press(&mut app, KeyCode::Char('d'));
    assert_eq!(app.look, Look::Ascii);
    let text = screen(&mut app);
    assert!(text.is_ascii(), "{text}");
    // Still a chart with an axis, a frame, and the run list's marks.
    assert!(text.contains("0.0 +") && text.contains("++---"), "{text}");
    assert!(
        text.contains(". Runs (3) -") && text.contains("'----"),
        "{text}"
    );
    assert!(
        text.contains("v alpha") && text.contains("x gamma"),
        "{text}"
    );

    press(&mut app, KeyCode::Char('d'));
    assert_eq!(app.look, Look::Blocks);
}

#[test]
fn the_ascii_style_never_leaves_ascii() {
    let fixture = Fixture::new("ascii");
    fixture.populate();
    let live = fixture.start("delta");
    live.log([("loss", 0.5)]);
    live.flush().unwrap();
    let mut app = fixture.app();
    app.look = Look::Ascii;
    let check = |app: &mut App, what: &str| {
        for (width, height) in [(140, 40), (100, 30), (60, 20)] {
            let text = render_to_text(app, width, height);
            let odd: String = text.chars().filter(|c| !c.is_ascii()).collect();
            assert!(
                odd.is_empty(),
                "{what} at {width}x{height} draws {odd:?}:\n{text}"
            );
        }
    };
    // The run that is still going, then every tab of the fullest run.
    check(&mut app, "live run");
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::End);
    assert_eq!(app.current().unwrap().meta.name, "alpha");
    check(&mut app, "two runs");
    press(&mut app, KeyCode::Char('c'));
    for tab in '1'..='7' {
        press(&mut app, KeyCode::Char(tab));
        check(&mut app, &format!("tab {tab}"));
        press(&mut app, KeyCode::Right);
        check(&mut app, &format!("tab {tab} focused"));
        press(&mut app, KeyCode::Left);
    }
    press(&mut app, KeyCode::Char('1'));
    press(&mut app, KeyCode::Right);
    for key in ['s', 'y', 'x', 'z', 'h', '+', 'H'] {
        press(&mut app, KeyCode::Char(key));
        check(&mut app, &format!("after {key}"));
    }
    assert!(app.zoom && app.pointer.is_some() && app.window.is_some());
    press(&mut app, KeyCode::Char('0'));
    press(&mut app, KeyCode::Char('/'));
    type_text(&mut app, "lo");
    check(&mut app, "typing a filter");
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Char('?'));
    check(&mut app, "help");
    let help = screen(&mut app);
    assert!(
        help.contains("j k  arrows") && help.contains("* v x ! #"),
        "{help}"
    );
    live.finish().unwrap();
}

#[test]
fn no_size_or_state_makes_drawing_panic() {
    let fixture = Fixture::new("sizes");
    fixture.populate();
    let mut app = fixture.app();
    press(&mut app, KeyCode::End);
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Up);
    let sizes: Vec<(u16, u16)> = (10..=58)
        .step_by(6)
        .flat_map(|h| (20..=230).step_by(15).map(move |w| (w, h)))
        .chain([
            (1, 1),
            (0, 0),
            (500, 3),
            (3, 300),
            (41, 11),
            (80, 10),
            (110, 10),
        ])
        .collect();
    for tab in ['1', '2', '3', '4', '5', '6'] {
        press(&mut app, KeyCode::Char(tab));
        for focus_main in [false, true] {
            press(
                &mut app,
                if focus_main {
                    KeyCode::Right
                } else {
                    KeyCode::Esc
                },
            );
            for zoom in [false, true] {
                if zoom {
                    press(&mut app, KeyCode::Enter);
                }
                for &(width, height) in &sizes {
                    let text = render_to_text(&mut app, width, height);
                    assert_eq!(text.lines().count(), height as usize);
                }
                if zoom {
                    press(&mut app, KeyCode::Esc);
                }
            }
        }
        press(&mut app, KeyCode::Esc);
        press(&mut app, KeyCode::Esc);
    }
    // Scrolling far past either end of every text view stays in bounds.
    for tab in ['2', '3', '6'] {
        press(&mut app, KeyCode::Char(tab));
        press(&mut app, KeyCode::Right);
        for code in [
            KeyCode::PageDown,
            KeyCode::PageDown,
            KeyCode::End,
            KeyCode::Down,
            KeyCode::PageUp,
            KeyCode::Home,
            KeyCode::Up,
        ] {
            press(&mut app, code);
            render_to_text(&mut app, 100, 12);
        }
        press(&mut app, KeyCode::Left);
    }
}

/// The words of a line of the main pane, without the border it ends in.
fn words(line: &str) -> Vec<&str> {
    line.trim_end_matches(['│', ' '])
        .split_whitespace()
        .collect()
}

/// What is in the main pane, without the list of runs beside it: a line of
/// the screen has a part of each.
fn main_pane(text: &str) -> String {
    text.lines()
        .map(|line| {
            line.split_once("\u{2502}\u{2502}")
                .map_or(line, |(_, main)| main)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn a_chart_of_ones_own_is_put_together_kept_and_changed() {
    let fixture = Fixture::new("custom");
    fixture.populate();
    let mut app = fixture.app();
    press(&mut app, KeyCode::End);
    assert_eq!(app.current().unwrap().meta.name, "alpha");
    assert!(screen(&mut app).contains(" 2 metrics"));

    // The form: what kind of chart, of which metrics, against what.
    press(&mut app, KeyCode::Char('a'));
    assert!(app.builder.is_some());
    let text = screen(&mut app);
    for part in [
        " Add a chart ",
        "kind      [lines]  1 of 10, arrows change it",
        "one or more metrics as curves",
        "metrics   none yet",
        "against   step",
        "scale     [linear]  log",
        "the chart appears here",
        "enter keep it",
    ] {
        assert!(text.contains(part), "{part:?} is missing:\n{text}");
    }
    // Kept as it is, it would be a chart of nothing: said, and the cursor
    // put where the answer goes.
    press(&mut app, KeyCode::Enter);
    let text = screen(&mut app);
    assert!(
        app.builder.is_some() && text.contains("choose a metric"),
        "{text}"
    );
    // Every metric that any listed run has, not only the run on the charts.
    for metric in ["[ ] acc", "[ ] grad_norm", "[ ] loss"] {
        assert!(text.contains(metric), "{metric}:\n{text}");
    }
    // Marked with the space bar; the chart beside the form follows.
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Char(' '));
    let text = screen(&mut app);
    assert!(
        text.contains("[x] acc") && text.contains("> [x] loss") && text.contains("2 of 3 marked"),
        "{text}"
    );
    assert!(
        text.contains("acc, loss  acc 0.9833 loss 0.03333"),
        "the chart as it stands, with each metric's last value:\n{text}"
    );
    // Typing narrows a list, and esc widens it again before it leaves.
    type_text(&mut app, "gr");
    let text = screen(&mut app);
    assert!(
        text.contains("/gr") && text.contains("> [ ] grad_norm"),
        "{text}"
    );
    assert!(!text.contains("[x] acc"), "{text}");
    press(&mut app, KeyCode::Esc);
    assert!(app.builder.is_some(), "esc first clears what was typed");
    assert!(screen(&mut app).contains("[x] acc"));
    // A name of one's own for it.
    press(&mut app, KeyCode::BackTab);
    press(&mut app, KeyCode::BackTab);
    assert!(screen(&mut app).contains("title     "));
    type_text(&mut app, "bothh");
    press(&mut app, KeyCode::Backspace);
    press(&mut app, KeyCode::Enter);

    // It is on the board, first, with the cursor on it.
    assert!(app.builder.is_none());
    assert_eq!(app.board.charts.len(), 1);
    assert_eq!((app.focus, app.panel), (Focus::Main, 0));
    let text = screen(&mut app);
    assert!(text.contains(" 1 of your own, 2 metrics"), "{text}");
    assert!(text.contains(" both  acc 0.9833 loss 0.03333"), "{text}");
    assert!(
        text.contains("e change") && text.contains("D remove") && text.contains("a add chart"),
        "{text}"
    );
    // And in the store, for the next time and the next person.
    let kept = fs::read_to_string(fixture.dir.join("store/charts.json")).unwrap();
    assert!(
        kept.contains("\"both\"") && kept.contains("\"lines\""),
        "{kept}"
    );
    let mut again = fixture.app();
    assert_eq!(again.board.charts, app.board.charts);
    assert!(screen(&mut again).contains(" both "));

    // With several runs on the charts each keeps its colour, and the
    // metrics are told apart by a mark, on the curve and in the legend.
    press(&mut app, KeyCode::Left);
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Up);
    press(&mut app, KeyCode::Right);
    let text = screen(&mut app);
    assert!(text.contains(" both  ● acc ■ loss"), "{text}");
    press(&mut app, KeyCode::Enter);
    let text = screen(&mut app);
    assert!(app.zoom);
    for (mark, rest) in [
        ('●', "alpha  acc  last 0.9833"),
        ('■', "alpha  loss  last 0.03333"),
        ('■', "beta  loss  last 0.075"),
    ] {
        let found = text
            .lines()
            .any(|line| line.contains(rest) && line.contains(mark));
        assert!(found, "{mark} {rest}:\n{text}");
    }
    assert!(
        !text.contains("beta  acc"),
        "beta never logged acc:\n{text}"
    );
    // A cursor reads every curve off, as on any chart.
    press(&mut app, KeyCode::Left);
    assert!(app.pointer.is_some());
    assert!(screen(&mut app).contains("at step 59"));
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Esc);
    assert!(!app.zoom);

    // Its scale is its own: `y` on it leaves the other charts alone.
    press(&mut app, KeyCode::Char('y'));
    assert!(app.board.charts[0].log && !app.log_y);
    assert!(fixture.app().board.charts[0].log, "and it is kept");
    press(&mut app, KeyCode::Char('y'));
    press(&mut app, KeyCode::Right);
    assert_eq!(app.panel, 1);
    press(&mut app, KeyCode::Char('y'));
    assert!(app.log_y && !app.board.charts[0].log);
    press(&mut app, KeyCode::Char('y'));
    // The charts drawn for every metric are not the user's to change.
    for key in ['e', 'D', '<', '>'] {
        press(&mut app, KeyCode::Char(key));
        assert!(app.builder.is_none() && app.board.charts.len() == 1);
        assert!(screen(&mut app).contains("a adds one of your own"), "{key}");
    }
    press(&mut app, KeyCode::Left);
    assert_eq!(app.panel, 0);

    // Changed in the same form, which opens as the chart is.
    press(&mut app, KeyCode::Char('e'));
    let text = screen(&mut app);
    assert!(
        text.contains(" Change a chart ") && text.contains("acc, loss"),
        "{text}"
    );
    assert!(text.contains("title     both"), "{text}");
    // Bars have one metric: the first that was marked stays.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Right);
    let text = screen(&mut app);
    assert!(
        text.contains("[bars]  3 of 10") && text.contains("metric    acc"),
        "{text}"
    );
    assert!(text.contains("a bar for each run"), "{text}");
    assert!(
        text.contains("value     [last]  min   max   mean"),
        "{text}"
    );
    assert!(
        !text.contains("against"),
        "bars are not drawn against anything:\n{text}"
    );
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.board.charts.len(), 1, "changed, not added");
    assert_eq!(app.board.charts[0].metrics, ["acc"]);

    // A second one, and their order.
    press(&mut app, KeyCode::Char('a'));
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.board.charts.len(), 2);
    assert_eq!(app.panel, 1, "the cursor is on the new one");
    assert_eq!(app.board.charts[1].metrics, ["grad_norm"]);
    press(&mut app, KeyCode::Char('<'));
    assert_eq!(app.panel, 0);
    assert_eq!(app.board.charts[0].metrics, ["grad_norm"]);
    press(&mut app, KeyCode::Char('<'));
    assert_eq!(app.panel, 0, "it is the first already");
    press(&mut app, KeyCode::Char('>'));
    assert_eq!(app.panel, 1);
    assert_eq!(app.board.charts[1].metrics, ["grad_norm"]);
    assert_eq!(
        fixture.app().board.charts,
        app.board.charts,
        "the order is kept too"
    );

    // The filter finds them by name and by metric, like the others.
    press(&mut app, KeyCode::Char('/'));
    type_text(&mut app, "both");
    press(&mut app, KeyCode::Enter);
    let text = screen(&mut app);
    assert!(
        text.contains(" both ") && !text.contains("grad_norm"),
        "{text}"
    );
    press(&mut app, KeyCode::Char('>'));
    assert!(screen(&mut app).contains("clear the filter"));
    press(&mut app, KeyCode::Esc);

    // Removed, and put back by the key the footer names.
    press(&mut app, KeyCode::Home);
    press(&mut app, KeyCode::Char('D'));
    assert_eq!(app.board.charts.len(), 1);
    let text = screen(&mut app);
    assert!(text.contains("removed \"both\": u puts it back"), "{text}");
    assert_eq!(fixture.app().board.charts.len(), 1);
    press(&mut app, KeyCode::Char('u'));
    assert_eq!(app.board.charts.len(), 2);
    assert_eq!(app.board.charts[0].title, "both");
    assert_eq!(fixture.app().board.charts.len(), 2);
    press(&mut app, KeyCode::Char('u'));
    assert_eq!(
        app.board.charts.len(),
        2,
        "there is nothing more to put back"
    );

    // Leaving the form keeps nothing, and the keys are the dashboard's again.
    press(&mut app, KeyCode::Char('a'));
    type_text(&mut app, "q");
    assert!(!app.quit, "in the form a letter is a letter");
    press(&mut app, KeyCode::Esc);
    assert!(app.builder.is_none());
    assert_eq!(app.board.charts.len(), 2);
    // The other views have no charts to add to.
    press(&mut app, KeyCode::Char('2'));
    press(&mut app, KeyCode::Char('a'));
    assert!(app.builder.is_none());
}

#[test]
fn bars_and_points_put_the_runs_side_by_side() {
    let fixture = Fixture::new("bars");
    for (name, lr) in [("slow", 0.0001), ("mid", 0.01), ("fast", 1.0)] {
        let run = ounce::init("proj")
            .store(fixture.dir.join("store"))
            .name(name)
            .capture_git(false)
            .system_interval(None)
            .config(json!({"lr": lr, "optimizer": if lr > 0.5 { "sgd" } else { "adam" }}))
            .start()
            .unwrap();
        for step in 0..40u64 {
            run.log([
                ("loss", lr + 1.0 / (step as f64 + 1.0)),
                ("epoch", (step / 10) as f64),
            ]);
        }
        run.finish().unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
    let broken = ounce::init("proj")
        .store(fixture.dir.join("store"))
        .name("broken")
        .capture_git(false)
        .system_interval(None)
        .start()
        .unwrap();
    broken.log([("loss", f64::NAN)]);
    broken.fail("diverged").unwrap();
    let mut app = fixture.app();
    let bar = |line: &str| line.chars().filter(|c| *c == '█').count();
    // The row of a run in a chart of bars: its name, then its bar or "nan".
    let row = |text: &str, name: &str| -> String {
        text.lines()
            .find(|line| line.contains(name) && (line.contains('█') || line.contains("nan")))
            .unwrap_or_else(|| panic!("no row for {name}:\n{text}"))
            .to_owned()
    };

    // Bars: one for each listed run, whichever are on the charts.
    press(&mut app, KeyCode::Char('a'));
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Tab);
    // Where one is to be chosen, it is the one the cursor is on.
    assert!(screen(&mut app).contains("> epoch"));
    press(&mut app, KeyCode::Down);
    let text = screen(&mut app);
    assert!(
        text.contains("> loss") && text.contains("2 to choose from"),
        "{text}"
    );
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains(" loss by run  last value of 4 runs"),
        "{text}"
    );
    // Smallest first, each as long as its value is large, and what is not
    // a number last and without a bar.
    let rows: Vec<String> = ["slow ", "mid ", "fast ", "broken "]
        .iter()
        .map(|name| row(&text, name))
        .collect();
    let at = |row: &str| text.lines().position(|line| line == row).unwrap();
    assert!(at(&rows[0]) < at(&rows[1]) && at(&rows[1]) < at(&rows[2]));
    assert!(at(&rows[2]) < at(&rows[3]));
    assert!(rows[0].contains("0.0251") && rows[1].contains("0.035") && rows[2].contains("1.025"));
    assert!(
        bar(&rows[0]) >= 1 && bar(&rows[0]) < bar(&rows[2]) / 10,
        "{text}"
    );
    assert!(bar(&rows[3]) == 0 && rows[3].contains("nan"), "{text}");
    // On a log scale the small ones can be told apart.
    let linear = bar(&rows[1]) - bar(&rows[0]);
    press(&mut app, KeyCode::Char('y'));
    let text = main_pane(&screen(&mut app));
    assert!(text.contains("last value of 4 runs, log scale"), "{text}");
    assert!(
        bar(&row(&text, "mid ")) - bar(&row(&text, "slow ")) > linear,
        "{text}"
    );
    // Another value of each run.
    press(&mut app, KeyCode::Char('e'));
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    // A run that never logged a number has no highest one, and no row.
    assert!(text.contains("highest value of 3 runs"), "{text}");
    assert!(
        row(&text, "fast ")
            .trim_end_matches(['│', ' '])
            .ends_with(" 2"),
        "the largest of fast's values is 2:\n{text}"
    );

    // Points against a setting: one for each run. The kinds go round.
    press(&mut app, KeyCode::Char('a'));
    for _ in 0..5 {
        press(&mut app, KeyCode::Left);
    }
    let text = screen(&mut app);
    assert!(text.contains("[points]  6 of 10"), "{text}");
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Tab);
    let text = screen(&mut app);
    for choice in [
        "> lr (a setting)",
        "optimizer (a setting)",
        "epoch",
        "4 to choose from",
    ] {
        assert!(text.contains(choice), "{choice}:\n{text}");
    }
    assert!(
        text.contains("loss against lr  3 runs"),
        "the chart beside it:\n{text}"
    );
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.board.charts[1].against, "config:lr");
    let text = screen(&mut app);
    assert!(text.contains(" loss against lr  3 runs"), "{text}");
    assert!(has_chart(&text));

    // Points against another metric: each run's own, step by step.
    press(&mut app, KeyCode::Char('a'));
    for _ in 0..5 {
        press(&mut app, KeyCode::Right);
    }
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Tab);
    type_text(&mut app, "epo");
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.board.charts[2].against, "metric:epoch");
    assert_eq!(app.board.charts[2].name(), "loss against epoch");
    assert!(screen(&mut app).contains(" loss against epoch "));

    // A chart of a metric that no run has: it is there, and says what it
    // lacks.
    fs::write(
        fixture.dir.join("store/charts.json"),
        r#"{"charts": [
            {"kind": "lines", "metrics": ["val/acc"], "against": "time"},
            {"kind": "pie", "metrics": ["loss"]},
            {"kind": "bars", "metrics": ["val/acc"]}
        ]}"#,
    )
    .unwrap();
    let mut app = fixture.app();
    assert_eq!(app.board.charts.len(), 2);
    let text = screen(&mut app);
    assert!(
        text.contains("no run on the charts has logged val/acc"),
        "{text}"
    );
    assert!(text.contains("no run here has logged val/acc"), "{text}");
    // A kind from a later version is not this build's to draw, or to drop.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Char('D'));
    let kept = fs::read_to_string(fixture.dir.join("store/charts.json")).unwrap();
    assert!(
        kept.contains("\"pie\"") && !kept.contains("\"time\""),
        "{kept}"
    );

    // A file that is not what ounce wrote does not stop the dashboard, and
    // is set aside, not written over.
    fs::write(fixture.dir.join("store/charts.json"), "not json").unwrap();
    let mut app = fixture.app();
    assert!(app.board.charts.is_empty());
    assert!(screen(&mut app).contains("charts.json is not what ounce wrote"));
    press(&mut app, KeyCode::Char('a'));
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Enter);
    assert_eq!(fixture.app().board.charts.len(), 1);
    assert_eq!(
        fs::read_to_string(fixture.dir.join("store/charts.json.unreadable")).unwrap(),
        "not json"
    );

    // Where nothing was logged there is nothing to chart, and that is said.
    let empty = Fixture::new("bars-empty");
    empty.start("nothing").finish().unwrap();
    let mut app = empty.app();
    press(&mut app, KeyCode::Char('a'));
    press(&mut app, KeyCode::Enter);
    assert!(app.builder.is_some());
    assert!(screen(&mut app).contains("no run here has logged a metric yet"));
}

#[test]
fn the_form_and_the_charts_made_in_it_fit_every_window_and_style() {
    let fixture = Fixture::new("custom-sizes");
    fixture.populate();
    fs::write(
        fixture.dir.join("store/charts.json"),
        r#"{"charts": [
            {"kind": "lines", "metrics": ["loss", "acc", "grad_norm"], "title": "all of them"},
            {"kind": "bars", "metrics": ["loss"], "value": "min", "log": true},
            {"kind": "points", "metrics": ["loss"], "against": "config:lr"},
            {"kind": "points", "metrics": ["loss"], "against": "metric:acc"},
            {"kind": "lines", "metrics": ["loss"], "against": "time", "log": true},
            {"kind": "bands", "metrics": ["loss"], "by": "lr"},
            {"kind": "boxes", "metrics": ["loss"], "by": "lr", "log": true},
            {"kind": "boxes", "metrics": ["acc"], "value": "mean"},
            {"kind": "heatmap", "metrics": ["loss"], "against": "config:lr", "by": "model.depth"},
            {"kind": "histogram", "metrics": ["loss"], "log": true},
            {"kind": "violins", "metrics": ["loss"], "by": "lr", "log": true},
            {"kind": "violins", "metrics": ["acc"]},
            {"kind": "density", "metrics": ["loss"]},
            {"kind": "cumulative", "metrics": ["loss"], "by": "lr", "log": true}
        ]}"#,
    )
    .unwrap();
    let sizes: Vec<(u16, u16)> = [10, 16, 40]
        .into_iter()
        .flat_map(|h| [20, 50, 80, 110, 200].map(move |w| (w, h)))
        .chain([(0, 0), (1, 1), (40, 10), (41, 11), (500, 3), (3, 300)])
        .collect();
    for look in [Look::Blocks, Look::Ascii] {
        let mut app = fixture.app();
        app.look = look;
        assert_eq!(app.board.charts.len(), 14);
        let check = |app: &mut App, what: &str| {
            for &(width, height) in &sizes {
                let text = render_to_text(app, width, height);
                assert_eq!(text.lines().count(), height as usize, "{what}");
                if look == Look::Ascii {
                    let odd: String = text.chars().filter(|c| !c.is_ascii()).collect();
                    assert!(
                        odd.is_empty(),
                        "{what} at {width}x{height} draws {odd:?}:\n{text}"
                    );
                }
            }
        };
        // Each of the charts, in the grid and on its own, for one run and
        // for several.
        for pinned in [false, true] {
            if pinned {
                press(&mut app, KeyCode::Char(' '));
                press(&mut app, KeyCode::Down);
                press(&mut app, KeyCode::Char(' '));
                press(&mut app, KeyCode::Down);
            }
            press(&mut app, KeyCode::Right);
            assert_eq!((app.focus, app.panel), (Focus::Main, 0));
            for chart in 0..14 {
                assert_eq!(app.selected_mine(), Some(chart));
                check(&mut app, &format!("chart {chart}"));
                press(&mut app, KeyCode::Enter);
                check(&mut app, &format!("chart {chart} zoomed"));
                press(&mut app, KeyCode::Left);
                press(&mut app, KeyCode::Char('+'));
                check(&mut app, &format!("chart {chart} with a cursor"));
                press(&mut app, KeyCode::Char('0'));
                press(&mut app, KeyCode::Esc);
                assert!(!app.zoom, "chart {chart}");
                press(&mut app, KeyCode::Right);
            }
            press(&mut app, KeyCode::Home);
            press(&mut app, KeyCode::Esc);
            assert_eq!(app.focus, Focus::Runs);
        }
        // The form, on every one of its lines, for every kind of chart.
        press(&mut app, KeyCode::Right);
        for kind in 0..10 {
            press(&mut app, KeyCode::Char('a'));
            for _ in 0..kind {
                press(&mut app, KeyCode::Right);
            }
            for line in 0..7 {
                check(&mut app, &format!("form of kind {kind}, line {line}"));
                type_text(&mut app, "o");
                check(
                    &mut app,
                    &format!("form of kind {kind}, line {line}, typed into"),
                );
                press(&mut app, KeyCode::Backspace);
                press(&mut app, KeyCode::Char(' '));
                press(&mut app, KeyCode::Tab);
            }
            press(&mut app, KeyCode::Esc);
            press(&mut app, KeyCode::Esc);
            assert!(app.builder.is_none());
        }
        press(&mut app, KeyCode::Char('?'));
        check(&mut app, "help");
        let help = screen(&mut app);
        assert!(help.contains("add a chart of your own"), "{help}");
    }
}

/// Twelve runs of a sweep: three learning rates, two batch sizes, two seeds.
fn sweep(fixture: &Fixture) {
    for (i, lr) in [0.001, 0.01, 0.1].into_iter().enumerate() {
        for batch in [32, 64] {
            for seed in [0, 1] {
                let run = ounce::init("proj")
                    .store(fixture.dir.join("store"))
                    .name(format!("lr{lr}-b{batch}-s{seed}"))
                    .capture_git(false)
                    .system_interval(None)
                    .config(json!({
                        "lr": lr, "batch_size": batch, "seed": seed,
                        "optimizer": if i == 2 { "sgd" } else { "adam" },
                    }))
                    .start()
                    .unwrap();
                let floor = lr * f64::from(batch) / 32.0 + f64::from(seed) * 0.02;
                for step in 0..50u64 {
                    let x = step as f64;
                    run.log([
                        ("loss", floor + 1.0 / (x + 1.0)),
                        ("acc", 1.0 - floor - 0.5 / (x + 1.0)),
                    ]);
                }
                run.finish().unwrap();
            }
        }
    }
}

#[test]
fn a_sweep_is_seen_whole_in_a_heatmap_boxes_bands_and_histograms() {
    let fixture = Fixture::new("sweep");
    sweep(&fixture);
    let mut app = fixture.app();
    assert_eq!(app.total_runs(), 12);
    // The lines of the main pane that begin with `label`.
    let line = |text: &str, label: &str| -> String {
        text.lines()
            .find(|line| line.trim_start().starts_with(label))
            .unwrap_or_else(|| panic!("no line for {label:?}:\n{text}"))
            .to_owned()
    };

    // A heatmap, put together in the form: a metric by two settings.
    press(&mut app, KeyCode::Char('a'));
    for _ in 0..6 {
        press(&mut app, KeyCode::Right);
    }
    let text = screen(&mut app);
    assert!(
        text.contains("[heatmap]  7 of 10") && text.contains("a metric by two settings"),
        "{text}"
    );
    // Its two settings are two different ones from the start.
    assert!(
        text.contains("across    batch_size (a setting)") && text.contains("down      lr"),
        "{text}"
    );
    assert!(text.contains("value     [last]"), "{text}");
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Down);
    assert!(screen(&mut app).contains("> loss"));
    // Set to the same setting twice, it cannot be kept, and says so.
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Down);
    assert!(screen(&mut app).contains("> lr (a setting)"));
    press(&mut app, KeyCode::Enter);
    let text = screen(&mut app);
    assert!(
        app.builder.is_some() && text.contains("two different settings"),
        "{text}"
    );
    press(&mut app, KeyCode::Up);
    assert!(screen(&mut app).contains("> batch_size"));
    press(&mut app, KeyCode::Enter);
    assert!(app.builder.is_none());
    assert_eq!(app.board.charts[0].against, "config:lr");
    assert_eq!(app.board.charts[0].by, "batch_size");
    assert_eq!(app.board.charts[0].name(), "loss by lr and batch_size");

    // A cell for each pair: the mean of the runs that have it, here two
    // seeds each, and a patch that is denser the larger the number.
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains(
            " loss by lr and batch_size  last value, mean of the runs in a cell, 12 runs"
        ),
        "{text}"
    );
    let heading = line(&text, "batch_size");
    let places: Vec<usize> = ["0.001", " 0.01", " 0.1"]
        .iter()
        .map(|column| {
            heading
                .find(column)
                .unwrap_or_else(|| panic!("{column}: {heading}"))
        })
        .collect();
    assert!(places[0] < places[1] && places[1] < places[2], "{heading}");
    let (small, large) = (line(&text, "32 "), line(&text, "64 "));
    for cell in ["░░ 0.031", "░░ 0.04", "▒▒ 0.13"] {
        assert!(small.contains(cell), "{cell}: {small}");
    }
    for cell in ["░░ 0.032", "░░ 0.05", "██ 0.23"] {
        assert!(large.contains(cell), "{cell}: {large}");
    }
    // On a log scale the small numbers are told apart.
    press(&mut app, KeyCode::Char('y'));
    let text = main_pane(&screen(&mut app));
    assert!(text.contains("12 runs, log scale"), "{text}");
    assert!(
        line(&text, "32 ").contains("░░ 0.031") && line(&text, "64 ").contains("▒▒ 0.05"),
        "{text}"
    );
    // A pair that no run has is an empty cell, not a nought.
    let odd = ounce::init("proj")
        .store(fixture.dir.join("store"))
        .name("odd")
        .capture_git(false)
        .system_interval(None)
        .config(json!({"lr": 0.5, "batch_size": 128}))
        .start()
        .unwrap();
    odd.log([("loss", 0.4)]);
    odd.finish().unwrap();
    app.refresh_runs().unwrap();
    let text = main_pane(&screen(&mut app));
    assert!(line(&text, "batch_size").contains(" 0.5"), "{text}");
    let newest = line(&text, "128 ");
    assert!(
        newest.contains(" 0.4") && newest.matches(" - ").count() == 3,
        "{newest}"
    );
    Store::at(fixture.dir.join("store"))
        .remove(odd.id())
        .unwrap();

    // The other kinds, as the file has them.
    fs::write(
        fixture.dir.join("store/charts.json"),
        r#"{"charts": [
            {"kind": "boxes", "metrics": ["loss"], "by": "lr"},
            {"kind": "boxes", "metrics": ["loss"], "value": "max"},
            {"kind": "bands", "metrics": ["loss"], "by": "optimizer"},
            {"kind": "histogram", "metrics": ["loss"]}
        ]}"#,
    )
    .unwrap();
    let mut app = fixture.app();
    assert_eq!(app.board.charts.len(), 4);
    press(&mut app, KeyCode::Right);

    // Boxes: for each value of the setting, from the lowest to the highest
    // of its runs, with the box of the middle half and a mark at the median.
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains(" loss by lr  last value of 12 runs"),
        "{text}"
    );
    for (value, median) in [
        ("0.001 ", "0.0315 (4)"),
        ("0.01 ", "0.045 (4)"),
        ("0.1 ", "0.18 (4)"),
    ] {
        let row = line(&text, value);
        assert!(row.contains(median), "{median}: {row}");
        assert!(row.contains('█') && row.contains('│'), "{row}");
    }
    // The runs with the largest learning rate lie apart from the others.
    let start = |row: &str| row.find(['│', '█', '─']).unwrap();
    assert!(
        start(&line(&text, "0.1 ")) > start(&line(&text, "0.01 ")) + 20,
        "{text}"
    );
    // Under them: what the rows are of, and what the scale is of between
    // its lowest and its highest value.
    assert_eq!(
        words(&line(&text, "lr ")),
        ["lr", "0.021", "loss", "0.24"],
        "{text}"
    );
    press(&mut app, KeyCode::Esc);

    // Without a setting, one box for all of them.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains(" loss across runs  highest value of 12 runs"),
        "{text}"
    );
    assert!(line(&text, "all runs").contains("(12)"), "{text}");
    press(&mut app, KeyCode::Esc);

    // Bands are of the runs on the charts: one, until more are pinned.
    press(&mut app, KeyCode::Right);
    let text = main_pane(&screen(&mut app));
    assert!(text.contains(" loss, mean by optimizer  1 run "), "{text}");
    press(&mut app, KeyCode::Char('A'));
    assert_eq!(app.pinned.len(), 12);
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(text.contains(" loss, mean by optimizer  12 runs"), "{text}");
    // Each group's mean, and the lowest and highest of its runs.
    assert!(
        text.contains("optimizer=adam  8 runs  last 0.03825  from 0.021 to 0.06"),
        "{text}"
    );
    assert!(
        text.contains("optimizer=sgd  4 runs  last 0.18  from 0.12 to 0.24"),
        "{text}"
    );
    assert!(has_chart(&text));
    // A cursor reads the mean and the range off where it stands.
    press(&mut app, KeyCode::Left);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains("0.03825  from 0.021 to 0.06  at step 49"),
        "{text}"
    );
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Esc);

    // A histogram for each run on the charts, on one scale.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(text.contains(" loss, how often  600 values"), "{text}");
    // Most of a loss's values are near where it ends, so the bars of a
    // run that ends higher begin further along.
    let begins = |name: &str| {
        let row = line(&text, name);
        row.find(['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█']).unwrap()
    };
    assert!(
        begins("lr0.1-b64-s1") > begins("lr0.001-b32-s0") + 5,
        "{text}"
    );
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Char('c'));
    let text = main_pane(&screen(&mut app));
    assert!(text.contains(" loss, how often  50 values"), "{text}");

    // The same spread as boxes show, as shapes: thick where the runs are.
    fs::write(
        fixture.dir.join("store/charts.json"),
        r#"{"charts": [
            {"kind": "violins", "metrics": ["loss"], "by": "optimizer"},
            {"kind": "cumulative", "metrics": ["loss"], "by": "optimizer"},
            {"kind": "density", "metrics": ["loss"]}
        ]}"#,
    )
    .unwrap();
    let mut app = fixture.app();
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains(" loss by optimizer, shape  last value of 12 runs"),
        "{text}"
    );
    let parts = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let (adam, sgd) = (line(&text, "adam"), line(&text, "sgd"));
    assert!(
        adam.contains("0.0405 (8)") && sgd.contains("0.18 (4)"),
        "{text}"
    );
    assert!(adam.contains(parts) && adam.contains('│'), "{adam}");
    // The runs of one lie apart from the runs of the other.
    assert!(
        sgd.find('│').unwrap() > adam.find('│').unwrap() + 20,
        "{text}"
    );
    // Several rows to a shape, and under them the lowest and highest value.
    let shaped = text.lines().filter(|l| l.contains(parts)).count();
    assert!(shaped >= 8, "{shaped} rows:\n{text}");
    assert_eq!(
        words(&line(&text, "optimizer ")),
        ["optimizer", "0.021", "loss", "0.24"],
        "{text}"
    );
    press(&mut app, KeyCode::Esc);

    // The share of the runs at or below each value: one curve for a group.
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains(" loss, share of runs by optimizer  last value of 12 runs"),
        "{text}"
    );
    assert!(has_chart(&text));
    assert!(
        text.contains("adam  8 runs  half at or below 0.0405"),
        "{text}"
    );
    assert!(
        text.contains("sgd  4 runs  half at or below 0.18"),
        "{text}"
    );
    // A cursor counts them: all of them at the right end, and fewer of
    // the runs that ended higher on the way to the left.
    press(&mut app, KeyCode::Left);
    let text = main_pane(&screen(&mut app));
    assert!(
        text.contains("8 of 8  at or below loss 0.24") && text.contains("4 of 4  at or below"),
        "{text}"
    );
    for _ in 0..6 {
        press(&mut app, KeyCode::Char('H'));
    }
    let text = main_pane(&screen(&mut app));
    assert!(text.contains("8 of 8") && text.contains("0 of 4"), "{text}");
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Esc);

    // A smooth curve of the values a metric took, for the runs on the
    // charts: one here, all twelve when they are pinned.
    press(&mut app, KeyCode::Right);
    let text = main_pane(&screen(&mut app));
    assert!(text.contains(" loss, density  50 values"), "{text}");
    press(&mut app, KeyCode::Char('A'));
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert!(text.contains(" loss, density  600 values"), "{text}");
    assert!(line(&text, "lr0.1-b64-s1").contains(parts), "{text}");
    assert_eq!(
        words(&line(&text, "0.021")),
        ["0.021", "loss", "1.22"],
        "{text}"
    );
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Char('c'));

    // Pinning them all stops at what a screen can hold, and says so.
    for extra in 0..13 {
        let run = ounce::init("proj")
            .store(fixture.dir.join("store"))
            .name(format!("extra-{extra}"))
            .capture_git(false)
            .system_interval(None)
            .start()
            .unwrap();
        run.log([("loss", 1.0)]);
        run.finish().unwrap();
    }
    app.refresh_runs().unwrap();
    assert_eq!(app.total_runs(), 25);
    press(&mut app, KeyCode::Char('A'));
    assert_eq!(app.pinned.len(), 24);
    assert!(screen(&mut app).contains("pinned the first 24 of 25 listed runs"));

    // A heatmap is of two settings: where the runs have one, it is said.
    let one = Fixture::new("sweep-one");
    let run = ounce::init("proj")
        .store(one.dir.join("store"))
        .name("only")
        .capture_git(false)
        .system_interval(None)
        .config(json!({"lr": 0.1}))
        .start()
        .unwrap();
    run.log([("loss", 1.0)]);
    run.finish().unwrap();
    let mut app = one.app();
    press(&mut app, KeyCode::Char('a'));
    for _ in 0..6 {
        press(&mut app, KeyCode::Right);
    }
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Char(' '));
    press(&mut app, KeyCode::Enter);
    assert!(app.builder.is_some());
    assert!(screen(&mut app).contains("these runs have fewer than two settings"));
}

#[test]
fn charts_say_what_their_axes_are_of() {
    let fixture = Fixture::new("axes");
    sweep(&fixture);
    let mut app = fixture.app();
    press(&mut app, KeyCode::Right);
    // Of a chart that has the pane to itself: what is written under the
    // numbers of its horizontal axis, and down its side (the letters that
    // begin its rows).
    let below = |text: &str| -> String {
        let rows: Vec<&str> = text.lines().collect();
        let axis = rows.iter().position(|row| row.contains('└')).unwrap();
        words(rows[axis + 2]).join(" ")
    };
    let side = |text: &str| -> String {
        let rows: Vec<&str> = text.lines().collect();
        let axis = rows.iter().position(|row| row.contains('└')).unwrap();
        rows[3..axis]
            .iter()
            .filter_map(|row| row.chars().next())
            .filter(|c| c.is_alphabetic())
            .collect()
    };

    // In the grid: what a chart is drawn against, before its numbers. What
    // it is of is its name, right above it.
    let text = main_pane(&screen(&mut app));
    let numbers = text
        .lines()
        .find(|row| row.starts_with("step  0 "))
        .unwrap_or_else(|| panic!("{text}"));
    assert_eq!(numbers.matches("step").count(), 2, "one for each chart");
    assert_eq!(side(&text), "", "{text}");

    // On its own, a chart has room for both: one under the numbers, in the
    // middle, the other down the side.
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("step", "acc"),
        "{text}"
    );
    // Whatever it is drawn against.
    press(&mut app, KeyCode::Char('x'));
    let text = main_pane(&screen(&mut app));
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("time", "acc"),
        "{text}"
    );
    press(&mut app, KeyCode::Char('X'));
    type_text(&mut app, "loss");
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("loss", "acc"),
        "{text}"
    );
    press(&mut app, KeyCode::Char('X'));
    type_text(&mut app, "batch_size");
    press(&mut app, KeyCode::Enter);
    let text = main_pane(&screen(&mut app));
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("batch_size", "acc"),
        "{text}"
    );
    press(&mut app, KeyCode::Esc);
    // In the grid a name that long does not fit before the numbers: it
    // stands after them, or the line above the charts has to say it.
    let text = main_pane(&screen(&mut app));
    assert!(text.contains("against batch_size"), "{text}");
    press(&mut app, KeyCode::Char('x'));

    // The charts of one's own say theirs too.
    fs::write(
        fixture.dir.join("store/charts.json"),
        r#"{"charts": [
            {"kind": "cumulative", "metrics": ["loss"], "by": "optimizer"},
            {"kind": "bands", "metrics": ["acc"], "against": "time"},
            {"kind": "points", "metrics": ["loss"], "against": "config:lr"},
            {"kind": "heatmap", "metrics": ["loss"], "against": "config:lr", "by": "batch_size"},
            {"kind": "histogram", "metrics": ["loss"]},
            {"kind": "lines", "metrics": ["loss", "acc"]}
        ]}"#,
    )
    .unwrap();
    let mut app = fixture.app();
    press(&mut app, KeyCode::Right);
    let zoomed = |app: &mut App| -> String {
        press(app, KeyCode::Enter);
        let text = main_pane(&screen(app));
        press(app, KeyCode::Esc);
        press(app, KeyCode::Right);
        text
    };
    // A cumulative curve runs along the values of its metric, and up
    // through the share of the runs.
    let text = zoomed(&mut app);
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("loss", "shareofruns"),
        "{text}"
    );
    let text = zoomed(&mut app);
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("time", "acc"),
        "{text}"
    );
    let text = zoomed(&mut app);
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("lr", "loss"),
        "{text}"
    );
    // A heatmap: what its lines are of in the corner, and what its columns
    // are of after the last of them.
    let text = zoomed(&mut app);
    let heading = text
        .lines()
        .find(|row| row.trim_start().starts_with("batch_size "))
        .unwrap_or_else(|| panic!("{text}"));
    assert_eq!(
        words(heading),
        ["batch_size", "0.001", "0.01", "0.1", "lr"],
        "{text}"
    );
    // A histogram, here of the one run on the charts: what its scale is
    // of, between the ends.
    let text = zoomed(&mut app);
    assert!(
        text.lines()
            .any(|row| words(row) == ["0.24", "loss", "1.22"]),
        "{text}"
    );
    // Several metrics on one chart: no one name for the side of it.
    let text = zoomed(&mut app);
    assert_eq!(
        (below(&text).as_str(), side(&text).as_str()),
        ("step", ""),
        "{text}"
    );
}
