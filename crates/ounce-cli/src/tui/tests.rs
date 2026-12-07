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
    fn new(name: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("ounce-tui-{name}-{}-{nanos:x}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Fixture { dir }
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
    assert!(text.lines().count() == 40);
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
        run.log([("loss", 10.0 - i as f64)]);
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
