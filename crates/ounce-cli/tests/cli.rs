//! The `ounce` binary, run for real against stores on disk.

// A helper that panics fails the test that called it, which is what is wanted.
#![allow(clippy::unwrap_used)]

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use ounce::{ArtifactOptions, Level, Run, Status, Store, TensorStats};
use serde_json::{Value, json};

struct Fixture {
    dir: PathBuf,
}

struct Output {
    stdout: String,
    stderr: String,
    code: i32,
}

impl Output {
    fn ok(self) -> String {
        assert_eq!(
            self.code, 0,
            "stdout:\n{}\nstderr:\n{}",
            self.stdout, self.stderr
        );
        self.stdout
    }

    fn fails_with(self, needle: &str) {
        assert_ne!(self.code, 0, "expected a failure, got:\n{}", self.stdout);
        assert!(
            self.stderr.contains(needle),
            "stderr lacks {needle:?}:\n{}",
            self.stderr
        );
    }
}

impl Fixture {
    fn new(name: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("cli-{name}-{}-{nanos:x}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn store_dir(&self) -> PathBuf {
        self.dir.join(".ounce")
    }

    fn store(&self) -> Store {
        Store::at(self.store_dir())
    }

    fn start(&self, project: &str, name: &str, config: Value) -> Run {
        ounce::init(project)
            .store(self.store_dir())
            .name(name)
            .config(config)
            .capture_git(false)
            .system_interval(None)
            .flush_interval(Duration::from_millis(5))
            .start()
            .unwrap()
    }

    /// alpha and beta (project vision, finished), gamma (project text, failed).
    fn populate(&self) {
        let alpha = self.start(
            "vision",
            "alpha",
            json!({"lr": 0.001, "batch_size": 64, "optimizer": "adam"}),
        );
        for step in 0..50u64 {
            let x = step as f64;
            alpha.log([("train/loss", 1.0 / (x + 1.0)), ("train/acc", x / 50.0)]);
            if step % 10 == 9 {
                alpha.log_at(step, [("val/loss", 1.5 / (x + 1.0))]);
            }
        }
        alpha.event(Level::Info, "warmup done");
        alpha.event_with(Level::Warn, "lr reduced", json!({"lr": 0.0001}));
        alpha.event(Level::Error, "one bad batch skipped");
        for (step, scale) in [(0u64, 1.0f32), (49, 2.0)] {
            let weights: Vec<f32> = (0..200)
                .map(|i| (i as f32 - 100.0) * 0.01 * scale)
                .collect();
            alpha.log_tensor_stats(
                "fc.weight",
                "weight",
                vec![10, 20],
                TensorStats::from_f32(&weights, 32),
                Some(step),
            );
            alpha.log_tensor_stats(
                "fc.weight",
                "grad",
                vec![10, 20],
                TensorStats::from_f32(&[0.0; 200], 32),
                Some(step),
            );
        }
        let checkpoint = self.dir.join("model.bin");
        fs::write(&checkpoint, vec![1u8; 4096]).unwrap();
        alpha
            .log_artifact(&checkpoint, ArtifactOptions::named("model").kind("model"))
            .unwrap();
        fs::write(&checkpoint, vec![2u8; 8192]).unwrap();
        alpha
            .log_artifact(
                &checkpoint,
                ArtifactOptions::named("model").kind("model").alias("best"),
            )
            .unwrap();
        fs::create_dir_all(self.dir.join("export/sub")).unwrap();
        fs::write(self.dir.join("export/a.txt"), b"a").unwrap();
        fs::write(self.dir.join("export/sub/b.txt"), b"bb").unwrap();
        alpha
            .log_artifact(self.dir.join("export"), ArtifactOptions::named("export"))
            .unwrap();
        alpha.set_tags(vec!["baseline".into()]);
        alpha.update_summary(json!({"best_acc": 0.98}).as_object().unwrap().clone());
        alpha.finish().unwrap();
        std::thread::sleep(Duration::from_millis(10));

        let beta = self.start(
            "vision",
            "beta",
            json!({"lr": 0.01, "batch_size": 64, "optimizer": "adam"}),
        );
        for step in 0..30u64 {
            beta.log([("train/loss", 2.0 / (step as f64 + 1.0))]);
        }
        beta.finish().unwrap();
        std::thread::sleep(Duration::from_millis(10));

        let gamma = self.start("text", "gamma", json!({"lr": 1.0}));
        gamma.log([("train/loss", 5.0)]);
        gamma.log([("train/loss", f64::NAN)]);
        gamma.fail("loss diverged").unwrap();
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = self.bare(&[]);
        command.arg("--dir").arg(self.store_dir()).args(args);
        command
    }

    /// The command without a store named: for the ones that find it
    /// themselves, or read one somewhere else.
    fn bare(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ounce"));
        command
            .args(args)
            .env_remove("OUNCE_REMOTE")
            .env_remove("OUNCE_SSH")
            .env_remove("OUNCE_PIPE")
            // Copies of remote stores go here, not into the real cache.
            .env("XDG_CACHE_HOME", self.dir.join("cache"))
            .env_remove("OUNCE_DIR")
            .env_remove("NO_COLOR")
            // The drawing style follows these; pin them down.
            .env_remove("OUNCE_STYLE")
            .env_remove("LC_ALL")
            .env_remove("LC_CTYPE")
            .env_remove("TERM_PROGRAM")
            .env("LANG", "en_US.UTF-8")
            .env("TERM", "xterm-256color")
            .env("COLUMNS", "120")
            .stdin(Stdio::null());
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        finish(self.command(args))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn finish(mut command: Command) -> Output {
    let output = command.output().expect("the ounce binary runs");
    Output {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        code: output.status.code().unwrap_or(-1),
    }
}

fn has_braille(text: &str) -> bool {
    text.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c))
}

fn has_sextants(text: &str) -> bool {
    text.chars()
        .any(|c| ('\u{1fb00}'..='\u{1fb3b}').contains(&c))
}

/// The lines under a chart that describe one run each.
fn legend_lines(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|l| l.contains(" point") && l.contains("last "))
        .collect()
}

/// One column of the run rows of `ounce ls`: the lines that start with a
/// run id, which leaves out the header and any footnote.
fn first_columns(table: &str, column: usize) -> Vec<String> {
    let is_run_id = |token: &str| {
        token.len() == 8
            && token
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    };
    table
        .lines()
        .skip(1)
        .filter(|line| line.split_whitespace().next().is_some_and(is_run_id))
        .filter_map(|line| line.split_whitespace().nth(column).map(str::to_owned))
        .collect()
}

#[test]
fn ls_lists_runs_newest_first() {
    let fixture = Fixture::new("ls");
    fixture.populate();
    let out = fixture.run(&["ls"]).ok();
    let header = out.lines().next().unwrap();
    for column in [
        "ID",
        "NAME",
        "PROJECT",
        "STATE",
        "STARTED",
        "RUNTIME",
        "STEP",
        "train/loss",
        "TAGS",
    ] {
        assert!(header.contains(column), "header lacks {column}: {header}");
    }
    assert_eq!(first_columns(&out, 1), ["gamma", "beta", "alpha"]);
    let gamma = out.lines().nth(1).unwrap();
    assert!(
        gamma.contains("failed") && gamma.contains("text") && gamma.contains("nan"),
        "{gamma}"
    );
    let alpha = out.lines().nth(3).unwrap();
    assert!(
        alpha.contains("finished") && alpha.contains("vision") && alpha.contains("baseline"),
        "{alpha}"
    );
    assert!(alpha.contains("0.02"), "last train/loss of alpha: {alpha}");
    assert!(!out.contains('\x1b'), "no colour when piped");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no trailing blanks");
}

#[test]
fn ls_filters_sorts_limits_and_selects_columns() {
    let fixture = Fixture::new("lsopts");
    fixture.populate();
    let names = |args: &[&str]| first_columns(&fixture.run(args).ok(), 1);

    assert_eq!(names(&["ls", "-p", "vision"]), ["beta", "alpha"]);
    assert_eq!(names(&["ls", "--status", "failed"]), ["gamma"]);
    assert_eq!(names(&["ls", "--tag", "baseline"]), ["alpha"]);
    assert_eq!(names(&["ls", "-r"]), ["alpha", "beta", "gamma"]);
    assert_eq!(names(&["ls", "--sort", "name"]), ["alpha", "beta", "gamma"]);
    assert_eq!(names(&["ls", "--sort", "step"]), ["gamma", "beta", "alpha"]);
    // By a metric: smallest first, and the run without a finite value last.
    assert_eq!(
        names(&["ls", "--sort", "train/loss", "--agg", "min"]),
        ["alpha", "beta", "gamma"]
    );
    assert_eq!(
        names(&["ls", "--sort", "train/loss", "--agg", "min", "-r"]),
        ["gamma", "beta", "alpha"]
    );
    // A metric only one run has: the others sort after it either way.
    assert_eq!(names(&["ls", "--sort", "val/loss"])[0], "alpha");
    assert_eq!(names(&["ls", "--sort", "val/loss", "-r"])[0], "alpha");

    let limited = fixture.run(&["ls", "-n", "1"]).ok();
    assert_eq!(first_columns(&limited, 1)[0], "gamma");
    assert!(limited.contains("1 of 3 runs shown"), "{limited}");
    assert!(
        !fixture
            .run(&["ls", "-n", "1", "-a"])
            .ok()
            .contains("runs shown")
    );

    let columns = fixture
        .run(&["ls", "-m", "val/loss", "-c", "lr,optimizer", "-p", "vision"])
        .ok();
    let header = columns.lines().next().unwrap();
    assert!(
        header.contains("lr") && header.contains("optimizer") && header.contains("val/loss"),
        "{header}"
    );
    assert!(
        !header.contains("train/acc"),
        "only the metrics asked for: {header}"
    );
    assert!(
        !header.contains("PROJECT"),
        "one project listed: no column for it"
    );
    assert!(columns.contains("0.01") && columns.contains("adam"));

    fixture
        .run(&["ls", "--status", "sleeping"])
        .fails_with("unknown status");
    fixture
        .run(&["ls", "--sort", "nonsense"])
        .fails_with("cannot sort by 'nonsense'");
    fixture
        .run(&["ls", "--sort", "train"])
        .fails_with("matches several metrics");
    fixture
        .run(&["ls", "-m", "nonsense"])
        .fails_with("no metric matches");
    assert!(
        fixture
            .run(&["ls", "-p", "nobody"])
            .ok()
            .contains("none of the 3 runs match")
    );
}

#[test]
fn ls_and_show_json_are_machine_readable() {
    let fixture = Fixture::new("json");
    fixture.populate();
    let list: Value = serde_json::from_str(&fixture.run(&["ls", "--json"]).ok()).unwrap();
    let list = list.as_array().unwrap();
    assert_eq!(list.len(), 3);
    assert_eq!(list[0]["name"], "gamma");
    assert_eq!(list[0]["status"], "failed");
    // NaN cannot be a JSON number; it is spelled out.
    assert_eq!(list[0]["metrics"]["train/loss"]["last"], "NaN");
    assert_eq!(list[0]["metrics"]["train/loss"]["min"], 5.0);
    let alpha = &list[2];
    assert_eq!(alpha["step"], 49);
    assert_eq!(alpha["config"]["batch_size"], 64);
    assert_eq!(alpha["summary"]["best_acc"], 0.98);
    assert_eq!(alpha["metrics"]["train/loss"]["min"], 0.02);
    assert_eq!(alpha["metrics"]["train/loss"]["count"], 50);
    assert_eq!(alpha["tags"], json!(["baseline"]));

    let show: Value =
        serde_json::from_str(&fixture.run(&["show", "alpha", "--json"]).ok()).unwrap();
    assert_eq!(show["id"], alpha["id"]);
    assert_eq!(show["artifacts"].as_array().unwrap().len(), 3);
    assert_eq!(show["events"], 3);
    assert_eq!(show["pid"], std::process::id());
}

#[test]
fn show_describes_one_run() {
    let fixture = Fixture::new("show");
    fixture.populate();
    let out = fixture.run(&["show", "alpha"]).ok();
    for needle in [
        "alpha",
        "finished",
        "project  vision",
        "runtime",
        "step     49 (55 log calls)",
        "tags     baseline",
        "config",
        "batch_size  64",
        "optimizer   adam",
        "summary",
        "best_acc  0.98",
        "metrics",
        "train/loss",
        "TREND",
        "weights",
        "2 tensors tracked over 2 snapshots",
        "artifacts",
        "model",
        "v1",
        "export",
        "events",
        "one bad batch skipped",
    ] {
        assert!(out.contains(needle), "show lacks {needle:?}:\n{out}");
    }
    // The newest run is the default, and a failure shows its reason.
    let latest = fixture.run(&["show"]).ok();
    assert!(latest.starts_with("gamma"), "{latest}");
    assert!(
        latest.contains("error    loss diverged") && latest.contains("(1 nan/inf)"),
        "{latest}"
    );
    // References: position, id prefix, name prefix.
    assert!(fixture.run(&["show", "@2"]).ok().starts_with("alpha"));
    assert!(fixture.run(&["show", "al"]).ok().starts_with("alpha"));
    let id = fixture.store().resolve("alpha").unwrap().meta.id;
    assert!(fixture.run(&["show", &id[..4]]).ok().starts_with("alpha"));
    fixture
        .run(&["show", "nobody"])
        .fails_with("no run matches 'nobody'");
    fixture
        .run(&["show", "@9"])
        .fails_with("no run matches '@9'");
}

#[test]
fn plot_draws_charts_in_text() {
    let fixture = Fixture::new("plot");
    fixture.populate();
    let out = fixture
        .run(&[
            "plot",
            "alpha",
            "-m",
            "train/loss",
            "--width",
            "80",
            "--height",
            "12",
        ])
        .ok();
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "train/loss");
    assert_eq!(
        lines.len(),
        1 + 12 + 1,
        "title, chart, one legend line:\n{out}"
    );
    // Curves in solid blocks by default, on box-drawing axes.
    assert!(
        has_sextants(&out) && out.contains('└') && out.contains('┤'),
        "{out}"
    );
    assert!(!has_braille(&out), "{out}");
    assert!(
        lines.iter().all(|l| l.chars().count() <= 80),
        "fits the width asked for"
    );
    assert!(
        lines[13].starts_with("  🬋🬋🬋  alpha  ")
            && lines[13].contains("last 0.02")
            && lines[13].contains("50 points"),
        "{}",
        lines[13]
    );

    // Several runs and several metrics: one chart per metric, one legend line per run.
    let both = fixture
        .run(&["plot", "alpha", "beta", "gamma", "-m", "loss"])
        .ok();
    assert_eq!(
        both.lines()
            .filter(|l| l.starts_with("train/loss") || l.starts_with("val/loss"))
            .count(),
        2
    );
    let legend = legend_lines(&both);
    assert_eq!(
        legend.len(),
        3 + 1,
        "train/loss has three runs, val/loss one:\n{both}"
    );
    assert!(both.contains("1 nan/inf"), "{both}");
    // Without colour each run has its own marker, in the legend and on its
    // line; a chart of one run needs none.
    for (line, swatch) in legend.iter().zip(["🬋●🬋", "🬋■🬋", "🬋▲🬋", "🬋🬋🬋"])
    {
        assert!(line.trim_start().starts_with(swatch), "{line}");
    }
    let chart: String = both.lines().take_while(|l| !l.contains(" point")).collect();
    assert!(chart.contains('●') && chart.contains('■'), "{both}");
    // The columns of the legend line up.
    let column = |line: &str, word: &str| {
        line.chars().count() - line.split(word).last().unwrap().chars().count()
    };
    for word in ["last ", "min ", "max "] {
        assert_eq!(column(legend[0], word), column(legend[1], word), "{both}");
    }
    let coloured = fixture
        .run(&[
            "--color",
            "always",
            "plot",
            "alpha",
            "beta",
            "-m",
            "train/loss",
        ])
        .ok();
    assert!(
        !coloured.contains('●') && !coloured.contains('■'),
        "{coloured}"
    );

    let options = fixture
        .run(&[
            "plot",
            "alpha",
            "-m",
            "train/loss",
            "--smooth",
            "0.9",
            "--log",
            "-x",
            "time",
        ])
        .ok();
    assert!(
        options.contains("smoothed 0.9, log scale, against time"),
        "{options}"
    );
    // The default plots everything the newest run logged.
    assert!(fixture.run(&["plot"]).ok().starts_with("train/loss"));
    let capped = fixture.run(&["plot", "alpha", "--max-charts", "1"]).ok();
    assert!(capped.contains("2 more metrics not drawn"), "{capped}");
    // Naming the same run twice does not draw it twice.
    assert_eq!(
        legend_lines(&fixture.run(&["plot", "alpha", "@2", "-m", "val/loss"]).ok()).len(),
        1
    );

    fixture
        .run(&["plot", "-m", "nonsense"])
        .fails_with("no metric matches");
    fixture
        .run(&["plot", "--smooth", "1"])
        .fails_with("--smooth must be");
    fixture
        .run(&["plot", "--system"])
        .fails_with("no system samples");
}

#[test]
fn the_style_changes_the_drawing_and_nothing_else() {
    let fixture = Fixture::new("style");
    fixture.populate();
    let plot = |style: &str| {
        fixture
            .run(&[
                "plot",
                "alpha",
                "beta",
                "-m",
                "train/loss",
                "--width",
                "80",
                "--style",
                style,
            ])
            .ok()
    };
    let line = plot("line");
    assert!(line.contains("─╮") && line.contains("╰─"), "{line}");
    assert!(!has_sextants(&line) && !has_braille(&line), "{line}");
    assert!(
        line.contains("─●─  alpha") && line.contains("─■─  beta"),
        "{line}"
    );
    // Same shape and same numbers in every style.
    let numbers = |text: &str| -> Vec<String> {
        legend_lines(text)
            .iter()
            .map(|l| l.split_whitespace().skip(1).collect::<Vec<_>>().join(" "))
            .collect()
    };
    for style in ["blocks", "braille", "ascii"] {
        let other = plot(style);
        assert_eq!(other.lines().count(), line.lines().count(), "{style}");
        assert_eq!(numbers(&other), numbers(&line), "{style}");
        assert!(
            other.lines().all(|l| l.chars().count() <= 80),
            "{style}:\n{other}"
        );
    }
    assert!(has_sextants(&plot("blocks")) && !has_braille(&plot("blocks")));
    assert!(has_braille(&plot("braille")) && !has_sextants(&plot("braille")));
    let ascii = plot("ascii");
    assert!(ascii.is_ascii(), "{ascii}");
    assert!(
        ascii.contains("-*-  alpha") && ascii.contains("-o-  beta"),
        "{ascii}"
    );
    assert!(ascii.contains("++--") && ascii.contains(" +"), "{ascii}");

    // The ASCII style holds for every command, not only for charts.
    for args in [
        vec!["ls"],
        vec!["show", "alpha"],
        vec!["compare", "alpha", "beta", "gamma"],
        vec!["weights", "alpha"],
        vec!["weights", "alpha", "--history"],
        vec!["events", "alpha"],
        vec!["artifacts", "alpha"],
        vec!["history", "alpha"],
        vec!["logs", "alpha", "-t"],
        vec!["reproduce", "alpha"],
        vec!["ls", "--group-by", "lr"],
        vec!["plot", "--group-by", "lr", "-m", "train/loss"],
        vec!["plot", "-x", "lr", "-m", "train/loss"],
        vec!["plot", "alpha", "--smooth", "0.9", "--log", "-x", "time"],
    ] {
        let mut styled = vec!["--style", "ascii"];
        styled.extend(&args);
        let out = fixture.run(&styled).ok();
        let odd: String = out.chars().filter(|c| !c.is_ascii()).collect();
        assert!(odd.is_empty(), "{args:?} prints {odd:?}:\n{out}");
        assert!(!out.trim().is_empty(), "{args:?}");
    }
    // The trend and distribution columns are still there, in ASCII.
    let show = fixture.run(&["--style", "ascii", "show", "alpha"]).ok();
    let trend = show
        .lines()
        .find(|l| l.trim_start().starts_with("train/loss"))
        .unwrap();
    assert!(trend.ends_with('_') && trend.contains('\''), "{trend}");
    let unicode = fixture.run(&["show", "alpha"]).ok();
    assert!(unicode.contains('▁') && unicode.contains('█'), "{unicode}");
    let weights = fixture.run(&["--style", "ascii", "weights", "alpha"]).ok();
    assert!(
        weights.contains('#') && weights.contains("alpha | step"),
        "{weights}"
    );

    // The environment sets the default; the flag beats the environment.
    let with_env = |pairs: &[(&str, &str)], args: &[&str]| {
        let mut command = fixture.command(args);
        for (name, value) in pairs {
            command.env(name, value);
        }
        finish(command)
    };
    let quick = ["plot", "alpha", "-m", "train/loss"];
    assert!(
        with_env(&[("OUNCE_STYLE", "ascii")], &quick)
            .ok()
            .is_ascii()
    );
    assert!(has_braille(
        &with_env(&[("OUNCE_STYLE", "BRAILLE")], &quick).ok()
    ));
    let flag_wins = with_env(
        &[("OUNCE_STYLE", "ascii")],
        &["plot", "alpha", "-m", "train/loss", "--style", "line"],
    )
    .ok();
    assert!(flag_wins.contains('╰'), "{flag_wins}");
    with_env(&[("OUNCE_STYLE", "crayon")], &quick)
        .fails_with("OUNCE_STYLE must be blocks, line, braille or ascii");
    // Nothing set: blocks.
    assert!(has_sextants(&fixture.run(&quick).ok()));
    // A terminal that says it cannot show more than ASCII gets ASCII.
    assert!(with_env(&[("LANG", "C")], &quick).ok().is_ascii());
    assert!(with_env(&[("LC_ALL", "POSIX")], &quick).ok().is_ascii());
    assert!(with_env(&[("TERM", "linux")], &quick).ok().is_ascii());
    assert!(has_sextants(&with_env(&[("LANG", "C.UTF-8")], &quick).ok()));
    // And macOS's own terminal, which has no font for the blocks, braille.
    assert!(has_braille(
        &with_env(&[("TERM_PROGRAM", "Apple_Terminal")], &quick).ok()
    ));
    fixture
        .run(&["plot", "--style", "crayon"])
        .fails_with("invalid value 'crayon'");
}

#[test]
fn logs_progress_stop_and_reproduce() {
    let fixture = Fixture::new("control");
    let run = ounce::init("text")
        .store(fixture.store_dir())
        .name("worker")
        .capture_git(false)
        .system_interval(None)
        .flush_interval(Duration::from_millis(5))
        .total_steps(1000)
        .command(vec![
            "python".into(),
            "train.py".into(),
            "--note".into(),
            "it's fine".into(),
        ])
        .start()
        .unwrap();
    for _ in 0..100 {
        run.log([("loss", 0.5)]);
        std::thread::sleep(Duration::from_millis(2));
    }
    run.write_output(false, "epoch 1 done\n");
    run.write_output(true, "\x1b[31mwarning: slow\x1b[0m\n");
    run.record_packages("numpy==2.5.5\ntorch==2.15.0\n");
    run.flush().unwrap();

    // What it printed.
    assert_eq!(fixture.run(&["logs"]).ok(), "epoch 1 done\nwarning: slow\n");
    assert_eq!(fixture.run(&["logs", "--stderr"]).ok(), "warning: slow\n");
    assert_eq!(
        fixture.run(&["logs", "-n", "1", "--stdout"]).ok(),
        "epoch 1 done\n"
    );
    let coloured = fixture.run(&["--color", "always", "logs"]).ok();
    assert!(
        coloured.contains("\x1b[31mwarning: slow\x1b[0m"),
        "{coloured:?}"
    );
    let timed = fixture.run(&["logs", "-t"]).ok();
    assert!(
        timed
            .lines()
            .all(|l| l.as_bytes()[2] == b':' && l.as_bytes()[8] == b' '),
        "{timed}"
    );
    let json: Vec<Value> = fixture
        .run(&["logs", "--json"])
        .ok()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(json.len(), 2);
    assert_eq!(json[1]["err"], true);

    // How far along it is.
    let table = fixture.run(&["ls"]).ok();
    let header = table.lines().next().unwrap();
    assert!(
        header.contains("DONE") && header.contains("LEFT"),
        "{table}"
    );
    assert!(table.lines().nth(1).unwrap().contains(" 10% "), "{table}");
    let show = fixture.run(&["show"]).ok();
    assert!(show.contains("progress  10% of 1,000 steps"), "{show}");
    assert!(show.contains("speed") && show.contains("left"), "{show}");
    assert!(
        show.contains("output\n  epoch 1 done\n  warning: slow"),
        "{show}"
    );
    let listed: Value = serde_json::from_str(&fixture.run(&["ls", "--json"]).ok()).unwrap();
    assert_eq!(listed[0]["total_steps"], 1000);
    assert_eq!(listed[0]["progress"], 0.1);
    assert!(listed[0]["eta"].as_f64().unwrap() > 0.0);
    assert!(listed[0]["steps_per_second"].as_f64().unwrap() > 0.0);

    // How to get it back. There is no repository here, and it says so.
    let script = fixture.run(&["reproduce", "worker"]).ok();
    assert!(
        script.contains("pip install -r") && script.contains("2 packages"),
        "{script}"
    );
    assert!(
        script.contains("\npython train.py --note 'it'\\''s fine'\n"),
        "{script}"
    );
    assert!(
        script.contains("# Not recorded, so not brought back:\n#   the code:"),
        "{script}"
    );
    assert_eq!(
        fixture.run(&["reproduce", "--packages"]).ok(),
        "numpy==2.5.5\ntorch==2.15.0\n"
    );
    fixture
        .run(&["reproduce", "--diff"])
        .fails_with("no uncommitted changes were saved for worker");

    // Asking it to stop.
    assert!(!run.should_stop());
    let asked = fixture.run(&["stop", "worker", "-m", "good enough"]).ok();
    assert!(asked.starts_with("asked worker ("), "{asked}");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !run.should_stop() {
        assert!(
            std::time::Instant::now() < deadline,
            "the request never arrived"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(run.stop_reason().as_deref(), Some("good enough"));
    assert!(fixture.run(&["show"]).ok().contains("asked to stop"));
    // Waiting for it: the run ends while the command watches.
    let waiter = {
        let mut command = fixture.command(&["stop", "worker", "--wait", "--timeout", "20"]);
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
        command.spawn().unwrap()
    };
    std::thread::sleep(Duration::from_millis(300));
    run.finish().unwrap();
    let waited = waiter.wait_with_output().unwrap();
    assert!(waited.status.success());
    let text = String::from_utf8_lossy(&waited.stdout);
    assert!(text.contains("worker stopped at step 99"), "{text}");
    assert!(
        fixture
            .run(&["ls", "-s", "stopped"])
            .ok()
            .contains("worker")
    );
    fixture.run(&["stop", "worker"]).fails_with("worker (");
    fixture
        .run(&["stop", "nobody"])
        .fails_with("no run matches");
    // Ended runs have no time left.
    assert!(!fixture.run(&["ls"]).ok().contains("LEFT"));
}

#[test]
fn groups_ranges_and_other_axes() {
    let fixture = Fixture::new("groups");
    // Two learning rates, three seeds each. The higher rate ends lower.
    for (lr, optimizer) in [(0.1, "sgd"), (0.01, "adam")] {
        for seed in 1..=3u64 {
            let run = fixture.start(
                "sweep",
                &format!("lr{lr}-s{seed}"),
                json!({"lr": lr, "seed": seed, "optimizer": optimizer}),
            );
            for step in 0..40u64 {
                let floor = if lr > 0.05 { 0.2 } else { 0.6 } + seed as f64 * 0.01;
                run.log([
                    ("loss", floor + 2.0 / (step as f64 + 1.0)),
                    ("epoch", (step / 10) as f64),
                ]);
            }
            run.finish().unwrap();
        }
    }

    // One row per group, with the mean and the spread across its runs.
    let by_lr = fixture.run(&["ls", "--group-by", "lr", "-m", "loss"]).ok();
    let rows: Vec<&str> = by_lr.lines().collect();
    assert_eq!(
        rows[0].split_whitespace().collect::<Vec<_>>(),
        ["lr", "RUNS", "STATE", "loss"]
    );
    assert!(
        rows[1].starts_with("0.01     3  finished  0.67 ±0.01"),
        "{by_lr}"
    );
    assert!(
        rows[2].starts_with("0.1      3  finished  0.27 ±0.01"),
        "{by_lr}"
    );
    assert!(
        rows[3].contains("mean ±spread of the last value"),
        "{by_lr}"
    );
    // Sorted by a metric: the group that did best comes first.
    let sorted = fixture
        .run(&["ls", "--group-by", "lr", "--sort", "loss"])
        .ok();
    assert!(
        sorted.lines().nth(1).unwrap().starts_with("0.1 "),
        "{sorted}"
    );
    // Across the seeds: the groups are named by what else differs.
    let across = fixture.run(&["ls", "--across", "seed", "-m", "loss"]).ok();
    assert_eq!(
        across
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["lr", "optimizer", "RUNS", "STATE", "loss"]
    );
    assert_eq!(across.lines().count(), 4, "{across}");
    let json: Value =
        serde_json::from_str(&fixture.run(&["ls", "--across", "seed", "--json"]).ok()).unwrap();
    assert_eq!(json.as_array().unwrap().len(), 2);
    assert_eq!(json[0]["group"], json!({"lr": 0.01, "optimizer": "adam"}));
    assert_eq!(json[0]["runs"].as_array().unwrap().len(), 3);
    assert_eq!(json[0]["metrics"]["loss"]["runs"], 3);
    assert!((json[0]["metrics"]["loss"]["std"].as_f64().unwrap() - 0.01).abs() < 1e-9);
    fixture
        .run(&["ls", "--group-by", "lr", "--sort", "nothing"])
        .fails_with("groups are sorted by a logged metric");

    // A line per group, with the range of its runs dotted in around it.
    let grouped = fixture
        .run(&[
            "plot", "--across", "seed", "-m", "loss", "--style", "ascii", "--width", "80",
        ])
        .ok();
    assert!(
        grouped.starts_with("loss  mean of each group, and the range its runs span\n"),
        "{grouped}"
    );
    let legend = legend_lines(&grouped);
    assert_eq!(legend.len(), 0, "groups have runs, not points: {grouped}");
    let groups: Vec<&str> = grouped.lines().filter(|l| l.contains(" 3 runs")).collect();
    assert_eq!(groups.len(), 2, "{grouped}");
    assert!(
        groups[0].contains("-*-  lr=0.01 optimizer=adam   last 0.67 +-0.01"),
        "{grouped}"
    );
    assert!(
        groups[1].contains("-o-  lr=0.1 optimizer=sgd "),
        "{grouped}"
    );
    assert!(grouped.is_ascii());
    // In colour the fine styles draw the range as a haze of the line's colour.
    let hazy = fixture
        .run(&[
            "--color",
            "always",
            "plot",
            "--group-by",
            "lr",
            "-m",
            "loss",
        ])
        .ok();
    assert!(
        hazy.contains("\x1b[2;36m") && hazy.contains("\x1b[36m"),
        "{hazy:?}"
    );

    // One point per run against a setting; names for what is not a number.
    let against = fixture
        .run(&[
            "plot", "-m", "loss", "-x", "lr", "--log-x", "--style", "ascii", "--width", "70",
        ])
        .ok();
    assert!(
        against.starts_with("loss  last value of each run against lr\n"),
        "{against}"
    );
    // Three seeds end on nearly the same spot: shown as their number, so
    // that six runs do not pass for two.
    let marks: String = against
        .lines()
        .skip(1)
        .take_while(|l| !l.trim_start().starts_with("++"))
        .filter_map(|l| l.split_once(['|', '+']).map(|(_, plot)| plot.to_owned()))
        .collect::<String>()
        .split_whitespace()
        .collect();
    assert_eq!(marks, "33", "{against}");
    assert!(
        against.contains("all runs   lowest 0.26 at 0.1   highest 0.68 at 0.01   6 runs"),
        "{against}"
    );
    assert!(
        against.contains("lowest: lr0.1-s1 | highest: lr0.01-s3"),
        "{against}"
    );
    let named = fixture
        .run(&[
            "plot",
            "-m",
            "loss",
            "-x",
            "optimizer",
            "--style",
            "ascii",
            "--width",
            "70",
        ])
        .ok();
    let axis = named.lines().find(|l| l.contains("adam")).unwrap();
    assert!(
        axis.find("adam").unwrap() < axis.find("sgd").unwrap(),
        "{named}"
    );
    fixture
        .run(&["plot", "-m", "loss", "-x", "optimizer", "--log-x"])
        .fails_with("cannot go on a log axis");

    // One metric against another, and a stretch of the axis.
    let epochs = fixture
        .run(&[
            "plot", "lr0.1-s1", "-m", "loss", "-x", "epoch", "--style", "ascii",
        ])
        .ok();
    assert!(epochs.starts_with("loss  against epoch\n"), "{epochs}");
    assert!(epochs.contains("40 points"), "{epochs}");
    let stretch = fixture
        .run(&[
            "plot", "lr0.1-s1", "-m", "loss", "--from", "10", "--to", "20", "--style", "ascii",
        ])
        .ok();
    assert!(stretch.starts_with("loss  from 10 to 20\n"), "{stretch}");
    assert!(stretch.contains("11 points"), "{stretch}");
    let labels = stretch.lines().rev().nth(1).unwrap();
    assert!(
        labels.contains("10") && labels.contains("20") && !labels.contains("30"),
        "{stretch}"
    );
    // The legend speaks of the stretch shown, not of the whole run.
    assert!(stretch.contains("max 0.3918"), "{stretch}");
    assert!(
        fixture
            .run(&["plot", "lr0.1-s1", "-m", "loss", "--from", "500"])
            .ok()
            .contains("nothing in this stretch")
    );

    // Every run with a tag, without naming them.
    let all = fixture.run(&["plot", "-p", "sweep", "-m", "loss"]).ok();
    assert_eq!(legend_lines(&all).len(), 6, "{all}");
    fixture
        .run(&["plot", "-p", "nope"])
        .fails_with("no run matches");
    fixture
        .run(&["plot", "--from", "5", "--to", "1"])
        .fails_with("--from must be less than --to");
    fixture
        .run(&["plot", "-x", "nonsense"])
        .fails_with("'nonsense' is not step, time, a logged metric");
}

/// Stands in for ssh: rsync hands it a host and a command, and it runs the
/// command right here. Everything else is as it would be across machines.
fn fake_ssh(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake-ssh");
    fs::write(
        &script,
        "#!/bin/sh\necho \"$1\" >> \"$(dirname \"$0\")/hosts-reached\"\nshift\nexec \"$@\"\n",
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
    script
}

#[test]
fn a_store_on_another_machine_is_read_through_a_copy() {
    let fixture = Fixture::new("remote");
    let ssh = fake_ssh(&fixture.dir);
    // "Over there": a project directory with its store.
    let project = fixture.dir.join("far/project");
    let far = project.join(".ounce");
    let start = |name: &str| {
        ounce::init("text")
            .store(&far)
            .name(name)
            .capture_git(false)
            .system_interval(None)
            .flush_interval(Duration::from_millis(5))
            .start()
            .unwrap()
    };
    let done = start("done");
    for step in 0..30u64 {
        done.log([("loss", 1.0 / (step as f64 + 1.0))]);
    }
    let weights = fixture.dir.join("weights.bin");
    fs::write(&weights, b"0123456789").unwrap();
    done.log_artifact(&weights, ArtifactOptions::named("model"))
        .unwrap();
    done.finish().unwrap();
    let live = start("live");
    live.log([("loss", 0.5)]);
    live.write_output(false, "first line\n");
    live.flush().unwrap();

    let there = format!("gpu:{}", project.display());
    let remote = |args: &[&str]| {
        let mut command = fixture.bare(&["--remote", &there]);
        command.args(args).env("OUNCE_SSH", &ssh);
        command
    };
    let run = |args: &[&str]| finish(remote(args));

    // Any reading command works, on a copy that says it is one.
    let table = run(&["ls"]).ok();
    assert_eq!(first_columns(&table, 1), ["live", "done"], "{table}");
    assert!(
        table.contains("running") && table.contains("finished"),
        "{table}"
    );
    assert!(
        table.contains(&format!("copy of {there}, synced just now")),
        "{table}"
    );
    assert!(
        run(&["show", "done"])
            .ok()
            .contains("step     29 (30 log calls)")
    );
    assert!(
        run(&["plot", "done", "--style", "ascii"])
            .ok()
            .contains("30 points")
    );
    assert_eq!(run(&["logs", "live"]).ok(), "first line\n");
    assert_eq!(run(&["history", "done", "--csv"]).ok().lines().count(), 31);
    assert_eq!(
        fs::read_to_string(fixture.dir.join("hosts-reached"))
            .unwrap()
            .lines()
            .next(),
        Some("gpu"),
        "it went through the remote shell"
    );
    // The original was only read.
    assert!(!far.join("mirror.json").exists());
    let copies: Vec<PathBuf> = fs::read_dir(fixture.dir.join("cache/ounce/remotes"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("runs").is_dir())
        .collect();
    assert_eq!(copies.len(), 1, "one copy, reused by every command");

    // What is logged over there shows up at the next command.
    for _ in 0..10 {
        live.log([("loss", 0.25)]);
    }
    live.write_output(false, "second line\n");
    live.flush().unwrap();
    let listed: Value = serde_json::from_str(&run(&["ls", "--json"]).ok()).unwrap();
    assert_eq!(listed[0]["name"], "live");
    assert_eq!(listed[0]["step"], 10);
    assert_eq!(run(&["logs", "live"]).ok(), "first line\nsecond line\n");

    // A follower keeps up across machines, and ends when the run does.
    let follower = {
        let mut command = remote(&["logs", "live", "-f"]);
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
        command.spawn().unwrap()
    };
    // The copy is not to be edited: the next sync would undo it.
    run(&["tag", "done", "nice"]).fails_with("this is a copy of gpu:");
    run(&["rm", "done", "-y"]).fails_with("delete runs there");
    assert!(!done_has_tag(&far), "and the original was not touched");

    // Stopping is the exception: the request is carried over.
    assert!(!live.should_stop());
    let asked = run(&["stop", "live", "-m", "from afar"]).ok();
    assert!(asked.starts_with("asked live ("), "{asked}");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !live.should_stop() {
        assert!(
            std::time::Instant::now() < deadline,
            "the request never arrived"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(live.stop_reason().as_deref(), Some("from afar"));
    live.write_output(false, "stopping\n");
    live.finish().unwrap();
    let followed = follower.wait_with_output().unwrap();
    assert!(
        followed.status.success(),
        "{}",
        String::from_utf8_lossy(&followed.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&followed.stdout),
        "first line\nsecond line\nstopping\n"
    );
    assert!(run(&["ls", "-s", "stopped"]).ok().contains("live"));

    // Artifacts: the record always, the contents when asked for.
    assert!(run(&["artifacts", "done"]).ok().contains("model"));
    let fetched = fixture.dir.join("fetched.bin");
    run(&[
        "get",
        "model",
        "-r",
        "done",
        "-o",
        fetched.to_str().unwrap(),
    ])
    .ok();
    assert_eq!(fs::read(&fetched).unwrap(), b"0123456789");

    // A run deleted over there goes here too.
    let mut delete = fixture.bare(&["--dir", far.to_str().unwrap(), "rm", "live", "-y"]);
    delete.env("OUNCE_SSH", &ssh);
    finish(delete).ok();
    assert_eq!(first_columns(&run(&["ls"]).ok(), 1), ["done"]);

    // `sync` on its own, the environment variable, and a plain path.
    let mut sync = fixture.bare(&["sync", &there]);
    sync.env("OUNCE_SSH", &ssh);
    let synced = finish(sync).ok();
    assert!(
        synced.starts_with(&format!("1 run from {there}\n")),
        "{synced}"
    );
    assert!(
        synced.contains("read them with: ounce --remote gpu:"),
        "{synced}"
    );
    let mut by_env = fixture.bare(&["ls"]);
    by_env.env("OUNCE_SSH", &ssh).env("OUNCE_REMOTE", &there);
    assert_eq!(first_columns(&finish(by_env).ok(), 1), ["done"]);
    // A store named outright wins over the variable.
    let mut local = fixture.bare(&["--dir", far.to_str().unwrap(), "ls"]);
    local.env("OUNCE_REMOTE", "nowhere:at/all");
    assert!(!finish(local).ok().contains("copy of"));
    // No host: a directory on this machine, a mounted disk for instance.
    let by_path = finish(fixture.bare(&["--remote", project.to_str().unwrap(), "ls"])).ok();
    assert_eq!(first_columns(&by_path, 1), ["done"]);
    assert!(
        by_path.contains(&format!("copy of {}", project.display())),
        "{by_path}"
    );

    // Problems are said plainly.
    let mut missing = fixture.bare(&["--remote", "gpu:/no/such/place", "ls"]);
    missing.env("OUNCE_SSH", &ssh);
    finish(missing).fails_with("there is no ounce store at gpu:/no/such/place");
    let mut unreachable = fixture.bare(&["--remote", &there, "ls"]);
    unreachable.env("OUNCE_SSH", "false");
    finish(unreachable).fails_with(&format!("cannot reach {there}"));
    finish(fixture.bare(&["sync"])).fails_with("which store?");
}

fn done_has_tag(store: &Path) -> bool {
    Store::at(store)
        .resolve("done")
        .is_ok_and(|run| !run.meta.tags.is_empty())
}

#[test]
fn compare_shows_what_differs() {
    let fixture = Fixture::new("compare");
    fixture.populate();
    let out = fixture.run(&["compare", "alpha", "beta"]).ok();
    assert!(
        out.lines().next().unwrap().contains("alpha")
            && out.lines().next().unwrap().contains("beta")
    );
    assert!(out.contains("config (differences)"), "{out}");
    let lr = out
        .lines()
        .find(|l| l.starts_with("lr"))
        .expect("lr differs");
    assert!(lr.contains("0.001") && lr.contains("0.01"), "{lr}");
    assert!(
        !out.lines().any(|l| l.starts_with("batch_size")),
        "identical values are left out:\n{out}"
    );
    assert!(
        out.contains("2 config values are the same in every run"),
        "{out}"
    );
    let loss = out.lines().find(|l| l.starts_with("train/loss")).unwrap();
    assert!(loss.contains("0.02") && loss.contains("0.06667"), "{loss}");
    assert!(
        out.lines()
            .find(|l| l.starts_with("val/loss"))
            .unwrap()
            .trim_end()
            .ends_with('-')
    );
    assert!(out.contains("best_acc"));

    let all = fixture
        .run(&[
            "compare", "alpha", "beta", "-a", "--agg", "max", "-m", "train/*",
        ])
        .ok();
    assert!(
        all.lines().any(|l| l.starts_with("batch_size")) && all.contains("metrics (max)"),
        "{all}"
    );
    assert!(!all.contains("val/loss"));
    // With no arguments: the two newest.
    let newest = fixture.run(&["compare"]).ok();
    assert!(
        newest.lines().next().unwrap().contains("gamma")
            && newest.lines().next().unwrap().contains("beta")
    );
    fixture
        .run(&["compare", "alpha"])
        .fails_with("at least two runs");
}

#[test]
fn history_prints_exactly_what_was_logged() {
    let fixture = Fixture::new("history");
    fixture.populate();
    let text = fixture.run(&["history", "alpha", "-n", "3"]).ok();
    assert_eq!(text.lines().count(), 3);
    assert!(
        text.lines().last().unwrap().contains("val/loss=0.03"),
        "{text}"
    );
    assert_eq!(
        fixture
            .run(&["history", "alpha", "--all"])
            .ok()
            .lines()
            .count(),
        55
    );

    // CSV: one row per step, values at full precision.
    let csv = fixture.run(&["history", "alpha", "--csv"]).ok();
    let mut rows = csv.lines();
    assert_eq!(
        rows.next().unwrap(),
        "step,time,train/acc,train/loss,val/loss"
    );
    let rows: Vec<Vec<&str>> = rows.map(|r| r.split(',').collect()).collect();
    assert_eq!(
        rows.len(),
        50,
        "the validation log calls merged into their step's row"
    );
    for (step, row) in rows.iter().enumerate() {
        assert_eq!(row[0].parse::<usize>().unwrap(), step);
        assert_eq!(
            row[3].parse::<f64>().unwrap(),
            1.0 / (step as f64 + 1.0),
            "bit-for-bit"
        );
        let expect_val = step % 10 == 9;
        assert_eq!(!row[4].is_empty(), expect_val, "row {step}: {row:?}");
        if expect_val {
            assert_eq!(row[4].parse::<f64>().unwrap(), 1.5 / (step as f64 + 1.0));
        }
    }
    let filtered = fixture
        .run(&["history", "alpha", "--csv", "-m", "val"])
        .ok();
    assert_eq!(filtered.lines().next().unwrap(), "step,time,val/loss");
    assert_eq!(filtered.lines().count(), 1 + 5);

    // JSON lines, with non-finite values spelled out.
    let json_lines = fixture.run(&["history", "gamma", "--json"]).ok();
    let records: Vec<Value> = json_lines
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["metrics"]["train/loss"], 5.0);
    assert_eq!(records[1]["metrics"]["train/loss"], "NaN");
    assert_eq!(records[1]["step"], 1);

    fixture
        .run(&["history", "alpha", "-m", "nonsense"])
        .fails_with("no metric matches");
    let empty = fixture.start("vision", "empty", json!({}));
    empty.finish().unwrap();
    assert!(
        fixture
            .run(&["history", "empty"])
            .ok()
            .contains("nothing logged yet")
    );
}

#[test]
fn events_weights_and_artifacts_are_listed() {
    let fixture = Fixture::new("lists");
    fixture.populate();

    let events = fixture.run(&["events", "alpha"]).ok();
    assert_eq!(events.lines().count(), 3);
    assert!(events.contains("info") && events.contains("warmup done"));
    assert!(
        events.contains("lr reduced") && events.contains("lr=0.0001") && events.contains("step=49")
    );
    let serious = fixture.run(&["events", "alpha", "--level", "warn"]).ok();
    assert_eq!(serious.lines().count(), 2);
    assert_eq!(
        fixture
            .run(&["events", "alpha", "-n", "1"])
            .ok()
            .lines()
            .count(),
        1
    );
    let parsed: Vec<Value> = fixture
        .run(&["events", "alpha", "--json"])
        .ok()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(parsed[2]["level"], "error");
    assert!(fixture.run(&["events", "beta"]).ok().contains("no events"));
    fixture
        .run(&["events", "alpha", "--level", "loud"])
        .fails_with("unknown level");

    let weights = fixture.run(&["weights", "alpha"]).ok();
    assert!(
        weights.contains("step 49") && weights.contains("200 parameters"),
        "{weights}"
    );
    let row = weights
        .lines()
        .find(|l| l.starts_with("fc.weight  weight"))
        .unwrap();
    assert!(
        row.contains("10×20") && row.contains("-2") && row.contains("1.98"),
        "{row}"
    );
    let grad = weights
        .lines()
        .find(|l| l.starts_with("fc.weight  grad"))
        .unwrap();
    assert!(
        grad.contains("100%") && grad.contains("all zero") && grad.contains("(single value)"),
        "{grad}"
    );
    assert!(weights.contains("2 snapshots recorded"));
    let history = fixture
        .run(&["weights", "alpha", "--history", "--kind", "weight"])
        .ok();
    assert_eq!(history.lines().count(), 1 + 2);
    assert!(history.lines().nth(1).unwrap().contains(" 0 "), "{history}");
    let at_start = fixture
        .run(&["weights", "alpha", "--step", "0", "--kind", "weight"])
        .ok();
    assert!(
        at_start.contains("step 0") && at_start.contains("0.99"),
        "{at_start}"
    );
    assert_eq!(
        fixture
            .run(&["weights", "alpha", "--json"])
            .ok()
            .lines()
            .count(),
        2
    );
    assert!(
        fixture
            .run(&["weights", "beta"])
            .ok()
            .contains("no weight statistics")
    );
    fixture
        .run(&["weights", "alpha", "-m", "conv"])
        .fails_with("no tensor matches");

    let artifacts = fixture.run(&["artifacts", "alpha"]).ok();
    assert_eq!(artifacts.lines().count(), 1 + 3);
    let v1 = artifacts.lines().find(|l| l.contains("v1")).unwrap();
    assert!(
        v1.starts_with("model") && v1.contains("8.00 KB") && v1.contains("best"),
        "{v1}"
    );
    let sha = ounce::hash_file(&fixture.dir.join("model.bin")).unwrap().0;
    assert!(
        v1.contains(&sha[..12]),
        "the hash shown is what sha256sum prints: {v1}"
    );
    assert!(
        artifacts
            .lines()
            .any(|l| l.starts_with("export") && l.contains("3 B"))
    );
    assert!(
        fixture
            .run(&["artifacts", "beta"])
            .ok()
            .contains("no artifacts")
    );
}

#[test]
fn get_restores_the_exact_bytes() {
    let fixture = Fixture::new("get");
    fixture.populate();
    let out_dir = fixture.dir.join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let out = out_dir.to_str().unwrap();

    let printed = fixture
        .run(&["get", "model", "-r", "alpha", "-o", out])
        .ok();
    assert_eq!(printed.trim(), out_dir.join("model.bin").to_str().unwrap());
    assert_eq!(
        fs::read(out_dir.join("model.bin")).unwrap(),
        vec![2u8; 8192],
        "the latest version"
    );
    // No silent overwrite; older versions by number; explicit file names.
    fixture
        .run(&["get", "model:v0", "-r", "alpha", "-o", out])
        .fails_with("already exists");
    fixture
        .run(&["get", "model:v0", "-r", "alpha", "-o", out, "--force"])
        .ok();
    assert_eq!(
        fs::read(out_dir.join("model.bin")).unwrap(),
        vec![1u8; 4096]
    );
    let named = out_dir.join("best.bin");
    fixture
        .run(&[
            "get",
            "model:best",
            "-r",
            "alpha",
            "-o",
            named.to_str().unwrap(),
        ])
        .ok();
    assert_eq!(fs::read(&named).unwrap(), vec![2u8; 8192]);
    // A directory artifact gets its own folder.
    let listed = fixture
        .run(&["get", "export", "-r", "alpha", "-o", out])
        .ok();
    assert_eq!(listed.lines().count(), 2);
    assert_eq!(fs::read(out_dir.join("export/sub/b.txt")).unwrap(), b"bb");

    fixture
        .run(&["get", "nope", "-r", "alpha"])
        .fails_with("this run has: export, model");
    fixture
        .run(&["get", "model:v7", "-r", "alpha"])
        .fails_with("no version 'v7'");
    fixture
        .run(&["get", "model"])
        .fails_with("this run has no artifacts");

    // Damage in the store is caught instead of handed out.
    let object = fixture
        .store()
        .object_path(&ounce::hash_file(&named).unwrap().0);
    fs::write(&object, b"corrupted").unwrap();
    let target = out_dir.join("again.bin");
    fixture
        .run(&[
            "get",
            "model:best",
            "-r",
            "alpha",
            "-o",
            target.to_str().unwrap(),
        ])
        .fails_with("no longer matches the recorded contents");
    assert!(!target.exists());
}

#[test]
fn tag_note_and_rename_edit_a_run() {
    let fixture = Fixture::new("edit");
    fixture.populate();
    let meta = || fixture.store().resolve("@1").unwrap().meta;

    assert_eq!(
        fixture.run(&["tag", "beta", "sweep", "keep"]).ok().trim(),
        "beta: sweep, keep"
    );
    fixture.run(&["tag", "beta", "sweep"]).ok();
    assert_eq!(
        meta().tags,
        ["sweep", "keep"],
        "adding twice changes nothing"
    );
    assert_eq!(
        fixture
            .run(&["tag", "beta", "sweep", "--remove"])
            .ok()
            .trim(),
        "beta: keep"
    );
    fixture
        .run(&["tag", "beta", "a,b"])
        .fails_with("cannot be a tag");

    fixture
        .run(&["note", "beta", "  learning rate was too high  "])
        .ok();
    assert_eq!(meta().notes, "learning rate was too high");
    assert!(
        fixture
            .run(&["show", "beta"])
            .ok()
            .contains("notes    learning rate was too high")
    );
    assert!(
        fixture
            .run(&["note", "beta", ""])
            .ok()
            .contains("notes cleared")
    );

    assert_eq!(
        fixture.run(&["rename", "beta", "beta-lr-0.01"]).ok().trim(),
        "beta is now beta-lr-0.01"
    );
    assert_eq!(meta().name, "beta-lr-0.01");
    assert!(fixture.run(&["ls"]).ok().contains("beta-lr-0.01"));
    fixture
        .run(&["rename", "beta-lr-0.01", "  "])
        .fails_with("visible text");
    // The data is untouched by any of it.
    assert_eq!(
        fixture
            .store()
            .resolve("@1")
            .unwrap()
            .scalars()
            .unwrap()
            .records,
        30
    );
}

#[test]
fn rm_asks_first_and_gc_frees_what_is_left() {
    let fixture = Fixture::new("rm");
    fixture.populate();
    let objects = || {
        fs::read_dir(fixture.store().objects_dir())
            .unwrap()
            .flat_map(|shard| fs::read_dir(shard.unwrap().path()).unwrap())
            .count()
    };
    assert_eq!(objects(), 4);

    // Nobody to ask: refuse rather than delete.
    fixture
        .run(&["rm", "alpha"])
        .fails_with("refusing to delete without --yes");
    assert_eq!(fixture.store().runs().unwrap().len(), 3);
    fixture
        .run(&["rm", "nobody", "-y"])
        .fails_with("no run matches");
    assert_eq!(
        fixture.store().runs().unwrap().len(),
        3,
        "a bad reference deletes nothing"
    );

    let live = fixture.start("vision", "live", json!({}));
    fixture
        .run(&["rm", "live", "-y"])
        .fails_with("still running");
    assert!(
        fixture
            .run(&["rm", "live", "-y", "--force"])
            .ok()
            .contains("deleted 1 run")
    );
    drop(live);

    let out = fixture.run(&["rm", "alpha", "beta", "alpha", "-y"]).ok();
    assert!(out.contains("deleted 2 runs"), "{out}");
    let left: Vec<String> = fixture
        .store()
        .runs()
        .unwrap()
        .into_iter()
        .map(|r| r.meta.name)
        .collect();
    assert_eq!(left, ["gamma"]);
    // Fresh objects survive the automatic sweep, then go on request.
    assert_eq!(objects(), 4);
    assert!(
        fixture
            .run(&["gc"])
            .ok()
            .contains("removed 0 unreferenced objects")
    );
    let swept = fixture.run(&["gc", "--grace", "0"]).ok();
    assert!(
        swept.contains("removed 4 unreferenced objects") && swept.contains("12.0 KB"),
        "{swept}"
    );
    assert_eq!(
        fs::read_dir(fixture.store().objects_dir()).unwrap().count(),
        0
    );
}

#[test]
fn a_run_being_written_shows_as_running_and_follow_keeps_up() {
    let fixture = Fixture::new("follow");
    let run = fixture.start("vision", "live", json!({}));
    for i in 0..3 {
        run.log([("loss", f64::from(i))]);
    }
    run.event(Level::Info, "first");
    run.flush().unwrap();
    assert!(fixture.run(&["ls"]).ok().contains("running"));

    let mut history = fixture
        .command(&["history", "live", "--follow", "--json"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut events = fixture
        .command(&["events", "live", "--follow"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut history_out = BufReader::new(history.stdout.take().unwrap());
    let mut line = String::new();
    for expected in 0..3 {
        line.clear();
        history_out.read_line(&mut line).unwrap();
        let record: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(record["step"], expected);
    }

    // Logged after the followers started.
    for i in 3..8 {
        run.log([("loss", f64::from(i))]);
    }
    run.event(Level::Warn, "second");
    run.flush().unwrap();
    for expected in 3..8 {
        line.clear();
        history_out.read_line(&mut line).unwrap();
        let record: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(record["step"], expected, "followed live");
    }

    // Both followers stop by themselves once the run ends.
    run.log([("loss", 8.0)]);
    run.finish().unwrap();
    let mut rest = String::new();
    history_out.read_to_string(&mut rest).unwrap();
    assert_eq!(
        rest.lines().count(),
        1,
        "the last record still arrives:\n{rest}"
    );
    assert!(history.wait().unwrap().success());
    let mut event_text = String::new();
    events
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut event_text)
        .unwrap();
    assert!(events.wait().unwrap().success());
    assert!(
        event_text.contains("first") && event_text.contains("second"),
        "{event_text}"
    );
    assert_eq!(
        fixture.store().resolve("live").unwrap().status(),
        Status::Finished
    );
}

#[test]
fn problems_are_reported_plainly() {
    let fixture = Fixture::new("errors");
    // No store there at all.
    fixture.run(&["ls"]).fails_with("is not an ounce store");
    // A store that exists but is empty is fine.
    Store::create(fixture.store_dir()).unwrap();
    assert!(fixture.run(&["ls"]).ok().contains("no runs yet"));
    fixture.run(&["show"]).fails_with("no runs yet");
    fixture.run(&["plot"]).fails_with("no runs yet");
    fixture
        .run(&["compare"])
        .fails_with("needs at least two runs");

    fixture.populate();
    let twin = fixture.start("vision", "alpha", json!({}));
    twin.finish().unwrap();
    fixture
        .run(&["show", "alpha"])
        .fails_with("'alpha' matches 2 runs");

    // The dashboard needs a terminal and says what to use instead.
    fixture.run(&["ui"]).fails_with("needs a terminal");
    // Usage mistakes exit with 2, as command lines conventionally do.
    let usage = fixture.run(&["ls", "--bogus"]);
    assert_eq!(usage.code, 2);
    assert!(usage.stderr.contains("--bogus"));
    let help = fixture.run(&["--help"]).ok();
    assert!(
        help.contains("Usage: ounce") && help.contains("compare") && help.contains("A RUN can be")
    );
    assert!(fixture.run(&["--version"]).ok().starts_with("ounce "));

    // A damaged run does not take the listing down with it.
    let victim = fixture.store().resolve("beta").unwrap().dir;
    fs::write(victim.join("meta.json"), b"{ not json").unwrap();
    let names = first_columns(&fixture.run(&["ls"]).ok(), 1);
    assert_eq!(names.len(), 3);
    assert!(!names.contains(&"beta".to_owned()));
    // Garbage inside a data file costs only the garbage.
    let alpha = fixture.store().resolve("@2").unwrap();
    let mut bytes = fs::read(alpha.metrics_path()).unwrap();
    bytes.extend_from_slice(b"\x00\xff garbage \n{\"s\":50,\"t\":1,\"m\":{\"train/loss\":0.5}}\n");
    fs::write(alpha.metrics_path(), bytes).unwrap();
    let csv = fixture.run(&["history", &alpha.meta.id, "--csv"]).ok();
    assert_eq!(csv.lines().count(), 1 + 51);
}

#[test]
fn colour_is_used_only_when_wanted() {
    let fixture = Fixture::new("colour");
    fixture.populate();
    assert!(!fixture.run(&["ls"]).ok().contains('\x1b'));
    let forced = fixture.run(&["--color", "always", "ls"]).ok();
    assert!(forced.contains("\x1b[31mfailed\x1b[0m"), "{forced:?}");
    assert!(
        fixture
            .run(&["--color", "always", "plot", "alpha", "-m", "val/loss"])
            .ok()
            .contains("\x1b[36m")
    );
    assert!(
        !fixture
            .run(&["--color", "never", "show"])
            .ok()
            .contains('\x1b')
    );
    // Colour never changes the text underneath.
    let strip = |text: &str| {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    };
    for args in [
        vec!["ls"],
        vec!["show", "alpha"],
        vec!["compare", "alpha", "beta"],
        vec!["weights", "alpha"],
    ] {
        let plain = fixture.run(&args).ok();
        let mut with_colour = vec!["--color", "always"];
        with_colour.extend(&args);
        let coloured = strip(&fixture.run(&with_colour).ok());
        // Relative ages can tick between the two invocations; compare shape.
        assert_eq!(plain.lines().count(), coloured.lines().count(), "{args:?}");
        assert_eq!(plain.lines().next(), coloured.lines().next(), "{args:?}");
    }
}

#[test]
fn a_reader_that_stops_early_is_not_an_error() {
    let fixture = Fixture::new("pipe");
    let run = fixture.start("vision", "long", json!({}));
    for i in 0..60_000 {
        run.log([("train/loss", f64::from(i)), ("train/acc", f64::from(i))]);
    }
    run.finish().unwrap();
    // Like `ounce history --all | head -1`: megabytes of output, one line read.
    let mut child = fixture
        .command(&["history", "long", "--all"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut first = String::new();
    stdout.read_line(&mut first).unwrap();
    assert!(first.contains("train/loss=0"), "{first}");
    drop(stdout);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{:?}", output.status);
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn the_store_is_found_from_a_subdirectory_or_the_environment() {
    let fixture = Fixture::new("discover");
    fixture.populate();
    let deep = fixture.dir.join("src/models");
    fs::create_dir_all(&deep).unwrap();
    let binary = env!("CARGO_BIN_EXE_ounce");

    let mut walking = Command::new(binary);
    walking
        .args(["path"])
        .current_dir(&deep)
        .env_remove("OUNCE_DIR")
        .stdin(Stdio::null());
    assert_eq!(
        finish(walking).ok().trim(),
        fixture.store_dir().to_str().unwrap()
    );

    let elsewhere = std::env::temp_dir();
    let mut by_env = Command::new(binary);
    by_env
        .args(["ls"])
        .current_dir(&elsewhere)
        .env("OUNCE_DIR", fixture.store_dir())
        .stdin(Stdio::null());
    assert!(finish(by_env).ok().contains("alpha"));

    let mut nowhere = Command::new(binary);
    nowhere
        .args(["ls"])
        .current_dir("/")
        .env_remove("OUNCE_DIR")
        .stdin(Stdio::null());
    finish(nowhere).fails_with("no ounce store found");

    let run_dir = fixture.run(&["path", "alpha"]).ok();
    assert!(Path::new(run_dir.trim()).join("metrics.jsonl").is_file());
    let completions = fixture.run(&["completions", "zsh"]).ok();
    assert!(completions.contains("#compdef ounce") && completions.contains("compare"));
    assert!(fixture.run(&["completions", "bash"]).ok().contains("ounce"));
}

/// Stands in for dumbpipe, without a network.
///
/// To connect, the "ticket" is the directory of the store to be read, and
/// what answers is an `ounce share --stdio` started on the spot, with the
/// flags found in the file `share-args` beside the script. To listen, it
/// says what dumbpipe says, notes where it was told to hand its connections,
/// and stays for as long as the file `keep-listening` is there.
fn fake_pipe(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake-dumbpipe");
    fs::write(
        &script,
        format!(
            r#"#!/bin/sh
here="$(dirname "$0")"
echo "using secret key 0123456789abcdef" >&2
case "$1" in
connect)
    exec "{ounce}" --dir "$2" share --stdio $(cat "$here/share-args" 2>/dev/null)
    ;;
listen-unix)
    echo "$3" > "$here/socket-path"
    echo "Forwarding incoming requests to '$3'." >&2
    echo "To connect, use e.g.:" >&2
    echo "dumbpipe connect-unix --socket-path /path/to/client.sock endpointfaketicket0123456789" >&2
    echo "dumbpipe connect-tcp --addr 127.0.0.1:8080 endpointfaketicket0123456789" >&2
    while [ -e "$here/keep-listening" ]; do sleep 0.05; done
    exit 0
    ;;
esac
exit 2
"#,
            ounce = env!("CARGO_BIN_EXE_ounce")
        ),
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
    script
}

#[test]
fn runs_shared_from_another_machine_are_read_through_a_copy() {
    let fixture = Fixture::new("peer");
    let pipe = fake_pipe(&fixture.dir);
    // What the other side started its share with.
    let shared_with = |flags: &str| fs::write(fixture.dir.join("share-args"), flags).unwrap();
    let far = fixture.dir.join("far/project/.ounce");
    let start = |name: &str| {
        ounce::init("text")
            .store(&far)
            .name(name)
            .capture_git(false)
            .system_interval(None)
            .flush_interval(Duration::from_millis(5))
            .command(vec![
                "python".into(),
                "train.py".into(),
                "--key=hunter2".into(),
            ])
            .start()
            .unwrap()
    };
    let done = start("done");
    for step in 0..30u64 {
        done.log([("loss", 1.0 / (step as f64 + 1.0))]);
    }
    let weights = fixture.dir.join("weights.bin");
    fs::write(&weights, b"0123456789").unwrap();
    done.log_artifact(&weights, ArtifactOptions::named("model"))
        .unwrap();
    done.finish().unwrap();
    let live = start("live");
    live.log([("loss", 0.5)]);
    live.write_output(false, "first line\n");
    live.flush().unwrap();

    let there = format!("peer:{}", far.display());
    let remote = |args: &[&str]| {
        let mut command = fixture.bare(&["--remote", &there]);
        command.args(args).env("OUNCE_PIPE", &pipe);
        command
    };
    let run = |args: &[&str]| finish(remote(args));

    // Reading commands work, on a copy that says it is one. The ticket is a
    // key, and is not written out in full anywhere.
    let table = run(&["ls"]).ok();
    assert_eq!(first_columns(&table, 1), ["live", "done"], "{table}");
    assert!(
        table.contains("running") && table.contains("finished"),
        "{table}"
    );
    let shown = format!("{}...", &there[..17]);
    assert!(
        table.contains(&format!("copy of {shown}, synced just now")),
        "{table}"
    );
    assert!(
        run(&["show", "done"])
            .ok()
            .contains("step     29 (30 log calls)")
    );
    assert!(
        run(&["plot", "done", "--style", "ascii"])
            .ok()
            .contains("30 points")
    );
    assert_eq!(run(&["history", "done", "--csv"]).ok().lines().count(), 31);
    let copies: Vec<PathBuf> = fs::read_dir(fixture.dir.join("cache/ounce/remotes"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(copies.len(), 1, "one copy, reused by every command");
    let copy = &copies[0];
    assert!(
        !copy.to_string_lossy().contains("project"),
        "the ticket is not in the name of the copy: {}",
        copy.display()
    );
    let mirror = fs::read_to_string(copy.join("mirror.json")).unwrap();
    assert!(
        mirror.contains(&shown) && !mirror.contains("project"),
        "{mirror}"
    );
    // The original was only read.
    assert!(!far.join("mirror.json").exists());

    // What the program printed, how it was started and its code stay behind
    // unless the other side offers them.
    let live_copy = copy.join("runs").join(live.id());
    assert!(!live_copy.join("output.jsonl").exists());
    let kept: Value = serde_json::from_str(&run(&["show", "done", "--json"]).ok()).unwrap();
    assert_eq!(kept["command"], json!([]), "{kept}");
    assert!(
        run(&["reproduce", "done"])
            .ok()
            .contains("the command line")
    );
    shared_with("--with output,command");
    assert_eq!(run(&["logs", "live"]).ok(), "first line\n");
    let offered: Value = serde_json::from_str(&run(&["show", "done", "--json"]).ok()).unwrap();
    assert_eq!(offered["command"][2], "--key=hunter2");

    // What is logged over there shows up at the next command.
    for _ in 0..10 {
        live.log([("loss", 0.25)]);
    }
    live.write_output(false, "second line\n");
    live.flush().unwrap();
    let listed: Value = serde_json::from_str(&run(&["ls", "--json"]).ok()).unwrap();
    assert_eq!(listed[0]["name"], "live");
    assert_eq!(listed[0]["step"], 10);
    assert_eq!(run(&["logs", "live"]).ok(), "first line\nsecond line\n");

    // A follower keeps up, over one connection, and ends when the run does.
    let follower = {
        let mut command = remote(&["logs", "live", "-f"]);
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
        command.spawn().unwrap()
    };
    // The copy is not to be edited.
    run(&["tag", "done", "nice"]).fails_with("this is a copy of peer:");
    run(&["rm", "done", "-y"]).fails_with("delete runs there");

    // Stopping a run is for the other side to allow.
    run(&["stop", "live"]).fails_with("ounce share --allow-stop");
    assert!(!live.should_stop());
    shared_with("--with output --allow-stop");
    let asked = run(&["stop", "live", "-m", "from afar"]).ok();
    assert!(asked.starts_with("asked live ("), "{asked}");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !live.should_stop() {
        assert!(
            std::time::Instant::now() < deadline,
            "the request never arrived"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(live.stop_reason().as_deref(), Some("from afar"));
    live.write_output(false, "stopping\n");
    live.finish().unwrap();
    let followed = follower.wait_with_output().unwrap();
    assert!(
        followed.status.success(),
        "{}",
        String::from_utf8_lossy(&followed.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&followed.stdout),
        "first line\nsecond line\nstopping\n"
    );
    assert!(run(&["ls", "-s", "stopped"]).ok().contains("live"));
    // No longer offered, what was copied before goes from the copy again.
    shared_with("");
    run(&["ls"]).ok();
    assert!(!live_copy.join("output.jsonl").exists());

    // Artifacts: the record always, the contents when they are offered.
    assert!(run(&["artifacts", "done"]).ok().contains("model"));
    let fetched = fixture.dir.join("fetched.bin");
    let get = [
        "get",
        "model",
        "-r",
        "done",
        "-o",
        fetched.to_str().unwrap(),
    ];
    run(&get).fails_with("ounce share --artifacts");
    assert!(!fetched.exists());
    shared_with("--artifacts");
    run(&get).ok();
    assert_eq!(fs::read(&fetched).unwrap(), b"0123456789");

    // Only the runs that are named, when some are.
    shared_with("done");
    assert_eq!(first_columns(&run(&["ls"]).ok(), 1), ["done"]);
    shared_with("--artifacts");

    // `sync` on its own, and the environment variable.
    let mut sync = fixture.bare(&["sync", &there]);
    sync.env("OUNCE_PIPE", &pipe);
    let synced = finish(sync).ok();
    assert!(
        synced.starts_with(&format!("2 runs from {shown}\n")),
        "{synced}"
    );
    let mut by_env = fixture.bare(&["ls"]);
    by_env.env("OUNCE_PIPE", &pipe).env("OUNCE_REMOTE", &there);
    assert_eq!(first_columns(&finish(by_env).ok(), 1), ["live", "done"]);

    // A run that has ended can be kept: imported into a store of one's own,
    // with the contents of its artifacts when asked.
    let home = fixture.dir.join("home");
    // A store there already, so that it is the nearest one: looking for a
    // store goes up through the directories, and there may be one above
    // the place the tests run in.
    Store::create(home.join(".ounce")).unwrap();
    let import = |args: &[&str]| {
        let mut command = remote(&["import"]);
        command.args(args).current_dir(&home);
        finish(command)
    };
    let imported = import(&["-r", "done", "--artifacts"]).ok();
    assert!(
        imported.starts_with(&format!("imported done ({}), at step 29\n", done.id())),
        "{imported}"
    );
    let mine = home.join(".ounce");
    let own = |args: &[&str]| {
        let mut command = fixture.bare(&["--dir", mine.to_str().unwrap()]);
        command.args(args);
        finish(command)
    };
    let table = own(&["ls"]).ok();
    assert_eq!(first_columns(&table, 1), ["done"], "{table}");
    assert!(!table.contains("copy of"), "{table}");
    own(&["tag", "done", "kept"]).ok();
    let again = fixture.dir.join("again.bin");
    own(&["get", "model", "-r", "done", "-o", again.to_str().unwrap()]).ok();
    assert_eq!(fs::read(&again).unwrap(), b"0123456789");
    // The rest follows, and what is here already is left as it is.
    let rest = import(&[]).ok();
    assert!(
        rest.contains("imported live (") && rest.contains("already here: done"),
        "{rest}"
    );
    assert!(own(&["show", "done"]).ok().contains("kept"));

    // Problems are said plainly.
    let mut missing = fixture.bare(&["--remote", &there, "ls"]);
    missing.env("OUNCE_PIPE", fixture.dir.join("no-such-program"));
    finish(missing).fails_with("dumbpipe is needed to read runs shared from another machine");
    let mut nobody = fixture.bare(&["--remote", "peer:/no/such/place/anywhere", "ls"]);
    nobody.env("OUNCE_PIPE", &pipe);
    let nobody = finish(nobody);
    assert!(
        !nobody.stderr.contains("secret key"),
        "what is not for people is not shown: {}",
        nobody.stderr
    );
    nobody.fails_with("cannot reach peer:/no/such/pla...: the other machine did not answer");
    finish(fixture.bare(&["--remote", "peer:", "ls"])).fails_with("followed by the ticket");
    finish(fixture.bare(&["--remote", "peer:-v", "ls"])).fails_with("that is not a ticket");
    // An archive and a store elsewhere are two sources: one at a time.
    finish(fixture.bare(&["--remote", &there, "import", "x.tar"]))
        .fails_with("not from both at once");
}

#[test]
fn sharing_hands_runs_to_dumbpipe_and_ends_with_it() {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    let fixture = Fixture::new("share");
    fixture.populate();
    let pipe = fake_pipe(&fixture.dir);
    let listening = fixture.dir.join("keep-listening");
    fs::write(&listening, "").unwrap();
    let mut sharing = fixture.command(&["share", "alpha", "--with", "code"]);
    sharing
        .env("OUNCE_PIPE", &pipe)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut sharing = sharing.spawn().unwrap();
    let mut said = BufReader::new(sharing.stdout.take().unwrap());
    let mut next = || {
        let mut line = String::new();
        said.read_line(&mut line).unwrap();
        line
    };

    // What is shared, what is not, and the one line to pass on.
    let mut banner = String::new();
    while !banner.contains("Ctrl-C") {
        let line = next();
        assert!(!line.is_empty(), "it ended early, after:\n{banner}");
        banner.push_str(&line);
    }
    assert!(banner.starts_with("sharing alpha, from "), "{banner}");
    assert!(
        banner.contains("not shared: what the program printed, the command line (--with"),
        "{banner}"
    );
    assert!(
        banner.contains("\n  ounce --remote peer:endpointfaketicket0123456789 ui\n"),
        "{banner}"
    );
    assert!(!banner.contains("secret key"), "{banner}");

    // The socket dumbpipe hands its connections to is in a directory that
    // is this user's alone.
    let socket = PathBuf::from(
        fs::read_to_string(fixture.dir.join("socket-path"))
            .unwrap()
            .trim(),
    );
    let room = socket.parent().unwrap().to_path_buf();
    let mode = fs::metadata(&room).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700, "{mode:o}");

    // Whoever comes through it gets the runs that were named, and is seen.
    let mut reader = UnixStream::connect(&socket).unwrap();
    assert!(next().ends_with("connected (1 reading now)\n"));
    reader
        .write_all(b"{\"hello\":1}\n{\"list\":true}\n")
        .unwrap();
    let mut replies = BufReader::new(reader.try_clone().unwrap());
    let mut reply = String::new();
    replies.read_line(&mut reply).unwrap();
    assert_eq!(reply, "{\"hello\":1}\n");
    reply.clear();
    replies.read_line(&mut reply).unwrap();
    let listed: Value = serde_json::from_str(&reply).unwrap();
    let runs = listed["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 1, "{listed}");
    assert_eq!(
        runs[0]["id"],
        fixture.store().resolve("alpha").unwrap().meta.id
    );
    drop(replies);
    drop(reader);
    assert!(next().ends_with("disconnected (0 reading now)\n"));

    // When dumbpipe goes, so does the share, and it tidies up after itself.
    fs::remove_file(&listening).unwrap();
    let ended = sharing.wait_with_output().unwrap();
    assert_eq!(ended.status.code(), Some(1));
    let why = String::from_utf8_lossy(&ended.stderr);
    assert!(why.contains("dumbpipe ended"), "{why}");
    assert!(!why.contains("secret key"), "{why}");
    assert!(!room.exists(), "{} was left behind", room.display());

    // Without dumbpipe there is nothing to share through, and that is said.
    let mut without = fixture.command(&["share"]);
    without.env("OUNCE_PIPE", fixture.dir.join("no-such-program"));
    finish(without).fails_with("dumbpipe is needed to share runs with another machine");
    fixture
        .run(&["share", "nothing-called-this"])
        .fails_with("nothing-called-this");
}

/// A file in a tar archive under exactly the name given: what the `tar`
/// crate would refuse to write, an archive from elsewhere may contain.
fn tar_entry(archive: &mut Vec<u8>, name: &str, kind: u8, data: &[u8]) {
    let mut header = [0u8; 512];
    header[..name.len()].copy_from_slice(name.as_bytes());
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    header[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
    header[136..148].copy_from_slice(b"00000000000\0");
    header[156] = kind;
    if kind == b'2' {
        header[157..168].copy_from_slice(b"/etc/passwd");
    }
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    header[148..156].copy_from_slice(b"        ");
    let sum: u32 = header.iter().map(|b| u32::from(*b)).sum();
    header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    archive.extend_from_slice(&header);
    archive.extend_from_slice(data);
    archive.resize(archive.len().div_ceil(512) * 512, 0);
}

#[test]
fn runs_travel_as_an_archive() {
    let fixture = Fixture::new("archive");
    fixture.populate();
    let live = fixture.start("vision", "live", json!({}));
    live.log([("train/loss", 0.5)]);
    live.write_output(false, "the password is hunter2\n");
    live.flush().unwrap();
    let alpha = fixture.store().resolve("alpha").unwrap();
    let archive = fixture.dir.join("runs.tar");
    let archive = archive.to_str().unwrap();

    // Every run that has ended, by default; and what is private stays out.
    let exported = fixture.run(&["export", "-o", archive]);
    assert!(
        exported
            .stderr
            .starts_with(&format!("3 runs exported to {archive}, ")),
        "{}",
        exported.stderr
    );
    assert!(
        exported
            .stderr
            .contains("not in it: what the program printed")
            && exported.stderr.contains("left out, still running: live"),
        "{}",
        exported.stderr
    );
    assert_eq!(exported.ok(), "");
    // Any tar reads it, and finds it laid out as a store is.
    let listing = Command::new("tar").args(["tf", archive]).output().unwrap();
    assert!(listing.status.success());
    let listing = String::from_utf8_lossy(&listing.stdout).into_owned();
    let inside: Vec<&str> = listing.lines().collect();
    assert!(
        inside.contains(&format!("runs/{}/metrics.jsonl", alpha.meta.id).as_str())
            && inside.contains(&format!("runs/{}/meta.json", alpha.meta.id).as_str()),
        "{listing}"
    );
    assert!(
        !listing.contains("output.jsonl") && !listing.contains("objects/"),
        "{listing}"
    );
    fixture
        .run(&["export", "live", "-o", archive])
        .fails_with("live (");
    fixture
        .run(&["export", "live"])
        .fails_with("is still running");

    // Imported somewhere else, the runs are what they were.
    let there = fixture.dir.join("there/.ounce");
    let there_arg = there.to_str().unwrap().to_owned();
    let other = |args: &[&str]| {
        let mut command = fixture.bare(&["--dir", &there_arg]);
        command.args(args);
        finish(command)
    };
    let imported = other(&["import", archive]).ok();
    for name in ["alpha", "beta", "gamma"] {
        assert!(
            imported.contains(&format!("imported {name} (")),
            "{imported}"
        );
    }
    assert!(
        imported.contains("without the contents of 4 artifact files: they are not in the archive"),
        "{imported}"
    );
    assert_eq!(
        first_columns(&other(&["ls"]).ok(), 1),
        ["gamma", "beta", "alpha"]
    );
    for args in [
        &["history", "alpha", "--csv", "--all"][..],
        &["events", "alpha", "--json"],
        &["weights", "alpha", "--json"],
        &["artifacts", "alpha", "--json"],
        &["history", "gamma", "--json"],
    ] {
        assert_eq!(other(args).ok(), fixture.run(args).ok(), "{args:?}");
    }
    let meta: Value = serde_json::from_str(&other(&["show", "alpha", "--json"]).ok()).unwrap();
    assert_eq!(meta["command"], json!([]));
    assert_eq!(meta["tags"], json!(["baseline"]));
    assert_eq!(meta["status"], "finished");
    assert!(
        !there
            .join("runs")
            .join(&alpha.meta.id)
            .join("output.jsonl")
            .exists()
    );
    let leftovers: Vec<String> = fs::read_dir(&there)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".incoming"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");

    // Again: nothing to do. Through a pipe, with everything: what was
    // missing is added to the runs that are here.
    let again = other(&["import", archive]).ok();
    assert!(
        again.starts_with("already here: ") && !again.contains("imported"),
        "{again}"
    );
    let whole = fixture
        .command(&["export", "alpha", "--with", "all", "--artifacts"])
        .output()
        .unwrap();
    assert!(whole.status.success());
    let mut piped = fixture.bare(&["--dir", &there_arg, "import", "-"]);
    piped.stdin(Stdio::piped()).stdout(Stdio::piped());
    let mut piped = piped.spawn().unwrap();
    {
        use std::io::Write;
        piped
            .stdin
            .take()
            .unwrap()
            .write_all(&whole.stdout)
            .unwrap();
    }
    let piped = piped.wait_with_output().unwrap();
    assert!(piped.status.success());
    assert_eq!(
        String::from_utf8_lossy(&piped.stdout),
        "already here: alpha (the contents of 4 artifact files were added)\n"
    );
    let best = fixture.dir.join("best.bin");
    other(&[
        "get",
        "model:best",
        "-r",
        "alpha",
        "-o",
        best.to_str().unwrap(),
    ])
    .ok();
    assert_eq!(fs::read(&best).unwrap(), vec![2u8; 8192]);

    // The same id on a run that is not the same one: refused, unless it is
    // given another id here.
    let third = fixture.dir.join("third/.ounce");
    let third_arg = third.to_str().unwrap().to_owned();
    let third_run = |args: &[&str]| {
        let mut command = fixture.bare(&["--dir", &third_arg]);
        command.args(args);
        finish(command)
    };
    let namesake = ounce::init("other")
        .store(&third)
        .id(&alpha.meta.id)
        .name("namesake")
        .capture_git(false)
        .system_interval(None)
        .start()
        .unwrap();
    namesake.finish().unwrap();
    third_run(&["import", archive]).fails_with(&format!(
        "already has a different run with the id {}",
        alpha.meta.id
    ));
    assert_eq!(
        first_columns(&third_run(&["ls"]).ok(), 1),
        ["namesake"],
        "nothing came in"
    );
    third_run(&["import", archive, "--as", "alpha-2"]).fails_with("--as names one run");
    third_run(&["import", archive, "-r", "alpha", "--as", "not/an/id"]).fails_with("does not fit");
    let renamed = third_run(&["import", archive, "-r", "alpha", "--as", "alpha-2"]).ok();
    assert!(
        renamed.starts_with("imported alpha (alpha-2), at step 49\n"),
        "{renamed}"
    );
    let both: Value = serde_json::from_str(&third_run(&["ls", "--json", "-a"]).ok()).unwrap();
    let ids: Vec<&str> = both
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&"alpha-2") && ids.contains(&alpha.meta.id.as_str()),
        "{ids:?}"
    );
    third_run(&["import", archive, "-r", "alpha", "--as", "alpha-2"])
        .fails_with("already has a different run with the id alpha-2");

    // A tar of a store's own directories is an archive too. A run in it
    // that is still going stays out: only its own machine can go on with it.
    let by_hand = fixture.dir.join("by-hand.tar");
    let made = Command::new("tar")
        .arg("cf")
        .arg(&by_hand)
        .arg("-C")
        .arg(&fixture.dir)
        .arg(".ounce/runs")
        .status()
        .unwrap();
    assert!(made.success());
    let fourth = fixture.dir.join("fourth/.ounce");
    let fourth_arg = fourth.to_str().unwrap().to_owned();
    let fourth_run = |args: &[&str]| {
        let mut command = fixture.bare(&["--dir", &fourth_arg]);
        command.args(args);
        finish(command)
    };
    let by_hand = by_hand.to_str().unwrap();
    fourth_run(&["import", by_hand, "-r", "live"]).fails_with("is still running");
    let taken = fourth_run(&["import", by_hand]).ok();
    assert!(taken.contains("left out, still running: live"), "{taken}");
    assert_eq!(
        first_columns(&fourth_run(&["ls"]).ok(), 1),
        ["gamma", "beta", "alpha"]
    );
    // Made by hand, it has everything in it, private or not.
    assert!(
        fourth
            .join("runs")
            .join(&alpha.meta.id)
            .join("output.jsonl")
            .exists()
            || !alpha.output_path().exists()
    );

    // An archive from a stranger: names that point out of the store, links,
    // and files a store does not have are passed over, and nothing of them
    // is written anywhere.
    let mut hostile = Vec::new();
    let meta = fs::read(alpha.dir.join("meta.json")).unwrap();
    let id = &alpha.meta.id;
    tar_entry(&mut hostile, "../escaped", b'0', b"out");
    tar_entry(
        &mut hostile,
        &format!("runs/{id}/../../../escaped"),
        b'0',
        b"out",
    );
    tar_entry(&mut hostile, "/tmp/ounce-test-escaped", b'0', b"out");
    tar_entry(&mut hostile, &format!("runs/{id}/stop.json"), b'0', b"{}");
    tar_entry(
        &mut hostile,
        &format!("runs/{id}/requirements.txt"),
        b'2',
        b"",
    );
    tar_entry(&mut hostile, "runs/../meta.json", b'0', &meta);
    tar_entry(&mut hostile, &format!("runs/{id}/metrics.jsonl"), b'0', b"");
    tar_entry(&mut hostile, &format!("runs/{id}/meta.json"), b'0', &meta);
    hostile.resize(hostile.len() + 1024, 0);
    let hostile_tar = fixture.dir.join("hostile.tar");
    fs::write(&hostile_tar, &hostile).unwrap();
    let fifth = fixture.dir.join("deep/down/fifth/.ounce");
    let fifth_arg = fifth.to_str().unwrap().to_owned();
    let mut careful = fixture.bare(&["--dir", &fifth_arg, "import", hostile_tar.to_str().unwrap()]);
    careful.current_dir(&fixture.dir);
    let careful = finish(careful).ok();
    assert!(
        careful.contains("imported alpha (") && careful.contains("passed over: 6 files"),
        "{careful}"
    );
    let arrived: Vec<String> = fs::read_dir(fifth.join("runs").join(id))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(arrived.len(), 2, "{arrived:?}");
    for place in [
        fixture.dir.join("escaped"),
        fixture.dir.join("deep/escaped"),
        fixture.dir.join("deep/down/escaped"),
        fixture.dir.join("deep/down/fifth/escaped"),
        fifth.join("escaped"),
        fifth.join("meta.json"),
        PathBuf::from("/tmp/ounce-test-escaped"),
    ] {
        assert!(!place.exists(), "{} was written", place.display());
    }
    // A run whose directory and metadata disagree about its id is not one.
    let mut liar = Vec::new();
    tar_entry(&mut liar, "runs/somebody-else/meta.json", b'0', &meta);
    liar.resize(liar.len() + 1024, 0);
    let liar_tar = fixture.dir.join("liar.tar");
    fs::write(&liar_tar, &liar).unwrap();
    fourth_run(&["import", liar_tar.to_str().unwrap()]).fails_with("says its id is");

    // What is not an archive, and where an archive cannot go.
    let junk = fixture.dir.join("junk");
    fs::write(&junk, "these are not the runs you are looking for\n").unwrap();
    fourth_run(&["import", junk.to_str().unwrap()]).fails_with("not an archive ounce can read");
    let empty = fixture.dir.join("empty.tar");
    fs::write(&empty, vec![0u8; 1024]).unwrap();
    fourth_run(&["import", empty.to_str().unwrap()]).fails_with("no runs in that archive");
    let zipped = fixture.dir.join("runs.tar.gz");
    fs::write(&zipped, [0x1f, 0x8b, 8, 0, 0, 0, 0, 0]).unwrap();
    fourth_run(&["import", zipped.to_str().unwrap()]).fails_with("gunzip -c FILE | ounce import -");
    fourth_run(&["import", "no-such-file.tar"]).fails_with("cannot read no-such-file.tar");
    fourth_run(&["import"]).fails_with("what to import?");
    Store::at(&fourth)
        .set_mirror(&ounce::Mirror {
            source: "gpu:work".into(),
            synced: ounce::now(),
        })
        .unwrap();
    fourth_run(&["import", archive]).fails_with("is a copy of gpu:work");
}
