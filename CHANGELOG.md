# Changelog

What changed in each release, newest first. Versions follow [semantic versioning](https://semver.org); the on-disk format has its own version number, described in [docs/FORMAT.md](docs/FORMAT.md).

## [Unreleased]

Runs can leave the machine they were recorded on without ssh between the two: shared live, or sent as a file. Stores are read and written as before, and nothing was renamed or removed.

- **`ounce share`.** Lets another machine read runs as they go, when neither can log into the other. It prints a ticket; `ounce --remote peer:TICKET ui` on the other machine opens the dashboard on them, and every reading command works the same way. The connection is made by [dumbpipe](https://github.com/n0-computer/dumbpipe), direct where the networks allow it and through a relay where they do not, encrypted from end to end. Starting a share needs Linux or macOS.
- **What a share gives out.** Metrics, settings, events, weight statistics, system load and the list of artifacts. What a program printed, its command line, and its uncommitted changes and package list stay behind unless `--with output`, `--with command` or `--with code` adds them; `--artifacts` shares the contents of artifacts and `--allow-stop` lets the other side stop runs.
- **`ounce export` and `ounce import`.** Runs that have ended, as a tar archive laid out like a store, with the same `--with` and `--artifacts`. `import` also takes runs straight from `--remote`, over ssh or from a share. A run comes in whole or not at all; one that is already there is left alone; `--as ID` settles two runs with one id.
- **Charts of your own in the dashboard.** `a` opens a form, with the chart drawn beside it as it is filled in. Ten kinds: `lines` with any number of metrics on one chart; `bands`, the mean of the runs on the charts with the range they span; `bars`, one per run; `boxes` and `violins`, how a value spreads over the runs for each value of a setting; `points`, a metric against a setting or another metric; a `heatmap` of a metric by two settings; a `histogram` of the values a metric took, and its `density` as a smooth curve; and `cumulative`, the share of the runs at or below each value. Shapes are drawn finer than a character, a cell filled to any eighth of its height. `e`, `D` and `u` change one, remove it and put it back; `<` and `>` move it. They are kept in the store, in `charts.json`.
- **Axis labels in the dashboard.** A zoomed chart says what its two axes are of, under the numbers and down its side. In the grid, what a chart is drawn against stands before its numbers. Boxes, violins, histograms and heatmaps name their scale and their rows too.
- **`A` in the dashboard** pins every listed run, up to 24, for the charts that take the runs together.
- **`ounce stop` on a copy of a shared store** says to give the ticket again, since only its beginning is kept.
- **Rust API.** `ounce::valid_ident` is public: the check that a run id or artifact name is safe to make a path of.
- **Documentation.** [docs/SHARING.md](docs/SHARING.md): the three ways to get runs to another machine, what is shared, who can read, and the conversation behind a share.

## [0.1.2] - 2026-12-07

One fix for Macs, and a pass over the code itself. Stores are read and written as before, and nothing in the commands, the Python API or the Rust API was renamed or removed.

- **`--remote` from a Mac.** A path with no store behind it is reported as "there is no ounce store at ..." there too. The rsync that macOS ships words the failure differently, and it came out as "cannot reach".
- **Python types.** The package passes `mypy --strict`. `Config` is a `dict[str, Any]`, `Artifact.files` and `Artifact.aliases` say what they hold, and `Run.__exit__` and the callbacks are annotated in full.
- **Rust API docs.** Every public item of the `ounce` crate is documented, and every function that can fail says when it does. `Init` and `ArtifactOptions` warn when they are built and then dropped unused.
- **Exit status.** The `ounce` binary exits with 1, not 0, if the command line ever reports a status outside 0 to 255.
- **Internal.** One lint policy for the workspace (clippy's pedantic group, no `unwrap` outside tests, every `unsafe` block explained), ruff and mypy for the Python code, and all of it in `scripts/check.sh`.

## [0.1.1] - 2026-12-07

Nothing in the code changed. This release exists so that the pages on PyPI and crates.io show the current README: 0.1.0 went out with one that still said the package was not on PyPI.

- **README.** Opens with a recording of the live dashboard, installs with `pip install ounce-ml` or `cargo install ounce-cli`, and has a section on how ounce compares with TensorBoard, MLflow, Trackio and Weights & Biases.
- **Reference pages.** The commands, dashboard keys and drawing styles moved to `docs/COMMANDS.md`, and the Python and Rust API to `docs/API.md`.

## [0.1.0] - 2026-12-07

The first release.

- **Tracking from Python and Rust.** `ounce.init`, `run.log`, events, a summary, config, tags and notes, written to plain JSON Lines files in a `.ounce` directory. A background thread does the writing; a crashed process loses at most one line.
- **Weights and artifacts.** Statistics and histograms of every layer with `run.watch(model)`, and versioned, deduplicated artifacts with `run.log_artifact`.
- **System load.** CPU, memory and NVIDIA GPU usage sampled while a run is going.
- **Console output.** What the program prints is kept with the run: `ounce logs`.
- **Progress.** With `total_steps`, `ounce ls` and the dashboard show how far along a run is, its speed and the time left.
- **Reproducing a run.** The commit, the uncommitted changes as a patch, the installed packages and the command line are recorded; `ounce reproduce` turns them into a script.
- **Stopping a run.** `ounce stop` asks, `run.should_stop()` answers, and the run ends as `stopped`.
- **The command line.** `ls`, `show`, `plot`, `compare`, `history`, `events`, `logs`, `weights`, `artifacts`, `get`, `stop`, `reproduce`, `sync`, and housekeeping.
- **Charts in the terminal**, in four drawing styles (`blocks`, `line`, `braille`, `ascii`), against the step, time, another metric or a config key.
- **Groups.** `--group-by` and `--across seed` give the mean and spread of repeated runs, and a band around the mean in plots.
- **The dashboard.** `ounce ui`: live charts, pinned runs side by side, a cursor that reads values off a zoomed chart, console output, weights and artifacts.
- **Other machines.** `--remote host:path` reads a store over ssh and rsync with nothing installed on the far side.
- **Framework hooks** for Hugging Face `Trainer` and PyTorch Lightning.
