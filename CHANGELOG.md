# Changelog

What changed in each release, newest first. Versions follow [semantic versioning](https://semver.org); the on-disk format has its own version number, described in [docs/FORMAT.md](docs/FORMAT.md).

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
