# Changelog

What changed in each release, newest first. Versions follow [semantic versioning](https://semver.org); the on-disk format has its own version number, described in [docs/FORMAT.md](docs/FORMAT.md).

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
