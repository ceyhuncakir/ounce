# ounce

Experiment tracking for machine learning that lives entirely in your terminal.

You log metrics, events, weights and checkpoints from Python (or Rust). ounce writes them to plain files in a `.ounce` directory next to your code. The `ounce` command lists, compares and plots your runs, and `ounce ui` is a live dashboard. There is no server, no account, no browser and no background process.

It is written in Rust. Logging costs well under a microsecond per call, the wheel is 1.5 MB, and the command line starts in about a millisecond.

```
 ounce  .ounce                                                                                3 runs · 18:31:25
┌ Runs (3) ──────────────────────────┐┌ 1 Charts  2  3  4  5  6  ──────────────────────────────────────────────┐
│ ✓ adam-too-hot                  227││ log scale · /loss · 2 metrics                                          │
│▌✓ sgd-0.1                       569││ train/loss  0.2314 0.001582                                            │
│▌✓ adam-0.05                     569││      │⠤⣤⣤⣀⣀⣄⣠⣀⣠⣠⣀⣀⣀⣀⣠⣀⣀⡀                                               │
│                                    ││    1 ┤  ⠈⠈⠈⠈⠉⠉⠉⢻⣴⡈⠉⠉⠉⠙⠉⠙⠛⠶⡦⣤⣤⣀⡀                                        │
│                                    ││      │          ⠹⢧⣇⣀⢀       ⠉⠛⠟⡶⢶⣼⣷⣤⣠⡀⡆⢀⡆⡆  ⢰⡆  ⡆ ⡄ ⢠ ⢠  ⡄ ⡄  ⣦ ⢠   ⡄ ⢰│
│                                    ││  0.1 ┤           ⠈⠏⣿⣾ ⡀   ⢰⡀      ⠋⠙⡏⠷⠿⠾⣿⣷⣼⣶⢿⣧⣶⣷⣇⣄⣇⢰⣸⡀⢸⡀⣀⡇ ⡇  ⣿ ⣸   ⡇ ⢸│
│                                    ││      │             ⠘⢿⣴⣧⡀⣀ ⣿⣇            ⠁⠘ ⠃⠘⠁⠻⢹⠛⠛⢿⠿⠛⠻⢿⢿⠿⣷⣷⢿⣿⡿⣿⡶⣿⣾⣶⣷⣷⣴⣿│
│                                    ││ 0.01 ┤               ⠛⠿⣷⣿⣴⣿⣿⣧⡄⡀                             ⠁   ⠉ ⠋⠁⠁⠁⠃│
│                                    ││      │                 ⠉⠻⠻⠋⠿⡿⣷⣧⡀                                       │
│                                    ││      │                      ⠁⠉⠋⠿⢾⣿⣆⣄⢀ ⣆⢠⣇⡀ ⢠⣠⡀⢀⡄⡀    ⡀        ⡀ ⢀   ⡀  │
│                                    ││0.001 ┤                          ⠈⠙⠉⠛⠟⠛⠘⠟⡿⢷⠾⣿⡿⡿⣿⣿⢷⣶⣿⣴⣾⣷⣾⣶⣷⣇⣆⣿⣾⣆⣿⣧⣼⣤⣆⣴⣧⣴⣿│
│                                    ││      └┬─────────────────────┬──────────────────────┬───────────────────│
│                                    ││       0                    200                    400                  │
└────────────────────────────────────┘└─────────────────────────────── ✓ adam-0.05 finished · 746ms · step 569 ┘
 ←↑↓→ chart   enter zoom   [ ] page   s smooth   y log   x time   / filter   ? help   q quit             ○ idle
```

## Install

You need a Rust toolchain (1.95 or newer; the repository pins 1.98.1 through `rust-toolchain.toml`) and Python 3.9 or newer.

```sh
# Into the Python environment you train in. This also installs the `ounce` command.
uv pip install /path/to/ounce            # or: pip install /path/to/ounce

# Optional: the same command as a native binary, usable outside any environment.
cargo install --path /path/to/ounce/crates/ounce-cli
```

To build one wheel that installs anywhere without a compiler, run `maturin build --release --out dist`. The wheel targets the stable Python ABI, so the same file works on every Python from 3.9 up.

The Python distribution is called `ounce-ml`, because the name `ounce` on PyPI belongs to someone else. You still `import ounce`.

## Track a run

```python
import ounce

run = ounce.init(project="mnist", config={"lr": 1e-3, "batch_size": 64})

for step in range(1000):
    loss, acc = train_step()
    run.log({"train/loss": loss, "train/acc": acc})

run.event("training done", epochs=10)
run.log_artifact("model.pt", name="model", aliases=["best"])
run.finish()
```

That prints one line when the run starts and one when it ends, and writes everything under `./.ounce`.

`examples/quickstart.py` needs nothing but ounce. `examples/train_torch.py` trains a small PyTorch classifier on generated data and uses every feature.

## Look at it

```console
$ ounce ls
ID        NAME          STATE     STARTED  RUNTIME  STEP  train/loss   val/loss  train/acc  TAGS
kpiw4dfk  adam-too-hot  finished  2m ago     654ms   227       1.511      2.845     0.7083  adam
muzwqzrx  sgd-0.1       finished  2m ago     953ms   569      0.2314    0.03594     0.9792  sgd
tosg835w  adam-0.05     finished  2m ago     746ms   569    0.001582  0.0009557          1  adam
4 more metrics (-m to choose)

$ ounce plot adam-0.05 sgd-0.1 -m val/loss --log
val/loss  log scale
      │⠤⠤⠤⠤⣤⣤⣤⣤⡤⠤⠤⠤⣀⣀⣀⣀⣀⣀⣀⣀
      │        ⠈⠒⢄         ⠉⠉⠒⠤⢄⣀
      │           ⠑⡄             ⠉⠉⠒⠒⠢⠤⠤⣀⣀⣀
  0.1 ┤            ⠈⠢⡀                     ⠉⠉⠑⠒⠒⠤⠤⠔⠒⠒⠢⠤⠤⣀⣀⣀⣀⣀⡀
      │              ⠈⠑⢄⡀     ⢀                              ⠈⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒
      │                 ⠈⠑⠢⢄⡠⠒⠁⠑⠤⡀
      │                          ⠈⠢⢄
      │                             ⠉⠒⠤⠤⣀⣀⣀⣀⣀⣀⣀⣀
0.001 ┤                                         ⠉⠉⠉⠉⠉⠉⠉⠉⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒⠒
      └─────────────────────────┬───────────────────────────┬───────────────────────
                               200                         400
  ● adam-0.05  tosg835w  last 0.0009557  min 0.0009557  max 0.8344  30 points
  ● sgd-0.1  muzwqzrx  last 0.03594  min 0.03594  max 1.004  30 points

$ ounce compare adam-0.05 sgd-0.1 -m "val/*"
                      adam-0.05   sgd-0.1
id                     tosg835w  muzwqzrx
state                  finished  finished
runtime                   746ms     953ms
step                        569       569

config (differences)
lr                         0.05       0.1
optimizer                  adam       sgd

metrics (last)
val/acc                       1         1
val/loss              0.0009557   0.03594

$ ounce weights adam-0.05 -m "0.*"
adam-0.05 · step 550 · 192 parameters
NAME      KIND    SHAPE  PARAMS      MEAN        STD         MIN        MAX       NORM  ZEROS  DISTRIBUTION
0.weight  weight   64×2     128  -0.05594      1.101      -2.372      1.946      12.47     0%  ▂▂▃▆██▇▆█▄▃▆▇▆▇█▇▆▃▅
0.weight  grad     64×2     128  -4.58e-7    2.59e-5    -5.29e-5    5.93e-5  0.0002936     0%  ▃▃▄▄▆▃▅▅▅█▇▄▄▄▃▅▄▃▂▂
0.bias    weight     64      64  -0.03538     0.4566      -0.784     0.8058      3.664     0%  █▆▆▂▄▃█▄█▇▇▅▂▄▆▆▅▅▄▄
0.bias    grad       64      64  -1.99e-5  0.0001354  -0.0003285  0.0002412   0.001095     0%  ▄▂▃▂▂▃▄▄█▅▅▄▆▇▆▅▃▃▂▄
12 snapshots recorded (--history to see them, --step N for one)
```

(The `compare` output above is trimmed by a few rows.)

### Commands

| Command | What it does |
| --- | --- |
| `ounce ls` | List runs, newest first. `-p PROJECT`, `-s STATUS`, `-t TAG` filter; `--sort METRIC` makes a leaderboard; `-m` and `-c` choose metric and config columns; `--json` for scripts. |
| `ounce show [RUN]` | One run in full: metadata, config, a digest and sparkline of every metric, artifacts, recent events. |
| `ounce plot [RUNS...] -m PATTERN` | Line charts, one line per run. `--smooth 0.9`, `--log`, `-x time`, `--system` for CPU, memory and GPU load. |
| `ounce compare [RUNS...]` | Config differences and results side by side. |
| `ounce history [RUN]` | The logged values. `-f` follows a live run; `--csv` exports one row per step; `--json` prints one object per record. |
| `ounce events [RUN]` | The run's events. `-f` follows, `--level warn` filters. |
| `ounce weights [RUN]` | Weight and gradient statistics per tensor. `--history` shows every snapshot. |
| `ounce artifacts [RUN]`, `ounce get NAME[:VERSION]` | List artifact versions; copy one out, verifying its hash. |
| `ounce ui` | The live dashboard. |
| `ounce tag`, `note`, `rename`, `rm`, `gc`, `path`, `completions` | Housekeeping. |

A RUN is `latest`, `@N` (the N-th newest), an id, a name, or a unique prefix of either. Commands that take one run default to the latest. Metric patterns are exact names, words (`loss` finds `train/loss` and `val/loss`) or globs (`val/*`).

Output is coloured at a terminal and plain when piped. `ounce history --csv | ...` and `ounce ls --json | jq ...` work as you would expect.

### Dashboard keys

| Key | Action |
| --- | --- |
| `↑` `↓` `j` `k` | Move in the focused pane |
| `←` `→` `h` `l` | Switch between the run list and the view |
| `space` | Pin a run. Pinned runs share the charts, each in its own colour |
| `tab`, `1`–`6` | Charts, Overview, Events, System, Weights, Artifacts |
| `enter` | Zoom the selected chart |
| `s` `y` `x` | Smoothing, log scale, time axis |
| `/` | Filter the focused pane (runs by name, tag or state; metrics by name) |
| `?` `q` | Help, quit |

The dashboard re-reads only what was appended since its last look, so it can stay open next to a training run. A cursor resting on the newest run follows new runs as they start.

## Python API

```python
run = ounce.init(
    project="mnist",          # default: $OUNCE_PROJECT, then the directory name
    name="baseline",          # default: generated, like brisk-heron-12
    config=args,              # dict, argparse.Namespace, dataclass, or any object
    tags=["adam"], notes="first attempt",
    dir=None,                 # default: $OUNCE_DIR, the nearest .ounce above, or ./.ounce
    system_interval=10,       # seconds between CPU/memory/GPU samples; 0 = off
)
```

**Metrics.** `run.log({"loss": 0.3})` logs at the next step. `run.log({...}, step=n)` logs at a step you choose; several calls can share a step. Nested dicts become `train/loss`. Values can be Python or NumPy numbers or one-element tensors, including a PyTorch loss straight out of the training step. NaN and infinity are recorded as such. Anything else raises a `TypeError` naming the offending key.

**Events.** `run.event("checkpoint saved", level="info", path=p)` records a timestamped message with structured fields. Levels are `debug`, `info`, `warn`, `error`.

**Config and summary.** `run.config` is a dict that saves itself: `run.config.lr`, `run.config["epochs"] = 20`, `run.config.update(...)`. `run.summary["best_acc"] = 0.98` pins results that `ounce show` and `ounce compare` display.

**Weights.** `run.watch(model, every=100)` records the distribution of every parameter and gradient as training goes on. `run.log_weights(model)` does it once. `run.log_histogram("activations", array)` records any array. Only statistics and a 64-bin histogram are stored, never the tensor. Models are PyTorch modules or dicts of arrays (NumPy, JAX, lists).

**Artifacts.** `run.log_artifact(path, name="model", aliases=["best"])` stores a file or a directory as a new version. Contents are stored once per distinct file, by SHA-256, so a version survives its source being overwritten. `copy=False` records only the path and hash. Fetch with `ounce get model:best`.

**Lifecycle.** `run.finish()` ends the run; so does the end of a `with ounce.init(...) as run:` block, or the end of the script. How a run ends is recorded:

| What happened | Status |
| --- | --- |
| `finish()`, end of script, `sys.exit()` | `finished` |
| An uncaught exception, or `finish("failed", reason)` | `failed`, with the error |
| Ctrl-C | `interrupted` |
| `kill -9`, out-of-memory kill, power loss, `os._exit()` | `crashed` |

A crashed run is never rewritten. Readers notice that a run marked running has no live process (or, from another machine, no heartbeat for 30 seconds) and report it as crashed. Whatever was logged up to half a second before the crash is on disk.

**Resuming.** `ounce.init(resume="<run>")` continues a run; steps carry on from where it stopped. `ounce.init(id="job-17", resume=True)` continues that run if it exists and creates it otherwise, which suits jobs that get restarted.

**Module-level shortcuts.** `ounce.log`, `ounce.event`, `ounce.finish`, `ounce.config`, `ounce.summary` and friends act on the current run, and `ounce.run` is that run.

**Switching it off.** `ounce.init(mode="disabled")` or `OUNCE_MODE=disabled` turns every call into a no-op and creates no files.

**Processes.** A forked child (a `DataLoader` worker, `multiprocessing`) gets an inert copy of the run: it cannot write to it or end it. `OUNCE_QUIET=1` or `quiet=True` silences the start and end lines.

## Rust API

```rust
let run = ounce::init("mnist")
    .config(serde_json::json!({"lr": 1e-3}))
    .start()?;
for step in 0..1000 {
    run.log([("train/loss", loss), ("train/acc", acc)]);
}
run.event(ounce::Level::Info, "training done");
run.finish()?;
```

`cargo run -p ounce --example demo` records a few simulated runs to look at. Reading is `ounce::Store::find(None)?.runs()?`.

## How it stores things

```
.ounce/
  runs/<run id>/
    meta.json        identity, config, status
    summary.json     digest of the metrics, heartbeat
    metrics.jsonl    one line per log call
    system.jsonl     CPU, memory and GPU samples
    events.jsonl     events
    tensors.jsonl    weight and gradient statistics
    artifacts.jsonl  artifact versions
  objects/<aa>/<sha256>   artifact contents
```

Every data file is JSON Lines, appended and never rewritten, so `grep`, `jq` and `tail -f` work on them and a crash costs at most the line being written. [docs/FORMAT.md](docs/FORMAT.md) describes each file.

A new store contains a `.gitignore` that ignores it. Delete that file if you want runs in version control.

## Performance

Measured on this project's development machine with `scripts/bench.py` (Linux, Python 3.13, a million `run.log` calls with three metrics each):

| | |
| --- | --- |
| `run.log`, per call | 0.66 µs |
| `run.log` with `mode="disabled"`, per call | 0.09 µs |
| On disk | 92 bytes per call |
| `ounce ls` (native binary) | 0.9 ms |
| `ounce ls` (through Python) | 27 ms, nearly all interpreter start-up |
| `ounce plot` of the million-step run | 0.26 s |
| Dashboard redraw with three million-point charts | 0.1 to 0.3 s |
| Statistics of a 100-million-value tensor (`log_histogram`) | 0.37 s |

Logging hands values to a background thread through a bounded queue. If you log faster than the disk can follow, `log` waits rather than letting memory grow.

## Limits

- One machine at a time. A store on a shared filesystem can be read from anywhere, but there is no syncing between stores.
- Scalars, events, tensor statistics and files. No images, audio or tables, and no capture of console output.
- No sweeps or hyperparameter search. ounce records what you run.
- One process writes a run. Other processes read.
- Developed and tested on Linux. macOS should work and is untested. Windows is untested and lacks the process-liveness check, so crash detection there relies on the heartbeat alone.
- A weight snapshot reads every parameter: about 0.4 seconds per 100 million parameters on this machine, plus the copy off the GPU. Keep `every` generous for large models.

## Development

```sh
scripts/check.sh      # format, lint, Rust tests, build the extension, Python tests
```

| Path | Contents |
| --- | --- |
| `crates/ounce` | The library: store format, writer, reader |
| `crates/ounce-cli` | The command line and dashboard |
| `crates/ounce-py` | The Python extension (PyO3) |
| `python/ounce` | The Python API on top of the extension |
| `tests` | Python tests; Rust tests sit next to the code they test |

## License

MIT. See [LICENSE](LICENSE).
