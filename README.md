# ounce

Experiment tracking for machine learning that lives entirely in your terminal.

You log metrics, events, weights and checkpoints from Python (or Rust). ounce writes them to plain files in a `.ounce` directory next to your code. The `ounce` command lists, compares and plots your runs, and `ounce ui` is a live dashboard. There is no server, no account, no browser and no background process.

It is written in Rust. Logging costs well under a microsecond per call, the wheel is 1.5 MB, and the command line starts in about a millisecond.

![The ounce dashboard: three runs compared on five charts](docs/img/dashboard.png)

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
ID        NAME         STATE     STARTED  RUNTIME   STEP  train/loss  val/loss  train/acc  val/acc
aaygjl1q  lr-too-high  failed    33s ago    155ms    445         nan    0.9303          0   0.6124
n3yh0wss  sgd          finished  34s ago    499ms  1,499       0.202    0.2281     0.9158   0.9049
fzmdj4p7  big-batch    finished  34s ago    493ms  1,499     0.05395   0.06826     0.9775   0.9716
pmjyf0qp  baseline     finished  35s ago    486ms  1,499     0.03181   0.04435     0.9867   0.9815
1 more metric (-m to choose)

$ ounce plot baseline big-batch sgd -m val/loss --style line
val/loss
2 ┤──╮
  │  ╰───╮
  │───╮  ╰───╮
  │─╮ ╰──╮   ╰────╮
  │ ╰─●  ╰───╮    ╰─▲───╮
1 ┤   ╰──╮   ■────╮     ╰──────╮
  │      ╰──╮     ╰──────╮     ╰─────────╮
  │         ╰──────╮     ╰──────╮        ▲───────────╮
  │                ╰───────╮    ╰─■─────────╮        ╰────────▲─────────────╮
  │                        ●────────────────╰───●──────■────────────────────╰──────▲────
0 ┤                                                  ╰───────────────●──────■───────────
  └──────────────────────┬──────────────────────────────┬───────────────────────────────
                        500                            1k
  ─●─  baseline   pmjyf0qp   last 0.04435   min 0.04435   max 1.337   10 points
  ─■─  big-batch  fzmdj4p7   last 0.06826   min 0.06826   max 1.687   10 points
  ─▲─  sgd        n3yh0wss   last  0.2281   min  0.2281   max 1.975   10 points

$ ounce plot sgd -m train/acc --style ascii
train/acc
    |                                                       ____________.---------------
0.8 +                                        ______.-------'
    |                              ____.----'
0.6 +                       __.---'
    |                 __.--'
0.4 +            __.-'
    |        _.-'
0.2 +     _.'
    |  .-'
0.0 +-'
    ++--------------------------+---------------------------+---------------------------
     0                         500                         1k
  ---  sgd  n3yh0wss   last 0.9158   min 0   max 0.9196   1,500 points

$ ounce compare baseline sgd -m "val/*"
                      baseline       sgd
id                    pmjyf0qp  n3yh0wss
state                 finished  finished
runtime                  486ms     499ms
step                     1,499     1,499

config (differences)
lr                       0.001      0.01
optimizer                 adam       sgd

metrics (last)
val/acc                 0.9815    0.9049
val/loss               0.04435    0.2281

$ ounce weights baseline --history -k grad
NAME        KIND   STEP        MEAN       STD        MIN       MAX    NORM  ZEROS  DISTRIBUTION
fc1.weight  grad      0     3.38e-5   0.02096   -0.08218   0.08259   2.964     0%  ▁▁▁▁▂▃▄▅▇██▇▅▄▂▂▁▁▁▁
fc1.weight  grad    100    -2.51e-5   0.01674   -0.06686   0.08281   2.368     0%   ▁▁▁▁▂▃▅▇██▆▄▃▂▁▁▁▁▁
fc1.weight  grad    200  -0.0001003   0.01359    -0.0542   0.06547   1.922     0%     ▁▁▁▂▃▆██▆▃▂▁▁▁▁
fc1.weight  grad    300     5.43e-5   0.01092   -0.04606     0.041   1.544     0%      ▁▁▁▂▅██▅▂▁▁
fc1.weight  grad    400    -8.95e-6  0.008901   -0.03778   0.03349   1.259     0%       ▁▁▂▄██▄▂▁▁
fc1.weight  grad    500    -1.51e-5  0.007198   -0.02998    0.0278   1.018     0%        ▁▁▃██▃▁▁
```

These are the runs that `cargo run -p ounce --example demo` records, and the output is cut short in places. The two charts name a style so that they show up right on this page; at a terminal, charts come in colour and in the `blocks` style of the picture at the top.

### Drawing styles

Charts can be drawn four ways. `--style` on any command chooses one, `OUNCE_STYLE` sets your default, and `d` in the dashboard steps through them.

![The same three runs in each drawing style](docs/img/styles.png)

| Style | Drawn with | Good to know |
| --- | --- | --- |
| `blocks` | Small solid blocks, three levels to a row | The default. Bold, and shows the band that noisy data covers. The characters date from 2020: if you see boxes or question marks instead, your terminal's font lacks them. |
| `line` | One stroke of box-drawing characters | Crisp in every terminal. Moves a whole row at a time, so a smooth curve becomes steps. |
| `braille` | Braille dots, four levels to a row | The finest detail and the lightest line. |
| `ascii` | Nothing outside ASCII | For log files, e-mail and terminals that cannot show the rest. The whole of ounce follows: tables, marks and the dashboard's frames too. |

ounce picks `ascii` by itself when the locale is not UTF-8 or on the Linux console, and `braille` in macOS's Terminal, whose fonts may lack the blocks.

Vertical axes are labelled with round numbers that sit exactly on their rows, the same number of rows apart. Where a column of a `line` or `ascii` chart stands for many points, the stroke runs through their mean and a dotted whisker reaches out to any that lie far from it. Without colour (when piped, or with `--color never`), each run gets a marker on its line and in the legend instead.

### Commands

| Command | What it does |
| --- | --- |
| `ounce ls` | List runs, newest first. `-p PROJECT`, `-s STATUS`, `-t TAG` filter; `--sort METRIC` makes a leaderboard; `-m` and `-c` choose metric and config columns; `--json` for scripts. |
| `ounce show [RUN]` | One run in full: metadata, config, a digest and sparkline of every metric, artifacts, recent events. |
| `ounce plot [RUNS...] -m PATTERN` | Line charts, one line per run. `--smooth 0.9`, `--log`, `-x time`, `--system` for CPU, memory and GPU load, `--style` for how they are drawn. |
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
| `d` | Next drawing style: blocks, line, braille, ascii |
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
| `ounce plot` of the million-step run, in any style | 0.28 s |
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
