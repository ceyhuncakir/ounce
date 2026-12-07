# ounce

[![ci](https://github.com/ceyhuncakir/ounce/actions/workflows/ci.yml/badge.svg)](https://github.com/ceyhuncakir/ounce/actions/workflows/ci.yml)
[![release](https://github.com/ceyhuncakir/ounce/actions/workflows/release.yml/badge.svg)](https://github.com/ceyhuncakir/ounce/releases)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Experiment tracking for machine learning that lives entirely in your terminal.

You log metrics, events, weights and checkpoints from Python (or Rust). ounce writes them to plain files in a `.ounce` directory next to your code, along with what the program printed and the exact state of its code. The `ounce` command lists, compares and plots your runs, and `ounce ui` is a live dashboard. There is no server, no account, no browser and no background process.

It is written in Rust. Logging costs well under a microsecond per call, a wheel is about 1.6 MB (3 MB on macOS, where it holds two architectures), and the command line starts in about a millisecond.

![The ounce dashboard: three runs compared on five charts](docs/img/dashboard.png)

## Install

**A prebuilt wheel.** Every [release](https://github.com/ceyhuncakir/ounce/releases) carries wheels for Linux (x86-64 and arm64), macOS (Intel and Apple silicon) and Windows (x86-64). Download the one for your platform and install the file into the Python environment you train in:

```sh
pip install ./ounce_ml-0.1.0-cp39-abi3-*.whl
```

One wheel serves every Python from 3.9 up, has no dependencies, and brings the `ounce` command with it.

**From source.** With a Rust toolchain, 1.95 or newer ([rustup](https://rustup.rs) installs one):

```sh
# The Python package, and with it the `ounce` command.
pip install git+https://github.com/ceyhuncakir/ounce

# Optional: the command alone as a native binary, usable outside any environment.
cargo install --git https://github.com/ceyhuncakir/ounce ounce-cli
```

The Python distribution is called `ounce-ml`, because the name `ounce` on PyPI belongs to someone else. You still `import ounce`. It is not on PyPI yet, so `pip install ounce-ml` on its own will not find it.

## Track a run

```python
import ounce

run = ounce.init(project="mnist", config={"lr": 1e-3, "batch_size": 64}, total_steps=1000)

for step in range(1000):
    loss, acc = train_step()
    run.log({"train/loss": loss, "train/acc": acc})
    if run.should_stop():        # someone ran `ounce stop`
        break

run.event("training done", epochs=10)
run.log_artifact("model.pt", name="model", aliases=["best"])
run.finish()
```

That prints one line when the run starts and one when it ends, and writes everything under `./.ounce`.

`examples/quickstart.py` needs nothing but ounce. `examples/train_torch.py` trains a small PyTorch classifier on generated data and uses every feature.

With Hugging Face or Lightning there is nothing to write in the training loop at all:

```python
from ounce.integrations.transformers import OunceCallback
trainer = Trainer(model, args, ..., callbacks=[OunceCallback(project="sentiment")])

from ounce.integrations.lightning import OunceCallback, OunceLogger
trainer = Trainer(logger=OunceLogger(project="mnist"), callbacks=[OunceCallback()])
```

Both record what the framework logs and its hyperparameters, say how many steps are planned, and end training when `ounce stop` asks. Both join a run you already started with `ounce.init` instead of making a second one.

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

### While a run is going

```console
$ ounce ls
ID        NAME      STATE    STARTED   RUNTIME  STEP  DONE  LEFT   loss
a0gapl5f  baseline  running  just now     3.2s   732   36%  5.0s  0.255

$ ounce logs -n 3
step 0: loss 2.300
step 250: loss 1.085
step 500: loss 0.512

$ ounce stop baseline -m "enough for today" --wait
asked baseline (a0gapl5f) to stop
baseline stopped at step 977
```

`DONE` and `LEFT` appear for runs that said how many steps they mean to take (`total_steps`). The time left comes from how fast the run has been going over the last minute or so.

`ounce logs` is what the program printed, standard error included; `-f` follows it. A progress bar that redraws itself is kept in its final state rather than a thousand times over. An uncaught exception leaves its traceback there.

`ounce stop` kills nothing. It leaves a request that `run.should_stop()` reports within a second or two, so the program can save a checkpoint and leave its loop. A run that ends in good order after being told is recorded as `stopped`.

### Getting a run back

```console
$ ounce reproduce baseline
# How to get back to what baseline (a0gapl5f) ran, started 2026-12-07 14:26:35 on gpu-box

cd /home/me/work/mnist
git checkout 55f4ac2e70857f956f02f1ad9c77d056e1bac6b3  # was on main
git apply /home/me/work/mnist/.ounce/runs/a0gapl5f/code.diff  # the uncommitted changes of the time
pip install -r /home/me/work/mnist/.ounce/runs/a0gapl5f/requirements.txt  # 59 packages, for Python 3.13.13
python train.py
```

Every run records its commit, its uncommitted changes as a patch, the installed packages with their versions, the working directory and the command line. `ounce reproduce` turns that into a script, and says at the end what it could not bring back: files git was not tracking, or code that was not in a repository at all. `--diff` and `--packages` print the patch and the package list on their own.

### Many runs at once

```console
$ ounce ls --across seed
lr    optimizer  RUNS  STATE                  acc              loss
0.01  adam          3  finished   0.9592 ±0.04272  0.08169 ±0.08543
0.03  adam          3  finished   0.9448 ±0.01618   0.1105 ±0.03237
0.1   sgd           3  finished    0.946 ±0.02527    0.108 ±0.05053
0.3   sgd           3  finished  0.9455 ±0.004967  0.1091 ±0.009935
mean ±spread of the last value across each group's runs

$ ounce plot --group-by optimizer -m loss --to 150 --style ascii
loss  mean of each group, and the range its runs span, from the start to 150
  |_:
2 +:'._::
  |  ::'*._:::
  |      ::'-.___:::
  |          ::'--o____:::::
  |             :::::'--.____:::::::
1 +                 ::::::::'*._______:::::::::
  |                      : :::::::::'--o-.________*::::::::::
  |                            : :::::::::::::'------.______o_______:::::::::::::
  |                                        :::::::::::::::::::'--------*--.______o______
  |                                                     :: ::::: :::::::::::::::::::::::
  ++---------------------------+---------------------------+---------------------------+
   0                          50                          100                        150
  -*-  optimizer=adam   last 0.3093 +-0.1268   min  0.303   max 2.089   6 runs
  -o-  optimizer=sgd    last  0.2764 +-0.101   min 0.2418   max 2.082   6 runs

$ ounce plot -m loss -x lr --log-x --style ascii
loss  last value of each run against lr
0.20 +
     |*
0.15 +                          *                            *
     |                          *                            *                         *
0.10 +                                                                                 2
     |                          *
0.05 +*                                                      *
     |*
0.00 +
     ++----------------+--------------------+----------------+---------------+----------
    0.01             0.02                 0.05              0.1             0.2
   *   all runs   lowest 0.01596 at 0.01   highest 0.1783 at 0.01   12 runs
  lowest: lr0.01-s1 | highest: lr0.01-s2
```

One run says little when the seed alone moves the result. `--across seed` puts together the runs that differ in nothing but their seed; `--group-by lr,optimizer` groups by the config keys you name. `ounce ls` then shows the mean and the spread of each metric per group, and `ounce plot` draws each group's mean with the range of its runs around it (a haze in colour; dotted in above).

`-x` chooses what a plot is drawn against: `step`, `time`, another metric (`-x epoch`), or a config key. A config key gives one point per run, its last value against that setting, on a number line (`--log-x` for learning rates) or by name when the setting is not a number. Runs that land on the same spot show as their count. `--from` and `--to` show a stretch of the axis.

### Runs on another machine

```console
$ ounce --remote gpu-box:work/mnist ls
$ ounce --remote gpu-box:work/mnist ui
$ ounce --remote gpu-box:work/mnist stop baseline
```

With `--remote host:path` (or `OUNCE_REMOTE`), any command reads the store in that directory on that machine. Nothing needs to be installed or running there except `rsync` and `ssh`: ounce copies the store over, a little at a time since the files only ever grow, and reads the copy. The dashboard keeps the copy fresh in the background and says how fresh it is; `logs -f` and friends follow along.

The copy cannot know what happened after its last sync, so its runs are judged as of then, and commands that would change it (`tag`, `rm`, ...) are refused. The one thing sent the other way is a stop request. `ounce sync host:path` makes or updates the copy on its own, and `--artifacts` brings the artifact contents too.

### Commands

| Command | What it does |
| --- | --- |
| `ounce ls` | List runs, newest first. `-p PROJECT`, `-s STATUS`, `-t TAG` filter; `--sort METRIC` makes a leaderboard; `-m` and `-c` choose metric and config columns; `--group-by KEYS` and `--across KEYS` give a row per group; `--json` for scripts. |
| `ounce show [RUN]` | One run in full: metadata, progress, config, a digest and sparkline of every metric, artifacts, recent events and output. |
| `ounce plot [RUNS...] -m PATTERN` | Line charts, one line per run. `--smooth 0.9`, `--log`, `-x time` (or a metric, or a config key), `--from`/`--to`, `--group-by`/`--across`, `-p`/`-t` for every run of a project or tag, `--system` for CPU, memory and GPU load, `--style` for how they are drawn. |
| `ounce compare [RUNS...]` | Config differences and results side by side. |
| `ounce history [RUN]` | The logged values. `-f` follows a live run; `--csv` exports one row per step; `--json` prints one object per record. |
| `ounce events [RUN]` | The run's events. `-f` follows, `--level warn` filters. |
| `ounce logs [RUN]` | What the program printed. `-f` follows, `--stderr` or `--stdout` picks one stream, `-t` adds the time. |
| `ounce stop RUN...` | Ask running runs to stop at their next `should_stop()`. `--wait` waits for it. |
| `ounce reproduce [RUN]` | The commands that bring back the code, packages and command line of a run. |
| `ounce weights [RUN]` | Weight and gradient statistics per tensor. `--history` shows every snapshot. |
| `ounce artifacts [RUN]`, `ounce get NAME[:VERSION]` | List artifact versions; copy one out, verifying its hash. |
| `ounce ui` | The live dashboard. |
| `ounce sync HOST:PATH` | Copy, or bring up to date, a store from another machine. `--watch` keeps at it. |
| `ounce tag`, `note`, `rename`, `rm`, `gc`, `path`, `completions` | Housekeeping. |

A RUN is `latest`, `@N` (the N-th newest), an id, a name, or a unique prefix of either. Commands that take one run default to the latest. Metric patterns are exact names, words (`loss` finds `train/loss` and `val/loss`) or globs (`val/*`).

Output is coloured at a terminal and plain when piped. `ounce history --csv | ...` and `ounce ls --json | jq ...` work as you would expect.

### Dashboard keys

| Key | Action |
| --- | --- |
| `↑` `↓` `j` `k` | Move in the focused pane |
| `←` `→` `h` `l` | Switch between the run list and the view |
| `space` | Pin a run. Pinned runs share the charts, each in its own colour |
| `tab`, `1`–`7` | Charts, Overview, Events, Output, System, Weights, Artifacts |
| `enter` | Zoom the selected chart |
| `←` `→`, with shift for bigger steps | In a zoomed chart: move a cursor along it. The legend shows each run's value there |
| `+` `-` `0` | In a zoomed chart: show half as much of the horizontal axis around the cursor, twice as much, all of it |
| `s` `y` `x` | Smoothing, log scale, time axis |
| `X` | Draw the charts against something else: a metric, or a config key for one point per listed run |
| `d` | Next drawing style: blocks, line, braille, ascii |
| `/` | Filter the focused pane (runs by name, tag or state; metrics by name) |
| `?` `q` | Help, quit |

![A zoomed chart with the cursor at step 415: the legend reads each run's value there](docs/img/cursor.png)

Zoomed into one chart, the arrows move a cursor along it and the legend reads off each run's value under it; `+` and `-` show less or more of the axis around the cursor.

The dashboard re-reads only what was appended since its last look, so it can stay open next to a training run. A cursor resting on the newest run follows new runs as they start.

## Python API

```python
run = ounce.init(
    project="mnist",          # default: $OUNCE_PROJECT, then the directory name
    name="baseline",          # default: generated, like brisk-heron-12
    config=args,              # dict, argparse.Namespace, dataclass, or any object
    tags=["adam"], notes="first attempt",
    dir=None,                 # default: $OUNCE_DIR, the nearest .ounce above, or ./.ounce
    total_steps=10_000,       # optional: gives progress and time remaining
    system_interval=10,       # seconds between CPU/memory/GPU samples; 0 = off
    console=True,             # keep what the program prints ($OUNCE_CONSOLE=0 turns it off)
    capture_git=True,         # commit, branch, and uncommitted changes as a patch
    packages=True,            # installed packages and versions
)
```

**Metrics.** `run.log({"loss": 0.3})` logs at the next step. `run.log({...}, step=n)` logs at a step you choose; several calls can share a step. Nested dicts become `train/loss`. Values can be Python or NumPy numbers or one-element tensors, including a PyTorch loss straight out of the training step. NaN and infinity are recorded as such. Anything else raises a `TypeError` naming the offending key.

**Events.** `run.event("checkpoint saved", level="info", path=p)` records a timestamped message with structured fields. Levels are `debug`, `info`, `warn`, `error`.

**Config and summary.** `run.config` is a dict that saves itself: `run.config.lr`, `run.config["epochs"] = 20`, `run.config.update(...)`. `run.summary["best_acc"] = 0.98` pins results that `ounce show` and `ounce compare` display.

**Weights.** `run.watch(model, every=100)` records the distribution of every parameter and gradient as training goes on. `run.log_weights(model)` does it once. `run.log_histogram("activations", array)` records any array. Only statistics and a 64-bin histogram are stored, never the tensor. Models are PyTorch modules or dicts of arrays (NumPy, JAX, lists).

**Artifacts.** `run.log_artifact(path, name="model", aliases=["best"])` stores a file or a directory as a new version. Contents are stored once per distinct file, by SHA-256, so a version survives its source being overwritten. `copy=False` records only the path and hash. Fetch with `ounce get model:best`.

**Output.** Everything the program prints while the run is open is kept, by standing in for `sys.stdout` and `sys.stderr`; the terminal sees exactly what it would have seen. What is written by C code or by subprocesses straight to the file descriptors is not caught, and neither is a `logging` handler that took hold of the stream before `ounce.init`.

**Progress and stopping.** `run.total_steps` can be set or corrected at any time. `run.should_stop()` is true once someone ran `ounce stop` on the run, and `run.stop_reason` says why; calling it every step costs nothing.

**Lifecycle.** `run.finish()` ends the run; so does the end of a `with ounce.init(...) as run:` block, or the end of the script. How a run ends is recorded:

| What happened | Status |
| --- | --- |
| `finish()`, end of script, `sys.exit()` | `finished` |
| An uncaught exception, or `finish("failed", reason)` | `failed`, with the error |
| Ctrl-C | `interrupted` |
| Ended normally after `should_stop()` said yes | `stopped` |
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
    .total_steps(1000)
    .start()?;
for step in 0..1000 {
    run.log([("train/loss", loss), ("train/acc", acc)]);
    if run.should_stop() {
        break;
    }
}
run.event(ounce::Level::Info, "training done");
run.finish()?;
```

`cargo run -p ounce --example demo` records a few simulated runs to look at. Reading is `ounce::Store::find(None)?.runs()?`. A Rust program's own output is not captured for it; hand lines over with `run.write_output(false, text)` if you want them in `ounce logs`.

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
    output.jsonl     what the program printed
    code.diff        uncommitted changes when the run started
    requirements.txt installed packages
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

- Runs are written on one machine and can be read from others (`--remote`), over ssh. There is no merging of stores and no server to push to. Machines are assumed to agree on the time to within a few seconds.
- Scalars, events, tensor statistics, console output and files. No images, audio or tables.
- No sweeps or hyperparameter search. ounce records what you run.
- One process writes a run. Other processes read.
- Linux is where ounce is developed, and where every commit runs all the tests. Before a release, each wheel is tried on the platform it is for:
  - Linux x86-64 and macOS: the whole Python test suite, against the wheel. The macOS wheel holds an Intel and an Apple silicon build, and only the one matching the Mac that built it is run.
  - Linux arm64 (under emulation) and Windows: an end-to-end check that tracks a run, reads it back through the command line and stops a live run from outside.
- Windows is the least proven. The test suite itself needs `fork` and Unix signals in places and does not run there. Recorded paths can come out in two spellings (git's `C:/…`, and a `\\?\` prefix on an artifact's source). There is no check that a run's process is still alive, so a crash is noticed through the heartbeat, after 30 seconds. `--remote` needs `rsync` and `ssh`.
- A weight snapshot reads every parameter: about 0.4 seconds per 100 million parameters on this machine, plus the copy off the GPU. Keep `every` generous for large models.

## Development

```sh
scripts/check.sh      # format, lint, Rust tests, build the extension, Python tests
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the rest: setting up, what a change needs, and how a release is made. [CHANGELOG.md](CHANGELOG.md) says what each release changed.

The tests of the framework hooks train tiny models with the real frameworks, and are skipped where those are missing: `uv pip install --python .venv/bin/python torch transformers accelerate lightning` to run them too.

| Path | Contents |
| --- | --- |
| `crates/ounce` | The library: store format, writer, reader |
| `crates/ounce-cli` | The command line and dashboard |
| `crates/ounce-py` | The Python extension (PyO3) |
| `python/ounce` | The Python API on top of the extension, and `integrations/` for Hugging Face and Lightning |
| `tests` | Python tests; Rust tests sit next to the code they test |

## License

MIT. See [LICENSE](LICENSE).
