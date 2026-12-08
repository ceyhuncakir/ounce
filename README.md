# ounce

[![ci](https://github.com/ceyhuncakir/ounce/actions/workflows/ci.yml/badge.svg)](https://github.com/ceyhuncakir/ounce/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ounce-ml)](https://pypi.org/project/ounce-ml/)
[![crates.io](https://img.shields.io/crates/v/ounce-cli)](https://crates.io/crates/ounce-cli)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Experiment tracking for machine learning that lives in your terminal.** No server, no account, no browser.

![The ounce dashboard following three live runs: pinning them side by side, reading values under a cursor, the console output, every run against its learning rate, and the four drawing styles](docs/img/demo.gif)

- **Plain files.** Runs are JSON Lines in a `.ounce` directory next to your code. `grep`, `jq` and `rsync` work on them.
- **A dashboard in the terminal.** Live charts, runs side by side, a cursor that reads values off a curve, console output. It works over SSH because it is just text.
- **Nothing to run.** No server, no daemon, no login. Install it, add three lines to your script, and look.
- **Small and fast.** Written in Rust. A `log` call costs under a microsecond, and the wheel is a couple of megabytes with no dependencies.

**Contents:** [Install](#install) · [Quick start](#quick-start) · [A tour](#a-tour) · [How it compares](#how-it-compares) · [Reference](#reference) · [Limits](#limits)

## Install

```sh
pip install ounce-ml
```

That brings the Python package and the `ounce` command. It works on Python 3.9 and up, with wheels for Linux, macOS and Windows; anywhere else pip builds from source, which needs a Rust toolchain. The package is called `ounce-ml` because `ounce` on PyPI belongs to someone else; you still `import ounce`.

Without Python, the command alone is a native binary:

```sh
cargo install ounce-cli
```

Rust programs can track runs with the `ounce` crate (`cargo add ounce`).

## Quick start

```python
import ounce

run = ounce.init(project="mnist", config={"lr": 1e-3, "batch_size": 64}, total_steps=1000)

for step in range(1000):
    loss, acc = train_step()
    run.log({"train/loss": loss, "train/acc": acc})
    if run.should_stop():        # someone ran `ounce stop`
        break

run.log_artifact("model.pt", name="model", aliases=["best"])
run.finish()
```

Then, in the same directory:

```sh
ounce ls              # every run, newest first
ounce plot -m loss    # charts, right in the terminal
ounce ui              # the live dashboard
```

With Hugging Face or Lightning there is nothing to add to the training loop:

```python
from ounce.integrations.transformers import OunceCallback
trainer = Trainer(model, args, ..., callbacks=[OunceCallback(project="sentiment")])

from ounce.integrations.lightning import OunceCallback, OunceLogger
trainer = Trainer(logger=OunceLogger(project="mnist"), callbacks=[OunceCallback()])
```

[`examples/quickstart.py`](examples/quickstart.py) runs with nothing but ounce installed. [`examples/train_torch.py`](examples/train_torch.py) trains a small PyTorch model and uses every feature.

## A tour

### List and compare runs

```console
$ ounce ls
ID        NAME         STATE     STARTED  RUNTIME   STEP  train/loss  val/loss  train/acc  val/acc
aaygjl1q  lr-too-high  failed    33s ago    155ms    445         nan    0.9303          0   0.6124
n3yh0wss  sgd          finished  34s ago    499ms  1,499       0.202    0.2281     0.9158   0.9049
fzmdj4p7  big-batch    finished  34s ago    493ms  1,499     0.05395   0.06826     0.9775   0.9716
pmjyf0qp  baseline     finished  35s ago    486ms  1,499     0.03181   0.04435     0.9867   0.9815
1 more metric (-m to choose)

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
```

`ounce ls --sort val/loss` makes a leaderboard, and `--json` feeds scripts. `ounce show RUN` prints one run in full.

### Plot in the terminal

```console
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
```

At a terminal the charts are in colour. They can be drawn four ways, chosen with `--style`:

![The same three runs in each drawing style](docs/img/styles.png)

`--smooth 0.9`, `--log`, `-x time` and `--from`/`--to` do what you would expect. `--style ascii` uses nothing outside ASCII, for log files and e-mail.

### Follow a live run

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

- **Progress.** `DONE` and `LEFT` appear when the script passed `total_steps`.
- **Console output.** `ounce logs` is everything the script printed, errors and tracebacks included. `-f` follows it.
- **Stopping.** `ounce stop` kills nothing. `run.should_stop()` turns true within a second or two, so the script can save a checkpoint and leave its loop.

### Get a run back

```console
$ ounce reproduce baseline
# How to get back to what baseline (a0gapl5f) ran, started 2026-12-07 14:26:35 on gpu-box

cd /home/me/work/mnist
git checkout 55f4ac2e70857f956f02f1ad9c77d056e1bac6b3  # was on main
git apply /home/me/work/mnist/.ounce/runs/a0gapl5f/code.diff  # the uncommitted changes of the time
pip install -r /home/me/work/mnist/.ounce/runs/a0gapl5f/requirements.txt  # 59 packages, for Python 3.13.13
python train.py
```

Every run records its commit, its uncommitted changes as a patch, the installed packages and the command line. `ounce reproduce` turns that into a script, and says what it could not bring back.

### Many seeds, one answer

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
```

One run says little when the seed alone moves the result. `--across seed` groups the runs that differ only in their seed, and `--group-by lr,optimizer` groups by the keys you name. Tables show the mean and spread; plots draw the mean with the range of the runs around it.

A plot can also be drawn against a setting, with one point per run:

```console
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

### Runs on another machine

```console
$ ounce --remote gpu-box:work/mnist ls
$ ounce --remote gpu-box:work/mnist ui
$ ounce --remote gpu-box:work/mnist stop baseline
```

Any command can read a store on another machine. The far side needs only `ssh` and `rsync`, with nothing installed or running. ounce keeps a local copy up to date, and the dashboard says how fresh it is.

### Share runs with someone

```console
$ ounce share baseline sgd
sharing baseline, sgd, from /home/me/work/mnist/.ounce
not shared: what the program printed, the code changes and the package list, the command line (--with adds them)

on the other machine:

  ounce --remote peer:endpointaaeaq... ui

whoever has that line can read these runs, until this is ended with Ctrl-C
```

For a machine you cannot log into, and that cannot log into yours. The line it prints opens the dashboard there, on the runs as they go. The two machines are connected directly where their networks allow it and through a relay where they do not, encrypted from end to end either way. Both need [dumbpipe](https://github.com/n0-computer/dumbpipe), which carries the connection.

What a program printed, its command line and its uncommitted code stay behind unless you add them with `--with`. For runs that have ended there is also a plain file to send:

```console
$ ounce export baseline -o baseline.tar
$ ounce import baseline.tar
```

[Sharing runs](docs/SHARING.md) has the rest: what is shared, who can read, and how it works.

### Weights and artifacts

```console
$ ounce weights baseline --history -k grad
NAME        KIND   STEP        MEAN       STD        MIN       MAX    NORM  ZEROS  DISTRIBUTION
fc1.weight  grad      0     3.38e-5   0.02096   -0.08218   0.08259   2.964     0%  ▁▁▁▁▂▃▄▅▇██▇▅▄▂▂▁▁▁▁
fc1.weight  grad    100    -2.51e-5   0.01674   -0.06686   0.08281   2.368     0%   ▁▁▁▁▂▃▅▇██▆▄▃▂▁▁▁▁▁
fc1.weight  grad    200  -0.0001003   0.01359    -0.0542   0.06547   1.922     0%     ▁▁▁▂▃▆██▆▃▂▁▁▁▁
```

`run.watch(model)` records the distribution of every weight and gradient as training goes on. Only statistics are stored, never the tensors.

`run.log_artifact("model.pt", name="model", aliases=["best"])` keeps versioned files, stored once per distinct content. `ounce get model:best` copies one back out.

### The dashboard

![A zoomed chart with the cursor at step 415: the legend reads each run's value there](docs/img/cursor.png)

`ounce ui` is the picture at the top of this page. The keys worth knowing first:

| Key | What it does |
| --- | --- |
| `space` | Pin a run. Pinned runs share the charts, each in its own colour |
| `enter` | Zoom into a chart. There, `←` `→` move a cursor that reads each run's value, and `+` `-` zoom along the axis |
| `X` | Draw the charts against something else: time, another metric, or a setting such as `lr` |
| `tab` | Charts, overview, events, console output, system load, weights, artifacts |
| `d` | The next drawing style |
| `a` | Add a chart of your own: several metrics on one chart, the runs as bars or boxes, a heatmap over two settings, and more |
| `?` | Every key |

## How it compares

| | Runs are kept in | You look at them in | It needs |
| --- | --- | --- | --- |
| **ounce** | JSON Lines files next to your code | the terminal | nothing running |
| TensorBoard | event files next to your code | a browser | a local web server while you look |
| MLflow | a SQLite file, or a tracking server | a browser | a web server, local or shared |
| Trackio | a SQLite file, or a Hugging Face Space | a browser | a local web server while you look |
| Weights & Biases | W&B's cloud, or a server you host | a browser, plus a terminal viewer for local runs | an account for the dashboard |

ounce is the small one. Reach for it when you train on machines you reach over SSH, want your runs as files you can read and copy, and would rather not start a server or open a browser.

Reach for one of the others when you need what ounce leaves out: images, audio and tables, a model registry, sweeps, or a hosted dashboard that a whole team shares. `ounce share` shows runs to someone for as long as you keep it going; it is not a place where a team's runs live.

## Reference

- [Commands, dashboard keys and drawing styles](docs/COMMANDS.md)
- [Python and Rust API](docs/API.md)
- [On-disk format](docs/FORMAT.md)
- [Sharing runs](docs/SHARING.md)
- [Changelog](CHANGELOG.md) and [contributing](CONTRIBUTING.md)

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

Every data file is JSON Lines, appended and never rewritten. `grep`, `jq` and `tail -f` work on them, and a crash costs at most the line being written.

A new store contains a `.gitignore` that ignores it. Delete that file if you want runs in version control.

## Performance

A million `run.log` calls with three metrics each, measured with [`scripts/bench.py`](scripts/bench.py) on the development machine (Linux, Python 3.13):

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

- **One machine writes.** Others can read over SSH with `--remote`, or what `ounce share` hands them. Runs that have ended can be moved between stores with `ounce export` and `ounce import`; a run that is going is written in one place only. There is no server to push to.
- **Numbers and text only.** Scalars, events, tensor statistics, console output and files. No images, audio or tables.
- **No sweeps.** ounce records what you run; it does not launch runs.
- **One process per run.** One process writes a run. Other processes read.
- **Linux and macOS.** Every commit runs all tests on both. Before a release, the Linux x86-64 and macOS wheels pass the whole Python test suite, and the Linux arm64 and Windows wheels pass an end-to-end check.
- **Windows is the least proven.** The test suite itself needs `fork` and Unix signals in places and does not run there. Recorded paths can come out in two spellings. A crashed run is noticed through its heartbeat, after 30 seconds, because there is no check that its process is alive. `--remote` needs `rsync` and `ssh`.
- **Large models.** A weight snapshot reads every parameter, about 0.4 seconds per 100 million. Keep `every` generous.

## Development

```sh
scripts/check.sh      # format, lint, Rust tests, build the extension, Python tests
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the rest: setting up, where things are, what a change needs, and how a release is made.

## License

MIT. See [LICENSE](LICENSE).
