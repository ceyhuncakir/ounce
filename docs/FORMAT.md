# On-disk format

A store is a directory, normally named `.ounce`. Everything in it is JSON or JSON Lines, readable with `cat`, `jq` and `grep`. This document describes format version 1.

```
.ounce/
  .gitignore              ignores the store; delete it to track runs in git
  mirror.json             only in a copy of a store from another machine
  charts.json             the charts someone put together in the dashboard
  .incoming-<pid>/        only while `ounce import` is bringing runs in
  runs/<run id>/
    meta.json
    summary.json
    metrics.jsonl
    system.jsonl
    events.jsonl
    tensors.jsonl
    artifacts.jsonl
    output.jsonl
    code.diff
    requirements.txt
    stop.json
  objects/<first two hex digits>/<sha256>
```

A run id is eight lowercase letters and digits starting with a letter, or an id you chose (letters, digits, `.`, `_`, `-`, at most 64 characters). Only `meta.json`, `summary.json` and `metrics.jsonl` always exist; the other files appear when something of that kind is first recorded.

## Rules that hold everywhere

- **Data files are append-only.** A `.jsonl` file is only ever appended to, one complete JSON object per line. Nothing in it is rewritten.
- **Readers trust only complete lines.** A line that does not end in a newline, or does not parse, is skipped. A process that dies mid-write costs at most that one line. When a run is resumed after such a death, the writer first ends the torn line so the next record is not glued to it.
- **`meta.json` and `summary.json` are replaced atomically** (written to a temporary file, then renamed), so a reader sees the old version or the new one, never half of each.
- **Non-finite numbers are strings.** JSON has no NaN or infinity, so they are written as `"NaN"`, `"Infinity"` and `"-Infinity"` wherever a metric value or statistic can be non-finite. Finite numbers are written with enough digits to read back bit for bit.
- **Times are Unix seconds** as floating-point numbers, with millisecond resolution in the data files.
- **Unknown fields are ignored**, so files written by a newer version with extra fields still read.

## meta.json

Who the run is, how it was started and how it ended.

| Field | Type | Meaning |
| --- | --- | --- |
| `format` | integer | Format version, `1`. A reader refuses versions newer than it knows. |
| `id`, `name`, `project` | string | Identity. The id is also the directory name. |
| `status` | string | `running`, `finished`, `failed`, `interrupted` or `stopped` (ended in good order after `ounce stop`). See below for `crashed`. |
| `created` | number | When the run was first created. |
| `started` | number | When the current stretch of work began; later than `created` after a resume. |
| `ended` | number, optional | When the run was closed. |
| `runtime` | number | Seconds of work in stretches that have ended. |
| `config` | object | Hyperparameters. |
| `summary` | object | Values the user pinned as results. |
| `tags` | array of strings | |
| `notes` | string | |
| `host`, `pid` | string, integer | The machine and process writing the run. |
| `cwd`, `command` | string, array of strings | Where and how it was started. |
| `git` | object, optional | The state of the code. See below. |
| `env` | object | Interpreter and library versions, the interpreter's path, the platform. |
| `total_steps` | integer, optional | How many steps the run means to take. Gives progress and time remaining. |
| `error` | string, optional | Why a failed run failed. |
| `resumes` | integer | How many times the run was resumed. |

The `git` object, for a run started inside a repository (or whose script lives in one):

| Field | Meaning |
| --- | --- |
| `commit`, `branch` | The commit checked out. `branch` is empty on a detached head. |
| `dirty` | Tracked files had uncommitted changes. |
| `root` | The top directory of the working tree. |
| `remote` | Where `origin` points, with any user name, password or token removed. Absent when there is none. |
| `patch` | `true` when the uncommitted changes were saved as `code.diff`. |
| `patch_note` | Why they were not, when they were not (too large, or git failed). |
| `untracked` | Files git was not tracking. Their names only; the contents are not kept. |

`crashed` is never written. A reader reports a run as crashed when `status` is `running` and either the process `pid` no longer exists on `host` (checked only on that host), or `summary.json`'s `heartbeat` is more than 30 seconds old. The writer refreshes the heartbeat every 5 seconds from a thread that does not depend on the training loop.

## metrics.jsonl and system.jsonl

One line per log call:

```json
{"s":12,"t":1765038000.123,"m":{"train/loss":0.31,"train/acc":0.92}}
```

| Field | Meaning |
| --- | --- |
| `s` | Step. |
| `t` | Time of the call. |
| `m` | Metric names to values. |

Steps usually increase but do not have to; several lines may share a step. `system.jsonl` has the same shape. Its metrics are `cpu` and `mem` (percent), `mem_gb`, `proc/cpu` (percent of one core, so four busy cores read 400), `proc/rss_gb`, and per NVIDIA GPU `gpuN/util`, `gpuN/mem` (percent), `gpuN/mem_gb`, `gpuN/temp` (°C) and `gpuN/power` (watts). Its `s` is the step the run was at when the sample was taken.

## summary.json

A digest of `metrics.jsonl`, so listing runs never re-reads their history.

| Field | Meaning |
| --- | --- |
| `metrics_len` | How many bytes of `metrics.jsonl` the digest accounts for. |
| `heartbeat` | When the writer last proved it was alive. |
| `step` | Step of the most recent log call. |
| `records` | Number of log calls. |
| `metrics` | Per metric: `last`, `last_step`, `min`, `min_step`, `max`, `max_step`, `sum` and `count` of the finite values, and `nonfinite`, the number of NaN or infinite values. |
| `pace` | A few moments of the current stretch of work, each a `[time, step]` pair: `first` and `last` log call, and `older` and `newer`, the starts of the previous and the current 30-second window. Speed is steps per second from `older` (from `first`, while there is no `older` yet) to `last`, so it covers the last 30 to 60 seconds; time remaining is the steps left to `total_steps` at that speed, less the time since `last`. The marks start afresh when a run is resumed. |

The digest is a cache. A reader uses it as is when `metrics_len` equals the file's length, reads only the remainder when the file is longer (the writer died between a flush and its next digest), and rebuilds it from scratch when it is missing or claims more bytes than exist. Readers never write it.

## events.jsonl

```json
{"t":1765038000.5,"s":149,"level":"info","msg":"epoch 0 done","data":{"val_acc":0.74}}
```

`level` is `debug`, `info`, `warn` or `error`. `s` is absent for events recorded before the first log call, and `data` is absent when there are no fields.

## output.jsonl

What the program printed, one line of output per record.

```json
{"t":1765038000.5,"text":"epoch 0: val loss 0.887"}
{"t":1765038001.2,"err":true,"text":"UserWarning: lr is very high"}
```

`err` is present, and true, for standard error. `text` has no line ending. A line redrawn in place with carriage returns (a progress bar) is recorded once, in its last state; a line longer than 16 KiB is broken into several records. Recording stops, with a last line saying so, once the file reaches 64 MiB.

## code.diff, requirements.txt

`code.diff` is the output of `git diff HEAD --binary` when the run started: every uncommitted change to tracked files, ready for `git apply` on top of `git.commit`. It is absent when there were no changes, and when the patch would be larger than 10 MB (`git.patch_note` then says so).

`requirements.txt` lists the installed Python packages as `name==version` lines, sorted, in the form `pip install -r` takes.

## stop.json

```json
{"t":1765038000.5,"reason":"enough for today"}
```

Written by `ounce stop`, by something other than the run's own process: the one file in a run directory that is. The writer of a running run looks for it about once a second and from then on reports that the run was asked to stop; what to do about it is up to the program. A stale request is removed when a run starts or is resumed. `reason` is absent when none was given.

## tensors.jsonl

Statistics of one tensor at one step. The tensor itself is not stored.

```json
{"t":1765038000.5,"s":100,"name":"fc1.weight","kind":"weight","shape":[128,784],
 "n":100352,"min":-0.51,"max":0.44,"mean":-0.0007,"std":0.072,"norm":22.8,
 "zeros":0,"nan":0,"inf":0,"hist":{"lo":-0.51,"hi":0.44,"counts":[1,3,9]}}
```

`kind` is `weight`, `grad` or whatever the caller chose. `min`, `max`, `mean`, `std` (population) and `norm` (Euclidean) cover the finite values; `nan` and `inf` count the rest; `zeros` counts exact zeros. `hist` splits `[lo, hi]` into equal bins, 64 by default, with the top edge belonging to the last bin.

## artifacts.jsonl

One line per artifact version.

| Field | Meaning |
| --- | --- |
| `name`, `version` | Versions count from 0 per name within a run. |
| `kind` | Free-form category. |
| `t`, `s` | When, and at which step. |
| `source` | Absolute path the files came from. |
| `is_dir` | Whether the artifact is a directory. |
| `files` | For each file: `path` relative to the artifact root with `/` separators, `sha256` and `size`. |
| `digest` | SHA-256 over the file list (`path`, a zero byte, the file's hash, a newline, for each file in path order). Equal digests mean equal contents. |
| `size` | Total bytes. |
| `stored` | Whether the contents were copied into `objects/`. When false the record is a reference: path, size and hash only. |
| `aliases` | Extra names for the version. An alias refers to the newest version that carries it. |
| `metadata` | Whatever the caller attached. |

## mirror.json

```json
{"source":"gpu-box:work/mnist","synced":1765038000.5}
```

Present only in a store that `ounce sync` or `--remote` copied from another machine. For a store that `ounce share` hands out, `source` is `peer:` and the first characters of its ticket, never all of it: the ticket is a key. Such a store is read as it stood at `synced`: a run counts as crashed when its heartbeat was more than 30 seconds old at that moment, not now, and the check for a living process is skipped, since the process is on another machine. Commands that would change the store refuse to.

## charts.json

The charts that someone added in the dashboard, in the order they are laid out. The one file a store has that is about looking at runs, not about the runs.

```json
{"charts": [
  {"kind": "lines", "metrics": ["train/loss", "val/loss"], "against": "step", "title": "loss"},
  {"kind": "bars", "metrics": ["val/acc"], "value": "max"},
  {"kind": "points", "metrics": ["val/loss"], "against": "config:lr", "log": true},
  {"kind": "heatmap", "metrics": ["val/loss"], "against": "config:lr", "by": "batch_size"},
  {"kind": "boxes", "metrics": ["val/acc"], "by": "optimizer"}
]}
```

| Field | Meaning |
| --- | --- |
| `kind` | `lines`, `bands`, `bars`, `boxes`, `violins`, `points`, `heatmap`, `histogram`, `density` or `cumulative`. |
| `metrics` | The metrics on the chart: any number for `lines`, one for the others. |
| `against` | What `lines`, `bands` and `points` are drawn against, as `ounce plot -x` takes it: `step`, `time`, `metric:NAME` or `config:KEY`. For a `heatmap`, the setting its columns are of, as `config:KEY`. Absent means `step`. |
| `by` | The config key that groups the runs: a band, a box, a violin or a cumulative curve for each of its values, or the rows of a `heatmap`. Absent, the runs are taken together. |
| `value` | Which value of each run `bars`, `boxes`, `violins`, a `heatmap` and `cumulative` are of: `last`, `min`, `max` or `mean`. Absent means `last`. |
| `log` | A logarithmic scale for the values. |
| `title` | A name for the chart. Absent, it is named after what it shows. |

It is replaced atomically, as `meta.json` is. A chart that a reader does not understand, such as one of a kind added later, is left out of what it draws and written back unchanged. The file is not part of an archive or of a share.

## Archives

`ounce export` writes runs as a tar file with the layout of a store: `runs/<run id>/<file>` for each file of each run, the run's `meta.json` last, and `objects/<first two hex digits>/<sha256>` for the contents of artifacts when those are included. `stop.json` is never part of one. A tar of a store's own `runs` and `objects` directories is such an archive.

`ounce import` unpacks into `.incoming-<pid>` inside the store and moves each run into `runs/` with one rename, so a run is there whole or not at all. See [Sharing runs](SHARING.md).

## objects/

The contents of every stored artifact file, one file per distinct content, at `objects/<first two hex digits>/<sha256>`. The SHA-256 is of the raw bytes, so `sha256sum` on an object prints its own name. Deleting a run leaves its objects in place; `ounce gc` removes those no run refers to, skipping objects modified in the last minute so that a version being attached at that moment is safe.
