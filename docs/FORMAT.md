# On-disk format

A store is a directory, normally named `.ounce`. Everything in it is JSON or JSON Lines, readable with `cat`, `jq` and `grep`. This document describes format version 1.

```
.ounce/
  .gitignore              ignores the store; delete it to track runs in git
  runs/<run id>/
    meta.json
    summary.json
    metrics.jsonl
    system.jsonl
    events.jsonl
    tensors.jsonl
    artifacts.jsonl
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
| `status` | string | `running`, `finished`, `failed` or `interrupted`. See below for `crashed`. |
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
| `git` | object, optional | `commit`, `branch`, and `dirty` (tracked files had uncommitted changes). |
| `env` | object | Interpreter and library versions. |
| `error` | string, optional | Why a failed run failed. |
| `resumes` | integer | How many times the run was resumed. |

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

The digest is a cache. A reader uses it as is when `metrics_len` equals the file's length, reads only the remainder when the file is longer (the writer died between a flush and its next digest), and rebuilds it from scratch when it is missing or claims more bytes than exist. Readers never write it.

## events.jsonl

```json
{"t":1765038000.5,"s":149,"level":"info","msg":"epoch 0 done","data":{"val_acc":0.74}}
```

`level` is `debug`, `info`, `warn` or `error`. `s` is absent for events recorded before the first log call, and `data` is absent when there are no fields.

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

## objects/

The contents of every stored artifact file, one file per distinct content, at `objects/<first two hex digits>/<sha256>`. The SHA-256 is of the raw bytes, so `sha256sum` on an object prints its own name. Deleting a run leaves its objects in place; `ounce gc` removes those no run refers to, skipping objects modified in the last minute so that a version being attached at that moment is safe.
