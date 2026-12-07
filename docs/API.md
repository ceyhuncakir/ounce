# Python and Rust API

## Python

`pip install ounce-ml`, then `import ounce`.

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

### Metrics

`run.log({"loss": 0.3})` logs at the next step. `run.log({...}, step=n)` logs at a step you choose; several calls can share a step. Nested dicts become `train/loss`. Values can be Python or NumPy numbers or one-element tensors, including a PyTorch loss straight out of the training step. NaN and infinity are recorded as such. Anything else raises a `TypeError` naming the offending key.

### Events

`run.event("checkpoint saved", level="info", path=p)` records a timestamped message with structured fields. Levels are `debug`, `info`, `warn`, `error`.

### Config and summary

`run.config` is a dict that saves itself: `run.config.lr`, `run.config["epochs"] = 20`, `run.config.update(...)`. `run.summary["best_acc"] = 0.98` pins results that `ounce show` and `ounce compare` display.

### Weights

`run.watch(model, every=100)` records the distribution of every parameter and gradient as training goes on. `run.log_weights(model)` does it once. `run.log_histogram("activations", array)` records any array. Only statistics and a 64-bin histogram are stored, never the tensor. Models are PyTorch modules or dicts of arrays (NumPy, JAX, lists).

### Artifacts

`run.log_artifact(path, name="model", aliases=["best"])` stores a file or a directory as a new version. Contents are stored once per distinct file, by SHA-256, so a version survives its source being overwritten. `copy=False` records only the path and hash. Fetch with `ounce get model:best`.

### Output

Everything the program prints while the run is open is kept, by standing in for `sys.stdout` and `sys.stderr`; the terminal sees exactly what it would have seen. What is written by C code or by subprocesses straight to the file descriptors is not caught, and neither is a `logging` handler that took hold of the stream before `ounce.init`.

### Progress and stopping

`run.total_steps` can be set or corrected at any time. `run.should_stop()` is true once someone ran `ounce stop` on the run, and `run.stop_reason` says why; calling it every step costs nothing.

### Lifecycle

`run.finish()` ends the run; so does the end of a `with ounce.init(...) as run:` block, or the end of the script. How a run ends is recorded:

| What happened | Status |
| --- | --- |
| `finish()`, end of script, `sys.exit()` | `finished` |
| An uncaught exception, or `finish("failed", reason)` | `failed`, with the error |
| Ctrl-C | `interrupted` |
| Ended normally after `should_stop()` said yes | `stopped` |
| `kill -9`, out-of-memory kill, power loss, `os._exit()` | `crashed` |

A crashed run is never rewritten. Readers notice that a run marked running has no live process (or, from another machine, no heartbeat for 30 seconds) and report it as crashed. Whatever was logged up to half a second before the crash is on disk.

### Resuming

`ounce.init(resume="<run>")` continues a run; steps carry on from where it stopped. `ounce.init(id="job-17", resume=True)` continues that run if it exists and creates it otherwise, which suits jobs that get restarted.

### Module-level shortcuts

`ounce.log`, `ounce.event`, `ounce.finish`, `ounce.config`, `ounce.summary` and friends act on the current run, and `ounce.run` is that run.

### Switching it off

`ounce.init(mode="disabled")` or `OUNCE_MODE=disabled` turns every call into a no-op and creates no files.

### Processes

A forked child (a `DataLoader` worker, `multiprocessing`) gets an inert copy of the run: it cannot write to it or end it. `OUNCE_QUIET=1` or `quiet=True` silences the start and end lines.

### Framework hooks

With Hugging Face or Lightning there is nothing to write in the training loop:

```python
from ounce.integrations.transformers import OunceCallback
trainer = Trainer(model, args, ..., callbacks=[OunceCallback(project="sentiment")])

from ounce.integrations.lightning import OunceCallback, OunceLogger
trainer = Trainer(logger=OunceLogger(project="mnist"), callbacks=[OunceCallback()])
```

Both record what the framework logs and its hyperparameters, say how many steps are planned, and end training when `ounce stop` asks. Both join a run you already started with `ounce.init` instead of making a second one.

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
