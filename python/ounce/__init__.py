"""ounce: lightweight experiment tracking in plain files.

    import ounce

    run = ounce.init(project="mnist", config={"lr": 1e-3, "batch_size": 64})
    for step in range(1000):
        loss, acc = train_step()
        run.log({"train/loss": loss, "train/acc": acc})
    run.event("training done")
    run.log_artifact("model.pt", name="model")
    run.finish()

Everything is written to a ``.ounce`` directory next to your code. Look at
it from the terminal with ``ounce ls``, ``ounce show``, ``ounce plot`` or the
live dashboard ``ounce ui``. There is no server and nothing to sign in to.
"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import json
import math
import os
import platform
import sys
import threading
import time
import traceback as _traceback
import weakref
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Union

if TYPE_CHECKING:
    from types import TracebackType

from . import _ounce
from ._ounce import Error, __version__

__all__ = [
    "Artifact",
    "Config",
    "Error",
    "Run",
    "__version__",
    "event",
    "finish",
    "flush",
    "init",
    "log",
    "log_artifact",
    "log_histogram",
    "log_weights",
    "should_stop",
    "unwatch",
    "watch",
]

PathLike = Union[str, "os.PathLike[str]"]

# Libraries whose version is worth recording when the script already uses them.
_KNOWN_LIBRARIES = (
    "torch",
    "numpy",
    "jax",
    "flax",
    "tensorflow",
    "keras",
    "transformers",
    "lightning",
    "pytorch_lightning",
    "sklearn",
    "xgboost",
    "lightgbm",
    "mlx",
)

_active: Run | None = None
_live: weakref.WeakSet[Run] = weakref.WeakSet()
_hooks_installed = False


# ---------------------------------------------------------------------------
# Turning Python values into JSON
# ---------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    """Make the things people put in configs serialisable.

    Whatever the value is, this returns something: a config entry that
    cannot be stored faithfully is stored as its text, never as an error.
    """
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"  # a class, such as a dtype
    # Whatever a value's own methods raise, the fallback below still applies.
    with contextlib.suppress(Exception):
        item = getattr(value, "item", None)
        if callable(item) and getattr(value, "shape", None) in ((), (1,)):
            return item()  # NumPy and tensor scalars
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return tolist()
        if isinstance(value, (set, frozenset)):
            return sorted(value, key=repr)
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
    return str(value)


def _dumps(value: Any) -> str:
    # JSON has no NaN or infinity; stored text must stay valid JSON.
    try:
        return json.dumps(value, default=_json_default, allow_nan=False)
    except ValueError:
        return json.dumps(_finite(json.loads(json.dumps(value, default=_json_default))))


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def _as_mapping(value: Any, what: str) -> dict[str, Any]:
    """Accept the shapes configs come in.

    A dict, an ``argparse.Namespace``, a dataclass, or anything with a
    mapping interface or plain attributes.
    """
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    for method in ("_asdict", "to_dict", "model_dump"):  # namedtuple, many config classes, pydantic
        convert = getattr(value, method, None)
        if callable(convert):
            return {str(k): v for k, v in convert().items()}
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    raise TypeError(f"{what} must be a mapping, a dataclass or an object with attributes, got {type(value).__name__}")


# ---------------------------------------------------------------------------
# Config and summary
# ---------------------------------------------------------------------------


class Config(dict[str, Any]):
    """A dict that saves itself to the run whenever it changes.

    Top-level keys can also be read and written as attributes::

        run.config.lr
        run.config.epochs = 20
        run.config.update({"lr": 3e-4})

    Changes made *inside* a nested value are not noticed; assign the nested
    value again, or call :meth:`save`.
    """

    __slots__ = ("_save",)

    def __init__(self, values: Mapping[str, Any], save: Callable[[str], None]) -> None:
        super().__init__(values)
        object.__setattr__(self, "_save", save)

    def save(self) -> None:
        """Write the current contents to the run."""
        self._save(_dumps(self))

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(str(key), value)
        self.save()

    def __delitem__(self, key: str) -> None:
        super().__delitem__(key)
        self.save()

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Merge in a mapping, an object with attributes, or keyword arguments, and save."""
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        if args:
            source = args[0]
            if not isinstance(source, Mapping) and not hasattr(source, "keys"):
                # Pairs and the like are left to dict.update.
                with contextlib.suppress(TypeError):
                    source = _as_mapping(source, "config")
            super().update(source)
        super().update(**kwargs)
        self.save()

    def setdefault(self, key: str, default: Any = None) -> Any:
        """Return the value of ``key``, setting and saving ``default`` first if it is missing."""
        if key not in self:
            self[key] = default
        return self[key]

    def pop(self, *args: Any) -> Any:
        """Remove a key and save. Like ``dict.pop``."""
        value = super().pop(*args)
        self.save()
        return value

    def popitem(self) -> tuple[str, Any]:
        """Remove the last key and save. Like ``dict.popitem``."""
        item = super().popitem()
        self.save()
        return item

    def clear(self) -> None:
        """Remove everything and save."""
        super().clear()
        self.save()

    def __ior__(self, other: Any) -> Config:  # type: ignore[override,misc]
        self.update(other)
        return self


# ---------------------------------------------------------------------------
# Tensors
# ---------------------------------------------------------------------------


def _numpy() -> Any:
    """NumPy, if it is installed."""
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _tensor_payload(value: Any) -> tuple[bytes, str, list[int]]:
    """Return (bytes, dtype, shape) for anything array-like.

    The bytes are little-endian float32 or float64.
    """
    # PyTorch, or anything shaped like it.
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach()
        if hasattr(tensor, "is_floating_point") and not tensor.is_floating_point():
            tensor = tensor.float()
        elif getattr(tensor, "dtype", None) is not None and str(tensor.dtype) not in ("torch.float32", "torch.float64"):
            tensor = tensor.float()  # half and bfloat16 have no NumPy counterpart
        value = tensor.cpu().numpy()
    elif hasattr(value, "numpy") and callable(value.numpy) and not hasattr(value, "__array__"):
        value = value.numpy()  # TensorFlow eager tensors

    np = _numpy()
    if np is not None:
        array = np.asarray(value)
        # Doubles stay doubles, whatever their byte order; everything else
        # (float32, halves, integers, booleans) is read as float32.
        if array.dtype.kind == "f" and array.dtype.itemsize == 8:
            wire, dtype = "<f8", "float64"
        else:
            wire, dtype = "<f4", "float32"
        # tobytes() writes C order even for strided views.
        return array.astype(wire, copy=False).tobytes(), dtype, list(array.shape)

    # Without NumPy: flat sequences of numbers.
    from array import array as flat_array

    def flatten(item: Any) -> Iterator[float]:
        if isinstance(item, (list, tuple)):
            for sub in item:
                yield from flatten(sub)
        else:
            yield float(item)

    values = flat_array("d", flatten(value))
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes(), "float64", [len(values)]


def _named_tensors(model: Any, grads: bool) -> Iterator[tuple[str, str, Any]]:
    """Yield (name, kind, tensor) for a model or a mapping of arrays."""
    named_parameters = getattr(model, "named_parameters", None)
    if callable(named_parameters):
        for name, parameter in named_parameters():
            yield name, "weight", parameter
            grad = getattr(parameter, "grad", None)
            if grads and grad is not None:
                yield name, "grad", grad
        return
    if isinstance(model, Mapping):
        stack: list[tuple[str, Mapping[Any, Any]]] = [("", model)]
        while stack:
            prefix, mapping = stack.pop()
            for key, value in mapping.items():
                name = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(value, Mapping):
                    stack.append((name, value))
                else:
                    yield name, "weight", value
        return
    raise TypeError(
        f"expected a model with named_parameters() or a mapping of names to arrays, got {type(model).__name__}"
    )


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Artifact:
    """One version of a file or directory attached to a run."""

    name: str
    version: int
    kind: str
    size: int
    #: Hash over the contents; equal digests mean equal contents.
    digest: str
    #: Whether the contents were copied into the store.
    stored: bool
    #: Where the files came from.
    source: str
    #: Relative path, SHA-256 and size of each file.
    files: tuple[dict[str, Any], ...]
    aliases: tuple[str, ...]
    step: int | None

    @property
    def sha256(self) -> str | None:
        """The SHA-256 of a single-file artifact, as ``sha256sum`` prints it."""
        return str(self.files[0]["sha256"]) if len(self.files) == 1 else None


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


class _Disabled:
    """Stands in for the native run when tracking is switched off."""

    id = "disabled"
    name = "disabled"
    project = "disabled"
    dir = None
    store = None
    active = False
    stop_reason = None

    def __init__(self) -> None:
        self._step = -1

    def should_stop(self) -> bool:
        return False

    @property
    def step(self) -> int | None:
        return self._step if self._step >= 0 else None

    def log(self, data: Mapping[str, Any], step: int | None = None) -> int:
        self._step = self._step + 1 if step is None else int(step)
        return self._step

    def log_artifact(self, path: Any, name: Any = None, kind: str = "file", *args: Any, **kwargs: Any) -> str:
        path = Path(path)
        return json.dumps(
            {
                "name": name or path.name,
                "version": 0,
                "kind": kind,
                "size": 0,
                "digest": "",
                "stored": False,
                "source": str(path),
                "files": [],
                "aliases": [],
                "s": None,
            }
        )

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


class _Tee:
    """Stands in for ``sys.stdout`` or ``sys.stderr`` while a run records output.

    Everything goes on to the real stream, and the run gets a copy.

    Only ``write`` is its own. Everything else (``flush``, ``isatty``,
    ``fileno``, ``encoding``) is the real stream's, so progress bars and
    colours behave as they would without it.
    """

    def __init__(self, stream: Any, sink: Callable[[str], None] | None) -> None:
        self._stream = stream
        self._sink = sink

    def write(self, text: Any) -> Any:
        written = self._stream.write(text)
        sink = self._sink
        if sink is not None and text:
            # Recording must never break printing.
            with contextlib.suppress(Exception):
                sink(text if isinstance(text, str) else bytes(text).decode("utf-8", "replace"))
        return written

    def writelines(self, lines: Iterable[Any]) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._stream)


def _capture_console(raw: _ounce.Run) -> list[tuple[str, _Tee]]:
    """Start copying what is printed to ``raw``.

    Returns what :func:`_release_console` needs to undo it.
    """
    tees: list[tuple[str, _Tee]] = []
    for name, err in (("stdout", False), ("stderr", True)):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "write"):
            continue  # a windowed program has no console at all
        tee = _Tee(stream, lambda text, err=err: raw.write_output(err, text))  # type: ignore[misc]
        setattr(sys, name, tee)
        tees.append((name, tee))
    return tees


def _release_console(tees: list[tuple[str, _Tee]]) -> None:
    for name, tee in tees:
        tee._sink = None
        # Something else may have wrapped the stream since; then the tee
        # stays where it is, passing text through and keeping no copy.
        if getattr(sys, name, None) is tee:
            setattr(sys, name, tee._stream)


def _installed_packages() -> str:
    """List every installed distribution as ``name==version``, one per line.

    That is what ``pip install -r`` needs to bring the same versions back.
    """
    from importlib import metadata

    found: dict[str, str] = {}
    for dist in metadata.distributions():
        try:
            name, version = dist.metadata["Name"], dist.version
        except Exception:  # noqa: BLE001 - one broken package must not cost the list
            continue
        if name and version:
            found.setdefault(name.lower().replace("_", "-"), f"{name}=={version}")
    return "".join(f"{line}\n" for _, line in sorted(found.items()))


@dataclasses.dataclass
class _Watch:
    model: Any
    every: int
    grads: bool
    bins: int
    last: int | None = None


class Run:
    """An experiment being recorded. Create one with :func:`ounce.init`."""

    def __init__(self, raw: _ounce.Run | _Disabled, config: Mapping[str, Any], quiet: bool) -> None:
        self._raw = raw
        self._quiet = quiet
        self._watched: list[_Watch] = []
        self._finished = False
        self._started = time.time()
        self._tees: list[tuple[str, _Tee]] = []
        self._packages: threading.Thread | None = None
        self._total_steps: int | None = None
        self._told_to_stop = False
        self.config = Config(config, raw.set_config)
        self.summary = Config({}, raw.set_summary)

    # -- identity -----------------------------------------------------------

    @property
    def id(self) -> str:
        """The run's unique id, which is also the name of its directory."""
        return self._raw.id

    @property
    def name(self) -> str:
        """The run's display name."""
        return self._raw.name

    @property
    def project(self) -> str:
        """The project the run belongs to."""
        return self._raw.project

    @property
    def dir(self) -> Path | None:
        """The directory holding this run's files."""
        return Path(self._raw.dir) if self._raw.dir is not None else None

    @property
    def step(self) -> int | None:
        """Step of the most recent :meth:`log`, or ``None`` before the first."""
        return self._raw.step

    @property
    def disabled(self) -> bool:
        """Whether tracking is switched off, so that nothing is recorded."""
        return isinstance(self._raw, _Disabled)

    @property
    def total_steps(self) -> int | None:
        """How many steps the run means to take.

        With it, ``ounce ls`` and the dashboard show how far along the run is
        and when it will be done. Can be set, or corrected, at any time.
        """
        return self._total_steps

    @total_steps.setter
    def total_steps(self, steps: int) -> None:
        steps = int(steps)
        if steps < 0:
            raise ValueError("total_steps cannot be negative")
        self._total_steps = steps
        self._raw.set_total_steps(steps)

    # -- stopping -----------------------------------------------------------

    def should_stop(self) -> bool:
        """Whether someone ran ``ounce stop`` on this run.

        Ask once per step, or per epoch, and leave the loop when the answer
        is yes::

            for batch in data:
                train(batch)
                if run.should_stop():
                    break
            save_checkpoint()

        It costs next to nothing to call. A run that ends normally after
        being told yes is recorded as ``stopped`` instead of ``finished``.
        """
        if self._raw.should_stop():
            self._told_to_stop = True
            return True
        return False

    @property
    def stop_reason(self) -> str | None:
        """The reason given to ``ounce stop``, or ``None`` if nobody asked."""
        return self._raw.stop_reason

    def __repr__(self) -> str:
        return f"<ounce.Run {self.name} ({self.id}) project={self.project!r}>"

    # -- logging ------------------------------------------------------------

    def log(self, data: Mapping[str, Any] | None = None, step: int | None = None, **metrics: Any) -> int:
        """Log numbers at a step and return the step.

        ``data`` maps metric names to numbers: Python or NumPy numbers, or
        one-element tensors. Nested dicts are joined with ``/``, so
        ``{"train": {"loss": 0.3}}`` logs ``train/loss``. Metrics can also be
        given as keyword arguments: ``run.log(loss=0.3)``.

        Without ``step`` each call advances the step by one. Pass ``step``
        to log several things at the same step, or to use your own counter.
        """
        if metrics:
            data = {**data, **metrics} if data else metrics
        elif data is None:
            raise TypeError("log() needs a dict of metrics or keyword arguments")
        elif type(data) is not dict:
            data = dict(data)
        used = self._raw.log(data, step)
        if self._watched:
            self._snapshot_watched(used)
        return used

    def event(self, message: str, level: str = "info", **fields: Any) -> None:
        """Record that something happened.

        An epoch ended, a checkpoint was written, the learning rate changed.
        ``level`` is ``debug``, ``info``, ``warn`` or ``error``. Keyword
        arguments are stored with the event as structured fields.
        """
        self._raw.event(str(message), level, _dumps(fields) if fields else None)

    def log_histogram(
        self,
        name: str,
        values: Any,
        step: int | None = None,
        kind: str = "values",
        bins: int = 64,
    ) -> None:
        """Record the distribution of an array.

        Its range, mean, spread, norm and a histogram are kept; the array
        itself is not stored.
        """
        data, dtype, shape = _tensor_payload(values)
        self._raw.log_tensor(str(name), kind, data, dtype, shape, step, bins)

    def log_weights(
        self,
        model: Any,
        step: int | None = None,
        grads: bool = True,
        bins: int = 64,
        prefix: str = "",
    ) -> int:
        """Record the distribution of every parameter of ``model``.

        Gradients are recorded too, where a parameter has one. ``model`` is a
        PyTorch module (anything with ``named_parameters()``) or a mapping
        from names to arrays, nested or flat. Returns how many tensors were
        recorded. Call it right after ``optimizer.step()``, before the
        gradients are cleared, to capture them too.
        """
        count = 0
        for name, kind, tensor in _named_tensors(model, grads):
            data, dtype, shape = _tensor_payload(tensor)
            self._raw.log_tensor(prefix + name, kind, data, dtype, shape, step, bins)
            count += 1
        return count

    def watch(self, model: Any, every: int = 100, grads: bool = True, bins: int = 64) -> None:
        """Record ``model``'s weights automatically as training goes on.

        After this, :meth:`log` takes a snapshot (see :meth:`log_weights`)
        whenever at least ``every`` steps have passed since the last one.
        A snapshot reads every parameter, so keep ``every`` generous for
        large models.
        """
        if every < 1:
            raise ValueError("every must be at least 1")
        self._watched = [w for w in self._watched if w.model is not model]
        self._watched.append(_Watch(model, int(every), grads, bins))

    def unwatch(self, model: Any = None) -> None:
        """Stop watching ``model``, or every model."""
        self._watched = [] if model is None else [w for w in self._watched if w.model is not model]

    def _snapshot_watched(self, step: int) -> None:
        for watch in self._watched:
            if watch.last is None or step - watch.last >= watch.every or step < watch.last:
                watch.last = step
                self.log_weights(watch.model, step=step, grads=watch.grads, bins=watch.bins)

    def log_artifact(
        self,
        path: PathLike,
        name: str | None = None,
        kind: str = "file",
        aliases: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
        copy: bool = True,
        step: int | None = None,
    ) -> Artifact:
        """Attach a file or directory as a new version of an artifact.

        The contents are copied into the store, once per distinct file, so
        the version survives the original being overwritten. With
        ``copy=False`` only the path, size and hash are recorded. Attaching
        unchanged contents again returns the existing version.

        ``aliases`` are extra names for this version, such as ``"best"``;
        fetch it later with ``ounce get NAME:best``.
        """
        if isinstance(aliases, str):
            aliases = [aliases]
        record = json.loads(
            self._raw.log_artifact(
                os.fspath(path),
                name,
                kind,
                list(aliases),
                _dumps(metadata) if metadata else None,
                copy,
                step,
            )
        )
        return Artifact(
            name=record["name"],
            version=record["version"],
            kind=record["kind"],
            size=record["size"],
            digest=record["digest"],
            stored=record["stored"],
            source=record["source"],
            files=tuple(record["files"]),
            aliases=tuple(record.get("aliases", ())),
            step=record.get("s"),
        )

    # -- metadata -----------------------------------------------------------

    def set_tags(self, tags: Iterable[str]) -> None:
        """Replace the run's tags."""
        self._raw.set_tags([str(t) for t in ([tags] if isinstance(tags, str) else tags)])

    def set_notes(self, notes: str) -> None:
        """Replace the run's notes."""
        self._raw.set_notes(str(notes))

    # -- lifecycle ----------------------------------------------------------

    def flush(self) -> None:
        """Wait until everything logged so far is on disk."""
        self._raw.flush()

    def finish(self, status: str = "finished", error: str | None = None) -> None:
        """End the run.

        ``status`` is ``finished``, ``failed`` or ``interrupted``. Called for
        you when the script exits, and when a ``with`` block ends. Calling it
        again does nothing.
        """
        global _active
        if self._finished:
            return
        self._finished = True
        self._watched = []
        if _active is self:
            _active = None
        _release_console(self._tees)
        self._tees = []
        if self._packages is not None:
            # Listing the installed packages takes a moment; a script that is
            # over sooner than that should still get its list.
            self._packages.join(timeout=10)
            self._packages = None
        try:
            self._raw.finish(status, error)
        finally:
            _live.discard(self)
            if not self._quiet and not self.disabled:
                step = self.step
                steps = f", {step + 1:,} steps" if step is not None else ""
                # Ending in good order after being told to stop is recorded
                # as stopped; say what was recorded.
                how = "stopped" if status == "finished" and self._told_to_stop else status
                _say(f"{self.name} {how} after {_duration(time.time() - self._started)}{steps} · ounce show {self.id}")

    def __enter__(self) -> Run:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.finish()
        elif issubclass(exc_type, KeyboardInterrupt):
            self.finish("interrupted")
        else:
            if self._tees:
                # Python prints the traceback after this block has ended and
                # the recording with it, so it is put on record here.
                with contextlib.suppress(Exception):
                    text = "".join(_traceback.format_exception(exc_type, exc, traceback))
                    self._raw.write_output(True, text)
            self.finish("failed", _describe(exc_type, exc))


# ---------------------------------------------------------------------------
# Process-wide behaviour
# ---------------------------------------------------------------------------


def _say(message: str) -> None:
    print(f"ounce: {message}", file=sys.stderr, flush=True)


def _duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def _describe(exc_type: type[BaseException], exc: BaseException | None) -> str:
    text = f"{exc_type.__name__}: {exc}" if str(exc) else exc_type.__name__
    return text[:2000]


def _finish_all(status: str = "finished", error: str | None = None) -> None:
    for run in list(_live):
        try:
            run.finish(status, error)
        except Exception as problem:  # noqa: BLE001, PERF203 - the script is ending: report, do not mask
            _say(f"could not close {run.name}: {problem}")


def _excepthook(exc_type: type[BaseException], exc: BaseException, traceback: TracebackType | None) -> None:
    # An uncaught exception ends the script. Let the traceback be printed
    # first, while what is printed is still being recorded; then record why
    # the runs ended, before atexit would mark them as finished.
    try:
        _previous_excepthook(exc_type, exc, traceback)
    finally:
        if issubclass(exc_type, KeyboardInterrupt):
            _finish_all("interrupted")
        else:
            _finish_all("failed", _describe(exc_type, exc))


def _after_fork_in_child() -> None:
    # The child has a copy of every run but not the thread that writes it.
    # The run belongs to the parent; the child's copies must stay silent.
    global _active
    for run in list(_live):
        with contextlib.suppress(Exception):
            run._raw.detach()
        run._finished = True
        run._watched = []
        # The streams are the child's own now: stop copying, keep printing.
        _release_console(run._tees)
        run._tees = []
        run._packages = None
    _live.clear()
    _active = None


_previous_excepthook = sys.excepthook


def _install_hooks() -> None:
    global _hooks_installed, _previous_excepthook
    if _hooks_installed:
        return
    _hooks_installed = True
    atexit.register(_finish_all)
    _previous_excepthook = sys.excepthook
    sys.excepthook = _excepthook
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork_in_child)


def _environment() -> dict[str, str]:
    env = {
        "python": platform.python_version(),
        "executable": sys.executable or "",
        "platform": platform.platform(),
        "ounce": __version__,
    }
    for name in _KNOWN_LIBRARIES:
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None)
        if isinstance(version, str):
            env[name] = version
    return env


def init(
    project: str | None = None,
    *,
    name: str | None = None,
    config: Any = None,
    tags: Iterable[str] | None = None,
    notes: str | None = None,
    dir: PathLike | None = None,
    id: str | None = None,
    resume: bool | str = False,
    mode: str | None = None,
    total_steps: int | None = None,
    system_interval: float = 10.0,
    flush_interval: float = 0.5,
    capture_git: bool = True,
    console: bool | None = None,
    packages: bool = True,
    quiet: bool | None = None,
) -> Run:
    """Start recording a run and make it the current one.

    project
        Groups runs. Defaults to ``$OUNCE_PROJECT``, then the name of the
        working directory.
    name
        Display name. Defaults to a generated one such as ``brisk-heron-12``.
    config
        Hyperparameters: a dict, an ``argparse.Namespace``, a dataclass, or
        any object with attributes. Available afterwards as ``run.config``.
    tags, notes
        Labels and free text to find the run by later.
    dir
        The store to write to. Defaults to ``$OUNCE_DIR``, then the nearest
        ``.ounce`` directory here or above, then a new ``./.ounce``.
    id, resume
        ``resume="<run>"`` continues an existing run (by id, name or
        prefix). ``id="job-17", resume=True`` continues that run if it
        exists and creates it otherwise, which suits jobs that get
        restarted. A bare ``id`` only chooses the id of a new run.
    mode
        ``"disabled"`` turns every call into a no-op, for debugging.
        Defaults to ``$OUNCE_MODE``.
    total_steps
        How many steps the run means to take. With it, ``ounce ls`` and the
        dashboard show progress and the time remaining.
    system_interval
        Seconds between samples of CPU, memory and GPU load; 0 turns
        sampling off.
    flush_interval
        The longest logged values wait in memory before reaching the disk.
    capture_git
        Record the commit and branch of the working directory, and its
        uncommitted changes as a patch, so that ``ounce reproduce`` can
        bring the code back.
    console
        Keep a copy of what the program prints, to read later with
        ``ounce logs``. Defaults to on; ``$OUNCE_CONSOLE=0`` turns it off.
    packages
        Record the installed packages and their versions.
    quiet
        Do not print the start and end lines. Defaults to ``$OUNCE_QUIET``.
    """
    global _active
    if _active is not None:
        _active.finish()

    mode = (mode or os.environ.get("OUNCE_MODE") or "online").lower()
    if mode not in ("online", "disabled"):
        raise ValueError(f"mode must be 'online' or 'disabled', got {mode!r}")
    if quiet is None:
        quiet = os.environ.get("OUNCE_QUIET", "") not in ("", "0", "false")
    if console is None:
        console = os.environ.get("OUNCE_CONSOLE", "1").lower() not in ("0", "false", "off", "no")
    if total_steps is not None:
        total_steps = int(total_steps)
        if total_steps < 0:
            raise ValueError("total_steps cannot be negative")
    values = _as_mapping(config, "config")
    if isinstance(tags, str):
        tags = [tags]
    tags = [str(t) for t in (tags or ())]

    if mode == "disabled":
        run = Run(_Disabled(), values, quiet=True)
        _active = run
        return run

    if resume is True and id is None:
        raise ValueError("resume=True needs id=...: the run to continue, or to create if it does not exist")
    program = os.path.basename(sys.executable or "python")
    # A script started from another directory: its code is where it lives,
    # not where it was started from.
    script = sys.argv[0] if sys.argv and sys.argv[0] else ""
    code_dir = os.path.dirname(os.path.abspath(script)) if os.path.isfile(script) else None
    raw = _ounce.Run.start(
        project=project or os.environ.get("OUNCE_PROJECT") or None,
        name=name,
        dir=os.fspath(dir) if dir is not None else None,
        id=id,
        resume=resume if isinstance(resume, str) else None,
        resume_if_exists=resume is True,
        config=_dumps(values) if values else None,
        tags=tags,
        notes=notes,
        command=[program, *[a for a in sys.argv if a]],
        env=_dumps(_environment()),
        capture_git=capture_git,
        system_interval=float(system_interval),
        flush_interval=float(flush_interval),
        total_steps=total_steps,
        code_dir=code_dir,
    )
    run = Run(raw, values, quiet)
    run._total_steps = total_steps
    _install_hooks()
    _live.add(run)
    _active = run
    if not quiet:
        _say(f"{run.name} ({run.id}) in {run.project} → {raw.store} · watch with: ounce ui")
    if packages:
        # In the background: reading the metadata of a few hundred packages
        # is no reason to hold up the start of training.
        def record() -> None:
            # A list that cannot be made is a list that is missing, no more.
            with contextlib.suppress(Exception):
                raw.record_packages(_installed_packages())

        run._packages = threading.Thread(target=record, name="ounce-packages", daemon=True)
        run._packages.start()
    if console:
        # After the line above, which is ounce talking, not the program.
        run._tees = _capture_console(raw)
    return run


def _current() -> Run:
    if _active is None:
        raise Error("no run is active: call ounce.init() first")
    return _active


def log(data: Mapping[str, Any] | None = None, step: int | None = None, **metrics: Any) -> int:
    """Log to the current run. See :meth:`Run.log`."""
    return _current().log(data, step, **metrics)


def event(message: str, level: str = "info", **fields: Any) -> None:
    """Record an event on the current run. See :meth:`Run.event`."""
    _current().event(message, level, **fields)


def log_histogram(name: str, values: Any, step: int | None = None, kind: str = "values", bins: int = 64) -> None:
    """See :meth:`Run.log_histogram`."""
    _current().log_histogram(name, values, step, kind, bins)


def log_weights(model: Any, step: int | None = None, grads: bool = True, bins: int = 64, prefix: str = "") -> int:
    """See :meth:`Run.log_weights`."""
    return _current().log_weights(model, step, grads, bins, prefix)


def watch(model: Any, every: int = 100, grads: bool = True, bins: int = 64) -> None:
    """See :meth:`Run.watch`."""
    _current().watch(model, every, grads, bins)


def unwatch(model: Any = None) -> None:
    """See :meth:`Run.unwatch`."""
    _current().unwatch(model)


def log_artifact(
    path: PathLike,
    name: str | None = None,
    kind: str = "file",
    aliases: Iterable[str] = (),
    metadata: Mapping[str, Any] | None = None,
    copy: bool = True,
    step: int | None = None,
) -> Artifact:
    """See :meth:`Run.log_artifact`."""
    return _current().log_artifact(path, name, kind, aliases, metadata, copy, step)


def flush() -> None:
    """Wait until everything logged to the current run is on disk."""
    _current().flush()


def should_stop() -> bool:
    """Whether the current run was asked to stop. See :meth:`Run.should_stop`."""
    return _active is not None and _active.should_stop()


def finish(status: str = "finished", error: str | None = None) -> None:
    """End the current run, if there is one."""
    if _active is not None:
        _active.finish(status, error)


def __getattr__(name: str) -> Any:
    # `ounce.run`, `ounce.config` and `ounce.summary` follow the current run.
    if name == "run":
        return _active
    if name in ("config", "summary"):
        return getattr(_current(), name)
    raise AttributeError(f"module 'ounce' has no attribute {name!r}")
