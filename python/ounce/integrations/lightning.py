"""Track PyTorch Lightning training with ounce.

    from lightning import Trainer
    from ounce.integrations.lightning import OunceCallback, OunceLogger

    trainer = Trainer(logger=OunceLogger(project="mnist"), callbacks=[OunceCallback()])
    trainer.fit(model, data)

The logger records what the module logs with ``self.log`` and the
hyperparameters it saves. The callback adds what a logger cannot know: how
many steps training will take, so that ``ounce ls`` can show the time
remaining, and whether ``ounce stop`` has asked for training to end.

Works with both the ``lightning`` and the older ``pytorch_lightning`` package.
"""

from __future__ import annotations

import math
from numbers import Number
from typing import Any, Mapping, Optional

try:
    from lightning.pytorch.callbacks import Callback
    from lightning.pytorch.loggers.logger import Logger, rank_zero_experiment
    from lightning.pytorch.utilities.rank_zero import rank_zero_only
except ImportError:  # the package under its older name
    from pytorch_lightning.callbacks import Callback
    from pytorch_lightning.loggers.logger import Logger, rank_zero_experiment
    from pytorch_lightning.utilities.rank_zero import rank_zero_only

import ounce

__all__ = ["OunceCallback", "OunceLogger"]


class OunceLogger(Logger):
    """A Lightning logger that writes to an ounce run.

    project, name
        Passed to :func:`ounce.init` when the first thing is logged.
    run
        Log to this run instead of starting one. Without it, a run that is
        already current (``ounce.run``) is used if there is one.
    init_kwargs
        Anything else :func:`ounce.init` takes, such as ``tags`` or ``dir``.

    The run stays open after ``fit``, so that ``trainer.test()`` is recorded
    too. It is closed when the script ends, or by ``ounce.finish()``.
    """

    def __init__(
        self,
        project: Optional[str] = None,
        *,
        name: Optional[str] = None,
        run: Optional[ounce.Run] = None,
        **init_kwargs: Any,
    ) -> None:
        super().__init__()
        self._project = project
        self._run_name = name
        self._run = run
        self._init_kwargs = init_kwargs

    @property
    @rank_zero_experiment
    def experiment(self) -> ounce.Run:
        """The ounce run, started on first use."""
        if self._run is None:
            self._run = ounce.run
        if self._run is None:
            self._run = ounce.init(self._project, name=self._run_name, **self._init_kwargs)
        return self._run

    @property
    def name(self) -> Optional[str]:
        return self._run.project if self._run is not None else self._project

    @property
    def version(self) -> Optional[str]:
        # Lightning names directories after this; the run id is unique.
        return self._run.id if self._run is not None else None

    @property
    def save_dir(self) -> Optional[str]:
        run_dir = self._run.dir if self._run is not None else None
        return str(run_dir) if run_dir is not None else None

    @rank_zero_only
    def log_hyperparams(self, params: Any = None, *args: Any, **kwargs: Any) -> None:
        if params is None:
            return
        values = dict(params) if isinstance(params, Mapping) else dict(vars(params))
        config = self.experiment.config
        # What the run was given by hand stays as it is.
        values = {key: value for key, value in values.items() if key not in config}
        if values:
            config.update(values)

    @rank_zero_only
    def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        numbers = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, Number) and not isinstance(value, bool)
        }
        if numbers:
            self.experiment.log(numbers, step=step)

    @rank_zero_only
    def save(self) -> None:
        if self._run is not None:
            self._run.flush()

    @rank_zero_only
    def finalize(self, status: str) -> None:
        # Called after every fit, validate and test: not the end of the run.
        if self._run is not None:
            self._run.flush()


class OunceCallback(Callback):
    """Tells the run how long training will take, and stops training when
    ``ounce stop`` asks for it.

    Uses the run of the trainer's :class:`OunceLogger` if it has one, else
    ``run``, else the current run.
    """

    def __init__(self, run: Optional[ounce.Run] = None) -> None:
        self._given = run

    def _run_of(self, trainer: Any) -> Optional[ounce.Run]:
        if self._given is not None:
            return self._given
        for logger in getattr(trainer, "loggers", None) or []:
            if isinstance(logger, OunceLogger):
                return logger.experiment
        return ounce.run

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        if not trainer.is_global_zero:
            return
        run = self._run_of(trainer)
        if run is None:
            return
        total = trainer.estimated_stepping_batches
        # Infinite for a dataset of unknown length trained without a limit.
        if isinstance(total, (int, float)) and math.isfinite(total) and total > 0:
            run.total_steps = int(total)

    def on_train_batch_end(self, trainer: Any, pl_module: Any, *args: Any, **kwargs: Any) -> None:
        if not trainer.is_global_zero:
            return
        run = self._run_of(trainer)
        if run is not None and run.should_stop():
            trainer.should_stop = True
