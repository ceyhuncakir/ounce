"""Track a Hugging Face ``Trainer`` with ounce.

    from transformers import Trainer
    from ounce.integrations.transformers import OunceCallback

    trainer = Trainer(model, args, ..., callbacks=[OunceCallback(project="sentiment")])
    trainer.train()

Everything the trainer logs is recorded, under the names Weights & Biases
users know: ``train/loss``, ``train/learning_rate``, ``eval/loss`` and so on.
The training arguments and the model's configuration become the run's config,
the planned number of steps gives ``ounce ls`` a time remaining, and
``ounce stop`` ends training at the next step, with the model intact.

Set ``report_to="none"`` in the ``TrainingArguments`` if the other reporting
integrations are not wanted alongside.
"""

from __future__ import annotations

import os
from numbers import Number
from typing import Any

from transformers import TrainerCallback

import ounce

__all__ = ["OunceCallback"]


def metric_name(key: str) -> str:
    """``eval_loss`` becomes ``eval/loss``, ``loss`` becomes ``train/loss``.

    Everything that is not an evaluation or test result goes under
    ``train/`` as it is, so that the closing summary of training
    (``train_loss``, the average) does not land on top of the loss curve.
    """
    for prefix in ("eval", "test"):
        if key.startswith(prefix + "_"):
            return f"{prefix}/{key[len(prefix) + 1 :]}"
    return f"train/{key}"


class OunceCallback(TrainerCallback):
    """Records a ``Trainer``'s run.

    project, name
        Passed to :func:`ounce.init`. The name defaults to the
        ``run_name`` of the training arguments, the project to
        ``$OUNCE_PROJECT`` or the directory name.
    run
        Log to this run instead of starting one. Without it, a run that is
        already current (``ounce.run``) is used if there is one.
    log_checkpoints
        Attach each checkpoint the trainer saves as a version of the
        ``checkpoint`` artifact. Off by default: checkpoints are large.
    init_kwargs
        Anything else :func:`ounce.init` takes, such as ``tags`` or ``dir``.

    The run stays open when training ends, so that a later
    ``trainer.evaluate()`` or ``trainer.predict()`` is recorded too. It is
    closed when the script ends, or by ``ounce.finish()``.
    """

    def __init__(
        self,
        project: str | None = None,
        *,
        name: str | None = None,
        run: ounce.Run | None = None,
        log_checkpoints: bool = False,
        **init_kwargs: Any,
    ) -> None:
        self._project = project
        self._name = name
        self._run = run
        self._log_checkpoints = log_checkpoints
        self._init_kwargs = init_kwargs

    @property
    def run(self) -> ounce.Run | None:
        """The run being logged to, once training has begun."""
        return self._run

    def on_train_begin(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        """Start or join the run, and record the configuration and the planned steps."""
        # With several processes, one of them speaks for all.
        if not state.is_world_process_zero:
            return
        config: dict[str, Any] = {}
        model_config = getattr(model, "config", None)
        if model_config is not None and hasattr(model_config, "to_dict"):
            config.update(model_config.to_dict())
        to_dict = getattr(args, "to_sanitized_dict", None) or getattr(args, "to_dict", None)
        if to_dict is not None:
            config.update(to_dict())

        if self._run is None:
            self._run = ounce.run
        if self._run is None:
            self._run = ounce.init(
                self._project,
                name=self._name or getattr(args, "run_name", None) or None,
                config=config,
                **self._init_kwargs,
            )
        else:
            # What the run was given by hand stays as it is: a `seed` the
            # user set means more than the trainer's default one.
            self._run.config.update({k: v for k, v in config.items() if k not in self._run.config})
        if state.max_steps and state.max_steps > 0:
            self._run.total_steps = int(state.max_steps)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Log what the trainer reports."""
        if self._run is None or not state.is_world_process_zero or not logs:
            return
        metrics = {
            metric_name(key): value
            for key, value in logs.items()
            # Text and nested values are not metrics; booleans are not measurements.
            if isinstance(value, Number) and not isinstance(value, bool)
        }
        if metrics:
            self._run.log(metrics, step=state.global_step)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """End training if ``ounce stop`` asked for it."""
        if self._run is not None and state.is_world_process_zero and self._run.should_stop():
            control.should_training_stop = True

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Attach the checkpoint just written, when asked to."""
        if self._run is None or not self._log_checkpoints or not state.is_world_process_zero:
            return
        checkpoint = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if os.path.isdir(checkpoint):
            self._run.log_artifact(checkpoint, name="checkpoint", kind="model", step=state.global_step)

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Record the best metric and checkpoint in the summary, and flush."""
        if self._run is None or not state.is_world_process_zero:
            return
        best = {
            "best_metric": getattr(state, "best_metric", None),
            "best_model_checkpoint": getattr(state, "best_model_checkpoint", None),
        }
        best = {key: value for key, value in best.items() if value is not None}
        if best:
            self._run.summary.update(best)
        self._run.flush()
