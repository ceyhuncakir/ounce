"""The framework hooks, against the real frameworks.

These tests train tiny models for a few steps. They are skipped where the
framework is not installed (``uv pip install transformers accelerate
lightning`` to run them all).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import ounce
import pytest
from conftest import listed, read_jsonl, read_meta, read_metrics

torch = pytest.importorskip("torch")


def stop_from_outside(store: Path, run_id: str) -> None:
    """What `ounce stop` does, from another process."""
    result = subprocess.run(
        [sys.executable, "-m", "ounce", "--dir", str(store), "stop", run_id, "-m", "test says so"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Hugging Face Trainer
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_trainer(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments

    class Sentences(torch.utils.data.Dataset):
        def __init__(self, count):
            generator = torch.Generator().manual_seed(0)
            self.ids = torch.randint(5, 50, (count, 12), generator=generator)

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, index):
            ids = self.ids[index]
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids[0] % 2}

    def build(callbacks, **overrides):
        torch.manual_seed(0)
        model = BertForSequenceClassification(
            BertConfig(
                vocab_size=64,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=16,
                num_labels=2,
            )
        )
        settings = {
            "output_dir": str(tmp_path / "out"),
            "max_steps": 12,
            "per_device_train_batch_size": 4,
            "logging_steps": 4,
            "eval_strategy": "steps",
            "eval_steps": 6,
            "save_strategy": "no",
            "report_to": "none",
            "use_cpu": True,
            "disable_tqdm": True,
            "learning_rate": 3e-4,
            "dataloader_pin_memory": False,
        }
        settings.update(overrides)
        return Trainer(
            model=model,
            args=TrainingArguments(**settings),
            train_dataset=Sentences(64),
            eval_dataset=Sentences(8),
            callbacks=callbacks,
        )

    return build


def test_a_hugging_face_trainer_is_tracked(tiny_trainer, store):
    from ounce.integrations.transformers import OunceCallback

    callback = OunceCallback(
        "sentiment",
        name="tiny-bert",
        dir=store,
        quiet=True,
        system_interval=0,
        capture_git=False,
        packages=False,
        tags=["hf"],
    )
    trainer = tiny_trainer([callback])
    assert callback.run is None, "nothing starts until training does"
    trainer.train()
    run = callback.run
    assert run is ounce.run and (run.project, run.name) == ("sentiment", "tiny-bert")
    run.flush()

    meta = read_meta(run.dir)
    assert meta["status"] == "running", "left open for a later evaluate()"
    assert meta["total_steps"] == 12 and meta["tags"] == ["hf"]
    # The training arguments and the model's configuration, side by side.
    assert meta["config"]["learning_rate"] == 3e-4 and meta["config"]["max_steps"] == 12
    assert meta["config"]["hidden_size"] == 16 and meta["config"]["num_hidden_layers"] == 1

    history = read_metrics(run.dir)

    def steps_with(name):
        return [step for step, values in history if name in values]

    assert steps_with("train/loss") == [4, 8, 12]
    assert steps_with("train/learning_rate") == [4, 8, 12]
    assert steps_with("eval/loss") == [6, 12]
    assert steps_with("train/train_runtime") == [12], "the closing summary of training"
    assert all(isinstance(v, (int, float)) for _, values in history for v in values.values())
    names = {name for _, values in history for name in values}
    assert not any(name.startswith("eval_") or "/" not in name for name in names), names

    # Evaluating afterwards lands in the same run.
    trainer.evaluate()
    run.flush()
    assert [step for step, values in read_metrics(run.dir) if "eval/loss" in values] == [6, 12, 12]
    ounce.finish()
    (seen,) = listed(store)
    assert seen["status"] == "finished" and seen["progress"] == 1.0


def test_a_hugging_face_trainer_joins_the_current_run_and_stops_when_asked(tiny_trainer, start, store):
    from ounce.integrations.transformers import OunceCallback
    from transformers import TrainerCallback

    run = start(name="mine", config={"seed": 7})

    class AskToStop(TrainerCallback):
        """Stands in for someone typing `ounce stop` while training runs."""

        def __init__(self):
            self.asked_at = None

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 3:
                stop_from_outside(store, run.id)
                self.asked_at = time.time()
            if self.asked_at and time.time() - self.asked_at > 60:
                raise AssertionError("training was not stopped")
            time.sleep(0.01)

    asker = AskToStop()
    callback = OunceCallback()
    trainer = tiny_trainer([asker, callback], max_steps=100_000, logging_steps=1, eval_strategy="no")
    trainer.train()
    assert callback.run is run, "the run that was already current is used"
    assert 3 <= trainer.state.global_step < 100_000
    assert run.stop_reason == "test says so"
    run.finish()

    meta = read_meta(run.dir)
    assert meta["status"] == "stopped"
    assert meta["config"]["seed"] == 7 and meta["config"]["max_steps"] == 100_000
    assert meta["total_steps"] == 100_000
    steps = [step for step, values in read_metrics(run.dir) if "train/loss" in values]
    assert steps[:3] == [1, 2, 3] and steps[-1] == trainer.state.global_step
    assert [e["msg"] for e in read_jsonl(run.dir / "events.jsonl")] == ["stop requested"]


def test_checkpoints_become_artifacts_when_asked(tiny_trainer, start):
    pytest.importorskip("transformers")
    from ounce.integrations.transformers import OunceCallback

    run = start()
    trainer = tiny_trainer(
        [OunceCallback(log_checkpoints=True)], max_steps=4, save_strategy="steps", save_steps=2, eval_strategy="no"
    )
    trainer.train()
    run.finish()
    versions = read_jsonl(run.dir / "artifacts.jsonl")
    assert [(v["name"], v["version"], v["s"], v["kind"]) for v in versions] == [
        ("checkpoint", 0, 2, "model"),
        ("checkpoint", 1, 4, "model"),
    ]
    assert any(f["path"].endswith("model.safetensors") for f in versions[0]["files"])


def test_metric_names_follow_the_usual_convention():
    pytest.importorskip("transformers")
    from ounce.integrations.transformers import metric_name

    assert metric_name("loss") == "train/loss"
    assert metric_name("learning_rate") == "train/learning_rate"
    assert metric_name("eval_loss") == "eval/loss"
    assert metric_name("eval_f1_macro") == "eval/f1_macro"
    assert metric_name("test_accuracy") == "test/accuracy"
    # The average loss reported when training ends is not a point on the loss curve.
    assert metric_name("train_loss") == "train/train_loss"
    assert metric_name("train_runtime") == "train/train_runtime"
    assert metric_name("epoch") == "train/epoch"
    assert metric_name("evaluation_time") == "train/evaluation_time", "only a whole word is a prefix"


# ---------------------------------------------------------------------------
# PyTorch Lightning
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_fit():
    lightning = pytest.importorskip("lightning")

    class Regression(lightning.LightningModule):
        def __init__(self, lr=0.05, width=4, slow=0.0):
            super().__init__()
            self.save_hyperparameters()
            self.layer = torch.nn.Linear(width, 1)

        def training_step(self, batch, batch_index):
            (x, y) = batch
            loss = torch.nn.functional.mse_loss(self.layer(x), y)
            self.log("train_loss", loss)
            if self.hparams.slow:
                time.sleep(self.hparams.slow)
            return loss

        def validation_step(self, batch, batch_index):
            (x, y) = batch
            self.log("val_loss", torch.nn.functional.mse_loss(self.layer(x), y))

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)

    def loader(count):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(count, 4, generator=generator)
        y = x.sum(dim=1, keepdim=True)
        return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=8)

    def fit(logger, callbacks=(), module=None, **overrides):
        torch.manual_seed(0)
        settings = {
            "max_epochs": 2,
            "logger": logger,
            "callbacks": list(callbacks),
            "accelerator": "cpu",
            "devices": 1,
            "enable_progress_bar": False,
            "enable_checkpointing": False,
            "enable_model_summary": False,
            "log_every_n_steps": 1,
        }
        settings.update(overrides)
        trainer = lightning.Trainer(**settings)
        trainer.fit(module or Regression(), loader(40), loader(16))
        return trainer

    fit.Regression = Regression
    return fit


def test_lightning_training_is_tracked(tiny_fit, store):
    from ounce.integrations.lightning import OunceCallback, OunceLogger

    logger = OunceLogger(
        "regression", name="line-fit", dir=store, quiet=True, system_interval=0, capture_git=False, packages=False
    )
    assert (logger.name, logger.version) == ("regression", None), "nothing starts until something is logged"
    trainer = tiny_fit(logger, [OunceCallback()])
    run = logger.experiment
    assert run is ounce.run and (run.project, run.name) == ("regression", "line-fit")
    assert (logger.name, logger.version, logger.save_dir) == ("regression", run.id, str(run.dir))
    run.flush()

    meta = read_meta(run.dir)
    assert meta["status"] == "running", "left open for a later test()"
    assert meta["config"] == {"lr": 0.05, "width": 4, "slow": 0.0}, "the saved hyperparameters"
    # Five batches an epoch, two epochs.
    assert meta["total_steps"] == 10 == trainer.estimated_stepping_batches
    history = read_metrics(run.dir)
    train = [(step, values["train_loss"]) for step, values in history if "train_loss" in values]
    assert [step for step, _ in train] == list(range(10))
    assert train[-1][1] < train[0][1], "it learned something"
    assert [step for step, values in history if "val_loss" in values] == [4, 9]
    ounce.finish()
    assert listed(store)[0]["status"] == "finished"


def test_lightning_training_joins_the_current_run_and_stops_when_asked(tiny_fit, start, store):
    lightning = pytest.importorskip("lightning")
    from ounce.integrations.lightning import OunceCallback, OunceLogger

    # The module's own `width` is 4: what was written by hand stays.
    run = start(name="mine", config={"seed": 7, "width": 64})

    class AskToStop(lightning.Callback):
        def on_train_batch_end(self, trainer, module, *args, **kwargs):
            if trainer.global_step == 3:
                stop_from_outside(store, run.id)

    logger = OunceLogger()
    trainer = tiny_fit(
        logger,
        [AskToStop(), OunceCallback()],
        module=tiny_fit.Regression(slow=0.02),
        max_epochs=2000,
        limit_val_batches=0,
    )
    assert logger.experiment is run
    assert 3 <= trainer.global_step < 10_000, "ended long before its two thousand epochs"
    assert run.stop_reason == "test says so"
    run.finish()
    meta = read_meta(run.dir)
    assert meta["status"] == "stopped"
    assert meta["config"] == {"seed": 7, "lr": 0.05, "width": 64, "slow": 0.02}
    assert meta["total_steps"] == 10_000


def test_the_lightning_callback_works_without_the_logger(tiny_fit, start):
    from ounce.integrations.lightning import OunceCallback

    run = start()
    tiny_fit(False, [OunceCallback()], max_epochs=1)
    run.finish()
    assert read_meta(run.dir)["total_steps"] == 5
    # And with nothing to report to, it stays out of the way.
    tiny_fit(False, [OunceCallback()], max_epochs=1)
