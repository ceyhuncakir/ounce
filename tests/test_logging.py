"""Logging numbers, events, config and summary."""

from __future__ import annotations

import argparse
import dataclasses
import math
import threading

import numpy as np
import ounce
import pytest
from conftest import read_jsonl, read_meta, read_metrics, series


def test_values_come_back_exactly(start):
    run = start()
    logged = []
    for step in range(300):
        value = math.sin(step * 0.37) / 3 + 1e-9 * step
        logged.append(value)
        assert run.log({"loss": value}) == step
    run.finish()
    assert series(run.dir, "loss") == logged  # bit for bit
    assert [step for step, _ in read_metrics(run.dir)] == list(range(300))


def test_all_the_ways_to_name_and_type_a_metric(start):
    run = start()
    run.log(
        {
            "train": {"loss": 0.5, "acc": {"top1": 0.9}},
            "int": 3,
            "bool": True,
            "np32": np.float32(0.25),
            "np64": np.float64(1e-300),
            "npint": np.int64(7),
            "zero_d": np.array(2.5),
            '名前 with spaces/and "quotes"': 1.0,
        },
        keyword=9.0,
    )
    run.log(only_keywords=1)
    run.log({"a": 1}, a=2)  # keywords win over the dict
    run.finish()
    (_, first), (_, second), (_, third) = read_metrics(run.dir)
    assert first == {
        "train/loss": 0.5,
        "train/acc/top1": 0.9,
        "int": 3.0,
        "bool": 1.0,
        "np32": 0.25,
        "np64": 1e-300,
        "npint": 7.0,
        "zero_d": 2.5,
        '名前 with spaces/and "quotes"': 1.0,
        "keyword": 9.0,
    }
    assert second == {"only_keywords": 1.0}
    assert third == {"a": 2.0}


def test_nan_and_infinity_are_recorded_not_lost(start):
    run = start()
    run.log({"loss": float("nan"), "up": float("inf"), "down": -math.inf, "fine": 1.0})
    run.finish()
    ((_, values),) = read_metrics(run.dir)
    assert math.isnan(values["loss"])
    assert values["up"] == math.inf and values["down"] == -math.inf and values["fine"] == 1.0
    # The file stays valid JSON for any other tool.
    raw = read_jsonl(run.dir / "metrics.jsonl")[0]["m"]
    assert raw["loss"] == "NaN" and raw["up"] == "Infinity" and raw["down"] == "-Infinity"


@pytest.mark.parametrize(
    ("bad", "fragment"),
    [
        ({"loss": "0.5"}, "cannot log 'loss': expected a number, got str"),
        ({"loss": None}, "got NoneType"),
        ({"loss": [1, 2]}, "got list"),
        ({"hist": np.zeros(3)}, "cannot log 'hist'"),
        ({"a": {"b": "text"}}, "cannot log 'a/b'"),
        ({1: 2.0}, "metric names must be strings, got int"),
    ],
)
def test_things_that_are_not_numbers_are_refused_clearly(start, bad, fragment):
    run = start()
    run.log({"ok": 1.0})
    with pytest.raises(TypeError) as error:
        run.log(bad)
    assert fragment in str(error.value)
    # The refused call logged nothing and did not use up a step.
    assert run.log({"ok": 2.0}) == 1
    run.finish()
    assert [values for _, values in read_metrics(run.dir)] == [{"ok": 1.0}, {"ok": 2.0}]


def test_log_needs_something_to_log(start):
    run = start()
    with pytest.raises(TypeError):
        run.log()
    assert run.step is None
    # An empty dict is allowed and is a no-op.
    run.log({})
    assert run.step is None
    assert run.log({"x": 1}) == 0


def test_steps_count_up_and_follow_explicit_steps(start):
    run = start()
    assert run.step is None
    assert run.log({"x": 1}) == 0
    assert run.log({"x": 1}) == 1
    assert run.log({"x": 1}, step=10) == 10
    assert run.log({"y": 1}, step=10) == 10  # same step, another metric
    assert run.log({"x": 1}) == 11
    assert run.step == 11
    with pytest.raises((OverflowError, TypeError)):
        run.log({"x": 1}, step=-1)
    with pytest.raises(TypeError):
        run.log({"x": 1}, step="3")
    run.finish()
    assert [step for step, _ in read_metrics(run.dir)] == [0, 1, 10, 10, 11]


def test_mappings_other_than_dict_can_be_logged(start):
    import collections
    import types

    run = start()
    run.log(collections.OrderedDict(a=1.0))
    run.log(types.MappingProxyType({"b": 2.0}))
    run.finish()
    assert [values for _, values in read_metrics(run.dir)] == [{"a": 1.0}, {"b": 2.0}]


def test_many_threads_can_log_at_once(start):
    run = start()
    per_thread = 2000

    def work(index: int) -> None:
        for i in range(per_thread):
            run.log({f"t{index}": i}, step=i)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    run.finish()
    for index in range(8):
        assert series(run.dir, f"t{index}") == [float(i) for i in range(per_thread)]


def test_events_carry_a_level_a_step_and_fields(start):
    run = start()
    run.event("before any step")
    run.log({"x": 1}, step=41)
    run.event("checkpoint written", path="ckpt/41.pt", size=np.int64(1024))
    run.event("lr reduced", level="warning", lr=1e-4)
    run.event("bad batch", level="error", loss=float("nan"))
    with pytest.raises(ValueError, match="unknown level"):
        run.event("x", level="loud")
    run.finish()
    events = read_jsonl(run.dir / "events.jsonl")
    assert [e["msg"] for e in events] == ["before any step", "checkpoint written", "lr reduced", "bad batch"]
    assert [e["level"] for e in events] == ["info", "info", "warn", "error"]
    assert "s" not in events[0] and events[1]["s"] == 41
    assert events[1]["data"] == {"path": "ckpt/41.pt", "size": 1024}
    assert events[3]["data"] == {"loss": "nan"}  # not a JSON number, kept as text
    assert all(e["t"] > 1e9 for e in events)


@dataclasses.dataclass
class Hyper:
    lr: float = 3e-4
    layers: tuple = (64, 64)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"lr": 0.1, "nested": {"a": [1, 2]}}, {"lr": 0.1, "nested": {"a": [1, 2]}}),
        (argparse.Namespace(lr=0.1, name="x"), {"lr": 0.1, "name": "x"}),
        (Hyper(), {"lr": 3e-4, "layers": [64, 64]}),
        (None, {}),
    ],
)
def test_config_accepts_the_shapes_configs_come_in(start, config, expected):
    run = start(config=config)
    assert dict(run.config) == {
        k: (tuple(v) if isinstance(v, list) and isinstance(config, Hyper) else v) for k, v in expected.items()
    }
    run.finish()
    assert read_meta(run.dir)["config"] == expected


def test_config_rejects_what_cannot_be_a_mapping(start):
    with pytest.raises(TypeError, match="config must be a mapping"):
        start(config=3)
    assert ounce.run is None


def test_awkward_config_values_are_stored_as_something_readable(start, tmp_path):
    run = start(
        config={
            "path": tmp_path,
            "dtype": np.float32,
            "scalar": np.float32(0.5),
            "array": np.arange(3),
            "set": {3, 1, 2},
            "nan": float("nan"),
            "callable": len,
            "bytes": b"abc",
            1: "integer key",
        }
    )
    run.finish()
    config = read_meta(run.dir)["config"]
    assert config["path"] == str(tmp_path)
    assert config["scalar"] == 0.5 and config["array"] == [0, 1, 2] and config["set"] == [1, 2, 3]
    assert config["nan"] == "nan" and config["bytes"] == "abc" and config["1"] == "integer key"
    assert "float32" in config["dtype"] and "len" in config["callable"]


def test_config_changes_are_saved_as_they_happen(start):
    run = start(config={"lr": 0.1, "drop": 0.5})
    assert run.config.lr == 0.1 and run.config["drop"] == 0.5
    run.config.epochs = 5
    run.config["lr"] = 0.01
    run.config.update({"optimizer": "adam"}, seed=1)
    run.config.update(argparse.Namespace(width=64))
    del run.config["drop"]
    run.config.setdefault("seed", 99)
    run.config.setdefault("warmup", 10)
    run.config |= {"extra": True}
    assert run.config.pop("extra") is True
    with pytest.raises(AttributeError):
        run.config.missing
    run.flush()
    expected = {"lr": 0.01, "epochs": 5, "optimizer": "adam", "seed": 1, "width": 64, "warmup": 10}
    assert dict(run.config) == expected
    assert read_meta(run.dir)["config"] == expected  # on disk while still running
    run.finish()
    assert read_meta(run.dir)["config"] == expected


def test_summary_pins_results(start):
    run = start()
    run.summary["best_acc"] = 0.93
    run.summary.update(best_epoch=7, note="early stop")
    run.summary.best_acc = np.float64(0.95)
    run.finish()
    assert read_meta(run.dir)["summary"] == {"best_acc": 0.95, "best_epoch": 7, "note": "early stop"}


def test_tags_and_notes(start):
    run = start(tags="solo", notes="first")
    run.flush()
    assert read_meta(run.dir)["tags"] == ["solo"]
    run.set_tags(["a", "b", "a"])
    run.set_notes("changed my mind")
    run.finish()
    meta = read_meta(run.dir)
    assert meta["tags"] == ["a", "b"] and meta["notes"] == "changed my mind"


def test_the_environment_is_recorded(start):
    run = start()
    run.finish()
    meta = read_meta(run.dir)
    assert meta["env"]["ounce"] == ounce.__version__
    assert meta["env"]["python"].count(".") == 2
    assert meta["env"]["numpy"] == np.__version__  # imported by this test file
    assert "torch" not in meta["env"] or isinstance(meta["env"]["torch"], str)
    assert meta["command"][0].startswith("python") and len(meta["command"]) >= 2
    assert meta["project"] == "tests" and meta["status"] == "finished"
    assert meta["pid"] > 0 and meta["host"]
