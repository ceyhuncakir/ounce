"""Weights, histograms and artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import ounce
import pytest
from conftest import cli, read_jsonl
from ounce import _ounce


def tensors(run_dir: Path) -> list:
    return read_jsonl(Path(run_dir) / "tensors.jsonl")


def number(value):
    return float(value) if isinstance(value, str) else value


def test_statistics_agree_with_numpy(start):
    rng = np.random.default_rng(7)
    values = rng.normal(0.3, 2.0, (50, 40)).astype(np.float32)
    values[0, 0] = 0.0
    run = start()
    run.log({"x": 1}, step=5)
    run.log_histogram("layer", values, bins=32)
    run.finish()
    (record,) = tensors(run.dir)
    assert record["name"] == "layer" and record["kind"] == "values"
    assert record["s"] == 5 and record["shape"] == [50, 40] and record["n"] == 2000
    wide = values.astype(np.float64)
    assert record["min"] == wide.min() and record["max"] == wide.max()
    assert record["mean"] == pytest.approx(wide.mean(), rel=1e-12)
    assert record["std"] == pytest.approx(wide.std(), rel=1e-9)
    assert record["norm"] == pytest.approx(np.linalg.norm(wide), rel=1e-12)
    assert record["zeros"] == 1 and record["nan"] == 0 and record["inf"] == 0
    counts, _ = np.histogram(wide, bins=32, range=(wide.min(), wide.max()))
    assert record["hist"]["counts"] == counts.tolist()
    assert record["hist"]["lo"] == wide.min() and record["hist"]["hi"] == wide.max()


@pytest.mark.parametrize(
    ("values", "dtype_bytes"),
    [
        (np.arange(10, dtype=np.float64) / 3, 8),
        (np.arange(10, dtype=np.float32), 4),
        (np.arange(10, dtype=np.int64), 4),
        (np.arange(10, dtype=np.float16), 4),
        (np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2], 4),  # not contiguous
        (np.arange(10, dtype=">f8"), 8),  # big-endian
        ([1.0, 2.0, 3.5], 8),
        ([[1, 2], [3, 4]], 4),
        (3.5, 8),
    ],
)
def test_any_array_like_is_accepted(values, dtype_bytes):
    payload, dtype, shape = ounce._tensor_payload(values)
    expected = np.asarray(values, dtype=np.float64)
    assert len(payload) == expected.size * dtype_bytes
    assert shape == list(expected.shape)
    stats = json.loads(_ounce.tensor_stats(payload, dtype, 4))
    assert stats["n"] == expected.size
    assert stats["min"] == expected.min() and stats["max"] == expected.max()
    assert stats["mean"] == pytest.approx(expected.mean())


def test_non_finite_weights_are_counted(start):
    run = start()
    run.log_histogram("bad", np.array([1.0, np.nan, np.inf, -np.inf, 3.0], dtype=np.float32))
    run.log_histogram("empty", np.array([], dtype=np.float32))
    run.log_histogram("all_nan", [float("nan")] * 3)
    run.finish()
    bad, empty, all_nan = tensors(run.dir)
    assert (bad["n"], bad["nan"], bad["inf"]) == (5, 1, 2)
    assert (bad["min"], bad["max"], bad["mean"]) == (1.0, 3.0, 2.0)
    assert empty["n"] == 0 and number(empty["mean"]) != number(empty["mean"])  # NaN
    assert all_nan["nan"] == 3 and all_nan["hist"]["counts"] == [0] * 64


def test_log_weights_walks_a_mapping_of_arrays(start):
    params = {
        "encoder": {"weight": np.ones((4, 3), dtype=np.float32), "bias": np.zeros(4)},
        "head": np.full(5, 2.0),
    }
    run = start()
    assert run.log_weights(params, step=3, prefix="model.") == 3
    run.finish()
    records = {r["name"]: r for r in tensors(run.dir)}
    assert set(records) == {"model.encoder.weight", "model.encoder.bias", "model.head"}
    assert records["model.encoder.weight"]["shape"] == [4, 3]
    assert records["model.encoder.bias"]["zeros"] == 4
    assert records["model.head"]["mean"] == 2.0
    assert all(r["kind"] == "weight" and r["s"] == 3 for r in records.values())
    with pytest.raises(TypeError, match="named_parameters"):
        ounce.init("x", mode="disabled").log_weights(object())


class FakeTensor:
    """Just enough of a torch.Tensor: detach().cpu().numpy(), dtype, grad."""

    def __init__(self, array, grad=None, dtype="torch.float32"):
        self._array = np.asarray(array)
        self.grad = grad
        self.dtype = dtype
        self.calls = []

    def detach(self):
        self.calls.append("detach")
        return self

    def is_floating_point(self):
        return self.dtype.startswith("torch.float") or self.dtype == "torch.bfloat16"

    def float(self):
        self.calls.append("float")
        return FakeTensor(self._array.astype(np.float32))

    def cpu(self):
        self.calls.append("cpu")
        return self

    def numpy(self):
        return self._array


class FakeModule:
    def __init__(self, parameters):
        self._parameters = parameters

    def named_parameters(self):
        return iter(self._parameters.items())


def test_log_weights_understands_modules_and_gradients(start):
    weight = FakeTensor(
        np.arange(6, dtype=np.float32).reshape(2, 3), grad=FakeTensor(np.full((2, 3), 0.5, dtype=np.float32))
    )
    frozen = FakeTensor(np.ones(4, dtype=np.float32))  # no gradient
    half = FakeTensor(np.ones(2, dtype=np.float16), dtype="torch.bfloat16")
    counts = FakeTensor(np.array([1, 2, 3]), dtype="torch.int64")
    model = FakeModule({"fc.weight": weight, "fc.frozen": frozen, "fc.half": half, "steps": counts})
    run = start()
    assert run.log_weights(model, step=0) == 5
    assert run.log_weights(model, step=1, grads=False) == 4
    run.finish()
    first = [(r["name"], r["kind"]) for r in tensors(run.dir) if r["s"] == 0]
    assert first == [
        ("fc.weight", "weight"),
        ("fc.weight", "grad"),
        ("fc.frozen", "weight"),
        ("fc.half", "weight"),
        ("steps", "weight"),
    ]
    grad = next(r for r in tensors(run.dir) if r["kind"] == "grad")
    assert grad["mean"] == 0.5 and grad["shape"] == [2, 3]
    # Types NumPy cannot hold are widened first; ordinary floats are not copied around.
    assert "float" in half.calls and "float" in counts.calls and "float" not in weight.calls
    assert weight.calls[:2] == ["detach", "cpu"]


def test_watch_takes_snapshots_as_training_goes_on(start):
    params = {"w": np.zeros(3)}
    run = start()
    run.watch(params, every=10)
    for _ in range(35):
        params["w"] = params["w"] + 1.0
        run.log({"loss": 1.0})
    run.unwatch(params)
    run.log({"loss": 1.0}, step=1000)
    run.finish()
    records = tensors(run.dir)
    assert [r["s"] for r in records] == [0, 10, 20, 30]
    # Each snapshot saw the weights as they were at that step.
    assert [r["mean"] for r in records] == [1.0, 11.0, 21.0, 31.0]

    run = start()
    with pytest.raises(ValueError):
        run.watch(params, every=0)
    run.watch(params, every=5)
    run.watch(params, every=2)  # watching again replaces the first
    for _ in range(5):
        run.log({"loss": 1.0})
    run.unwatch()
    run.log({"loss": 1.0})
    run.finish()
    assert [r["s"] for r in tensors(run.dir)] == [0, 2, 4]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_artifacts_are_versioned_and_stored_by_content(start, store, tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"epoch one" * 1000)
    run = start()
    run.log({"x": 1}, step=7)

    first = run.log_artifact(checkpoint, name="model", kind="model", metadata={"acc": 0.9})
    assert (first.name, first.version, first.kind, first.size) == ("model", 0, "model", 9000)
    assert first.sha256 == sha256(checkpoint) and first.stored and first.step == 7
    assert first.source == str(checkpoint) and first.files[0]["path"] == "model.pt"

    # Unchanged contents: the same version. Changed: the next one.
    assert run.log_artifact(checkpoint, name="model") == first
    checkpoint.write_bytes(b"epoch two" * 1000)
    second = run.log_artifact(str(checkpoint), name="model", aliases="best", step=9)
    assert second.version == 1 and second.aliases == ("best",) and second.step == 9

    # The first version is still there although the file was overwritten.
    stored = store / "objects" / first.sha256[:2] / first.sha256
    assert stored.read_bytes() == b"epoch one" * 1000

    # A directory, and a file recorded by reference only.
    folder = tmp_path / "export"
    (folder / "sub").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "sub" / "weights.bin").write_bytes(b"\x00" * 10)
    exported = run.log_artifact(folder)
    assert exported.name == "export" and exported.sha256 is None
    assert [f["path"] for f in exported.files] == ["config.json", "sub/weights.bin"]
    big = tmp_path / "dataset.bin"
    big.write_bytes(b"x" * 100)
    reference = run.log_artifact(big, copy=False)
    assert not reference.stored and reference.sha256 == sha256(big)
    assert not (store / "objects" / reference.sha256[:2] / reference.sha256).exists()

    with pytest.raises(OSError):
        run.log_artifact(tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="artifact name"):
        run.log_artifact(checkpoint, name="has space")
    with pytest.raises(ValueError, match="alias"):
        run.log_artifact(checkpoint, name="model", aliases=["latest"])
    run.finish()
    with pytest.raises(ValueError, match="already finished"):
        run.log_artifact(checkpoint)

    records = read_jsonl(run.dir / "artifacts.jsonl")
    assert [(r["name"], r["version"]) for r in records] == [
        ("model", 0),
        ("model", 1),
        ("export", 0),
        ("dataset.bin", 0),
    ]
    assert records[0]["metadata"] == {"acc": 0.9}

    # And the command line hands back exactly the bytes that went in.
    out = tmp_path / "restored"
    out.mkdir()
    result = cli(store, "get", "model:v0", "-o", str(out))
    assert result.returncode == 0, result.stderr
    assert (out / "model.pt").read_bytes() == b"epoch one" * 1000
    result = cli(store, "get", "model:best", "-o", str(out / "best.pt"))
    assert result.returncode == 0, result.stderr
    assert (out / "best.pt").read_bytes() == b"epoch two" * 1000


def test_real_torch_models_if_torch_is_installed(start):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run = start()
    run.watch(model, every=2)
    import warnings

    with warnings.catch_warnings():
        # Logging the loss tensor as it comes out of the step must not make
        # PyTorch complain about reading a tensor that tracks gradients.
        warnings.simplefilter("error")
        for _ in range(4):
            optimizer.zero_grad()
            loss = model(torch.randn(16, 8)).pow(2).mean()
            assert loss.requires_grad
            loss.backward()
            optimizer.step()
            run.log({"loss": loss, "lr": torch.tensor(0.1)})  # one-element tensors log as numbers
    with pytest.raises(TypeError, match="cannot log 'batch'"):
        run.log({"batch": torch.zeros(3)})
    run.log_histogram("half", torch.ones(3, dtype=torch.bfloat16))
    run.finish()
    records = tensors(run.dir)
    watched = [r for r in records if r["name"] != "half"]
    assert sorted({r["s"] for r in watched}) == [0, 2]
    names = {(r["name"], r["kind"]) for r in watched}
    assert ("0.weight", "weight") in names and ("0.weight", "grad") in names and ("2.bias", "grad") in names
    first = next(r for r in watched if r["name"] == "0.weight" and r["kind"] == "weight")
    assert first["shape"] == [4, 8] and first["n"] == 32
    assert next(r for r in records if r["name"] == "half")["mean"] == 1.0
    from conftest import read_meta, series

    assert len(series(run.dir, "loss")) == 4 and series(run.dir, "lr") == [pytest.approx(0.1)] * 4
    assert read_meta(run.dir)["env"]["torch"] == torch.__version__
