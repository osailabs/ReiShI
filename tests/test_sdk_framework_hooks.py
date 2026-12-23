"""CPU-only tests for lazy-imported PyTorch & JAX SDK training framework hooks."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reishi.common.config import ReishiConfig
from reishi.sdk import (
    BackendAvailability,
    JaxStepHookAdapter,
    TorchStepHookAdapter,
    TrainingTelemetrySession,
    detect_available_backends,
    to_numpy_array,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOKS_PATH = REPO_ROOT / "packages" / "sdk" / "src" / "reishi" / "sdk" / "framework_hooks.py"

FORBIDDEN_TOP_LEVEL = {"torch", "jax", "triton", "pynvml", "ttnn", "vllm"}


def _build_temp_cfg(tmp_path: Path) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "analytics_db": {"local_parquet_root": str(tmp_path / "parquet")},
            "artifact_store": {"local_root": str(tmp_path / "artifacts")},
            "telemetry_sync": {
                "spool_dir": str(tmp_path / "spool"),
                "flush_interval_sec": 60,
                "retry_backoff_max_sec": 2,
            },
        }
    )


class _FakeTorchTensor:
    """Duck-typed tensor mimicking PyTorch `.detach().cpu().numpy()` and `.grad`."""

    def __init__(self, data: np.ndarray, grad: _FakeTorchTensor | None = None) -> None:
        self._data = np.asarray(data, dtype=np.float32)
        self.grad = grad
        self.detached = False
        self.on_cpu = False

    def detach(self) -> _FakeTorchTensor:
        out = _FakeTorchTensor(self._data, grad=self.grad)
        out.detached = True
        return out

    def cpu(self) -> _FakeTorchTensor:
        out = _FakeTorchTensor(self._data, grad=self.grad)
        out.detached = self.detached
        out.on_cpu = True
        return out

    def numpy(self) -> np.ndarray:
        return self._data


class _FakeTorchModule:
    def __init__(self, params: list[tuple[str, _FakeTorchTensor]]) -> None:
        self._params = params

    def named_parameters(self) -> list[tuple[str, _FakeTorchTensor]]:
        return list(self._params)


class _FakeJaxArray:
    """Duck-typed array exposing `__array__` like a JAX DeviceArray."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data, dtype=np.float32)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._data, dtype=dtype)


def test_framework_hooks_has_zero_forbidden_top_level_imports() -> None:
    tree = ast.parse(HOOKS_PATH.read_text(encoding="utf-8"), filename=str(HOOKS_PATH))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])

    assert top_imports.isdisjoint(FORBIDDEN_TOP_LEVEL)


def test_detect_available_backends_and_to_numpy_array() -> None:
    avail = detect_available_backends()
    assert isinstance(avail, BackendAvailability)
    assert avail.numpy is True
    assert isinstance(avail.torch, bool)
    assert isinstance(avail.torch_cuda, bool)
    assert isinstance(avail.jax, bool)
    assert isinstance(avail.jax_devices, list)

    raw = np.array([[1.0, -2.0], [3.5, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(to_numpy_array(raw), raw.astype(np.float64))
    np.testing.assert_allclose(to_numpy_array(_FakeTorchTensor(raw)), raw.astype(np.float64))
    np.testing.assert_allclose(to_numpy_array(_FakeJaxArray(raw)), raw.astype(np.float64))


def test_torch_step_hook_adapter_logs_to_duckdb(tmp_path: Path) -> None:
    cfg = _build_temp_cfg(tmp_path)
    rng = np.random.default_rng(1)

    w_emb = _FakeTorchTensor(
        rng.standard_normal((16, 8)),
        grad=_FakeTorchTensor(rng.standard_normal((16, 8)) * 0.05),
    )
    w_qkv = _FakeTorchTensor(
        rng.standard_normal((24, 8)),
        grad=_FakeTorchTensor(rng.standard_normal((24, 8)) * 0.02),
    )
    w_norm = _FakeTorchTensor(
        np.ones(8),
        grad=_FakeTorchTensor(np.full(8, 0.01)),
    )
    model = _FakeTorchModule(
        [
            ("embed_tokens.weight", w_emb),
            ("blocks.0.attn.qkv.weight", w_qkv),
            ("blocks.0.norm.weight", w_norm),
        ]
    )
    named_updates = {
        "embed_tokens.weight": _FakeTorchTensor(rng.standard_normal((16, 8)) * 1e-3),
        "blocks.0.attn.qkv.weight": _FakeTorchTensor(rng.standard_normal((24, 8)) * 1e-3),
        "blocks.0.norm.weight": _FakeTorchTensor(np.full(8, 1e-4)),
    }

    with TrainingTelemetrySession(
        cfg,
        run_id="run-torch-hook",
        auto_flush=False,
        probe_gpu=False,
        register_wakeup=False,
    ) as session:
        adapter = TorchStepHookAdapter(
            session,
            precision_every_n=2,
            spectrum_every_n=2,
            default_precision_format="fp8_e4m3",
        )
        c1 = adapter.log_module_step(
            step=1,
            named_params=adapter.from_torch_module(model),
            named_updates=named_updates,
            optimizer_name="adamw",
            effective_lr=3e-4,
        )
        assert c1 == {
            "layer_metrics": 3,
            "optimizer_metrics": 3,
            "weight_spectrum_metrics": 0,
            "precision_metrics": 0,
        }

        c2 = adapter.log_module_step(
            step=2,
            named_params=adapter.from_torch_module(model),
            named_updates=named_updates,
            optimizer_name="adamw",
            effective_lr=3e-4,
        )
        assert c2 == {
            "layer_metrics": 3,
            "optimizer_metrics": 3,
            "weight_spectrum_metrics": 2,  # 2D weights only
            "precision_metrics": 3,
        }

    reader = DuckDBTelemetryReader(parquet_root=tmp_path / "parquet")
    assert reader.query_metrics_sql("SELECT COUNT(*) FROM layer_metrics").rows[0][0] == 6
    assert reader.query_metrics_sql("SELECT COUNT(*) FROM optimizer_metrics").rows[0][0] == 6
    assert (
        reader.query_metrics_sql("SELECT COUNT(*) FROM weight_spectrum_metrics").rows[0][0] == 2
    )
    assert reader.query_metrics_sql("SELECT COUNT(*) FROM precision_metrics").rows[0][0] == 3

    layers = reader.query_metrics_sql(
        "SELECT DISTINCT layer_idx, component FROM layer_metrics ORDER BY layer_idx, component"
    ).rows
    assert (-1, "embed") in [tuple(r) for r in layers]
    assert (0, "attn_q") in [tuple(r) for r in layers]
    assert (0, "norm") in [tuple(r) for r in layers]


def test_jax_step_hook_adapter_flattens_pytree_and_logs_to_duckdb(tmp_path: Path) -> None:
    cfg = _build_temp_cfg(tmp_path)
    rng = np.random.default_rng(11)

    params: dict[str, Any] = {
        "blocks": {
            "0": {
                "attn": {"qkv": _FakeJaxArray(rng.standard_normal((16, 8)))},
                "mlp": {"fc1": _FakeJaxArray(rng.standard_normal((16, 16)))},
            }
        },
        "lm_head": {"weight": _FakeJaxArray(rng.standard_normal((32, 8)))},
    }
    grads: dict[str, Any] = {
        "blocks": {
            "0": {
                "attn": {"qkv": _FakeJaxArray(rng.standard_normal((16, 8)) * 0.01)},
                "mlp": {"fc1": _FakeJaxArray(rng.standard_normal((16, 16)) * 0.01)},
            }
        },
        "lm_head": {"weight": _FakeJaxArray(rng.standard_normal((32, 8)) * 0.01)},
    }
    updates: dict[str, Any] = {
        "blocks": {
            "0": {
                "attn": {"qkv": _FakeJaxArray(rng.standard_normal((16, 8)) * 1e-3)},
                "mlp": {"fc1": _FakeJaxArray(rng.standard_normal((16, 16)) * 1e-3)},
            }
        },
        "lm_head": {"weight": _FakeJaxArray(rng.standard_normal((32, 8)) * 1e-3)},
    }

    flat = JaxStepHookAdapter.flatten_pytree(params)
    assert set(flat) == {"blocks.0.attn.qkv", "blocks.0.mlp.fc1", "lm_head.weight"}

    with TrainingTelemetrySession(
        cfg,
        run_id="run-jax-hook",
        auto_flush=False,
        probe_gpu=False,
        register_wakeup=False,
    ) as session:
        adapter = JaxStepHookAdapter(
            session,
            precision_every_n=5,
            spectrum_every_n=5,
            default_precision_format="bf16",
        )
        counts = adapter.log_pytree_step(
            step=5,
            params=params,
            grads=grads,
            updates=updates,
            optimizer_name="muon",
            effective_lr=0.02,
        )
        assert counts == {
            "layer_metrics": 3,
            "optimizer_metrics": 3,
            "weight_spectrum_metrics": 3,
            "precision_metrics": 3,
        }

    reader = DuckDBTelemetryReader(parquet_root=tmp_path / "parquet")
    opts = reader.query_metrics_sql(
        "SELECT DISTINCT optimizer_name, param_group FROM optimizer_metrics ORDER BY param_group"
    ).rows
    assert [tuple(r) for r in opts] == [
        ("muon", "attn_qkv"),
        ("muon", "lm_head"),
        ("muon", "mlp"),
    ]
    assert reader.query_metrics_sql("SELECT COUNT(*) FROM layer_metrics").rows[0][0] == 3
    assert (
        reader.query_metrics_sql("SELECT COUNT(*) FROM weight_spectrum_metrics").rows[0][0] == 3
    )
    assert reader.query_metrics_sql("SELECT COUNT(*) FROM precision_metrics").rows[0][0] == 3

    with pytest.raises(TypeError, match="named_parameters"):
        TorchStepHookAdapter.from_torch_module(object())
