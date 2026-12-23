"""Lazy-imported PyTorch and JAX step-hook adapters for `TrainingTelemetrySession`.

Never imports `torch`, `jax`, `triton`, `pynvml`, `ttnn`, or `vllm` at module import time;
works cleanly with duck-typed tensors and nested PyTrees on CPU-only hosts.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from reishi.sdk.session import TrainingTelemetrySession

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:blocks?|layers?|h|transformer_blocks?)\.(\d+)(?:\.|$)")
_ANY_INT_SEGMENT_RE = re.compile(r"(?:^|\.)(\d+)(?:\.|$)")


class BackendAvailability(BaseModel):
    """Runtime availability snapshot for numerical/ML framework backends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    numpy: bool
    torch: bool
    torch_cuda: bool
    jax: bool
    jax_devices: list[str] = Field(default_factory=list)


def detect_available_backends() -> BackendAvailability:
    """Lazily probe whether NumPy, PyTorch (and CUDA), and JAX (and devices) are available."""
    numpy_ok = False
    try:
        importlib.import_module("numpy")
        numpy_ok = True
    except ImportError:
        numpy_ok = False

    torch_ok = False
    torch_cuda = False
    try:
        torch_mod = importlib.import_module("torch")
        torch_ok = True
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda_mod, "is_available", None)
        if callable(is_avail):
            try:
                torch_cuda = bool(is_avail())
            except Exception:
                torch_cuda = False
    except ImportError:
        torch_ok = False
        torch_cuda = False

    jax_ok = False
    jax_devices: list[str] = []
    try:
        jax_mod = importlib.import_module("jax")
        jax_ok = True
        devices_fn = getattr(jax_mod, "devices", None)
        if callable(devices_fn):
            try:
                jax_devices = [str(dev) for dev in devices_fn()]
            except Exception:
                jax_devices = []
    except ImportError:
        jax_ok = False
        jax_devices = []

    return BackendAvailability(
        numpy=numpy_ok,
        torch=torch_ok,
        torch_cuda=torch_cuda,
        jax=jax_ok,
        jax_devices=jax_devices,
    )


def to_numpy_array(tensor: Any) -> NDArray[np.float64]:
    """Convert a NumPy array, duck-typed PyTorch tensor, or JAX DeviceArray to float64 NumPy."""
    if isinstance(tensor, np.ndarray):
        return np.asarray(tensor, dtype=np.float64)

    current = tensor
    detach_fn = getattr(current, "detach", None)
    if callable(detach_fn):
        current = detach_fn()

    cpu_fn = getattr(current, "cpu", None)
    if callable(cpu_fn):
        current = cpu_fn()

    numpy_fn = getattr(current, "numpy", None)
    if callable(numpy_fn):
        try:
            raw = numpy_fn()
        except TypeError:
            # PyTorch bfloat16 tensors require casting to float32 before .numpy().
            float_fn = getattr(current, "float", None)
            if callable(float_fn):
                raw = float_fn().numpy()
            else:
                raise
        return np.asarray(raw, dtype=np.float64)

    return np.asarray(current, dtype=np.float64)


def _parse_layer_and_component(param_name: str) -> tuple[int, str]:
    low = param_name.lower()

    if any(tok in low for tok in ("embed", "tok_emb", "wte", "wpe")):
        return -1, "embed"
    if "lm_head" in low or low.endswith(".head.weight") or low == "head.weight":
        return -2, "lm_head"

    layer_match = _LAYER_INDEX_RE.search(low)
    if layer_match is not None:
        layer_idx = int(layer_match.group(1))
    else:
        int_match = _ANY_INT_SEGMENT_RE.search(low)
        layer_idx = int(int_match.group(1)) if int_match is not None else 0

    if "router" in low or ("gate" in low and "moe" in low):
        component = "router"
    elif "qkv" in low or ("attn" in low and "q_proj" in low):
        component = "attn_q"
    elif "k_proj" in low or "attn_k" in low:
        component = "attn_k"
    elif "v_proj" in low or "attn_v" in low:
        component = "attn_v"
    elif "o_proj" in low or "out_proj" in low or "w_o" in low or "attn_o" in low:
        component = "attn_o"
    elif "norm" in low or "ln_" in low or "rms" in low:
        component = "norm"
    elif "mlp" in low or "ffn" in low or "fc1" in low or "fc2" in low:
        component = "mlp"
    elif "attn" in low:
        component = "attn_q"
    else:
        component = "mlp"

    return layer_idx, component


def _infer_param_group(param_name: str, weight: NDArray[np.float64]) -> str:
    low = param_name.lower()
    if any(tok in low for tok in ("embed", "tok_emb", "wte", "wpe")):
        return "embed"
    if "lm_head" in low:
        return "lm_head"
    if "router" in low:
        return "router"
    if weight.ndim <= 1 or "norm" in low or "ln_" in low:
        return "norm_1d"
    if "attn" in low or "qkv" in low:
        return "attn_qkv"
    if "mlp" in low or "ffn" in low:
        return "mlp"
    return "2d_hidden"


def _validate_cadence(name: str, value: int | None) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be None or >= 1, got {value!r}")


def _log_named_arrays(
    session: TrainingTelemetrySession,
    *,
    step: int,
    params: Mapping[str, NDArray[np.float64]],
    grads: Mapping[str, NDArray[np.float64]],
    updates: Mapping[str, NDArray[np.float64]],
    optimizer_name: str,
    effective_lr: float,
    param_group: str | None,
    precision_every_n: int | None,
    spectrum_every_n: int | None,
    default_precision_format: str,
    opt_step_ms: float | None,
    opt_vram_gb: float | None,
    opt_flops_per_step: float | None,
) -> dict[str, int]:
    counts: dict[str, int] = {
        "layer_metrics": 0,
        "optimizer_metrics": 0,
        "weight_spectrum_metrics": 0,
        "precision_metrics": 0,
    }
    log_spectrum = spectrum_every_n is not None and step % spectrum_every_n == 0
    log_precision = precision_every_n is not None and step % precision_every_n == 0

    for name, w_arr in params.items():
        g_arr = grads.get(name)
        u_arr = updates.get(name)
        layer_idx, component = _parse_layer_and_component(name)

        session.log_layer(
            step,
            layer_idx,
            component,
            weight=w_arr,
            grad=g_arr,
            update=u_arr,
        )
        counts["layer_metrics"] += 1

        group = param_group if param_group is not None else _infer_param_group(name, w_arr)
        session.log_optimizer(
            step,
            group,
            optimizer_name,
            effective_lr,
            weight=w_arr,
            grad=g_arr,
            update=u_arr,
            opt_step_ms=opt_step_ms,
            opt_vram_gb=opt_vram_gb,
            opt_flops_per_step=opt_flops_per_step,
        )
        counts["optimizer_metrics"] += 1

        if log_spectrum and w_arr.ndim >= 2 and min(w_arr.shape) >= 1:
            session.log_weight_spectrum(
                step,
                layer_idx,
                component,
                w_arr,
                g_arr,
            )
            counts["weight_spectrum_metrics"] += 1

        if log_precision and w_arr.size > 0:
            session.log_precision(
                step,
                layer_idx,
                "weights",
                default_precision_format,
                w_arr,
            )
            counts["precision_metrics"] += 1

    return counts


class TorchStepHookAdapter:
    """Adapter logging duck-typed PyTorch modules and parameter/grad mappings into a session."""

    def __init__(
        self,
        session: TrainingTelemetrySession,
        *,
        precision_every_n: int | None = None,
        spectrum_every_n: int | None = None,
        default_precision_format: str = "bf16",
    ) -> None:
        _validate_cadence("precision_every_n", precision_every_n)
        _validate_cadence("spectrum_every_n", spectrum_every_n)
        self.session = session
        self.precision_every_n = precision_every_n
        self.spectrum_every_n = spectrum_every_n
        self.default_precision_format = default_precision_format

    @staticmethod
    def from_torch_module(model: Any) -> list[tuple[str, Any]]:
        """Iterate `model.named_parameters()` on a duck-typed PyTorch `nn.Module`."""
        named_parameters = getattr(model, "named_parameters", None)
        if not callable(named_parameters):
            raise TypeError("model must provide a callable named_parameters() method")
        return [(str(name), param) for name, param in named_parameters()]

    def log_module_step(
        self,
        step: int,
        named_params: Iterable[tuple[str, Any]],
        *,
        named_grads: Mapping[str, Any] | None = None,
        named_updates: Mapping[str, Any] | None = None,
        optimizer_name: str = "adamw",
        effective_lr: float = 1e-3,
        param_group: str | None = None,
        opt_step_ms: float | None = None,
        opt_vram_gb: float | None = None,
        opt_flops_per_step: float | None = None,
    ) -> dict[str, int]:
        """Extract parameter/grad/update arrays via `to_numpy_array` and log telemetry rows."""
        params_np: dict[str, NDArray[np.float64]] = {}
        grads_np: dict[str, NDArray[np.float64]] = {}
        updates_np: dict[str, NDArray[np.float64]] = {}

        for raw_name, param in named_params:
            name = str(raw_name)
            params_np[name] = to_numpy_array(param)
            if named_grads is not None:
                if name in named_grads and named_grads[name] is not None:
                    grads_np[name] = to_numpy_array(named_grads[name])
            else:
                attached_grad = getattr(param, "grad", None)
                if attached_grad is not None:
                    grads_np[name] = to_numpy_array(attached_grad)

            if named_updates is not None and name in named_updates and named_updates[name] is not None:
                updates_np[name] = to_numpy_array(named_updates[name])

        return _log_named_arrays(
            self.session,
            step=step,
            params=params_np,
            grads=grads_np,
            updates=updates_np,
            optimizer_name=optimizer_name,
            effective_lr=effective_lr,
            param_group=param_group,
            precision_every_n=self.precision_every_n,
            spectrum_every_n=self.spectrum_every_n,
            default_precision_format=self.default_precision_format,
            opt_step_ms=opt_step_ms,
            opt_vram_gb=opt_vram_gb,
            opt_flops_per_step=opt_flops_per_step,
        )


class JaxStepHookAdapter:
    """Adapter flattening nested JAX/Flax PyTrees and logging telemetry into a session."""

    def __init__(
        self,
        session: TrainingTelemetrySession,
        *,
        precision_every_n: int | None = None,
        spectrum_every_n: int | None = None,
        default_precision_format: str = "bf16",
    ) -> None:
        _validate_cadence("precision_every_n", precision_every_n)
        _validate_cadence("spectrum_every_n", spectrum_every_n)
        self.session = session
        self.precision_every_n = precision_every_n
        self.spectrum_every_n = spectrum_every_n
        self.default_precision_format = default_precision_format

    @classmethod
    def flatten_pytree(
        cls,
        tree: Mapping[str, Any],
        prefix: str = "",
    ) -> dict[str, NDArray[np.float64]]:
        """Recursively flatten a nested PyTree mapping into dot-separated float64 leaf arrays."""
        flat: dict[str, NDArray[np.float64]] = {}
        for key, value in tree.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, Mapping):
                flat.update(cls.flatten_pytree(value, prefix=path))
            elif value is not None:
                flat[path] = to_numpy_array(value)
        return flat

    def log_pytree_step(
        self,
        step: int,
        params: Mapping[str, Any],
        grads: Mapping[str, Any] | None = None,
        updates: Mapping[str, Any] | None = None,
        *,
        optimizer_name: str = "muon",
        effective_lr: float = 1e-3,
        param_group: str | None = None,
        opt_step_ms: float | None = None,
        opt_vram_gb: float | None = None,
        opt_flops_per_step: float | None = None,
    ) -> dict[str, int]:
        """Flatten nested JAX/Flax PyTrees and log telemetry rows on the configured cadence."""
        params_np = self.flatten_pytree(params)
        grads_np = self.flatten_pytree(grads) if grads is not None else {}
        updates_np = self.flatten_pytree(updates) if updates is not None else {}

        return _log_named_arrays(
            self.session,
            step=step,
            params=params_np,
            grads=grads_np,
            updates=updates_np,
            optimizer_name=optimizer_name,
            effective_lr=effective_lr,
            param_group=param_group,
            precision_every_n=self.precision_every_n,
            spectrum_every_n=self.spectrum_every_n,
            default_precision_format=self.default_precision_format,
            opt_step_ms=opt_step_ms,
            opt_vram_gb=opt_vram_gb,
            opt_flops_per_step=opt_flops_per_step,
        )


__all__ = [
    "BackendAvailability",
    "JaxStepHookAdapter",
    "TorchStepHookAdapter",
    "detect_available_backends",
    "to_numpy_array",
]
