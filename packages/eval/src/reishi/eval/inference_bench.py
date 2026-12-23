"""Inference/serving benchmarking, PTQ sensitivity analysis, and attention multi-length parity audit.

Self-contained inside `packages/eval` (Layer 2) using pure NumPy quantization kernels
so it never imports `reishi.sdk`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.flops import nll_to_bpb
from reishi.storage.parquet_sink import ParquetTelemetryWriter

_FP8_E4M3_MAX = 448.0
_FP4_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_FP4_E2M1_MAX = 6.0
_FP4_BLOCK_SIZE = 16
_INT4_GROUP_SIZE = 32
_DEFAULT_MAX_SQNR_DB = 140.0
_GIB_BYTES = float(1024**3)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InferenceBenchResult(_StrictModel):
    """Row model matching `inference_benchmarks` in `schemas/analytics/001_telemetry_tables.sql` 1-to-1."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    run_id: str
    step: int = Field(ge=0)
    ts: datetime
    hardware_sku: str
    serving_engine: str
    batch_size: int = Field(gt=0)
    context_len: int = Field(gt=0)
    prefill_ttft_ms: float | None = Field(default=None, ge=0.0)
    decode_tpot_ms: float | None = Field(default=None, ge=0.0)
    decode_tok_per_s: float | None = Field(default=None, ge=0.0)
    prefill_arith_intensity: float | None = Field(default=None, ge=0.0)
    decode_arith_intensity: float | None = Field(default=None, ge=0.0)
    kv_cache_gb: float | None = Field(default=None, ge=0.0)
    ptq_format: str = "native"
    ptq_eval_suite_id: str | None = None
    ptq_bpb_delta: float | None = None
    ptq_nll_delta: float | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a row mapping accepted by `ParquetTelemetryWriter.write_row('inference_benchmarks', ...)`."""
        ts_utc = self.ts.replace(tzinfo=UTC) if self.ts.tzinfo is None else self.ts.astimezone(UTC)
        return {
            "run_id": self.run_id,
            "step": self.step,
            "ts": ts_utc,
            "hardware_sku": self.hardware_sku,
            "serving_engine": self.serving_engine,
            "batch_size": self.batch_size,
            "context_len": self.context_len,
            "prefill_ttft_ms": self.prefill_ttft_ms,
            "decode_tpot_ms": self.decode_tpot_ms,
            "decode_tok_per_s": self.decode_tok_per_s,
            "prefill_arith_intensity": self.prefill_arith_intensity,
            "decode_arith_intensity": self.decode_arith_intensity,
            "kv_cache_gb": self.kv_cache_gb,
            "ptq_format": self.ptq_format,
            "ptq_eval_suite_id": self.ptq_eval_suite_id,
            "ptq_bpb_delta": self.ptq_bpb_delta,
            "ptq_nll_delta": self.ptq_nll_delta,
        }


class PtqFormatResult(_StrictModel):
    """Post-training quantization sensitivity result for a single quantization scheme."""

    quant_scheme: str
    sqnr_db: float
    ptq_nll_delta: float
    ptq_bpb_delta: float
    bytes_per_param: float = Field(gt=0.0)


class AttentionLengthBucket(_StrictModel):
    """Evaluated loss and optional retrieval accuracy at a single context length."""

    context_len: int = Field(gt=0)
    bpb: float
    retrieval_acc: float | None = Field(default=None, ge=0.0, le=1.0)


class AttentionParityAuditReport(_StrictModel):
    """Multi-length attention parity and KV/state footprint audit report."""

    passed: bool
    required_lengths: list[int]
    missing_lengths: list[int]
    kv_or_state_bytes_per_token: int = Field(ge=0)
    max_allowed_kv_bytes_per_token: int | None = None
    long_context_degradation_bpb: float | None = None
    retrieval_floor_passed: bool
    failure_reasons: list[str]


def compute_kv_bytes_per_token(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: float = 2.0,
    mla_latent_dim: int | None = None,
    ssm_state_bytes_per_layer: int | None = None,
) -> int:
    """Compute exact KV cache or recurrent state bytes per token across all layers."""
    if n_layers <= 0:
        raise ValueError("n_layers must be > 0")
    if n_kv_heads < 0 or head_dim < 0:
        raise ValueError("n_kv_heads and head_dim must be >= 0")
    if dtype_bytes <= 0.0:
        raise ValueError("dtype_bytes must be > 0")

    kv_bytes = 0.0
    if mla_latent_dim is not None:
        if mla_latent_dim <= 0:
            raise ValueError("mla_latent_dim must be > 0 when provided")
        kv_bytes = float(n_layers * mla_latent_dim) * float(dtype_bytes)
    elif ssm_state_bytes_per_layer is None:
        if n_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("n_kv_heads and head_dim must be > 0 for standard KV cache")
        kv_bytes = 2.0 * float(n_layers * n_kv_heads * head_dim) * float(dtype_bytes)
    elif n_kv_heads > 0 and head_dim > 0:
        # Hybrid attention + SSM model: sum KV cache bytes and recurrent state bytes.
        kv_bytes = 2.0 * float(n_layers * n_kv_heads * head_dim) * float(dtype_bytes)

    ssm_bytes = 0.0
    if ssm_state_bytes_per_layer is not None:
        if ssm_state_bytes_per_layer < 0:
            raise ValueError("ssm_state_bytes_per_layer must be >= 0")
        ssm_bytes = float(n_layers * ssm_state_bytes_per_layer)

    return round(kv_bytes + ssm_bytes)


def _resolve_ptq_format(quant_scheme: str, ptq_format: str | None) -> str:
    if ptq_format is not None:
        return ptq_format
    normalized = quant_scheme.strip().lower()
    if normalized in {"bf16", "fp16", "fp32", "native"}:
        return "native"
    return normalized


def run_inference_benchmark(
    *,
    run_id: str,
    hardware_sku: str,
    serving_engine: str,
    batch_size: int,
    context_len: int,
    prefill_fn: Callable[[], Any],
    decode_step_fn: Callable[[], Any],
    decode_steps: int = 8,
    model_active_params: int,
    kv_bytes_per_token: int,
    weight_dtype_bytes: float = 2.0,
    quant_scheme: str = "bf16",
    ptq_format: str | None = None,
    ptq_eval_suite_id: str | None = None,
    ptq_bpb_delta: float | None = None,
    ptq_nll_delta: float | None = None,
    step: int = 0,
    ts: datetime | None = None,
    telemetry_writer: ParquetTelemetryWriter | None = None,
) -> InferenceBenchResult:
    """Benchmark prefill TTFT, decode TPOT/throughput, KV cache footprint, and arithmetic intensity."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if context_len <= 0:
        raise ValueError("context_len must be > 0")
    if decode_steps <= 0:
        raise ValueError("decode_steps must be > 0")
    if model_active_params <= 0:
        raise ValueError("model_active_params must be > 0")
    if kv_bytes_per_token < 0:
        raise ValueError("kv_bytes_per_token must be >= 0")
    if weight_dtype_bytes <= 0.0:
        raise ValueError("weight_dtype_bytes must be > 0")

    t_prefill_start = time.perf_counter()
    prefill_fn()
    prefill_s = max(time.perf_counter() - t_prefill_start, 0.0)
    prefill_ttft_ms = prefill_s * 1000.0

    t_decode_start = time.perf_counter()
    for _ in range(decode_steps):
        decode_step_fn()
    decode_total_s = max(time.perf_counter() - t_decode_start, 0.0)
    decode_tpot_ms = (decode_total_s * 1000.0) / float(decode_steps)
    decode_tok_per_s = (
        float(batch_size * decode_steps) / max(decode_total_s, 1e-12)
    )

    kv_cache_bytes = float(batch_size * context_len * kv_bytes_per_token)
    kv_cache_gb = kv_cache_bytes / _GIB_BYTES
    weight_bytes = float(model_active_params) * float(weight_dtype_bytes)
    total_traffic_bytes = max(weight_bytes + kv_cache_bytes, 1.0)

    decode_flops = 2.0 * float(model_active_params) * float(batch_size)
    prefill_flops = decode_flops * float(context_len)
    decode_arith_intensity = decode_flops / total_traffic_bytes
    prefill_arith_intensity = prefill_flops / total_traffic_bytes

    event_ts = (
        ts.replace(tzinfo=UTC)
        if ts is not None and ts.tzinfo is None
        else (ts.astimezone(UTC) if ts is not None else datetime.now(UTC))
    )

    result = InferenceBenchResult(
        run_id=run_id,
        step=step,
        ts=event_ts,
        hardware_sku=hardware_sku,
        serving_engine=serving_engine,
        batch_size=batch_size,
        context_len=context_len,
        prefill_ttft_ms=prefill_ttft_ms,
        decode_tpot_ms=decode_tpot_ms,
        decode_tok_per_s=decode_tok_per_s,
        prefill_arith_intensity=prefill_arith_intensity,
        decode_arith_intensity=decode_arith_intensity,
        kv_cache_gb=kv_cache_gb,
        ptq_format=_resolve_ptq_format(quant_scheme, ptq_format),
        ptq_eval_suite_id=ptq_eval_suite_id,
        ptq_bpb_delta=ptq_bpb_delta,
        ptq_nll_delta=ptq_nll_delta,
    )

    if telemetry_writer is not None:
        telemetry_writer.write_row("inference_benchmarks", result.to_telemetry_row())

    return result


# ---------------------------------------------------------------------------
# Self-contained pure NumPy PTQ quantization kernels (no reishi.sdk import)
# ---------------------------------------------------------------------------


def _pad_and_block(x: NDArray[np.float64], block_size: int) -> tuple[NDArray[np.float64], int]:
    flat = x.ravel()
    orig_len = int(flat.size)
    rem = orig_len % block_size
    if rem != 0:
        flat = np.pad(flat, (0, block_size - rem), mode="constant", constant_values=0.0)
    return flat.reshape(-1, block_size), orig_len


def _qdq_fp_grid(
    x: NDArray[np.float64],
    *,
    max_val: float,
    min_normal_exp: int,
    mantissa_bits: int,
) -> NDArray[np.float64]:
    sign = np.sign(x)
    mag = np.minimum(np.abs(x), max_val)
    min_normal = math.ldexp(1.0, min_normal_exp)
    subnormal_step = math.ldexp(1.0, min_normal_exp - mantissa_bits)

    q_mag = np.zeros_like(mag)
    sub_mask = (mag > 0.0) & (mag < min_normal)
    if np.any(sub_mask):
        q_mag[sub_mask] = np.rint(mag[sub_mask] / subnormal_step) * subnormal_step

    norm_mask = mag >= min_normal
    if np.any(norm_mask):
        vals = mag[norm_mask]
        exps = np.floor(np.log2(vals))
        steps = np.exp2(exps - float(mantissa_bits))
        q_mag[norm_mask] = np.minimum(np.rint(vals / steps) * steps, max_val)

    return np.asarray(sign * q_mag, dtype=np.float64)


def _qdq_e2m1_levels(scaled: NDArray[np.float64]) -> NDArray[np.float64]:
    sign = np.sign(scaled)
    mag = np.minimum(np.abs(scaled), _FP4_E2M1_MAX)
    diffs = np.abs(mag[..., None] - _FP4_E2M1_LEVELS)
    idx = np.argmin(diffs, axis=-1)
    return np.asarray(sign * _FP4_E2M1_LEVELS[idx], dtype=np.float64)


def _qdq_bf16(x: NDArray[np.float64]) -> NDArray[np.float64]:
    x32 = x.astype(np.float32)
    bits = x32.view(np.uint32)
    finite = np.isfinite(x32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded = np.where(finite, (bits + bias) & np.uint32(0xFFFF0000), bits)
    return rounded.astype(np.uint32).view(np.float32).astype(np.float64)


def _qdq_int8_per_tensor(x: NDArray[np.float64]) -> NDArray[np.float64]:
    amax = float(np.max(np.abs(x)))
    if amax <= 0.0:
        return np.zeros_like(x)
    scale = amax / 127.0
    q = np.clip(np.rint(x / scale), -127.0, 127.0)
    return np.asarray(q * scale, dtype=np.float64)


def _qdq_int4_group(x: NDArray[np.float64], group_size: int = _INT4_GROUP_SIZE) -> NDArray[np.float64]:
    blocks, orig_len = _pad_and_block(x, group_size)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.where(amax > 0.0, amax / 7.0, 1.0)
    q = np.where(amax[:, None] > 0.0, np.clip(np.rint(blocks / scales[:, None]), -7.0, 7.0), 0.0)
    return (q * scales[:, None]).ravel()[:orig_len].reshape(x.shape)


def _qdq_fp8_e4m3(x: NDArray[np.float64]) -> NDArray[np.float64]:
    amax = float(np.max(np.abs(x)))
    if amax <= 0.0:
        return np.zeros_like(x)
    scale = amax / _FP8_E4M3_MAX
    q_scaled = _qdq_fp_grid(x / scale, max_val=_FP8_E4M3_MAX, min_normal_exp=-6, mantissa_bits=3)
    return np.asarray(q_scaled * scale, dtype=np.float64)


def _qdq_nvfp4(x: NDArray[np.float64]) -> NDArray[np.float64]:
    blocks, orig_len = _pad_and_block(x, _FP4_BLOCK_SIZE)
    tensor_amax = float(np.max(np.abs(blocks)))
    if tensor_amax <= 0.0:
        return np.zeros_like(x)

    global_scale = tensor_amax / (_FP8_E4M3_MAX * _FP4_E2M1_MAX)
    amax = np.max(np.abs(blocks), axis=1)
    raw_local_scale = amax / (_FP4_E2M1_MAX * global_scale)
    local_scale = _qdq_fp_grid(
        raw_local_scale, max_val=_FP8_E4M3_MAX, min_normal_exp=-6, mantissa_bits=3
    )
    eff_scale = local_scale * global_scale
    safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)
    q_scaled = np.where(
        eff_scale[:, None] > 0.0,
        _qdq_e2m1_levels(blocks / safe_scale[:, None]),
        0.0,
    )
    return (q_scaled * eff_scale[:, None]).ravel()[:orig_len].reshape(x.shape)


def _qdq_fp4_e2m1(x: NDArray[np.float64]) -> NDArray[np.float64]:
    blocks, orig_len = _pad_and_block(x, _FP4_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    exps = np.zeros_like(amax)
    nonzero = amax > 0.0
    if np.any(nonzero):
        exps[nonzero] = np.clip(np.ceil(np.log2(amax[nonzero] / _FP4_E2M1_MAX)), -127.0, 127.0)
    scales = np.exp2(exps)
    q_scaled = _qdq_e2m1_levels(blocks / scales[:, None])
    return (q_scaled * scales[:, None]).ravel()[:orig_len].reshape(x.shape)


_PTQ_SCHEMES: dict[str, tuple[Callable[[NDArray[np.float64]], NDArray[np.float64]], float]] = {
    "fp32": (lambda w: w.astype(np.float32).astype(np.float64), 4.0),
    "bf16": (_qdq_bf16, 2.0),
    "int8": (_qdq_int8_per_tensor, 1.0),
    "fp8_e4m3": (_qdq_fp8_e4m3, 1.0),
    "nvfp4": (_qdq_nvfp4, 0.5 + 1.0 / float(_FP4_BLOCK_SIZE)),
    "fp4_e2m1": (_qdq_fp4_e2m1, 0.5 + 1.0 / float(_FP4_BLOCK_SIZE)),
    "int4": (_qdq_int4_group, 0.5 + 2.0 / float(_INT4_GROUP_SIZE)),
}


def _compute_sqnr_db(ref: NDArray[np.float64], quant: NDArray[np.float64]) -> float:
    err = ref - quant
    sig_pow = float(np.sum(ref * ref))
    noise_pow = float(np.sum(err * err))
    if noise_pow == 0.0:
        return _DEFAULT_MAX_SQNR_DB if sig_pow > 0.0 else 0.0
    if sig_pow == 0.0:
        return 0.0
    return float(min(10.0 * math.log10(sig_pow / noise_pow), _DEFAULT_MAX_SQNR_DB))


def evaluate_ptq_sensitivity(
    weights: NDArray[np.floating[Any]],
    eval_fn: Callable[[NDArray[np.float64]], tuple[float, int]],
    *,
    schemes: Sequence[str] = ("fp8_e4m3", "int8", "nvfp4", "int4"),
) -> list[PtqFormatResult]:
    """Quantize/dequantize `weights` across PTQ formats and measure SQNR, NLL delta, and BPB delta."""
    w_fp64 = np.asarray(weights, dtype=np.float64)
    if w_fp64.size == 0:
        raise ValueError("weights must not be empty")
    if not np.all(np.isfinite(w_fp64)):
        raise ValueError("weights must contain only finite values")
    if not schemes:
        raise ValueError("schemes must not be empty")

    base_nll_sum, base_byte_count = eval_fn(w_fp64)
    if not math.isfinite(base_nll_sum) or base_nll_sum < 0.0:
        raise ValueError(f"eval_fn baseline nll_sum must be finite and >= 0, got {base_nll_sum!r}")
    if base_byte_count <= 0:
        raise ValueError(f"eval_fn baseline byte_count must be > 0, got {base_byte_count!r}")
    base_bpb = nll_to_bpb(base_nll_sum, base_byte_count)

    results: list[PtqFormatResult] = []
    for scheme in schemes:
        key = scheme.strip().lower()
        if key not in _PTQ_SCHEMES:
            known = ", ".join(sorted(_PTQ_SCHEMES))
            raise ValueError(f"Unsupported PTQ scheme {scheme!r}. Supported: {known}")
        qdq_fn, bytes_per_param = _PTQ_SCHEMES[key]
        w_q = qdq_fn(w_fp64)
        sqnr_db = _compute_sqnr_db(w_fp64, w_q)

        q_nll_sum, q_byte_count = eval_fn(w_q)
        if not math.isfinite(q_nll_sum) or q_nll_sum < 0.0:
            raise ValueError(
                f"eval_fn nll_sum for scheme {scheme!r} must be finite and >= 0, got {q_nll_sum!r}"
            )
        if q_byte_count <= 0:
            raise ValueError(
                f"eval_fn byte_count for scheme {scheme!r} must be > 0, got {q_byte_count!r}"
            )
        q_bpb = nll_to_bpb(q_nll_sum, q_byte_count)

        results.append(
            PtqFormatResult(
                quant_scheme=key,
                sqnr_db=sqnr_db,
                ptq_nll_delta=float(q_nll_sum - base_nll_sum),
                ptq_bpb_delta=float(q_bpb - base_bpb),
                bytes_per_param=bytes_per_param,
            )
        )
    return results


def audit_multi_length_attention_parity(
    buckets: Sequence[AttentionLengthBucket],
    *,
    kv_or_state_bytes_per_token: int,
    required_lengths: Sequence[int] = (4096, 16384, 32768, 65536),
    max_long_context_bpb_increase: float = 0.05,
    min_retrieval_acc: float = 0.80,
    max_kv_bytes_per_token: int | None = None,
) -> AttentionParityAuditReport:
    """Audit attention quality and KV/state footprint across required context lengths (e.g. 4k..64k)."""
    if kv_or_state_bytes_per_token < 0:
        raise ValueError("kv_or_state_bytes_per_token must be >= 0")
    if not required_lengths:
        raise ValueError("required_lengths must not be empty")
    if max_kv_bytes_per_token is not None and max_kv_bytes_per_token < 0:
        raise ValueError("max_kv_bytes_per_token must be >= 0")
    if not (0.0 <= min_retrieval_acc <= 1.0):
        raise ValueError("min_retrieval_acc must be within [0.0, 1.0]")

    req_list = sorted({int(x) for x in required_lengths})
    by_len: dict[int, AttentionLengthBucket] = {b.context_len: b for b in buckets}
    missing = [ctx_len for ctx_len in req_list if ctx_len not in by_len]

    failure_reasons: list[str] = []
    if missing:
        failure_reasons.append(f"Missing required context length evaluation(s): {missing}")

    degradation_bpb: float | None = None
    short_len = req_list[0]
    long_len = req_list[-1]
    if short_len in by_len and long_len in by_len:
        degradation_bpb = float(by_len[long_len].bpb - by_len[short_len].bpb)
        if degradation_bpb > max_long_context_bpb_increase:
            failure_reasons.append(
                f"Long-context BPB degradation {degradation_bpb:.4f} "
                f"(L={long_len} minus L={short_len}) exceeds limit "
                f"{max_long_context_bpb_increase:.4f}"
            )

    retrieval_floor_passed = True
    for bucket in buckets:
        if bucket.retrieval_acc is not None and bucket.retrieval_acc < min_retrieval_acc:
            retrieval_floor_passed = False
            failure_reasons.append(
                f"Retrieval accuracy {bucket.retrieval_acc:.4f} at context_len={bucket.context_len} "
                f"is below floor {min_retrieval_acc:.4f}"
            )

    if max_kv_bytes_per_token is not None and kv_or_state_bytes_per_token > max_kv_bytes_per_token:
        failure_reasons.append(
            f"kv_or_state_bytes_per_token={kv_or_state_bytes_per_token} exceeds budget "
            f"{max_kv_bytes_per_token}"
        )

    return AttentionParityAuditReport(
        passed=len(failure_reasons) == 0,
        required_lengths=req_list,
        missing_lengths=missing,
        kv_or_state_bytes_per_token=kv_or_state_bytes_per_token,
        max_allowed_kv_bytes_per_token=max_kv_bytes_per_token,
        long_context_degradation_bpb=degradation_bpb,
        retrieval_floor_passed=retrieval_floor_passed,
        failure_reasons=failure_reasons,
    )


__all__ = [
    "AttentionLengthBucket",
    "AttentionParityAuditReport",
    "InferenceBenchResult",
    "PtqFormatResult",
    "audit_multi_length_attention_parity",
    "compute_kv_bytes_per_token",
    "evaluate_ptq_sensitivity",
    "run_inference_benchmark",
]
