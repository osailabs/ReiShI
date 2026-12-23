"""Numeric precision shadow probe simulating BF16, FP8, MXFP8, NVFP4, FP4, and BFP8_B.

Implements `precision_metrics` from `schemas/analytics/001_telemetry_tables.sql`
using vectorized NumPy quantization-dequantization kernels.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

_EPS = 1e-12
DEFAULT_MAX_SQNR_DB = 140.0
_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0
_FP4_E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_FP4_E2M1_MAX = 6.0
_MXFP8_BLOCK_SIZE = 32
_FP4_BLOCK_SIZE = 16
_BFP8_BLOCK_SIZE = 16


class NumericFormat(StrEnum):
    FP32 = "fp32"
    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    MXFP8 = "mxfp8"
    NVFP4 = "nvfp4"
    FP4_E2M1 = "fp4_e2m1"
    BFP8_B = "bfp8_b"


class PrecisionMetricSnapshot(BaseModel):
    """Telemetry row matching `precision_metrics` columns 1-to-1."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step: int
    layer_idx: int
    tensor_role: str
    numeric_format: str
    sqnr_db: float | None = None
    rel_l2_quant_error: float | None = None
    clip_saturation_frac: float | None = None
    underflow_zero_frac: float | None = None
    update_swamping_frac: float | None = None
    block_scale_exp_p50: float | None = None
    block_scale_exp_p99: float | None = None
    precision_gap_bpb: float | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a Parquet/DuckDB-ready dict matching `precision_metrics`."""
        return self.model_dump()


def outlier_kurtosis(tensor: NDArray[Any]) -> float | None:
    """Compute crest factor / outlier ratio max(|x|) / RMS(x)."""
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.size == 0:
        return None
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= _EPS:
        return None
    return float(np.max(np.abs(arr)) / rms)


def _format_clip_bound(numeric_format: NumericFormat) -> float | None:
    if numeric_format is NumericFormat.FP8_E4M3:
        return _FP8_E4M3_MAX
    if numeric_format is NumericFormat.FP8_E5M2:
        return _FP8_E5M2_MAX
    if numeric_format is NumericFormat.FP32:
        return float(np.finfo(np.float32).max)
    if numeric_format is NumericFormat.BF16:
        return float(np.finfo(np.float32).max)
    return None


def _qdq_bf16(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Round FP32 values to bfloat16 (round-to-nearest-even) and back to float64."""
    x32 = x.astype(np.float32)
    bits = x32.view(np.uint32)
    finite = np.isfinite(x32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    rounded_bits = np.where(finite, (bits + bias) & np.uint32(0xFFFF0000), bits)
    return rounded_bits.astype(np.uint32).view(np.float32).astype(np.float64)


def _qdq_fp_grid(
    x: NDArray[np.float64],
    *,
    max_val: float,
    min_normal_exp: int,
    mantissa_bits: int,
) -> NDArray[np.float64]:
    """Vectorized IEEE/OCP mini-float round-to-nearest-even quantize-dequantize."""
    sign = np.sign(x)
    mag = np.abs(x)
    mag_clipped = np.minimum(mag, max_val)
    min_normal = math.ldexp(1.0, min_normal_exp)
    subnormal_step = math.ldexp(1.0, min_normal_exp - mantissa_bits)

    q_mag = np.zeros_like(mag_clipped)
    sub_mask = (mag_clipped > 0.0) & (mag_clipped < min_normal)
    if np.any(sub_mask):
        q_mag[sub_mask] = np.rint(mag_clipped[sub_mask] / subnormal_step) * subnormal_step

    norm_mask = mag_clipped >= min_normal
    if np.any(norm_mask):
        vals = mag_clipped[norm_mask]
        exps = np.floor(np.log2(vals))
        steps = np.exp2(exps - float(mantissa_bits))
        q_norm = np.rint(vals / steps) * steps
        q_mag[norm_mask] = np.minimum(q_norm, max_val)

    return np.asarray(sign * q_mag, dtype=np.float64)


def _qdq_e2m1_levels(scaled: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quantize signed tensor onto FP4 E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    sign = np.sign(scaled)
    mag = np.minimum(np.abs(scaled), _FP4_E2M1_MAX)
    diffs = np.abs(mag[..., None] - _FP4_E2M1_LEVELS)
    idx = np.argmin(diffs, axis=-1)
    return np.asarray(sign * _FP4_E2M1_LEVELS[idx], dtype=np.float64)


def _pad_and_block(
    x: NDArray[np.float64],
    block_size: int,
) -> tuple[NDArray[np.float64], int]:
    flat = x.ravel()
    orig_len = int(flat.size)
    rem = orig_len % block_size
    if rem != 0:
        flat = np.pad(flat, (0, block_size - rem), mode="constant", constant_values=0.0)
    return flat.reshape(-1, block_size), orig_len


def _qdq_mxfp8(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """OCP MXFP8: block-32 shared E8M0 power-of-2 exponent + FP8 E4M3 elements."""
    blocks, orig_len = _pad_and_block(x, _MXFP8_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    exps = np.zeros_like(amax)
    nonzero = amax > 0.0
    if np.any(nonzero):
        exps[nonzero] = np.clip(np.ceil(np.log2(amax[nonzero] / _FP8_E4M3_MAX)), -127.0, 127.0)
    scales = np.exp2(exps)
    scaled = blocks / scales[:, None]
    q_scaled = _qdq_fp_grid(scaled, max_val=_FP8_E4M3_MAX, min_normal_exp=-6, mantissa_bits=3)
    deq = (q_scaled * scales[:, None]).ravel()[:orig_len].reshape(x.shape)
    return deq, exps


def _qdq_fp4_e2m1(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Block-16 shared power-of-2 scale + FP4 E2M1 levels."""
    blocks, orig_len = _pad_and_block(x, _FP4_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    exps = np.zeros_like(amax)
    nonzero = amax > 0.0
    if np.any(nonzero):
        exps[nonzero] = np.clip(np.ceil(np.log2(amax[nonzero] / _FP4_E2M1_MAX)), -127.0, 127.0)
    scales = np.exp2(exps)
    q_scaled = _qdq_e2m1_levels(blocks / scales[:, None])
    deq = (q_scaled * scales[:, None]).ravel()[:orig_len].reshape(x.shape)
    return deq, exps


def _qdq_nvfp4(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """NVIDIA NVFP4: per-tensor FP32 global scale + block-16 E4M3 local scale + FP4 E2M1 levels."""
    blocks, orig_len = _pad_and_block(x, _FP4_BLOCK_SIZE)
    tensor_amax = float(np.max(np.abs(blocks)))
    if tensor_amax <= 0.0:
        return np.zeros_like(x), np.zeros(blocks.shape[0], dtype=np.float64)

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
    deq = (q_scaled * eff_scale[:, None]).ravel()[:orig_len].reshape(x.shape)

    exps = np.zeros_like(eff_scale)
    pos = eff_scale > 0.0
    if np.any(pos):
        exps[pos] = np.floor(np.log2(eff_scale[pos]))
    return deq, exps


def _qdq_bfp8_b(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Tenstorrent BFP8_B: block-16 shared 8-bit exponent + 7-bit signed-magnitude mantissa."""
    blocks, orig_len = _pad_and_block(x, _BFP8_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1)
    exps = np.zeros_like(amax)
    nonzero = amax > 0.0
    if np.any(nonzero):
        exps[nonzero] = np.clip(np.floor(np.log2(amax[nonzero])) + 1.0, -127.0, 127.0)
    scales = np.exp2(exps)
    normed = np.clip(blocks / scales[:, None], -127.0 / 128.0, 127.0 / 128.0)
    q_normed = np.rint(normed * 128.0) / 128.0
    deq = (q_normed * scales[:, None]).ravel()[:orig_len].reshape(x.shape)
    return deq, exps


def quantize_dequantize(
    tensor: NDArray[Any],
    numeric_format: NumericFormat | str,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Simulate quantization followed by dequantization for the requested `NumericFormat`.

    Returns `(dequantized_float64_tensor, block_scale_exponents_or_none)`.
    """
    fmt = NumericFormat(numeric_format)
    x = np.asarray(tensor, dtype=np.float64)
    if x.size == 0:
        raise ValueError("tensor must be non-empty")

    if fmt is NumericFormat.FP32:
        return x.astype(np.float32).astype(np.float64), None
    if fmt is NumericFormat.BF16:
        return _qdq_bf16(x), None
    if fmt is NumericFormat.FP8_E4M3:
        return (
            _qdq_fp_grid(x, max_val=_FP8_E4M3_MAX, min_normal_exp=-6, mantissa_bits=3),
            None,
        )
    if fmt is NumericFormat.FP8_E5M2:
        return (
            _qdq_fp_grid(x, max_val=_FP8_E5M2_MAX, min_normal_exp=-14, mantissa_bits=2),
            None,
        )
    if fmt is NumericFormat.MXFP8:
        return _qdq_mxfp8(x)
    if fmt is NumericFormat.NVFP4:
        return _qdq_nvfp4(x)
    if fmt is NumericFormat.FP4_E2M1:
        return _qdq_fp4_e2m1(x)
    if fmt is NumericFormat.BFP8_B:
        return _qdq_bfp8_b(x)
    raise ValueError(f"Unsupported numeric format: {fmt}")


def analyze_tensor_precision(
    run_id: str,
    step: int,
    layer_idx: int,
    tensor_role: str,
    numeric_format: NumericFormat | str,
    ref_tensor: NDArray[Any],
    quant_tensor: NDArray[Any] | None = None,
    *,
    prev_weights: NDArray[Any] | None = None,
    updated_weights_quant: NDArray[Any] | None = None,
    updated_weights_ref: NDArray[Any] | None = None,
    ref_bpb: float | None = None,
    quant_bpb: float | None = None,
    max_sqnr_db: float = DEFAULT_MAX_SQNR_DB,
) -> PrecisionMetricSnapshot:
    """Compare a reference FP32/FP64 tensor against its quantized shadow counterpart."""
    if not math.isfinite(max_sqnr_db) or max_sqnr_db <= 0.0:
        raise ValueError("max_sqnr_db must be a finite positive number")
    fmt = NumericFormat(numeric_format)
    ref = np.asarray(ref_tensor, dtype=np.float64)
    if ref.size == 0:
        raise ValueError("ref_tensor must be non-empty")

    block_exps: NDArray[np.float64] | None = None
    if quant_tensor is None:
        quant, block_exps = quantize_dequantize(ref, fmt)
    else:
        quant = np.asarray(quant_tensor, dtype=np.float64)
        if quant.shape != ref.shape:
            raise ValueError(
                f"quant_tensor shape {quant.shape} does not match ref_tensor shape {ref.shape}"
            )

    err = ref - quant
    sig_pow = float(np.sum(ref * ref))
    noise_pow = float(np.sum(err * err))

    sqnr_db: float | None
    if noise_pow == 0.0:
        sqnr_db = float(max_sqnr_db) if sig_pow > 0.0 else None
    elif sig_pow == 0.0:
        sqnr_db = 0.0
    else:
        raw_sqnr = 10.0 * math.log10(sig_pow / noise_pow)
        sqnr_db = float(min(raw_sqnr, max_sqnr_db))

    rel_l2_quant_error = math.sqrt(noise_pow) / math.sqrt(sig_pow) if sig_pow > 0.0 else 0.0

    clip_bound = _format_clip_bound(fmt)
    if clip_bound is not None:
        clip_saturation_frac = float(np.mean(np.abs(ref) > clip_bound))
    else:
        clip_saturation_frac = 0.0

    nonzero_ref = ref != 0.0
    underflow_zero_frac = float(np.mean(quant[nonzero_ref] == 0.0)) if np.any(nonzero_ref) else 0.0

    update_swamping_frac: float | None = None
    if (
        prev_weights is not None
        and updated_weights_quant is not None
        and updated_weights_ref is not None
    ):
        pw = np.asarray(prev_weights, dtype=np.float64)
        uw_q = np.asarray(updated_weights_quant, dtype=np.float64)
        uw_r = np.asarray(updated_weights_ref, dtype=np.float64)
        if not (pw.shape == uw_q.shape == uw_r.shape):
            raise ValueError("prev_weights, updated_weights_quant, and updated_weights_ref must share shape")
        ref_delta = uw_r - pw
        quant_delta = uw_q - pw
        active = ref_delta != 0.0
        update_swamping_frac = float(np.mean(quant_delta[active] == 0.0)) if np.any(active) else 0.0

    block_scale_exp_p50: float | None = None
    block_scale_exp_p99: float | None = None
    if block_exps is not None and block_exps.size > 0:
        p50, p99 = np.percentile(block_exps, [50.0, 99.0])
        block_scale_exp_p50 = float(p50)
        block_scale_exp_p99 = float(p99)

    precision_gap_bpb: float | None = None
    if ref_bpb is not None and quant_bpb is not None:
        precision_gap_bpb = float(quant_bpb - ref_bpb)

    return PrecisionMetricSnapshot(
        run_id=run_id,
        step=step,
        layer_idx=layer_idx,
        tensor_role=tensor_role,
        numeric_format=str(fmt),
        sqnr_db=sqnr_db,
        rel_l2_quant_error=rel_l2_quant_error,
        clip_saturation_frac=clip_saturation_frac,
        underflow_zero_frac=underflow_zero_frac,
        update_swamping_frac=update_swamping_frac,
        block_scale_exp_p50=block_scale_exp_p50,
        block_scale_exp_p99=block_scale_exp_p99,
        precision_gap_bpb=precision_gap_bpb,
    )
