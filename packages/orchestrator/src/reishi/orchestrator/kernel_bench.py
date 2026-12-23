"""T0_kernel_bench harness: FP64 numerical equivalence, roofline timing & sanitizer checks."""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from reishi.storage.parquet_sink import ParquetTelemetryWriter

KernelBackend = Literal[
    "cuda",
    "triton",
    "pallas",
    "tt_metal",
    "cute",
    "cutlass",
    "torch_compile",
    "numpy_ref",
]


class KernelBenchResult(BaseModel):
    """Result packet matching every column of `kernel_benchmarks` 1-to-1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Exact `kernel_benchmarks` Parquet/SQL columns (24 columns)
    run_id: str
    ts: datetime
    kernel_name: str
    backend: KernelBackend
    hardware_sku: str
    shape_signature: str
    fwd_latency_us: float | None = None
    bwd_latency_us: float | None = None
    baseline_latency_us: float | None = None
    speedup_vs_baseline: float | None = None
    achieved_tflops: float | None = None
    achieved_hbm_gbps: float | None = None
    roofline_pct: float | None = None
    occupancy_pct: float | None = None
    register_spills: int = 0
    vram_delta_mb: float | None = None
    fwd_max_abs_err: float | None = None
    fwd_rel_l2_err: float | None = None
    fwd_cos_sim: float | None = None
    bwd_max_abs_err: float | None = None
    bwd_rel_l2_err: float | None = None
    bwd_cos_sim: float | None = None
    sanitizer_passed: bool
    equiv_passed: bool

    # Additional harness diagnostics (excluded from `to_telemetry_row()`)
    passed: bool
    sanitizer_checked: bool = False
    sanitizer_output: str | None = None
    failure_reasons: list[str] = Field(default_factory=list)

    def to_telemetry_row(self) -> dict[str, Any]:
        """Return a dict strictly matching `TELEMETRY_TABLE_SCHEMAS['kernel_benchmarks']`."""
        return {
            "run_id": self.run_id,
            "ts": self.ts,
            "kernel_name": self.kernel_name,
            "backend": self.backend,
            "hardware_sku": self.hardware_sku,
            "shape_signature": self.shape_signature,
            "fwd_latency_us": self.fwd_latency_us,
            "bwd_latency_us": self.bwd_latency_us,
            "baseline_latency_us": self.baseline_latency_us,
            "speedup_vs_baseline": self.speedup_vs_baseline,
            "achieved_tflops": self.achieved_tflops,
            "achieved_hbm_gbps": self.achieved_hbm_gbps,
            "roofline_pct": self.roofline_pct,
            "occupancy_pct": self.occupancy_pct,
            "register_spills": self.register_spills,
            "vram_delta_mb": self.vram_delta_mb,
            "fwd_max_abs_err": self.fwd_max_abs_err,
            "fwd_rel_l2_err": self.fwd_rel_l2_err,
            "fwd_cos_sim": self.fwd_cos_sim,
            "bwd_max_abs_err": self.bwd_max_abs_err,
            "bwd_rel_l2_err": self.bwd_rel_l2_err,
            "bwd_cos_sim": self.bwd_cos_sim,
            "sanitizer_passed": self.sanitizer_passed,
            "equiv_passed": self.equiv_passed,
        }


def _to_flat_float64(value: Any) -> NDArray[np.float64]:
    """Convert an array-like object (including nested tuples/lists or detached tensors) to float64."""
    if isinstance(value, (tuple, list)):
        if not value:
            return np.zeros((0,), dtype=np.float64)
        parts = [_to_flat_float64(item) for item in value]
        return np.concatenate(parts, axis=0)
    if isinstance(value, dict):
        parts = [_to_flat_float64(value[k]) for k in sorted(value.keys())]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float64)
    # Support PyTorch tensors lazily without importing torch.
    detach = getattr(value, "detach", None)
    if callable(detach):
        arr = detach().cpu().numpy()
        return np.asarray(arr, dtype=np.float64).reshape(-1)
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _unpack_fwd_bwd(result: Any) -> tuple[Any, Any | None]:
    if isinstance(result, tuple) and len(result) == 2:
        return result[0], result[1]
    return result, None


def _compare_float64_parity(
    label: str,
    reference: Any,
    candidate: Any,
    *,
    max_abs_tol: float,
    rel_l2_tol: float,
    min_cos_sim: float,
) -> tuple[float | None, float | None, float | None, list[str]]:
    """Compute float64 max-abs error, relative L2 error, and cosine similarity."""
    failures: list[str] = []
    ref = _to_flat_float64(reference)
    cand = _to_flat_float64(candidate)

    if ref.shape != cand.shape:
        failures.append(f"{label} shape mismatch: ref={ref.shape} vs cand={cand.shape}")
        return None, None, None, failures

    if not np.all(np.isfinite(ref)):
        failures.append(f"{label} reference output contains non-finite values (NaN/Inf)")
        return None, None, None, failures
    if not np.all(np.isfinite(cand)):
        failures.append(f"{label} candidate output contains non-finite values (NaN/Inf)")
        return None, None, None, failures

    if ref.size == 0:
        return 0.0, 0.0, 1.0, failures

    diff = cand - ref
    max_abs_err = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref))
    cand_norm = float(np.linalg.norm(cand))
    diff_norm = float(np.linalg.norm(diff))

    if ref_norm == 0.0 and cand_norm == 0.0:
        rel_l2_err = 0.0
        cos_sim = 1.0
    elif ref_norm == 0.0 or cand_norm == 0.0:
        rel_l2_err = 1.0 if ref_norm == 0.0 else diff_norm / ref_norm
        cos_sim = 0.0
    else:
        rel_l2_err = diff_norm / ref_norm
        raw_cos = float(np.dot(ref, cand) / (ref_norm * cand_norm))
        cos_sim = max(-1.0, min(1.0, raw_cos))

    if max_abs_err > max_abs_tol:
        failures.append(f"{label} max_abs_err {max_abs_err:.3e} > tol {max_abs_tol:.3e}")
    if rel_l2_err > rel_l2_tol:
        failures.append(f"{label} rel_l2_err {rel_l2_err:.3e} > tol {rel_l2_tol:.3e}")
    if cos_sim < min_cos_sim:
        failures.append(f"{label} cos_sim {cos_sim:.6f} < min_cos_sim {min_cos_sim:.6f}")

    return max_abs_err, rel_l2_err, cos_sim, failures


def run_kernel_benchmark(
    *,
    run_id: str,
    kernel_name: str,
    backend: KernelBackend,
    hardware_sku: str,
    shape_signature: str,
    reference_fn: Callable[..., Any],
    candidate_fn: Callable[..., Any],
    inputs: Sequence[Any],
    dtype: str = "float32",
    flops_per_call: float = 0.0,
    bytes_moved_per_call: float = 0.0,
    peak_tflops: float = 0.0,
    peak_hbm_gbps: float = 0.0,
    warmup_iters: int = 2,
    bench_iters: int = 10,
    max_abs_tol: float = 1e-3,
    rel_l2_tol: float = 1e-2,
    min_cos_sim: float = 0.999,
    sanitizer_cmd: list[str] | None = None,
    sanitizer_timeout_sec: int = 30,
    register_spills: int = 0,
    occupancy_pct: float | None = None,
    vram_delta_mb: float | None = None,
    telemetry_writer: ParquetTelemetryWriter | None = None,
) -> KernelBenchResult:
    """Execute numerical equivalence, performance/roofline timing, and optional sanitizer checks."""
    if warmup_iters < 0:
        raise ValueError("warmup_iters must be >= 0")
    if bench_iters <= 0:
        raise ValueError("bench_iters must be > 0")
    if flops_per_call < 0.0 or bytes_moved_per_call < 0.0:
        raise ValueError("flops_per_call and bytes_moved_per_call must be non-negative")
    if peak_tflops < 0.0 or peak_hbm_gbps < 0.0:
        raise ValueError("peak_tflops and peak_hbm_gbps must be non-negative")

    effective_sig = shape_signature
    if dtype and f"dtype={dtype}" not in shape_signature:
        effective_sig = f"{shape_signature},dtype={dtype}" if shape_signature else f"dtype={dtype}"

    args = tuple(inputs)
    failure_reasons: list[str] = []

    # 1. Numerical equivalence vs reference oracle (float64)
    ref_fwd, ref_bwd = _unpack_fwd_bwd(reference_fn(*args))
    cand_fwd, cand_bwd = _unpack_fwd_bwd(candidate_fn(*args))

    fwd_max_abs, fwd_rel_l2, fwd_cos, fwd_failures = _compare_float64_parity(
        "fwd",
        ref_fwd,
        cand_fwd,
        max_abs_tol=max_abs_tol,
        rel_l2_tol=rel_l2_tol,
        min_cos_sim=min_cos_sim,
    )
    failure_reasons.extend(fwd_failures)

    bwd_max_abs: float | None = None
    bwd_rel_l2: float | None = None
    bwd_cos: float | None = None
    if ref_bwd is not None or cand_bwd is not None:
        if ref_bwd is None or cand_bwd is None:
            failure_reasons.append("bwd presence mismatch between reference and candidate")
        else:
            bwd_max_abs, bwd_rel_l2, bwd_cos, bwd_failures = _compare_float64_parity(
                "bwd",
                ref_bwd,
                cand_bwd,
                max_abs_tol=max_abs_tol,
                rel_l2_tol=rel_l2_tol,
                min_cos_sim=min_cos_sim,
            )
            failure_reasons.extend(bwd_failures)

    equiv_passed = len(failure_reasons) == 0

    # 2. Warmup + perf_counter_ns timing
    for _ in range(warmup_iters):
        reference_fn(*args)
        candidate_fn(*args)

    t0_ref = time.perf_counter_ns()
    for _ in range(bench_iters):
        reference_fn(*args)
    ref_total_ns = max(time.perf_counter_ns() - t0_ref, 1)

    t0_cand = time.perf_counter_ns()
    for _ in range(bench_iters):
        candidate_fn(*args)
    cand_total_ns = max(time.perf_counter_ns() - t0_cand, 1)

    baseline_latency_us = ref_total_ns / (bench_iters * 1000.0)
    fwd_latency_us = cand_total_ns / (bench_iters * 1000.0)
    # candidate_fn returns (fwd, bwd) in one combined call, so leave bwd_latency_us unset
    # to avoid double-counting combined latency as separate forward and backward timings.
    bwd_latency_us = None
    speedup_vs_baseline = baseline_latency_us / fwd_latency_us if fwd_latency_us > 0.0 else None

    elapsed_sec = fwd_latency_us * 1e-6
    achieved_tflops = (
        (flops_per_call / elapsed_sec) / 1e12
        if flops_per_call > 0.0 and elapsed_sec > 0.0
        else None
    )
    achieved_hbm_gbps = (
        (bytes_moved_per_call / elapsed_sec) / 1e9
        if bytes_moved_per_call > 0.0 and elapsed_sec > 0.0
        else None
    )

    ceilings: list[float] = []
    if achieved_tflops is not None and peak_tflops > 0.0:
        ceilings.append((achieved_tflops / peak_tflops) * 100.0)
    if achieved_hbm_gbps is not None and peak_hbm_gbps > 0.0:
        ceilings.append((achieved_hbm_gbps / peak_hbm_gbps) * 100.0)
    roofline_pct = max(ceilings) if ceilings else None
    if roofline_pct is not None and not math.isfinite(roofline_pct):
        roofline_pct = None

    # 3. Optional compute-sanitizer subprocess check
    sanitizer_checked = False
    sanitizer_passed = True
    sanitizer_output: str | None = None
    if sanitizer_cmd is not None:
        sanitizer_checked = True
        try:
            proc = subprocess.run(
                sanitizer_cmd,
                timeout=sanitizer_timeout_sec,
                capture_output=True,
                text=True,
                check=False,
            )
            sanitizer_output = (proc.stdout + "\n" + proc.stderr).strip()
            sanitizer_passed = proc.returncode == 0
            if not sanitizer_passed:
                failure_reasons.append(
                    f"compute-sanitizer failed with exit code {proc.returncode}"
                )
        except subprocess.TimeoutExpired:
            sanitizer_passed = False
            sanitizer_output = f"Timed out after {sanitizer_timeout_sec}s"
            failure_reasons.append(f"compute-sanitizer timed out after {sanitizer_timeout_sec}s")
        except OSError as exc:
            sanitizer_passed = False
            sanitizer_output = str(exc)
            failure_reasons.append(f"compute-sanitizer execution error: {exc}")

    passed = equiv_passed and sanitizer_passed
    result = KernelBenchResult(
        run_id=run_id,
        ts=datetime.now(UTC),
        kernel_name=kernel_name,
        backend=backend,
        hardware_sku=hardware_sku,
        shape_signature=effective_sig,
        fwd_latency_us=fwd_latency_us,
        bwd_latency_us=bwd_latency_us,
        baseline_latency_us=baseline_latency_us,
        speedup_vs_baseline=speedup_vs_baseline,
        achieved_tflops=achieved_tflops,
        achieved_hbm_gbps=achieved_hbm_gbps,
        roofline_pct=roofline_pct,
        occupancy_pct=occupancy_pct,
        register_spills=register_spills,
        vram_delta_mb=vram_delta_mb,
        fwd_max_abs_err=fwd_max_abs,
        fwd_rel_l2_err=fwd_rel_l2,
        fwd_cos_sim=fwd_cos,
        bwd_max_abs_err=bwd_max_abs,
        bwd_rel_l2_err=bwd_rel_l2,
        bwd_cos_sim=bwd_cos,
        sanitizer_passed=sanitizer_passed,
        equiv_passed=equiv_passed,
        passed=passed,
        sanitizer_checked=sanitizer_checked,
        sanitizer_output=sanitizer_output,
        failure_reasons=failure_reasons,
    )

    if telemetry_writer is not None:
        telemetry_writer.write_row("kernel_benchmarks", result.to_telemetry_row())
        telemetry_writer.flush_table("kernel_benchmarks")

    return result


__all__ = [
    "KernelBackend",
    "KernelBenchResult",
    "run_kernel_benchmark",
]
