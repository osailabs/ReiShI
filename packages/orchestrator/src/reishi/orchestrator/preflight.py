"""Pre-Flight Verification Gate & Three-Zone Governance checks.

Implements `docs/RUNNER_SPEC.md` Section 4 with real perturbation-based causality verification,
gradient finiteness/connectivity checks, determinism checks, and muP width-invariance validation.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from reishi.common.config import ReishiConfig
from reishi.common.enums import CodeZone, ExitClassification
from reishi.common.paths import classify_code_zone
from reishi.orchestrator.protocol import PreflightCheckResult, PreflightReport, RunSpec


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def check_three_zone_governance(
    changed_paths: Sequence[str],
    cfg: ReishiConfig,
) -> tuple[CodeZone, list[str]]:
    """Classify candidate diff paths into Zone A, Zone B (replay), or Zone C (hard-blocked)."""
    return classify_code_zone(
        changed_paths,
        cfg.runner.zone_c_immutable_paths,
        cfg.runner.zone_b_replay_paths,
    )


def check_future_token_causality(
    forward_fn: Callable[[NDArray[np.int64]], NDArray[np.float64]],
    *,
    seq_len: int = 16,
    vocab_size: int = 32,
    tol: float = 1e-6,
    seed: int = 0,
) -> PreflightCheckResult:
    """Verify strict autoregressive causality by perturbing future tokens (> t).

    Generates a deterministic token sequence `x`, computes baseline logits of shape
    `(T, V)` or `(B, T, V)`, then perturbs strictly positions `> t` across multiple
    pivot positions `t` and verifies `max(|logits_pert[..., :t+1, :] - logits_base[..., :t+1, :]|) < tol`.
    """
    t0 = time.perf_counter()
    if seq_len < 2:
        return PreflightCheckResult(
            name="future_token_causality",
            passed=False,
            detail=f"seq_len must be >= 2 for causality perturbation test, got {seq_len}.",
            elapsed_ms=_elapsed_ms(t0),
        )
    if vocab_size < 2:
        return PreflightCheckResult(
            name="future_token_causality",
            passed=False,
            detail=f"vocab_size must be >= 2 so perturbations differ, got {vocab_size}.",
            elapsed_ms=_elapsed_ms(t0),
        )

    rng = np.random.default_rng(seed)
    x = rng.integers(0, vocab_size, size=(seq_len,), dtype=np.int64)
    try:
        logits_base = np.asarray(forward_fn(x.copy()), dtype=np.float64)
    except Exception as exc:
        return PreflightCheckResult(
            name="future_token_causality",
            passed=False,
            detail=f"Baseline forward_fn raised {type(exc).__name__}: {exc}",
            elapsed_ms=_elapsed_ms(t0),
        )

    if logits_base.ndim not in (2, 3):
        return PreflightCheckResult(
            name="future_token_causality",
            passed=False,
            detail=(
                f"Expected logits with shape (T, V) or (B, T, V), got {logits_base.shape}."
            ),
            elapsed_ms=_elapsed_ms(t0),
        )
    if logits_base.shape[-2] != seq_len:
        return PreflightCheckResult(
            name="future_token_causality",
            passed=False,
            detail=(
                f"Expected sequence dimension {seq_len} at axis -2, got {logits_base.shape}."
            ),
            elapsed_ms=_elapsed_ms(t0),
        )
    if not np.all(np.isfinite(logits_base)):
        return PreflightCheckResult(
            name="future_token_causality",
            passed=False,
            detail="Baseline logits contain NaN or Inf values.",
            elapsed_ms=_elapsed_ms(t0),
        )

    raw_pivots = [seq_len // 4, seq_len // 2, (3 * seq_len) // 4]
    pivots = sorted({min(max(p, 0), seq_len - 2) for p in raw_pivots})

    worst_diff = 0.0
    worst_pivot = pivots[0]
    for pivot in pivots:
        x_pert = x.copy()
        deltas = rng.integers(1, vocab_size, size=(seq_len - pivot - 1,), dtype=np.int64)
        x_pert[pivot + 1 :] = (x_pert[pivot + 1 :] + deltas) % vocab_size
        try:
            logits_pert = np.asarray(forward_fn(x_pert), dtype=np.float64)
        except Exception as exc:
            return PreflightCheckResult(
                name="future_token_causality",
                passed=False,
                detail=(
                    f"Perturbed forward_fn (pivot={pivot}) raised "
                    f"{type(exc).__name__}: {exc}"
                ),
                elapsed_ms=_elapsed_ms(t0),
            )
        if logits_pert.shape != logits_base.shape:
            return PreflightCheckResult(
                name="future_token_causality",
                passed=False,
                detail=(
                    f"Shape mismatch at pivot={pivot}: "
                    f"{logits_pert.shape} vs {logits_base.shape}."
                ),
                elapsed_ms=_elapsed_ms(t0),
            )
        if not np.all(np.isfinite(logits_pert)):
            return PreflightCheckResult(
                name="future_token_causality",
                passed=False,
                detail=f"Perturbed logits contain NaN or Inf values at pivot={pivot}.",
                elapsed_ms=_elapsed_ms(t0),
            )

        diff = float(np.max(np.abs(logits_pert[..., : pivot + 1, :] - logits_base[..., : pivot + 1, :])))
        if diff > worst_diff:
            worst_diff = diff
            worst_pivot = pivot

    passed = worst_diff < tol
    if passed:
        detail = (
            f"Strict causality passed across pivots {pivots}; "
            f"max_prefix_diff={worst_diff:.3e} < tol={tol:.3e}."
        )
    else:
        detail = (
            f"Future-token leakage detected at pivot={worst_pivot}; "
            f"max_prefix_diff={worst_diff:.3e} >= tol={tol:.3e}."
        )
    return PreflightCheckResult(
        name="future_token_causality",
        passed=passed,
        detail=detail,
        elapsed_ms=_elapsed_ms(t0),
    )


def check_finite_gradients(grads: Mapping[str, NDArray[Any]]) -> PreflightCheckResult:
    """Verify gradients are non-empty, finite (no NaN/Inf), and not all-zero."""
    t0 = time.perf_counter()
    if not grads:
        return PreflightCheckResult(
            name="finite_gradients",
            passed=False,
            detail="Gradient tree is empty.",
            elapsed_ms=_elapsed_ms(t0),
        )

    bad_nonfinite: list[str] = []
    global_max_abs = 0.0
    total_elements = 0

    for name, raw_arr in grads.items():
        arr = np.asarray(raw_arr, dtype=np.float64)
        if arr.size == 0:
            continue
        total_elements += int(arr.size)
        if not np.all(np.isfinite(arr)):
            bad_nonfinite.append(name)
            continue
        local_max = float(np.max(np.abs(arr)))
        if local_max > global_max_abs:
            global_max_abs = local_max

    if bad_nonfinite:
        return PreflightCheckResult(
            name="finite_gradients",
            passed=False,
            detail=f"Non-finite (NaN/Inf) gradients detected in: {', '.join(bad_nonfinite)}.",
            elapsed_ms=_elapsed_ms(t0),
        )
    if total_elements == 0 or global_max_abs == 0.0:
        return PreflightCheckResult(
            name="finite_gradients",
            passed=False,
            detail="Disconnected gradient tree: all gradient entries are identically zero.",
            elapsed_ms=_elapsed_ms(t0),
        )

    return PreflightCheckResult(
        name="finite_gradients",
        passed=True,
        detail=(
            f"All {len(grads)} gradient tensors ({total_elements} elements) are finite "
            f"with max_abs={global_max_abs:.3e}."
        ),
        elapsed_ms=_elapsed_ms(t0),
    )


def check_determinism(
    step_fn: Callable[[], NDArray[Any]],
    *,
    tol: float = 1e-6,
) -> PreflightCheckResult:
    """Execute two identical microsteps and verify outputs agree within `tol`."""
    t0 = time.perf_counter()
    try:
        out_a = np.asarray(step_fn(), dtype=np.float64)
        out_b = np.asarray(step_fn(), dtype=np.float64)
    except Exception as exc:
        return PreflightCheckResult(
            name="determinism",
            passed=False,
            detail=f"Determinism step_fn raised {type(exc).__name__}: {exc}",
            elapsed_ms=_elapsed_ms(t0),
        )

    if out_a.shape != out_b.shape:
        return PreflightCheckResult(
            name="determinism",
            passed=False,
            detail=f"Shape mismatch between repeated microsteps: {out_a.shape} vs {out_b.shape}.",
            elapsed_ms=_elapsed_ms(t0),
        )
    if not (np.all(np.isfinite(out_a)) and np.all(np.isfinite(out_b))):
        return PreflightCheckResult(
            name="determinism",
            passed=False,
            detail="Non-finite outputs detected during determinism check.",
            elapsed_ms=_elapsed_ms(t0),
        )
    if out_a.size == 0:
        return PreflightCheckResult(
            name="determinism",
            passed=True,
            detail="Empty output arrays matched exactly.",
            elapsed_ms=_elapsed_ms(t0),
        )

    max_diff = float(np.max(np.abs(out_a - out_b)))
    passed = max_diff <= tol
    detail = (
        f"Determinism {'passed' if passed else 'failed'}: "
        f"max_abs_diff={max_diff:.3e} {'<=' if passed else '>'} tol={tol:.3e}."
    )
    return PreflightCheckResult(
        name="determinism",
        passed=passed,
        detail=detail,
        elapsed_ms=_elapsed_ms(t0),
    )


def check_mup_width_invariance(
    activation_rms_by_width: Mapping[int, float],
    *,
    max_rel_drift: float = 0.25,
) -> PreflightCheckResult:
    """Verify activation/update RMS stays bounded across model widths (e.g., w vs 2w vs 4w)."""
    t0 = time.perf_counter()
    if len(activation_rms_by_width) < 2:
        return PreflightCheckResult(
            name="mup_width_invariance",
            passed=False,
            detail="Need at least 2 width measurements for muP width-invariance check.",
            elapsed_ms=_elapsed_ms(t0),
        )

    ordered = sorted(activation_rms_by_width.items(), key=lambda kv: kv[0])
    for width, rms in ordered:
        if width <= 0 or not np.isfinite(rms) or rms <= 0.0:
            return PreflightCheckResult(
                name="mup_width_invariance",
                passed=False,
                detail=f"Invalid muP measurement: width={width}, rms={rms}.",
                elapsed_ms=_elapsed_ms(t0),
            )

    ref_width, ref_rms = ordered[0]
    worst_drift = 0.0
    worst_width = ref_width
    for width, rms in ordered[1:]:
        drift = abs(rms - ref_rms) / ref_rms
        if drift > worst_drift:
            worst_drift = drift
            worst_width = width

    passed = worst_drift <= max_rel_drift
    detail = (
        f"muP width invariance {'passed' if passed else 'failed'} vs ref width={ref_width} "
        f"(rms={ref_rms:.4f}): max_rel_drift={worst_drift:.3f} at width={worst_width} "
        f"({'<=' if passed else '>'} {max_rel_drift:.3f})."
    )
    return PreflightCheckResult(
        name="mup_width_invariance",
        passed=passed,
        detail=detail,
        elapsed_ms=_elapsed_ms(t0),
    )


def _run_subprocess_check(
    name: str,
    cmd: Sequence[str],
    spec: RunSpec,
    timeout_sec: float,
) -> PreflightCheckResult:
    t0 = time.perf_counter()
    if timeout_sec <= 0.0:
        return PreflightCheckResult(
            name=name,
            passed=False,
            detail="Pre-flight timeout budget exhausted before running check.",
            elapsed_ms=_elapsed_ms(t0),
        )

    env = os.environ.copy()
    env.update(spec.env)
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(spec.working_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PreflightCheckResult(
            name=name,
            passed=False,
            detail=f"Command timed out after {timeout_sec:.1f}s: {' '.join(cmd)}",
            elapsed_ms=_elapsed_ms(t0),
        )
    except OSError as exc:
        return PreflightCheckResult(
            name=name,
            passed=False,
            detail=f"Failed to execute check command: {exc}",
            elapsed_ms=_elapsed_ms(t0),
        )

    if proc.returncode == 0:
        return PreflightCheckResult(
            name=name,
            passed=True,
            detail=f"Command exited 0: {' '.join(cmd)}",
            elapsed_ms=_elapsed_ms(t0),
        )

    tail = (proc.stderr or proc.stdout or "").strip()
    if len(tail) > 400:
        tail = tail[-400:]
    return PreflightCheckResult(
        name=name,
        passed=False,
        detail=f"Command exited {proc.returncode}: {tail or 'no output'}",
        elapsed_ms=_elapsed_ms(t0),
    )


def run_preflight_gate(
    spec: RunSpec,
    cfg: ReishiConfig,
    *,
    command_checks: Sequence[tuple[str, list[str]]] = (),
    forward_fn: Callable[[NDArray[np.int64]], NDArray[np.float64]] | None = None,
    grads: Mapping[str, NDArray[Any]] | None = None,
    determinism_fn: Callable[[], NDArray[Any]] | None = None,
    mup_rms: Mapping[int, float] | None = None,
    timeout_sec: int = 60,
) -> PreflightReport:
    """Execute the full Pre-Flight Gate, short-circuiting immediately on Zone C hits."""
    gate_start = time.perf_counter()
    deadline = gate_start + float(timeout_sec)
    checks: list[PreflightCheckResult] = []

    # 1. Three-Zone Governance Guard (ALWAYS runs first; Zone C short-circuits immediately)
    z_start = time.perf_counter()
    code_zone, zone_hits = check_three_zone_governance(spec.changed_paths, cfg)
    if code_zone == CodeZone.ZONE_C_BLOCKED:
        checks.append(
            PreflightCheckResult(
                name="three_zone_governance",
                passed=False,
                detail=f"Zone C immutable paths blocked: {', '.join(zone_hits)}",
                elapsed_ms=_elapsed_ms(z_start),
            )
        )
        return PreflightReport(
            passed=False,
            code_zone=CodeZone.ZONE_C_BLOCKED,
            blocked_paths=zone_hits,
            exit_classification=ExitClassification.PROTECTED_PATH_BLOCKED,
            checks=checks,
            total_elapsed_ms=_elapsed_ms(gate_start),
        )

    zone_detail = (
        f"Zone B replay paths matched (route to zone_b_replay): {', '.join(zone_hits)}"
        if code_zone == CodeZone.ZONE_B
        else "All changed paths reside in Zone A."
    )
    checks.append(
        PreflightCheckResult(
            name="three_zone_governance",
            passed=True,
            detail=zone_detail,
            elapsed_ms=_elapsed_ms(z_start),
        )
    )

    # 2. Subprocess static / repo checks with shared timeout deadline
    for name, cmd in command_checks:
        remaining = deadline - time.perf_counter()
        checks.append(_run_subprocess_check(name, cmd, spec, remaining))

    # 3. Optional mathematical invariants
    if forward_fn is not None:
        checks.append(check_future_token_causality(forward_fn))
    if grads is not None:
        checks.append(check_finite_gradients(grads))
    if determinism_fn is not None:
        checks.append(check_determinism(determinism_fn))
    if mup_rms is not None:
        checks.append(check_mup_width_invariance(mup_rms))

    passed = all(c.passed for c in checks)
    return PreflightReport(
        passed=passed,
        code_zone=code_zone,
        blocked_paths=[],
        exit_classification=None if passed else ExitClassification.PREFLIGHT_REJECTED,
        checks=checks,
        total_elapsed_ms=_elapsed_ms(gate_start),
    )
