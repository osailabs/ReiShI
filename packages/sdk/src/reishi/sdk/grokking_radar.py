"""20-feature width- and permutation-invariant Grokking Radar weight-space probe.

Implements `weight_spectrum_metrics` from `schemas/analytics/001_telemetry_tables.sql`
and `docs/MODEL1_INTEGRATION_SPEC.md` (Section 4).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

_EPS = 1e-12


class WeightSpectrumSnapshot(BaseModel):
    """Telemetry row matching `weight_spectrum_metrics` columns 1-to-1."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step: int
    layer_idx: int
    component: str
    frobenius_norm: float | None = None
    delta_frob_norm_rel: float | None = None
    delta2_frob_norm: float | None = None
    spectral_norm: float | None = None
    sigma1_to_frob: float | None = None
    stable_rank: float | None = None
    delta_stable_rank: float | None = None
    effective_rank: float | None = None
    sigma1_to_sigma2: float | None = None
    sigma4_to_sigma16: float | None = None
    spectral_entropy: float | None = None
    esd_powerlaw_alpha: float | None = None
    weight_kurtosis: float | None = None
    weight_near_zero_frac: float | None = None
    top_singular_values: list[float] | None = None
    grad_low_freq_energy_ratio: float | None = None
    cos_g_fast_g_slow: float | None = None
    grad_temporal_persistence: float | None = None
    cos_w_g_slow: float | None = None
    cos_w_g_fast: float | None = None
    delta_w_norm: float | None = None
    delta_w_cos_sim: float | None = None
    dist_from_init_ratio: float | None = None
    sam_sharpness_proxy: float | None = None
    hessian_top_eig_proxy: float | None = None
    adjacent_subspace_alignment: float | None = None
    specialization_entropy: float | None = None
    weight_delta_uri: str | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a Parquet/DuckDB-ready dict matching `weight_spectrum_metrics`."""
        row = self.model_dump()
        if row["top_singular_values"] is not None:
            row["top_singular_values"] = json.dumps(row["top_singular_values"])
        return row


@dataclass
class _ModuleState:
    w_init: NDArray[np.float64]
    w_prev: NDArray[np.float64]
    frob_prev: float
    delta_frob_prev: float | None = None
    stable_rank_prev: float | None = None
    delta_w_prev: NDArray[np.float64] | None = None
    grad_prev: NDArray[np.float64] | None = None
    g_slow: NDArray[np.float64] | None = None
    g_fast: NDArray[np.float64] | None = None


def _as_2d_float64(tensor: NDArray[Any]) -> NDArray[np.float64]:
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("weight/gradient tensor must be non-empty")
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim == 2:
        return arr
    return arr.reshape(arr.shape[0], -1)


def _cosine_sim(a: NDArray[np.float64], b: NDArray[np.float64]) -> float | None:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= _EPS or nb <= _EPS:
        return None
    return float(np.sum(a * b) / (na * nb))


def _estimate_esd_powerlaw_alpha(
    singular_values: NDArray[np.float64],
    *,
    min_count: int = 16,
    min_tail: int = 8,
) -> float | None:
    """Clauset-Shalizi-Newman MLE power-law exponent on squared singular values lambda_i = sigma_i^2.

    Uses only singular values, so it is strictly invariant to row/column permutations
    and orthogonal basis transforms.
    """
    eigs = singular_values * singular_values
    eigs = eigs[eigs > _EPS]
    n = int(eigs.size)
    if n < min_count:
        return None

    eigs_asc = np.sort(eigs)
    log_eigs = np.log(eigs_asc)
    # Suffix sums of log(eigs) allow O(n) evaluation of all candidate xmin values
    suffix_log_sum = np.cumsum(log_eigs[::-1])[::-1]

    effective_min_tail = max(2, min(min_tail, n))
    max_start = n - effective_min_tail

    best_ks = math.inf
    best_alpha: float | None = None

    for idx in range(max_start + 1):
        xmin = float(eigs_asc[idx])
        if idx > 0 and xmin == float(eigs_asc[idx - 1]):
            continue
        tail = eigs_asc[idx:]
        tail_n = n - idx
        log_ratio_sum = float(suffix_log_sum[idx]) - tail_n * math.log(xmin)
        if log_ratio_sum <= _EPS:
            continue

        alpha = 1.0 + float(tail_n) / log_ratio_sum
        exponent = alpha - 1.0
        if not math.isfinite(alpha) or exponent <= 0.0:
            continue

        empirical_cdf = np.arange(1, tail_n + 1, dtype=np.float64) / float(tail_n)
        model_cdf = 1.0 - np.power(tail / xmin, -exponent)
        ks_dist = float(np.max(np.abs(empirical_cdf - model_cdf)))
        if ks_dist < best_ks:
            best_ks = ks_dist
            best_alpha = float(alpha)

    return best_alpha


def _excess_kurtosis(arr: NDArray[np.float64]) -> float | None:
    """Compute Fisher excess kurtosis E[(w - mu)^4] / sigma^4 - 3 (0.0 for Gaussian)."""
    flat = arr.ravel()
    if flat.size < 4:
        return None
    centered = flat - float(np.mean(flat))
    var = float(np.mean(centered * centered))
    if var <= _EPS * _EPS:
        return None
    m4 = float(np.mean(centered * centered * centered * centered))
    return float(m4 / (var * var) - 3.0)


def compute_adjacent_subspace_alignment(
    u_next: NDArray[Any],
    v_curr: NDArray[Any],
    k: int = 4,
) -> float:
    """Compute ||U_{l+1, 1:k}^T V_{l, 1:k}||_F / sqrt(k) in [0, 1].

    For k=4, denominator is sqrt(4) = 2, matching GROKKING_RADAR_SPEC.md exactly.
    Inputs `u_next` and `v_curr` contain singular vectors as columns.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    u = np.asarray(u_next, dtype=np.float64)
    v = np.asarray(v_curr, dtype=np.float64)
    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("u_next and v_curr must be 2D matrices with singular vectors as columns")
    if u.shape[0] != v.shape[0]:
        raise ValueError(
            f"subspace ambient dimensions must match: got {u.shape[0]} and {v.shape[0]}"
        )
    k_eff = min(k, u.shape[1], v.shape[1])
    if k_eff < 1:
        raise ValueError("u_next and v_curr must each have at least 1 column")
    proj = u[:, :k_eff].T @ v[:, :k_eff]
    return float(np.linalg.norm(proj, ord="fro") / math.sqrt(float(k_eff)))


def compute_specialization_entropy(
    probs: NDArray[Any],
    *,
    normalize: bool = False,
) -> float:
    """Compute mean Shannon entropy (in nats) of attention head or MoE routing distributions.

    Accepts a 1D distribution or 2D array of shape (n_items, n_choices).
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("probs must be non-empty")
    if np.any(arr < 0.0):
        raise ValueError("probs must be non-negative")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError("probs must be a 1D or 2D array")

    totals = np.sum(arr, axis=-1, keepdims=True)
    if np.any(totals <= _EPS):
        raise ValueError("each distribution in probs must have positive sum")
    p = arr / totals
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, p * np.log(p), 0.0)
    ent = -np.sum(terms, axis=-1)
    if normalize and arr.shape[1] > 1:
        ent = ent / math.log(float(arr.shape[1]))
    mean_ent = float(np.mean(ent))
    return 0.0 if mean_ent == 0.0 else mean_ent


def compress_weight_delta_svd(
    delta_w: NDArray[Any],
    rank: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Compute truncated rank-r SVD of a weight delta matrix and its relative reconstruction error.

    Returns `(u_r, s_r, vt_r, reconstruction_rel_err)`.
    """
    if rank < 1:
        raise ValueError("rank must be >= 1")
    d2d = _as_2d_float64(delta_w)
    u, s, vt = np.linalg.svd(d2d, full_matrices=False)
    r = min(rank, int(s.size))
    u_r = u[:, :r].copy()
    s_r = s[:r].copy()
    vt_r = vt[:r, :].copy()

    denom = float(np.linalg.norm(d2d))
    if denom <= _EPS:
        return u_r, s_r, vt_r, 0.0
    recon = (u_r * s_r) @ vt_r
    rel_err = float(np.linalg.norm(d2d - recon) / denom)
    return u_r, s_r, vt_r, rel_err


class GrokkingRadarTracker:
    """Stateful per-module tracker computing all 20+ Grokking Radar spectral and trajectory metrics."""

    def __init__(
        self,
        *,
        ema_beta_slow: float = 0.98,
        ema_beta_fast: float = 0.50,
        near_zero_threshold: float = 0.01,
        top_k: int = 16,
        min_esd_count: int = 16,
    ) -> None:
        if not (0.0 < ema_beta_fast < ema_beta_slow < 1.0):
            raise ValueError("Expected 0 < ema_beta_fast < ema_beta_slow < 1")
        if near_zero_threshold < 0.0:
            raise ValueError("near_zero_threshold must be non-negative")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if min_esd_count < 2:
            raise ValueError("min_esd_count must be >= 2")

        self.ema_beta_slow = ema_beta_slow
        self.ema_beta_fast = ema_beta_fast
        self.near_zero_threshold = near_zero_threshold
        self.top_k = top_k
        self.min_esd_count = min_esd_count
        self._states: dict[tuple[int, str], _ModuleState] = {}

    def reset(self) -> None:
        """Clear all tracked per-module state."""
        self._states.clear()

    def observe(
        self,
        run_id: str,
        step: int,
        layer_idx: int,
        component: str,
        weight: NDArray[Any],
        grad: NDArray[Any] | None = None,
        *,
        sam_sharpness_proxy: float | None = None,
        hessian_top_eig_proxy: float | None = None,
        adjacent_subspace_alignment: float | None = None,
        specialization_entropy: float | None = None,
        weight_delta_uri: str | None = None,
    ) -> WeightSpectrumSnapshot:
        """Record a weight (and optional gradient) snapshot for `(layer_idx, component)`."""
        w2d = _as_2d_float64(weight)
        s = np.linalg.svd(w2d, compute_uv=False)

        frob = float(np.linalg.norm(s))
        spectral_norm = float(s[0])
        sigma1_to_frob = (spectral_norm / frob) if frob > _EPS else None
        stable_rank = (
            ((frob * frob) / (spectral_norm * spectral_norm)) if spectral_norm > _EPS else None
        )

        eig = s * s
        eig_sum = float(np.sum(eig))
        if eig_sum > _EPS:
            p = eig / eig_sum
            with np.errstate(divide="ignore", invalid="ignore"):
                p_terms = np.where(p > 0.0, p * np.log(p), 0.0)
            spectral_entropy_val = float(-np.sum(p_terms))
            spectral_entropy: float | None = (
                0.0 if spectral_entropy_val == 0.0 else spectral_entropy_val
            )
            effective_rank: float | None = float(math.exp(spectral_entropy_val))
        else:
            spectral_entropy = None
            effective_rank = None

        sigma1_to_sigma2 = (
            float(s[0] / s[1]) if s.size >= 2 and float(s[1]) > _EPS else None
        )
        sigma4_to_sigma16 = (
            float(s[3] / s[15]) if s.size >= 16 and float(s[15]) > _EPS else None
        )
        esd_alpha = _estimate_esd_powerlaw_alpha(s, min_count=self.min_esd_count)
        kurt = _excess_kurtosis(w2d)

        rms = float(np.sqrt(np.mean(w2d * w2d)))
        if rms <= _EPS:
            near_zero_frac = 1.0
        else:
            near_zero_frac = float(np.mean(np.abs(w2d) < (self.near_zero_threshold * rms)))

        top_sv = [float(v) for v in s[: self.top_k]]

        key = (layer_idx, component)
        state = self._states.get(key)

        delta_frob_norm_rel: float | None = None
        delta2_frob_norm: float | None = None
        delta_stable_rank: float | None = None
        delta_w_norm: float | None = None
        delta_w_cos_sim: float | None = None
        dist_from_init_ratio: float | None = None
        delta_frob_curr: float | None = None
        delta_w_curr: NDArray[np.float64] | None = None

        if state is None:
            init_norm = frob
            dist_from_init_ratio = 0.0 if init_norm > _EPS else None
            state = _ModuleState(
                w_init=w2d.copy(),
                w_prev=w2d.copy(),
                frob_prev=frob,
                delta_frob_prev=None,
                stable_rank_prev=stable_rank,
                delta_w_prev=None,
            )
            self._states[key] = state
        else:
            if state.w_prev.shape != w2d.shape:
                raise ValueError(
                    f"Weight shape changed for module {key}: {state.w_prev.shape} -> {w2d.shape}"
                )
            delta_frob_curr = frob - state.frob_prev
            delta_frob_norm_rel = (
                (delta_frob_curr / state.frob_prev) if state.frob_prev > _EPS else None
            )
            if state.delta_frob_prev is not None:
                delta2_frob_norm = delta_frob_curr - state.delta_frob_prev
            if stable_rank is not None and state.stable_rank_prev is not None:
                delta_stable_rank = stable_rank - state.stable_rank_prev

            delta_w_curr = w2d - state.w_prev
            delta_w_norm = float(np.linalg.norm(delta_w_curr))
            if state.delta_w_prev is not None:
                delta_w_cos_sim = _cosine_sim(delta_w_curr, state.delta_w_prev)

            init_norm = float(np.linalg.norm(state.w_init))
            if init_norm > _EPS:
                dist_from_init_ratio = float(np.linalg.norm(w2d - state.w_init) / init_norm)

            state.w_prev = w2d.copy()
            state.frob_prev = frob
            state.delta_frob_prev = delta_frob_curr
            state.stable_rank_prev = stable_rank
            state.delta_w_prev = delta_w_curr

        grad_low_freq_energy_ratio: float | None = None
        cos_g_fast_g_slow: float | None = None
        grad_temporal_persistence: float | None = None
        cos_w_g_slow: float | None = None
        cos_w_g_fast: float | None = None

        if grad is not None:
            g2d = _as_2d_float64(grad)
            if g2d.shape != w2d.shape:
                raise ValueError(
                    f"Gradient shape {g2d.shape} does not match weight shape {w2d.shape}"
                )
            if state.g_slow is None or state.g_fast is None:
                state.g_slow = g2d.copy()
                state.g_fast = g2d.copy()
            else:
                state.g_slow = (
                    self.ema_beta_slow * state.g_slow + (1.0 - self.ema_beta_slow) * g2d
                )
                state.g_fast = (
                    self.ema_beta_fast * state.g_fast + (1.0 - self.ema_beta_fast) * g2d
                )

            g_slow_norm = float(np.linalg.norm(state.g_slow))
            g_fast_norm = float(np.linalg.norm(state.g_fast))
            grad_low_freq_energy_ratio = g_slow_norm / (g_fast_norm + _EPS)
            cos_g_fast_g_slow = _cosine_sim(state.g_fast, state.g_slow)
            if state.grad_prev is not None:
                grad_temporal_persistence = _cosine_sim(g2d, state.grad_prev)
            cos_w_g_slow = _cosine_sim(w2d, state.g_slow)
            cos_w_g_fast = _cosine_sim(w2d, state.g_fast)
            state.grad_prev = g2d.copy()

        return WeightSpectrumSnapshot(
            run_id=run_id,
            step=step,
            layer_idx=layer_idx,
            component=component,
            frobenius_norm=frob,
            delta_frob_norm_rel=delta_frob_norm_rel,
            delta2_frob_norm=delta2_frob_norm,
            spectral_norm=spectral_norm,
            sigma1_to_frob=sigma1_to_frob,
            stable_rank=stable_rank,
            delta_stable_rank=delta_stable_rank,
            effective_rank=effective_rank,
            sigma1_to_sigma2=sigma1_to_sigma2,
            sigma4_to_sigma16=sigma4_to_sigma16,
            spectral_entropy=spectral_entropy,
            esd_powerlaw_alpha=esd_alpha,
            weight_kurtosis=kurt,
            weight_near_zero_frac=near_zero_frac,
            top_singular_values=top_sv,
            grad_low_freq_energy_ratio=grad_low_freq_energy_ratio,
            cos_g_fast_g_slow=cos_g_fast_g_slow,
            grad_temporal_persistence=grad_temporal_persistence,
            cos_w_g_slow=cos_w_g_slow,
            cos_w_g_fast=cos_w_g_fast,
            delta_w_norm=delta_w_norm,
            delta_w_cos_sim=delta_w_cos_sim,
            dist_from_init_ratio=dist_from_init_ratio,
            sam_sharpness_proxy=sam_sharpness_proxy,
            hessian_top_eig_proxy=hessian_top_eig_proxy,
            adjacent_subspace_alignment=adjacent_subspace_alignment,
            specialization_entropy=specialization_entropy,
            weight_delta_uri=weight_delta_uri,
        )
