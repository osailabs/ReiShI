"""Archive-as-Baseline power-law frontier fitting and scaling decision engine.

Implements `docs/FLOP_AND_MULTIPLIER_SPEC.md` and the `evaluate_scaling_decision` schema
defined in `docs/MCP_SPEC.md`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    HardwareValidityFlag,
    MultiplierTrend,
    RunTier,
)
from reishi.common.flops import (
    MultiplierEstimate,
    PowerLawFrontier,
    bayesian_shrunk_variance,
    classify_multiplier_trend,
    compute_multiplier_with_ci,
    should_prune_in_flight,
)

ScalingRecommendation = Literal[
    "kill",
    "continue",
    "extend_in_flight",
    "fork_wsd_cooldown",
    "scale_next_tier",
    "confirm_seed",
    "rebenchmark_clean_hw",
    "promote",
]

_SLOW_WARMUP_AXES: frozenset[str] = frozenset(
    {
        ExperimentAxis.OPTIMIZER_SCHEDULE.value,
        ExperimentAxis.ARCHITECTURE.value,
        ExperimentAxis.WEIGHT_SPACE.value,
    }
)

_SYSTEMS_WALLCLOCK_AXES: frozenset[str] = frozenset(
    {
        ExperimentAxis.KERNELS.value,
        ExperimentAxis.SYSTEMS_DISTRIBUTED.value,
    }
)


class MultiplierCI(BaseModel):
    """Point estimate and confidence interval for a compute multiplier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    point: float
    ci_low: float
    ci_high: float


class ScalingDecision(BaseModel):
    """Decision packet matching `docs/MCP_SPEC.md` `evaluate_scaling_decision`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recommendation: ScalingRecommendation
    confidence: float = Field(ge=0.0, le=1.0)
    within_grace_period: bool
    frontier_delta_slope: float
    hardware_validity_flag: HardwareValidityFlag
    m_flop: MultiplierCI
    m_wallclock: MultiplierCI
    m_dollar: MultiplierCI
    multiplier_trend: MultiplierTrend
    in_ambiguity_band: bool
    baseline_fairness_ok: bool
    rationale: str


def _fit_given_e(
    log_c: np.ndarray,
    c: np.ndarray,
    l_obs: np.ndarray,
    e: float,
) -> tuple[float, float, float] | None:
    """Solve closed-form log-space OLS for (A, alpha) at fixed E and return BPB-space SSE."""
    residual_l = l_obs - e
    if np.any(residual_l <= 0.0):
        return None
    y = np.log(residual_l)
    x_mean = float(np.mean(log_c))
    y_mean = float(np.mean(y))
    denom = float(np.sum((log_c - x_mean) ** 2))
    if denom <= 0.0:
        return None
    slope = float(np.sum((log_c - x_mean) * (y - y_mean))) / denom
    alpha = -slope
    if not math.isfinite(alpha) or alpha <= 0.0:
        return None
    intercept = y_mean - slope * x_mean
    scale_a = math.exp(intercept)
    if not math.isfinite(scale_a) or scale_a <= 0.0:
        return None
    pred = e + scale_a * np.power(c, -alpha)
    sse = float(np.sum((pred - l_obs) ** 2))
    if not math.isfinite(sse):
        return None
    return (scale_a, alpha, sse)


def fit_power_law_frontier(
    computes: Sequence[float],
    bpbs: Sequence[float],
    *,
    irreducible_e: float | None = None,
) -> PowerLawFrontier:
    """Fit `L(C) = E + A * C^(-alpha)` minimizing squared BPB residual via profile OLS."""
    if len(computes) != len(bpbs):
        raise ValueError("computes and bpbs must have equal length.")
    min_pts = 2 if irreducible_e is not None else 3
    if len(computes) < min_pts:
        raise ValueError(f"Need at least {min_pts} points to fit a power-law frontier.")

    c = np.asarray(computes, dtype=np.float64)
    l_obs = np.asarray(bpbs, dtype=np.float64)
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(l_obs))):
        raise ValueError("computes and bpbs must be finite.")
    if np.any(c <= 0.0) or np.any(l_obs <= 0.0):
        raise ValueError("computes and bpbs must be strictly positive.")
    log_c = np.log(c)
    if float(np.ptp(log_c)) <= 0.0:
        raise ValueError("computes must span at least two distinct values.")

    if irreducible_e is not None:
        if irreducible_e < 0.0 or irreducible_e >= float(np.min(l_obs)):
            raise ValueError("irreducible_e must lie in [0, min(bpbs)).")
        fit = _fit_given_e(log_c, c, l_obs, irreducible_e)
        if fit is None:
            raise ValueError("Could not fit a valid decreasing power-law frontier.")
        return PowerLawFrontier(irreducible_e=irreducible_e, scale_a=fit[0], alpha=fit[1])

    min_l = float(np.min(l_obs))
    linear_grid = np.linspace(0.0, 0.99 * min_l, num=250)
    near_floor_grid = min_l - np.geomspace(1e-6 * min_l, 0.1 * min_l, num=80)
    grid = np.unique(np.concatenate([linear_grid, near_floor_grid]))
    grid = grid[(grid >= 0.0) & (grid < min_l)]

    best_idx = -1
    best_e = 0.0
    best_fit: tuple[float, float, float] | None = None
    for idx, e_val in enumerate(grid):
        cand = _fit_given_e(log_c, c, l_obs, float(e_val))
        if cand is None:
            continue
        if best_fit is None or cand[2] < best_fit[2]:
            best_fit = cand
            best_e = float(e_val)
            best_idx = idx

    if best_fit is None:
        raise ValueError("Could not fit a valid decreasing power-law frontier to the data.")

    # Golden-section refinement around the best grid point for sub-1e-6 accuracy
    lo = float(grid[max(best_idx - 1, 0)])
    hi = float(grid[min(best_idx + 1, len(grid) - 1)])
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0

    def _sse(e_val: float) -> float:
        res = _fit_given_e(log_c, c, l_obs, e_val)
        return res[2] if res is not None else float("inf")

    for _ in range(48):
        if hi - lo < 1e-11:
            break
        m1 = hi - inv_phi * (hi - lo)
        m2 = lo + inv_phi * (hi - lo)
        if _sse(m1) <= _sse(m2):
            hi = m2
        else:
            lo = m1

    refined_e = 0.5 * (lo + hi)
    refined = _fit_given_e(log_c, c, l_obs, refined_e)
    if refined is not None and refined[2] <= best_fit[2]:
        best_e = refined_e
        best_fit = refined

    return PowerLawFrontier(irreducible_e=best_e, scale_a=best_fit[0], alpha=best_fit[1])


def _to_multiplier_ci(est: MultiplierEstimate) -> MultiplierCI:
    return MultiplierCI(point=est.point, ci_low=est.ci_low, ci_high=est.ci_high)


def _z_to_confidence(z_score: float, *, penalized: bool = False) -> float:
    base = 0.5 * (1.0 + math.erf(abs(z_score) / math.sqrt(2.0)))
    if penalized:
        base = min(base, 0.72)
    return min(max(base, 0.5), 0.999)


def evaluate_scaling_decision(
    flop_frontier: PowerLawFrontier,
    candidate_bpb: float,
    candidate_flops: float,
    bpb_stderr: float,
    *,
    wallclock_frontier: PowerLawFrontier | None = None,
    candidate_wallclock_hours: float | None = None,
    dollar_frontier: PowerLawFrontier | None = None,
    candidate_cost_usd: float | None = None,
    candidate_sku: str = "default",
    baseline_sku: str = "default",
    hardware_validity_flag: HardwareValidityFlag = HardwareValidityFlag.CLEAN,
    is_complete: bool = True,
    progress_frac: float = 1.0,
    axis: ExperimentAxis | str = ExperimentAxis.ARCHITECTURE,
    tier: RunTier = RunTier.T1_PROXY,
    frontier_delta_slope: float = 0.0,
    frontier_z_score: float | None = None,
    n_historical_runs: int = 10,
    prior_bpb_var: float | None = None,
    z_kill: float = 2.0,
    z_critical: float = 1.96,
    baseline_fairness_ok: bool = True,
    historical_compute_scales: Sequence[float] = (),
    historical_multipliers: Sequence[float] = (),
    cfg: ReishiConfig | None = None,
) -> ScalingDecision:
    """Compute Archive-as-Baseline multipliers and return a governance-aware scaling decision."""
    if bpb_stderr < 0.0:
        raise ValueError("bpb_stderr must be non-negative.")

    min_hist_runs = cfg.scaling.bootstrap_min_historical_runs if cfg is not None else 10
    default_grace = cfg.scaling.default_prune_grace_period_pct if cfg is not None else 0.15
    slow_grace = cfg.scaling.slow_warmup_axes_grace_period_pct if cfg is not None else 0.25

    sample_var = bpb_stderr * bpb_stderr
    if n_historical_runs < min_hist_runs:
        prior_var = prior_bpb_var if prior_bpb_var is not None else max(sample_var * 2.0, 1e-6)
        effective_stderr = math.sqrt(
            bayesian_shrunk_variance(sample_var, n_historical_runs, prior_var)
        )
    else:
        effective_stderr = bpb_stderr

    m_flop_est = compute_multiplier_with_ci(
        flop_frontier,
        candidate_bpb,
        candidate_flops,
        effective_stderr,
        z_critical=z_critical,
    )

    if (
        wallclock_frontier is not None
        and candidate_wallclock_hours is not None
        and candidate_wallclock_hours > 0.0
    ):
        m_wall_est = compute_multiplier_with_ci(
            wallclock_frontier,
            candidate_bpb,
            candidate_wallclock_hours,
            effective_stderr,
            z_critical=z_critical,
        )
    else:
        m_wall_est = m_flop_est

    if (
        dollar_frontier is not None
        and candidate_cost_usd is not None
        and candidate_cost_usd > 0.0
    ):
        m_dollar_est = compute_multiplier_with_ci(
            dollar_frontier,
            candidate_bpb,
            candidate_cost_usd,
            effective_stderr,
            z_critical=z_critical,
        )
    else:
        m_dollar_est = m_wall_est

    sku_mismatch = candidate_sku != baseline_sku
    if historical_compute_scales and historical_multipliers:
        trend = classify_multiplier_trend(
            list(historical_compute_scales), list(historical_multipliers)
        )
    else:
        trend = MultiplierTrend.SINGLE_POINT

    axis_str = axis.value if isinstance(axis, ExperimentAxis) else str(axis)
    grace_pct = slow_grace if axis_str in _SLOW_WARMUP_AXES else default_grace
    within_grace = (not is_complete) and (progress_frac < grace_pct)

    baseline_bpb = flop_frontier.predict_bpb(candidate_flops)
    z_score = (
        frontier_z_score
        if frontier_z_score is not None
        else (candidate_bpb - baseline_bpb) / max(effective_stderr, 1e-12)
    )

    in_ambiguity = m_flop_est.in_ambiguity_band
    sku_note = (
        f" Wallclock multiplier is hardware-confounded across mismatched SKUs "
        f"({candidate_sku} vs {baseline_sku})."
        if sku_mismatch
        else ""
    )

    recommendation: ScalingRecommendation
    penalized = False

    if hardware_validity_flag != HardwareValidityFlag.CLEAN:
        recommendation = "rebenchmark_clean_hw"
        penalized = True
        rationale = (
            f"Hardware validity flag is '{hardware_validity_flag.value}'; refusing to refute "
            f"algorithmic M_FLOP={m_flop_est.point:.2f}x on a degraded slice. "
            f"Re-benchmark throughput on a clean slice.{sku_note}"
        )
    elif not is_complete:
        if within_grace:
            recommendation = "continue"
            penalized = True
            rationale = (
                f"Protected inside grace period ({progress_frac:.0%} < {grace_pct:.0%} "
                f"for axis '{axis_str}'); z={z_score:.2f}, M_FLOP={m_flop_est.point:.2f}x.{sku_note}"
            )
        elif should_prune_in_flight(
            progress_frac, grace_pct, z_score, frontier_delta_slope, z_kill=z_kill
        ):
            recommendation = "kill"
            rationale = (
                f"Past grace period ({progress_frac:.0%} >= {grace_pct:.0%}), z={z_score:.2f} "
                f"> z_kill={z_kill:.2f}, and delta slope {frontier_delta_slope:+.4f} >= 0 "
                f"(gap not narrowing); pruning.{sku_note}"
            )
        elif z_score > z_kill and frontier_delta_slope < 0.0:
            recommendation = "continue"
            penalized = True
            rationale = (
                f"Late-bloomer protection active: trailing frontier (z={z_score:.2f}) but "
                f"delta slope {frontier_delta_slope:+.4f} < 0 indicates rapid convergence.{sku_note}"
            )
        elif m_flop_est.is_verified_win and frontier_delta_slope <= 0.0:
            recommendation = "fork_wsd_cooldown" if progress_frac >= 0.5 else "extend_in_flight"
            rationale = (
                f"Strong in-flight win (M_FLOP={m_flop_est.point:.2f}x, "
                f"CI [{m_flop_est.ci_low:.2f}, {m_flop_est.ci_high:.2f}], "
                f"slope={frontier_delta_slope:+.4f}) at {progress_frac:.0%}.{sku_note}"
            )
        else:
            recommendation = "continue"
            penalized = in_ambiguity
            rationale = (
                f"In-flight run at {progress_frac:.0%} (z={z_score:.2f}, "
                f"slope={frontier_delta_slope:+.4f}, M_FLOP={m_flop_est.point:.2f}x); "
                f"continuing.{sku_note}"
            )
    else:
        if (
            axis_str in _SYSTEMS_WALLCLOCK_AXES
            and not sku_mismatch
            and m_wall_est.is_clear_loss
        ):
            recommendation = "kill"
            rationale = (
                f"Systems/kernel axis '{axis_str}' regressed SKU-matched wallclock throughput "
                f"(M_wallclock={m_wall_est.point:.2f}x, "
                f"CI [{m_wall_est.ci_low:.2f}, {m_wall_est.ci_high:.2f}] < 1.0x on "
                f"'{candidate_sku}'); refusing promotion despite M_FLOP={m_flop_est.point:.2f}x."
                f"{sku_note}"
            )
        elif trend == MultiplierTrend.DECAYING:
            recommendation = "kill"
            rationale = (
                f"Multiplier trend is 'decaying' across compute scales "
                f"(M_FLOP={m_flop_est.point:.2f}x); small-scale mirage washes out at scale.{sku_note}"
            )
        elif m_flop_est.is_verified_win and baseline_fairness_ok:
            if tier in {RunTier.T0_PROBE, RunTier.T1_PROXY, RunTier.OPT_LR_SWEEP}:
                recommendation = "scale_next_tier"
                rationale = (
                    f"Verified exploratory win (M_FLOP={m_flop_est.point:.2f}x, "
                    f"CI [{m_flop_est.ci_low:.2f}, {m_flop_est.ci_high:.2f}], "
                    f"trend={trend.value}) at tier '{tier.value}'; scale to next tier.{sku_note}"
                )
            else:
                recommendation = "promote"
                rationale = (
                    f"Verified win (M_FLOP={m_flop_est.point:.2f}x, "
                    f"CI [{m_flop_est.ci_low:.2f}, {m_flop_est.ci_high:.2f}], "
                    f"trend={trend.value}) with fair baseline; recommend promotion.{sku_note}"
                )
        elif m_flop_est.is_verified_win and not baseline_fairness_ok:
            recommendation = "confirm_seed"
            penalized = True
            rationale = (
                f"Positive M_FLOP={m_flop_est.point:.2f}x but baseline fairness check failed; "
                f"confirm with fair rerun/seed before promotion.{sku_note}"
            )
        elif in_ambiguity:
            recommendation = "confirm_seed"
            penalized = True
            rationale = (
                f"Ambiguity band (M_FLOP={m_flop_est.point:.2f}x, "
                f"CI [{m_flop_est.ci_low:.2f}, {m_flop_est.ci_high:.2f}] straddles 1.0x); "
                f"run confirmation seed.{sku_note}"
            )
        elif m_flop_est.is_clear_loss:
            recommendation = "kill"
            rationale = (
                f"Clear loss (M_FLOP={m_flop_est.point:.2f}x, "
                f"CI [{m_flop_est.ci_low:.2f}, {m_flop_est.ci_high:.2f}] < 1.0x); refute.{sku_note}"
            )
        else:
            recommendation = "confirm_seed"
            penalized = True
            rationale = (
                f"Inconclusive completed result (M_FLOP={m_flop_est.point:.2f}x); "
                f"run confirmation seed.{sku_note}"
            )

    return ScalingDecision(
        recommendation=recommendation,
        confidence=_z_to_confidence(z_score, penalized=penalized),
        within_grace_period=within_grace,
        frontier_delta_slope=frontier_delta_slope,
        hardware_validity_flag=hardware_validity_flag,
        m_flop=_to_multiplier_ci(m_flop_est),
        m_wallclock=_to_multiplier_ci(m_wall_est),
        m_dollar=_to_multiplier_ci(m_dollar_est),
        multiplier_trend=trend,
        in_ambiguity_band=in_ambiguity,
        baseline_fairness_ok=baseline_fairness_ok,
        rationale=rationale,
    )
