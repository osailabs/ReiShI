"""Canonical FLOP accounting, Archive-as-Baseline curve inversion, and compute-multiplier math.

Implements `docs/FLOP_AND_MULTIPLIER_SPEC.md` (Zone C mathematical TCB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.enums import MultiplierTrend


class ModelFlopSpec(BaseModel):
    """Exact model geometry required for canonical Direct Pretraining FLOP accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_active_non_embed_params: int = Field(gt=0)
    n_layers: int = Field(gt=0)
    d_attn: int = Field(gt=0)
    effective_context_len: int = Field(gt=0)
    loop_recurrence_factor: float = Field(default=1.0, ge=1.0)
    router_flops_per_token: float = Field(default=0.0, ge=0.0)
    mtp_flops_per_token: float = Field(default=0.0, ge=0.0)
    optimizer_flops_per_token: float = Field(default=0.0, ge=0.0)


def direct_flops_per_token(spec: ModelFlopSpec) -> float:
    """Canonical Direct Pretraining FLOPs per token (always 3x forward; excl. activation recompute).

    C_direct(tok) = loop_factor * (6 * N_active_non_embed + 12 * n_layers * d_attn * L_eff
                    + C_router) + C_mtp + C_opt
    """
    mat_flops = 6.0 * float(spec.n_active_non_embed_params)
    attn_flops = 12.0 * float(spec.n_layers * spec.d_attn * spec.effective_context_len)
    trunk = spec.loop_recurrence_factor * (mat_flops + attn_flops + spec.router_flops_per_token)
    return trunk + spec.mtp_flops_per_token + spec.optimizer_flops_per_token


def total_direct_flops(spec: ModelFlopSpec, tokens_seen: int) -> float:
    if tokens_seen < 0:
        raise ValueError("tokens_seen must be non-negative")
    return direct_flops_per_token(spec) * float(tokens_seen)


def compute_all_in_flops(
    direct_flops: float,
    tokens_seen: int,
    upstream_corpus_prep_flops: float = 0.0,
    corpus_total_tokens: int = 1,
    run_specific_overhead_flops: float = 0.0,
) -> float:
    """Per-token amortized All-In FLOPs preventing hidden offline data/distillation compute."""
    if direct_flops < 0.0 or upstream_corpus_prep_flops < 0.0 or run_specific_overhead_flops < 0.0:
        raise ValueError("FLOP inputs must be non-negative")
    if tokens_seen < 0:
        raise ValueError("tokens_seen must be non-negative")
    if upstream_corpus_prep_flops > 0.0 and corpus_total_tokens <= 0:
        raise ValueError("corpus_total_tokens must be positive when upstream prep FLOPs > 0")
    amortized_prep = (
        (upstream_corpus_prep_flops / float(corpus_total_tokens)) * float(tokens_seen)
        if upstream_corpus_prep_flops > 0.0
        else 0.0
    )
    return direct_flops + amortized_prep + run_specific_overhead_flops


def nll_to_bpb(nll_sum: float, byte_count: int) -> float:
    """Exact tokenizer-invariant Bits-Per-Byte from total negative log-likelihood (nats)."""
    if byte_count <= 0:
        raise ValueError("byte_count must be positive")
    if nll_sum < 0.0:
        raise ValueError("nll_sum must be non-negative")
    return nll_sum / (float(byte_count) * math.log(2.0))


def nll_to_log_ppl(nll_sum: float, token_count: int) -> float:
    """Per-token mean log-perplexity (nats/token; compare strictly within fixed tokenizer)."""
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if nll_sum < 0.0:
        raise ValueError("nll_sum must be non-negative")
    return nll_sum / float(token_count)


@dataclass(frozen=True)
class PowerLawFrontier:
    """Archived power-law frontier L(C) = irreducible_e + scale_a * C^(-alpha)."""

    irreducible_e: float
    scale_a: float
    alpha: float

    def __post_init__(self) -> None:
        if self.irreducible_e < 0.0:
            raise ValueError("irreducible_e must be non-negative")
        if self.scale_a <= 0.0:
            raise ValueError("scale_a must be positive")
        if self.alpha <= 0.0:
            raise ValueError("alpha must be positive")

    def predict_bpb(self, compute: float) -> float:
        if compute <= 0.0:
            raise ValueError("compute must be positive")
        return self.irreducible_e + self.scale_a * math.pow(compute, -self.alpha)

    def invert_compute(self, target_bpb: float) -> float:
        """Return compute C_equiv such that L(C_equiv) == target_bpb."""
        if target_bpb <= self.irreducible_e:
            raise ValueError(
                f"target_bpb ({target_bpb}) must exceed irreducible_e ({self.irreducible_e})"
            )
        ratio = (target_bpb - self.irreducible_e) / self.scale_a
        return math.pow(ratio, -1.0 / self.alpha)


def bayesian_shrunk_variance(
    sample_var: float,
    n_runs: int,
    prior_var: float,
    prior_dof: float = 5.0,
) -> float:
    """Shrink sample variance toward conservative prior_var during cold start (N < 10)."""
    if sample_var < 0.0 or prior_var <= 0.0 or prior_dof <= 0.0:
        raise ValueError("Variance and prior degrees of freedom must be valid positive numbers")
    if n_runs <= 1:
        return prior_var
    return (prior_dof * prior_var + float(n_runs - 1) * sample_var) / (prior_dof + float(n_runs - 1))


@dataclass(frozen=True)
class MultiplierEstimate:
    point: float
    ci_low: float
    ci_high: float

    @property
    def is_verified_win(self) -> bool:
        return self.ci_low > 1.0

    @property
    def is_clear_loss(self) -> bool:
        return self.ci_high < 1.0

    @property
    def in_ambiguity_band(self) -> bool:
        return self.ci_low <= 1.0 <= self.ci_high


def compute_multiplier_with_ci(
    frontier: PowerLawFrontier,
    candidate_bpb: float,
    candidate_compute: float,
    bpb_stderr: float,
    z_critical: float = 1.96,
) -> MultiplierEstimate:
    """Compute M = C_equiv / C_cand with propagated [ci_low, ci_high] from BPB uncertainty.

    Lower BPB => higher equivalent compute => higher multiplier M.
    """
    if candidate_compute <= 0.0:
        raise ValueError("candidate_compute must be positive")
    if bpb_stderr < 0.0 or z_critical <= 0.0:
        raise ValueError("bpb_stderr must be >= 0 and z_critical > 0")

    point = frontier.invert_compute(candidate_bpb) / candidate_compute
    bpb_high = candidate_bpb + z_critical * bpb_stderr
    bpb_low = max(candidate_bpb - z_critical * bpb_stderr, frontier.irreducible_e + 1e-9)

    ci_low = frontier.invert_compute(bpb_high) / candidate_compute
    ci_high = frontier.invert_compute(bpb_low) / candidate_compute
    return MultiplierEstimate(point=point, ci_low=ci_low, ci_high=ci_high)


def classify_multiplier_trend(
    compute_scales: list[float],
    multipliers: list[float],
    slope_epsilon: float = 0.02,
) -> MultiplierTrend:
    """Classify shift vs. slope across >= 2 compute scales via OLS on (log C, log M)."""
    if len(compute_scales) != len(multipliers):
        raise ValueError("compute_scales and multipliers must have equal length")
    if len(compute_scales) < 2:
        return MultiplierTrend.SINGLE_POINT
    if any(c <= 0.0 for c in compute_scales) or any(m <= 0.0 for m in multipliers):
        raise ValueError("compute_scales and multipliers must be strictly positive")

    xs = [math.log(c) for c in compute_scales]
    ys = [math.log(m) for m in multipliers]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0.0:
        return MultiplierTrend.SINGLE_POINT
    gamma = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / denom

    if gamma > slope_epsilon:
        return MultiplierTrend.EXPANDING
    if gamma < -slope_epsilon:
        return MultiplierTrend.DECAYING
    return MultiplierTrend.CONSTANT


def should_prune_in_flight(
    progress_frac: float,
    grace_period_frac: float,
    frontier_z_score: float,
    frontier_delta_slope: float,
    z_kill: float = 2.0,
) -> bool:
    """Level-and-slope pruning gate protecting late-blooming ideas (e.g., Muon/MoE warmup).

    Prunes ONLY when past grace period AND statistically worse than frontier AND not catching up.
    """
    if progress_frac < grace_period_frac:
        return False
    return frontier_z_score > z_kill and frontier_delta_slope >= 0.0


def stacking_efficiency(combined_multiplier: float, individual_multipliers: list[float]) -> float:
    """Compute eta_stack = M_combined / prod(M_i); ~1.0 confirms orthogonal compounding."""
    if not individual_multipliers:
        raise ValueError("individual_multipliers must not be empty")
    if combined_multiplier <= 0.0 or any(m <= 0.0 for m in individual_multipliers):
        raise ValueError("multipliers must be positive")
    prod = 1.0
    for m in individual_multipliers:
        prod *= m
    return combined_multiplier / prod
