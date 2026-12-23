"""Mathematical invariant tests for `reishi.common.flops` (Zone C TCB)."""

from __future__ import annotations

import math

import pytest

from reishi.common.enums import MultiplierTrend
from reishi.common.flops import (
    ModelFlopSpec,
    PowerLawFrontier,
    bayesian_shrunk_variance,
    classify_multiplier_trend,
    compute_all_in_flops,
    compute_multiplier_with_ci,
    direct_flops_per_token,
    nll_to_bpb,
    nll_to_log_ppl,
    should_prune_in_flight,
    stacking_efficiency,
    total_direct_flops,
)


def test_direct_flops_includes_attention_loops_router_mtp_and_opt() -> None:
    spec = ModelFlopSpec(
        n_active_non_embed_params=100_000_000,
        n_layers=12,
        d_attn=768,
        effective_context_len=2048,
        loop_recurrence_factor=4.0,
        router_flops_per_token=1_000_000.0,
        mtp_flops_per_token=50_000_000.0,
        optimizer_flops_per_token=25_000_000.0,
    )
    expected_trunk = 4.0 * (
        6.0 * 100_000_000 + 12.0 * 12 * 768 * 2048 + 1_000_000.0
    )
    expected = expected_trunk + 50_000_000.0 + 25_000_000.0
    assert math.isclose(direct_flops_per_token(spec), expected, rel_tol=1e-12)
    assert math.isclose(total_direct_flops(spec, 1000), expected * 1000.0, rel_tol=1e-12)


def test_all_in_flops_per_token_amortization() -> None:
    # 1e20 corpus prep across 1e12 corpus tokens => 1e8 prep FLOPs/token
    all_in = compute_all_in_flops(
        direct_flops=1e18,
        tokens_seen=1_000_000_000,
        upstream_corpus_prep_flops=1e20,
        corpus_total_tokens=1_000_000_000_000,
        run_specific_overhead_flops=5e16,
    )
    assert math.isclose(all_in, 1e18 + 1e17 + 5e16, rel_tol=1e-12)


def test_bpb_and_log_ppl_conversions() -> None:
    # 100 nats across 100 bytes => 1 / ln(2) bits per byte
    assert math.isclose(nll_to_bpb(100.0, 100), 1.0 / math.log(2.0), rel_tol=1e-12)
    assert math.isclose(nll_to_log_ppl(100.0, 40), 2.5, rel_tol=1e-12)
    with pytest.raises(ValueError):
        nll_to_bpb(10.0, 0)


def test_power_law_inversion_and_multiplier_ci() -> None:
    frontier = PowerLawFrontier(irreducible_e=0.20, scale_a=100.0, alpha=0.15)
    c_base = 1e19
    bpb_base = frontier.predict_bpb(c_base)
    assert math.isclose(frontier.invert_compute(bpb_base), c_base, rel_tol=1e-9)

    # Candidate reaches baseline's 1.5x compute BPB using only 1x compute => M = 1.5
    bpb_better = frontier.predict_bpb(1.5 * c_base)
    est = compute_multiplier_with_ci(
        frontier=frontier,
        candidate_bpb=bpb_better,
        candidate_compute=c_base,
        bpb_stderr=0.001,
    )
    assert math.isclose(est.point, 1.5, rel_tol=1e-9)
    assert est.ci_low < est.point < est.ci_high
    assert est.is_verified_win
    assert not est.in_ambiguity_band


def test_bayesian_variance_shrinkage() -> None:
    # With n_runs=1, returns conservative prior variance
    assert bayesian_shrunk_variance(0.0, n_runs=1, prior_var=0.01, prior_dof=5.0) == 0.01
    # With large n_runs, converges smoothly toward empirical sample_var
    shrunk = bayesian_shrunk_variance(0.001, n_runs=500, prior_var=0.01, prior_dof=5.0)
    assert 0.001 < shrunk < 0.0012


def test_shift_vs_slope_classification() -> None:
    assert classify_multiplier_trend([1e18], [1.2]) == MultiplierTrend.SINGLE_POINT
    assert (
        classify_multiplier_trend([1e18, 4e18, 1.6e19], [1.20, 1.45, 1.75])
        == MultiplierTrend.EXPANDING
    )
    assert (
        classify_multiplier_trend([1e18, 4e18, 1.6e19], [1.30, 1.31, 1.29])
        == MultiplierTrend.CONSTANT
    )
    assert (
        classify_multiplier_trend([1e18, 4e18, 1.6e19], [1.40, 1.18, 1.04])
        == MultiplierTrend.DECAYING
    )


def test_slope_aware_pruning_protects_late_bloomers() -> None:
    # Within grace period -> never prune
    assert not should_prune_in_flight(0.10, 0.15, frontier_z_score=4.0, frontier_delta_slope=0.1)
    # Past grace, behind frontier, BUT rapidly catching up (slope < 0) -> do NOT prune
    assert not should_prune_in_flight(0.25, 0.15, frontier_z_score=3.0, frontier_delta_slope=-0.02)
    # Past grace, behind frontier, and NOT catching up (slope >= 0) -> prune
    assert should_prune_in_flight(0.25, 0.15, frontier_z_score=3.0, frontier_delta_slope=0.005)


def test_stacking_efficiency() -> None:
    assert math.isclose(stacking_efficiency(1.69, [1.3, 1.3]), 1.0, rel_tol=1e-9)
    assert math.isclose(stacking_efficiency(1.40, [1.3, 1.3]), 1.40 / 1.69, rel_tol=1e-9)
