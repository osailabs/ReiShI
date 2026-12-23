"""Unit and mathematical-invariant tests for ReiShI Layer 2 SDK core probes."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from reishi.common.enums import HardwareValidityFlag
from reishi.common.flops import nll_to_bpb
from reishi.sdk import (
    GrokkingRadarTracker,
    LossAnomalyEvent,
    LossSpikeDetector,
    NumericFormat,
    PrecisionMetricSnapshot,
    ResourceProfiler,
    ResourceProfileSample,
    WeightSpectrumSnapshot,
    analyze_tensor_precision,
    classify_hardware_validity,
    classify_roofline_regime,
    compress_weight_delta_svd,
    compute_adjacent_subspace_alignment,
    compute_decomposed_nll,
    compute_energy_metrics,
    compute_specialization_entropy,
    outlier_kurtosis,
    quantize_dequantize,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "analytics" / "001_telemetry_tables.sql"


def _sql_table_columns(table_name: str) -> set[str]:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    pattern = rf"CREATE TABLE IF NOT EXISTS {re.escape(table_name)}\s*\((.*?)\);"
    match = re.search(pattern, sql, flags=re.DOTALL)
    assert match is not None, f"Table {table_name} not found in {SCHEMA_PATH}"
    cols: set[str] = set()
    for line in match.group(1).splitlines():
        stripped = line.split("--", 1)[0].strip().rstrip(",")
        if not stripped:
            continue
        cols.add(stripped.split()[0])
    return cols


def test_snapshot_models_match_sql_schema_one_to_one() -> None:
    assert set(WeightSpectrumSnapshot.model_fields) == _sql_table_columns("weight_spectrum_metrics")
    assert set(PrecisionMetricSnapshot.model_fields) == _sql_table_columns("precision_metrics")
    assert set(LossAnomalyEvent.model_fields) == _sql_table_columns("loss_anomalies")
    assert set(ResourceProfileSample.model_fields) == _sql_table_columns("resource_profiles")


# ---------------------------------------------------------------------------
# Grokking Radar
# ---------------------------------------------------------------------------


def test_grokking_radar_permutation_and_orthogonal_invariance() -> None:
    rng = np.random.default_rng(42)
    m, n = 40, 32
    # Construct a heavy-tailed spectrum so power-law alpha and tail ratios are well-defined.
    u_base, _ = np.linalg.qr(rng.standard_normal((m, n)))
    v_base, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sing = np.array([10.0 * ((i + 1) ** -0.8) for i in range(n)], dtype=np.float64)
    w = (u_base * sing) @ v_base.T

    # Random row/column permutation P W Q^T
    p_idx = rng.permutation(m)
    q_idx = rng.permutation(n)
    w_perm = w[p_idx][:, q_idx]

    # Random orthogonal transform U W V^T
    u_rot, _ = np.linalg.qr(rng.standard_normal((m, m)))
    v_rot, _ = np.linalg.qr(rng.standard_normal((n, n)))
    w_orth = u_rot @ w @ v_rot.T

    t_orig = GrokkingRadarTracker().observe("r1", 0, 0, "mlp_up", w)
    t_perm = GrokkingRadarTracker().observe("r1", 0, 0, "mlp_up", w_perm)
    t_orth = GrokkingRadarTracker().observe("r1", 0, 0, "mlp_up", w_orth)

    invariant_fields = [
        "frobenius_norm",
        "spectral_norm",
        "sigma1_to_frob",
        "stable_rank",
        "effective_rank",
        "spectral_entropy",
        "sigma1_to_sigma2",
        "sigma4_to_sigma16",
        "esd_powerlaw_alpha",
    ]
    for field in invariant_fields:
        v0 = getattr(t_orig, field)
        vp = getattr(t_perm, field)
        vo = getattr(t_orth, field)
        assert v0 is not None and vp is not None and vo is not None, f"{field} was None"
        assert math.isclose(v0, vp, rel_tol=1e-9, abs_tol=1e-9), f"perm drift in {field}: {v0} vs {vp}"
        assert math.isclose(v0, vo, rel_tol=1e-9, abs_tol=1e-9), f"orth drift in {field}: {v0} vs {vo}"

    # Kurtosis and sparsity are also permutation-invariant.
    assert t_orig.weight_kurtosis is not None and t_perm.weight_kurtosis is not None
    assert math.isclose(t_orig.weight_kurtosis, t_perm.weight_kurtosis, rel_tol=1e-9, abs_tol=1e-9)
    assert t_orig.weight_near_zero_frac == pytest.approx(t_perm.weight_near_zero_frac, abs=1e-12)


def test_grokking_radar_multistep_dynamics_and_telemetry_row() -> None:
    tracker = GrokkingRadarTracker(ema_beta_slow=0.9, ema_beta_fast=0.5)
    w0 = np.diag([4.0, 2.0, 1.0, 0.5]).astype(np.float64)
    g0 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.float64)

    s0 = tracker.observe(
        "run-1",
        0,
        2,
        "w_o",
        w0,
        grad=g0,
        sam_sharpness_proxy=0.05,
        hessian_top_eig_proxy=12.3,
        adjacent_subspace_alignment=0.75,
        specialization_entropy=1.2,
        weight_delta_uri="s3://bucket/deltas/step0.npz",
    )
    assert s0.dist_from_init_ratio == pytest.approx(0.0)
    assert s0.delta_frob_norm_rel is None
    assert s0.delta2_frob_norm is None
    assert s0.delta_stable_rank is None
    assert s0.delta_w_cos_sim is None
    assert s0.sigma4_to_sigma16 is None
    assert s0.esd_powerlaw_alpha is None
    assert s0.grad_low_freq_energy_ratio == pytest.approx(1.0, abs=1e-9)
    assert s0.cos_g_fast_g_slow == pytest.approx(1.0, abs=1e-9)
    assert s0.cos_w_g_slow is not None
    assert s0.cos_w_g_fast is not None
    assert s0.grad_temporal_persistence is None
    assert s0.sam_sharpness_proxy == pytest.approx(0.05)
    assert s0.hessian_top_eig_proxy == pytest.approx(12.3)

    # Step 1: radial growth along diagonal
    w1 = w0 * 1.25
    g1 = g0 * 2.0
    s1 = tracker.observe("run-1", 1, 2, "w_o", w1, grad=g1)
    assert s1.frobenius_norm is not None and s0.frobenius_norm is not None
    expected_delta_frob_1 = s1.frobenius_norm - s0.frobenius_norm
    assert s1.delta_frob_norm_rel == pytest.approx(expected_delta_frob_1 / s0.frobenius_norm)
    assert s1.delta_frob_norm_rel == pytest.approx(0.25)
    assert s1.delta2_frob_norm is None
    assert s1.delta_stable_rank == pytest.approx(0.0, abs=1e-12)
    assert s1.delta_w_norm == pytest.approx(np.linalg.norm(w1 - w0))
    assert s1.delta_w_cos_sim is None
    assert s1.dist_from_init_ratio == pytest.approx(0.25)
    assert s1.grad_temporal_persistence == pytest.approx(1.0, abs=1e-9)
    assert s1.grad_low_freq_energy_ratio is not None
    assert s1.grad_low_freq_energy_ratio < 1.0  # g_fast reacts faster to doubled gradient

    # Step 2: larger radial step -> positive delta2_frob_norm and cos_sim == 1.0
    w2 = w0 * 1.75
    g2 = g0 * 2.0
    s2 = tracker.observe("run-1", 2, 2, "w_o", w2, grad=g2)
    assert s2.frobenius_norm is not None
    expected_delta_frob_2 = s2.frobenius_norm - s1.frobenius_norm
    assert s2.delta2_frob_norm == pytest.approx(expected_delta_frob_2 - expected_delta_frob_1)
    assert s2.delta_w_cos_sim == pytest.approx(1.0, abs=1e-12)
    assert s2.dist_from_init_ratio == pytest.approx(0.75)

    row = s2.to_telemetry_row()
    assert set(row.keys()) == _sql_table_columns("weight_spectrum_metrics")
    assert isinstance(row["top_singular_values"], str)
    assert len(json.loads(row["top_singular_values"])) == 4


def test_adjacent_subspace_alignment_specialization_and_svd_compression() -> None:
    eye = np.eye(8, dtype=np.float64)
    assert compute_adjacent_subspace_alignment(eye[:, :4], eye[:, :4], k=4) == pytest.approx(1.0)
    assert compute_adjacent_subspace_alignment(eye[:, :4], eye[:, 4:8], k=4) == pytest.approx(0.0)

    one_hot = np.array([1.0, 0.0, 0.0, 0.0])
    uniform = np.full(4, 0.25)
    assert compute_specialization_entropy(one_hot) == pytest.approx(0.0)
    assert compute_specialization_entropy(uniform) == pytest.approx(math.log(4.0))
    assert compute_specialization_entropy(uniform, normalize=True) == pytest.approx(1.0)

    # Exact rank-3 matrix reconstructs with ~0 error at rank=3
    rng = np.random.default_rng(7)
    a = rng.standard_normal((16, 3))
    b = rng.standard_normal((3, 12))
    low_rank = a @ b
    u_r, s_r, vt_r, rel_err = compress_weight_delta_svd(low_rank, rank=3)
    assert u_r.shape == (16, 3)
    assert s_r.shape == (3,)
    assert vt_r.shape == (3, 12)
    assert rel_err < 1e-12
    assert np.allclose((u_r * s_r) @ vt_r, low_rank, atol=1e-12)

    # Full-rank truncation has strictly positive error < 1
    full_rank = rng.standard_normal((16, 12))
    _, _, _, trunc_err = compress_weight_delta_svd(full_rank, rank=3)
    assert 0.0 < trunc_err < 1.0


# ---------------------------------------------------------------------------
# Precision Probe
# ---------------------------------------------------------------------------


def test_precision_probe_format_hierarchy_and_metrics() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal((128, 64)).astype(np.float32)

    fp32 = analyze_tensor_precision("r1", 1, 0, "weights", NumericFormat.FP32, x)
    bf16 = analyze_tensor_precision("r1", 1, 0, "weights", NumericFormat.BF16, x)
    fp8_e4m3 = analyze_tensor_precision("r1", 1, 0, "weights", NumericFormat.FP8_E4M3, x)
    mxfp8 = analyze_tensor_precision("r1", 1, 0, "weights", NumericFormat.MXFP8, x)
    nvfp4 = analyze_tensor_precision("r1", 1, 0, "weights", NumericFormat.NVFP4, x)
    bfp8_b = analyze_tensor_precision("r1", 1, 0, "weights", NumericFormat.BFP8_B, x)

    assert fp32.sqnr_db == pytest.approx(140.0)
    assert fp32.rel_l2_quant_error == 0.0

    for snap in (fp32, bf16, fp8_e4m3, mxfp8, nvfp4, bfp8_b):
        assert snap.sqnr_db is not None and math.isfinite(snap.sqnr_db)
        json.dumps(snap.to_telemetry_row(), allow_nan=False)

    assert fp32.sqnr_db is not None
    assert nvfp4.sqnr_db is not None
    assert fp8_e4m3.sqnr_db is not None
    assert bf16.sqnr_db is not None
    assert mxfp8.sqnr_db is not None
    assert bfp8_b.sqnr_db is not None
    assert nvfp4.sqnr_db < fp8_e4m3.sqnr_db < bf16.sqnr_db < fp32.sqnr_db
    assert mxfp8.block_scale_exp_p50 is not None and mxfp8.block_scale_exp_p99 is not None
    assert nvfp4.block_scale_exp_p50 is not None and nvfp4.block_scale_exp_p99 is not None
    assert bfp8_b.block_scale_exp_p50 is not None and bfp8_b.block_scale_exp_p99 is not None

    # FP4 E2M1 quantization lands strictly on scaled E2M1 levels
    fp4_vals = np.array([-6.0, -3.2, -0.4, 0.0, 0.6, 1.4, 2.2, 5.1], dtype=np.float64)
    q_fp4, exps = quantize_dequantize(fp4_vals, NumericFormat.FP4_E2M1)
    assert exps is not None
    scale = 2.0 ** exps[0]
    allowed = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    for v in np.abs(q_fp4 / scale):
        assert float(v) in allowed


def test_precision_probe_clipping_underflow_swamping_and_bpb_gap() -> None:
    arr = np.array([10.0, 100.0, 448.0, 500.0, 1000.0, 1e-6, -1e-6, 0.0], dtype=np.float64)
    snap = analyze_tensor_precision(
        "r1",
        5,
        3,
        "activations",
        NumericFormat.FP8_E4M3,
        arr,
        ref_bpb=0.610,
        quant_bpb=0.625,
    )
    assert snap.clip_saturation_frac == pytest.approx(2.0 / 8.0)
    assert snap.underflow_zero_frac == pytest.approx(2.0 / 7.0)
    assert snap.precision_gap_bpb == pytest.approx(0.015)

    snap_e5m2 = analyze_tensor_precision(
        "r1",
        5,
        3,
        "grad_output",
        NumericFormat.FP8_E5M2,
        np.array([1000.0, 57344.0, 60000.0, -70000.0]),
    )
    assert snap_e5m2.clip_saturation_frac == pytest.approx(0.5)

    # Update swamping: 3 of 4 nonzero FP32 updates disappear after low-precision rounding
    prev = np.ones(4, dtype=np.float64)
    upd_ref = np.array([1.0 + 1e-5, 1.0 - 2e-5, 1.0 + 5e-6, 1.0 + 0.1], dtype=np.float64)
    upd_quant, _ = quantize_dequantize(upd_ref, NumericFormat.BF16)
    swamp = analyze_tensor_precision(
        "r1",
        5,
        3,
        "weights",
        NumericFormat.BF16,
        upd_ref,
        quant_tensor=upd_quant,
        prev_weights=prev,
        updated_weights_quant=upd_quant,
        updated_weights_ref=upd_ref,
    )
    assert swamp.update_swamping_frac == pytest.approx(0.75)

    # Outlier kurtosis: max(|x|) / RMS(x)
    vec = np.array([1.0, 1.0, 1.0, 5.0])
    expected_rms = math.sqrt((1.0 + 1.0 + 1.0 + 25.0) / 4.0)
    assert outlier_kurtosis(vec) == pytest.approx(5.0 / expected_rms)
    assert outlier_kurtosis(np.zeros(4)) is None


# ---------------------------------------------------------------------------
# Decomposed NLL & Loss Spike Detector
# ---------------------------------------------------------------------------


def test_decomposed_nll_hand_verified_metrics() -> None:
    # Two tokens, vocab size 6:
    # Token 0 (high entropy / decision): uniform logits -> p_i = 1/6, NLL = log(6), H = log(6), rank 1
    # Token 1 (low entropy / boilerplate): sharp logit at idx 2 -> p_2 ~= 1, NLL ~= 0, H ~= 0, rank 1
    logits = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-20.0, -20.0, 20.0, -20.0, -20.0, -20.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([3, 2], dtype=np.int64)
    ref_nll = np.array([math.log(6.0) - 0.2, 0.1], dtype=np.float64)

    res = compute_decomposed_nll(
        logits,
        targets,
        byte_count=4,
        ref_nll_per_token=ref_nll,
        decision_entropy_threshold=1.0,
    )

    nll0 = math.log(6.0)
    assert res.train_loss == pytest.approx(nll0 / 2.0, abs=1e-6)
    assert res.train_bpb == pytest.approx(nll_to_bpb(nll0, 4), abs=1e-6)
    assert res.pred_entropy == pytest.approx(nll0 / 2.0, abs=1e-6)
    assert res.calibration_gap == pytest.approx(0.0, abs=1e-6)
    assert res.decision_tok_nll == pytest.approx(nll0, abs=1e-6)
    assert res.boilerplate_tok_nll == pytest.approx(0.0, abs=1e-6)
    assert res.icl_context_slope is not None and res.icl_context_slope < 0.0
    # Token 0 is a 6-way tie (E[top1]=1/6, E[top5]=5/6, E[RR]=H_6/6); token 1 is untied rank 1.
    expected_mrr_tie6 = sum(1.0 / r for r in range(1, 7)) / 6.0
    assert res.top1_acc == pytest.approx((1.0 / 6.0 + 1.0) / 2.0)
    assert res.top5_acc == pytest.approx((5.0 / 6.0 + 1.0) / 2.0)
    assert res.true_tok_mrr == pytest.approx((expected_mrr_tie6 + 1.0) / 2.0)
    assert res.logit_z_loss == pytest.approx((nll0 * nll0 + 20.0 * 20.0) / 2.0, abs=1e-4)
    assert res.excess_rho_loss == pytest.approx(((nll0 - ref_nll[0]) + (0.0 - ref_nll[1])) / 2.0, abs=1e-6)
    assert "0-128" in res.loss_by_pos_bucket

    # Pure collapsed all-zero logits must match uniform random baseline exactly
    collapsed = compute_decomposed_nll(np.zeros((2, 6)), targets, byte_count=4)
    assert collapsed.top1_acc == pytest.approx(1.0 / 6.0)
    assert collapsed.top5_acc == pytest.approx(5.0 / 6.0)
    assert collapsed.true_tok_mrr == pytest.approx(expected_mrr_tie6)

    # Partial tie (2-way tie for ranks 2..3)
    partial_tie = compute_decomposed_nll(
        np.array([[10.0, 5.0, 5.0, 1.0, 0.0, 0.0]], dtype=np.float64),
        np.array([2], dtype=np.int64),
        byte_count=2,
    )
    assert partial_tie.top1_acc == pytest.approx(0.0)
    assert partial_tie.top5_acc == pytest.approx(1.0)
    assert partial_tie.true_tok_mrr == pytest.approx((0.5 + 1.0 / 3.0) / 2.0)

    # Tie straddling the top-5 boundary (4 strictly greater, 2 tied at ranks 5..6)
    straddle = compute_decomposed_nll(
        np.array([[10.0, 9.0, 8.0, 7.0, 5.0, 5.0]], dtype=np.float64),
        np.array([5], dtype=np.int64),
        byte_count=2,
    )
    assert straddle.top1_acc == pytest.approx(0.0)
    assert straddle.top5_acc == pytest.approx(0.5)
    assert straddle.true_tok_mrr == pytest.approx((1.0 / 5.0 + 1.0 / 6.0) / 2.0)

    # Verify numerical stability with huge logit shift (+1000)
    shifted = compute_decomposed_nll(logits + 1000.0, targets, byte_count=4)
    assert math.isclose(shifted.train_loss, res.train_loss, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(shifted.pred_entropy, res.pred_entropy, rel_tol=1e-9, abs_tol=1e-9)

    # Verify ranking metrics (true token ranked 2nd and 6th)
    rank_logits = np.array(
        [
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    rank_targets = np.array([1, 5], dtype=np.int64)
    rank_res = compute_decomposed_nll(rank_logits, rank_targets, byte_count=4)
    assert rank_res.top1_acc == pytest.approx(0.0)
    assert rank_res.top5_acc == pytest.approx(0.5)
    assert rank_res.true_tok_mrr == pytest.approx((0.5 + 1.0 / 6.0) / 2.0)


def test_loss_spike_detector_baseline_protection_recovery_and_nan() -> None:
    detector = LossSpikeDetector(window_size=20, z_threshold=3.5, min_warmup_steps=10, run_id="r-spike")
    base_ts = datetime(2026, 1, 1, tzinfo=UTC)

    # Warmup with stable oscillating losses around 2.0 (std ~= 0.01)
    for step in range(10):
        loss = 2.0 + (0.01 if step % 2 == 0 else -0.01)
        assert detector.update(step, loss, ts=base_ts) is None

    mean_before = detector.baseline_mean
    std_before = detector.baseline_std

    # Finite spike at step 10 must trigger and NOT pollute the baseline
    spike = detector.update(10, 5.0, ts=base_ts, batch_hash="abc123", offending_doc_ids=["d1"])
    assert spike is not None
    assert spike.anomaly_type == "loss_spike"
    assert spike.delta_loss == pytest.approx(3.0)
    assert spike.recovery_steps is None
    assert detector.baseline_mean == pytest.approx(mean_before)
    assert detector.baseline_std == pytest.approx(std_before)

    # Elevated step 11 stays unrecovered
    spike2 = detector.update(11, 3.0, ts=base_ts)
    assert spike2 is not None
    assert spike.recovery_steps is None

    # Return to baseline at step 12 resolves both spikes
    assert detector.update(12, 2.0, ts=base_ts) is None
    assert spike.recovery_steps == 2
    assert spike2.recovery_steps == 1

    # NaN and Inf always trigger nan_inf and do not corrupt baseline
    nan_ev = detector.update(13, float("nan"), ts=base_ts)
    inf_ev = detector.update(14, float("inf"), ts=base_ts)
    assert nan_ev is not None and nan_ev.anomaly_type == "nan_inf" and nan_ev.delta_loss is None
    assert inf_ev is not None and inf_ev.anomaly_type == "nan_inf" and inf_ev.delta_loss is None

    row = spike.to_telemetry_row()
    assert set(row.keys()) == _sql_table_columns("loss_anomalies")
    assert json.loads(row["offending_doc_ids"]) == ["d1"]


# ---------------------------------------------------------------------------
# Resource Profiler
# ---------------------------------------------------------------------------


def test_resource_profiler_live_host_sample() -> None:
    with ResourceProfiler(
        run_id="r-host",
        node_id="local-node",
        hardware_sku="cpu-test",
        rank=0,
        gpu_index=0,
    ) as profiler:
        s0 = profiler.sample(step=0)
        assert s0.cpu_util_pct is not None and s0.cpu_util_pct >= 0.0
        assert s0.host_ram_gb is not None and s0.host_ram_gb > 0.0
        assert s0.hardware_validity_flag in HardwareValidityFlag
        # Allocator-reserved HBM must stay None when no framework hook supplies it.
        assert s0.hbm_reserved_gb is None

        s1 = profiler.sample(
            step=1,
            step_time_ms=100.0,
            fwd_ms=30.0,
            bwd_ms=55.0,
            opt_ms=10.0,
            comm_wait_ms=5.0,
            dataloader_stall_ms=0.0,
            straggler_skew_ms=2.0,
            tokens_per_sec=10000.0,
            achieved_tflops=200.0,
            gpu_power_w=400.0,
            probe_gpu=False,
        )
        # Without a GPU probe or override, GPU-only fields remain honestly None.
        assert s1.gpu_sm_util_pct is None
        assert s1.hbm_alloc_gb is None
        assert s1.hbm_reserved_gb is None
        assert s1.gpu_temp_c is None
        assert s1.tflops_per_watt == pytest.approx(0.5)
        assert s1.tok_per_sec_per_watt == pytest.approx(25.0)
        assert profiler.last_energy is not None
        assert profiler.last_energy.joules_per_token == pytest.approx(0.04)
        assert s1.roofline_regime == "compute"
        assert s1.hardware_validity_flag is HardwareValidityFlag.CLEAN

        row = s1.to_telemetry_row()
        assert set(row.keys()) == _sql_table_columns("resource_profiles")
        assert row["hardware_validity_flag"] == "clean"


def test_hardware_validity_roofline_and_energy_helpers() -> None:
    assert (
        classify_hardware_validity(
            clock_throttled=True,
            step_time_ms=100.0,
            straggler_skew_ms=50.0,
            dataloader_stall_ms=50.0,
        )
        is HardwareValidityFlag.DEGRADED_THROTTLED
    )
    assert (
        classify_hardware_validity(
            clock_throttled=False,
            step_time_ms=100.0,
            straggler_skew_ms=20.0,
            dataloader_stall_ms=5.0,
        )
        is HardwareValidityFlag.DEGRADED_STRAGGLER
    )
    assert (
        classify_hardware_validity(
            clock_throttled=False,
            step_time_ms=100.0,
            straggler_skew_ms=5.0,
            dataloader_stall_ms=30.0,
        )
        is HardwareValidityFlag.DEGRADED_IO_CONTENTION
    )
    assert (
        classify_hardware_validity(
            clock_throttled=False,
            step_time_ms=100.0,
            straggler_skew_ms=5.0,
            dataloader_stall_ms=5.0,
        )
        is HardwareValidityFlag.CLEAN
    )

    assert classify_roofline_regime(step_time_ms=100.0, dataloader_stall_ms=30.0) == "io"
    assert classify_roofline_regime(step_time_ms=100.0, comm_wait_ms=30.0) == "comm"
    assert classify_roofline_regime(gpu_sm_util_pct=40.0, hbm_bw_util_pct=85.0) == "memory"
    assert classify_roofline_regime(gpu_sm_util_pct=85.0, hbm_bw_util_pct=40.0) == "compute"

    energy = compute_energy_metrics(gpu_power_w=500.0, achieved_tflops=250.0, tokens_per_sec=2000.0)
    assert energy.tflops_per_watt == pytest.approx(0.5)
    assert energy.tok_per_sec_per_watt == pytest.approx(4.0)
    assert energy.joules_per_token == pytest.approx(0.25)

    no_power = compute_energy_metrics(gpu_power_w=None, achieved_tflops=250.0, tokens_per_sec=2000.0)
    assert no_power.tflops_per_watt is None
    assert no_power.tok_per_sec_per_watt is None
    assert no_power.joules_per_token is None


def test_resource_profiler_nvml_lifecycle_and_hbm_reserved(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    counts = {"init": 0, "shutdown": 0, "handle": 0}

    class _FakeNVML(types.ModuleType):
        NVMLError = RuntimeError
        NVML_TEMPERATURE_GPU = 0
        NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
        NVML_VOLATILE_ECC = 0
        nvmlClocksThrottleReasonGpuIdle = 1
        nvmlClocksThrottleReasonApplicationsClocksSetting = 2

        def nvmlInit(self) -> None:
            counts["init"] += 1

        def nvmlShutdown(self) -> None:
            counts["shutdown"] += 1

        def nvmlDeviceGetHandleByIndex(self, idx: int) -> str:
            counts["handle"] += 1
            return f"dev-{idx}"

        def nvmlDeviceGetUtilizationRates(self, handle: str) -> object:
            return types.SimpleNamespace(gpu=77.0)

        def nvmlDeviceGetMemoryInfo(self, handle: str) -> object:
            gib = 1024**3
            return types.SimpleNamespace(used=12 * gib, total=80 * gib)

        def nvmlDeviceGetTemperature(self, handle: str, sensor: int) -> int:
            return 61

        def nvmlDeviceGetPowerUsage(self, handle: str) -> int:
            return 350_000

        def nvmlDeviceGetCurrentClocksThrottleReasons(self, handle: str) -> int:
            return 1  # benign idle bit only

        def nvmlDeviceGetTotalEccErrors(self, handle: str, err_type: int, counter_type: int) -> int:
            return 0

    monkeypatch.setitem(sys.modules, "pynvml", _FakeNVML("pynvml"))

    with ResourceProfiler(
        run_id="r-nvml",
        node_id="gpu-node",
        hardware_sku="h100",
        rank=0,
        gpu_index=0,
    ) as profiler:
        s0 = profiler.sample(step=0, probe_gpu=True)
        s1 = profiler.sample(step=1, probe_gpu=True)

    assert counts == {"init": 1, "handle": 1, "shutdown": 1}
    assert s0.gpu_sm_util_pct == pytest.approx(77.0)
    assert s0.hbm_alloc_gb == pytest.approx(12.0)
    assert s0.hbm_reserved_gb is None  # Must NOT fall back to 80 GB total capacity
    assert s1.gpu_power_w == pytest.approx(350.0)
    assert s1.gpu_temp_c == pytest.approx(61.0)
    assert s1.clock_throttled is False

