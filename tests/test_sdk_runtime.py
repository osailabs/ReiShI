"""Unit and end-to-end tests for ReiShI Layer 2 SDK runtime modules."""

from __future__ import annotations

import ast
import math
import os
import re
import signal
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reishi.common.config import ReishiConfig
from reishi.common.flops import PowerLawFrontier
from reishi.sdk.optimizer_probe import (
    LayerMetricSnapshot,
    OptimizerMetricSnapshot,
    analyze_layer_step,
    analyze_optimizer_step,
)
from reishi.sdk.session import AsyncTelemetryFlusher, TrainingTelemetrySession
from reishi.sdk.steering import (
    FileSteeringChannel,
    SteerAck,
    SteerActionKind,
    SteerCommand,
    WeightNudgeGuard,
    register_wakeup_handler,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.parquet_sink import FlushReport, TelemetrySpoolFlusher
from reishi.storage.telemetry_query import DuckDBTelemetryReader

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "analytics" / "001_telemetry_tables.sql"
STEERING_PATH = REPO_ROOT / "packages" / "sdk" / "src" / "reishi" / "sdk" / "steering.py"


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


def _build_temp_cfg(tmp_path: Path, *, flush_interval_sec: int = 1) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "analytics_db": {
                "local_parquet_root": str(tmp_path / "parquet"),
            },
            "artifact_store": {
                "local_root": str(tmp_path / "artifacts"),
            },
            "telemetry_sync": {
                "spool_dir": str(tmp_path / "spool"),
                "flush_interval_sec": flush_interval_sec,
                "retry_backoff_max_sec": 2,
            },
        }
    )


# ---------------------------------------------------------------------------
# Optimizer & Layer Probes
# ---------------------------------------------------------------------------


def test_optimizer_and_layer_snapshots_match_sql_schema() -> None:
    assert set(OptimizerMetricSnapshot.model_fields) == _sql_table_columns("optimizer_metrics")
    assert set(LayerMetricSnapshot.model_fields) == _sql_table_columns("layer_metrics")


def test_analyze_optimizer_step_ortho_and_ranks() -> None:
    rng = np.random.default_rng(7)
    # Tall orthogonal matrix (6x4) -> G^T G = I_4
    q_tall, _ = np.linalg.qr(rng.standard_normal((6, 4)))
    snap_tall = analyze_optimizer_step(
        "r1",
        10,
        "2d_hidden",
        "muon",
        effective_lr=0.02,
        ortho_update_matrix=q_tall,
    )
    assert snap_tall.ortho_residual_err is not None
    assert snap_tall.ortho_residual_err == pytest.approx(0.0, abs=1e-12)

    # Wide orthogonal matrix (4x6) -> G G^T = I_4
    q_wide = q_tall.T
    snap_wide = analyze_optimizer_step(
        "r1",
        10,
        "2d_hidden",
        "muon",
        effective_lr=0.02,
        ortho_update_matrix=q_wide,
    )
    assert snap_wide.ortho_residual_err is not None
    assert snap_wide.ortho_residual_err == pytest.approx(0.0, abs=1e-12)

    # Non-orthogonal matrix -> strictly positive residual
    non_ortho = q_tall * 2.0
    snap_bad = analyze_optimizer_step(
        "r1",
        10,
        "2d_hidden",
        "muon",
        effective_lr=0.02,
        ortho_update_matrix=non_ortho,
    )
    assert snap_bad.ortho_residual_err is not None
    # ||4 I_4 - I_4||_F = 3 * sqrt(4) = 6.0
    assert snap_bad.ortho_residual_err == pytest.approx(6.0, rel=1e-12)

    # Rank-1 update -> effective rank 1.0; Identity(4) update -> effective rank 4.0
    u_rank1 = np.outer(np.array([1.0, 2.0, 3.0]), np.array([1.0, -1.0]))
    snap_r1 = analyze_optimizer_step("r1", 1, "mlp", "muon", 1e-3, update=u_rank1)
    assert snap_r1.update_effective_rank == pytest.approx(1.0, rel=1e-12)

    u_eye = np.eye(4, dtype=np.float64)
    snap_eye = analyze_optimizer_step("r1", 1, "mlp", "muon", 1e-3, update=u_eye)
    assert snap_eye.update_effective_rank == pytest.approx(4.0, rel=1e-12)
    assert snap_eye.rms_update_norm == pytest.approx(0.5, rel=1e-12)


def test_analyze_optimizer_step_gns_scaling_and_conditioning() -> None:
    # Construct exact balanced zero-mean microbatch perturbations so g_bar == g_true exactly.
    g_true = np.array([10.0, 0.0, 0.0, 0.0], dtype=np.float64)
    unit_noise = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sigma1 = 0.2
    sigma2 = 0.4  # doubled std -> var_trace quadruples
    mb1 = g_true[None, :] + sigma1 * unit_noise
    mb2 = g_true[None, :] + sigma2 * unit_noise

    b_micro = 1024
    snap1 = analyze_optimizer_step(
        "r1",
        5,
        "attn_qkv",
        "adamw",
        3e-4,
        microbatch_grads=mb1,
        microbatch_tokens=b_micro,
        realized_batch_tokens=4096,
    )
    snap2 = analyze_optimizer_step(
        "r1",
        5,
        "attn_qkv",
        "adamw",
        3e-4,
        microbatch_grads=mb2,
        microbatch_tokens=b_micro,
        realized_batch_tokens=4096,
    )

    assert snap1.grad_noise_scale_b_simple is not None
    assert snap2.grad_noise_scale_b_simple is not None

    # Analytical values for mb1:
    # sum_sq_dev = 4 * sigma^2, M = 4, var_trace = 4/3 * sigma^2
    # g_true_sq = 100 - var_trace / 4
    expected_var1 = (4.0 / 3.0) * (sigma1**2)
    expected_b1 = (expected_var1 * b_micro) / (100.0 - expected_var1 / 4.0)
    assert snap1.grad_noise_scale_b_simple == pytest.approx(expected_b1, rel=1e-12)
    assert snap1.batch_to_gns_ratio == pytest.approx(4096.0 / expected_b1, rel=1e-12)

    # Doubling noise std quadruples variance trace -> ~4x B_simple (exact ratio with unbiased denom)
    expected_var2 = (4.0 / 3.0) * (sigma2**2)
    expected_b2 = (expected_var2 * b_micro) / (100.0 - expected_var2 / 4.0)
    assert snap2.grad_noise_scale_b_simple == pytest.approx(expected_b2, rel=1e-12)
    assert (snap2.grad_noise_scale_b_simple / snap1.grad_noise_scale_b_simple) == pytest.approx(
        4.0, rel=1e-2
    )

    # M < 2 returns None
    snap_single = analyze_optimizer_step(
        "r1",
        5,
        "attn_qkv",
        "adamw",
        3e-4,
        microbatch_grads=mb1[:1],
        microbatch_tokens=b_micro,
    )
    assert snap_single.grad_noise_scale_b_simple is None
    assert snap_single.batch_to_gns_ratio is None

    # Pure noise with zero true gradient -> G_hat^2 <= 0 -> None
    pure_noise = unit_noise * 2.0
    snap_noisy = analyze_optimizer_step(
        "r1",
        5,
        "attn_qkv",
        "adamw",
        3e-4,
        microbatch_grads=pure_noise,
        microbatch_tokens=b_micro,
    )
    assert snap_noisy.grad_noise_scale_b_simple is None


def test_analyze_optimizer_step_momentum_precond_and_zero_weight() -> None:
    w_zero = np.zeros((2, 2), dtype=np.float64)
    g = np.array([[1.0, -2.0], [0.0, 4.0]], dtype=np.float64)
    u = np.array([[1.0, -2.0], [0.0, 4.0]], dtype=np.float64)
    m = np.array([[0.5, 1.0], [1.0, 2.0]], dtype=np.float64)
    # Positive entries: 1..100 (plus 0 and -5 which must be filtered out)
    v = np.concatenate(([0.0, -5.0], np.linspace(1.0, 100.0, 100)))

    snap = analyze_optimizer_step(
        "r1",
        3,
        "mlp",
        "adamw",
        1e-3,
        weight=w_zero,
        grad=g,
        update=u,
        momentum=m,
        second_moment=v,
        opt_step_ms=1.5,
        opt_vram_gb=2.25,
        opt_flops_per_step=1e6,
    )
    assert snap.update_to_weight_ratio is None
    assert snap.grad_update_cos_sim == pytest.approx(1.0, rel=1e-12)
    # Nonzero pairs: (1, 0.5) agree, (-2, 1) disagree, (4, 2) agree -> 2/3
    assert snap.momentum_sign_agreement == pytest.approx(2.0 / 3.0, rel=1e-12)
    # Percentile on 1..100: p50=50.5, p99=99.01
    assert snap.precond_cond_p99_p50 == pytest.approx(99.01 / 50.5, rel=1e-6)
    assert snap.opt_step_ms == 1.5
    assert snap.opt_vram_gb == 2.25
    assert snap.opt_flops_per_step == 1e6

    row = snap.to_telemetry_row()
    assert set(row) == _sql_table_columns("optimizer_metrics")


def test_analyze_layer_step_exact_metrics() -> None:
    w = np.array([[3.0, 4.0]], dtype=np.float64)
    g = np.array([[1.0, 0.0]], dtype=np.float64)
    prev_g = np.array([[0.0, 1.0]], dtype=np.float64)
    u = np.array([[0.3, 0.4]], dtype=np.float64)

    res_in = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float64)  # norm 5
    br_out = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)  # norm 1 -> ratio 0.2
    prev_h = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    acts = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 0.0]], dtype=np.float64)  # unit 1 dead -> 1/3

    # 2D attention matrix (q_len=3, k_len=3):
    # row 0: [1, 0, 0] -> sink=1, dist=0, H=0
    # row 1: [0.5, 0.5, 0] -> sink=0.5, dist=0.5, H=ln(2)
    # row 2: [0.25, 0.25, 0.5] -> sink=0.25, dist=0.25*2 + 0.25*1 = 0.75
    attn_probs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.25, 0.25, 0.5],
        ],
        dtype=np.float64,
    )
    attn_logits = np.array([[1.0, 5.5, -2.0]], dtype=np.float64)
    prev_r = np.array([0, 1, 2, 3])
    curr_r = np.array([0, 2, 2, 1])  # 2 of 4 flipped -> 0.5

    loop_prev = np.array([3.0, 4.0], dtype=np.float64)  # norm 5
    loop_curr = np.array([4.0, 4.0], dtype=np.float64)  # delta norm 1 -> 0.2
    adam_v = np.array([1.0, 3.0, 5.0], dtype=np.float64)

    snap = analyze_layer_step(
        "r1",
        7,
        2,
        "attn_o",
        weight=w,
        grad=g,
        update=u,
        activations=acts,
        residual_in=res_in,
        branch_out=br_out,
        prev_layer_hidden=prev_h,
        attn_probs=attn_probs,
        attn_logits=attn_logits,
        router_assignments=curr_r,
        prev_router_assignments=prev_r,
        loop_pass_idx=1,
        loop_prev_hidden=loop_prev,
        loop_curr_hidden=loop_curr,
        loop_exit_nll=1.42,
        adam_v=adam_v,
        prev_grad=prev_g,
    )
    assert snap.param_norm == pytest.approx(5.0, rel=1e-12)
    assert snap.grad_norm == pytest.approx(1.0, rel=1e-12)
    assert snap.update_to_weight_ratio == pytest.approx(0.1, rel=1e-12)
    assert snap.grad_cos_sim == pytest.approx(0.0, abs=1e-12)
    assert snap.act_max == pytest.approx(3.0, rel=1e-12)
    assert snap.dead_unit_frac == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert snap.max_attn_logit == pytest.approx(5.5, rel=1e-12)
    assert snap.residual_branch_ratio == pytest.approx(0.2, rel=1e-12)
    expected_cos = 28.0 / (math.sqrt(32.0) * 5.0)
    assert snap.layer_delta_cos_sim == pytest.approx(expected_cos, rel=1e-12)
    assert snap.attn_sink_mass == pytest.approx((1.0 + 0.5 + 0.25) / 3.0, rel=1e-12)
    assert snap.mean_attended_dist == pytest.approx((0.0 + 0.5 + 0.75) / 3.0, rel=1e-12)
    expected_h = (
        0.0
        + math.log(2.0)
        + (-(0.25 * math.log(0.25) + 0.25 * math.log(0.25) + 0.5 * math.log(0.5)))
    ) / 3.0
    assert snap.attn_head_entropy == pytest.approx(expected_h, rel=1e-12)
    assert snap.router_flip_rate == pytest.approx(0.5, rel=1e-12)
    assert snap.loop_pass_idx == 1
    assert snap.loop_residual_delta == pytest.approx(0.2, rel=1e-12)
    assert snap.loop_exit_nll == pytest.approx(1.42, rel=1e-12)
    assert snap.adam_v_mean == pytest.approx(3.0, rel=1e-12)

    # Check layer_delta_cos_sim using residual_in + branch_out when activations omitted
    snap_cos = analyze_layer_step(
        "r1",
        7,
        2,
        "mlp",
        residual_in=res_in,
        branch_out=br_out,
        prev_layer_hidden=prev_h,
    )
    # (res_in + br_out) = diag(4, 4); prev_h = diag(3, 4) -> cos = (12+16)/(sqrt(32)*5)
    expected_cos = 28.0 / (math.sqrt(32.0) * 5.0)
    assert snap_cos.layer_delta_cos_sim == pytest.approx(expected_cos, rel=1e-12)

    # Zero residual_in & loop_prev_hidden return None safely
    snap_zero = analyze_layer_step(
        "r1",
        7,
        2,
        "mlp",
        residual_in=np.zeros((2, 2)),
        branch_out=np.ones((2, 2)),
        loop_prev_hidden=np.zeros(4),
        loop_curr_hidden=np.ones(4),
    )
    assert snap_zero.residual_branch_ratio is None
    assert snap_zero.loop_residual_delta is None

    # KV-cached causal decode (q_len=1 < k_len=4): query sits at position k_len - q_len = 3.
    decode_sink = analyze_layer_step(
        "r1",
        7,
        2,
        "attn_o",
        attn_probs=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    assert decode_sink.mean_attended_dist == pytest.approx(3.0, rel=1e-12)
    decode_local = analyze_layer_step(
        "r1",
        7,
        2,
        "attn_o",
        attn_probs=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    )
    assert decode_local.mean_attended_dist == pytest.approx(0.0, abs=1e-12)

    assert set(snap.to_telemetry_row()) == _sql_table_columns("layer_metrics")


# ---------------------------------------------------------------------------
# Cross-OS Steering IPC & Weight-Nudge Rollback Guard
# ---------------------------------------------------------------------------


def test_steering_source_has_no_bare_posix_signals() -> None:
    tree = ast.parse(STEERING_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert not (
                node.value.id == "signal" and node.attr in {"SIGUSR1", "SIGUSR2", "SIGHUP"}
            ), f"Found bare signal.{node.attr} at line {node.lineno}"


def test_file_steering_channel_round_trip_and_cross_os_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orch = FileSteeringChannel(tmp_path / "ctrl", "run-alpha")
    worker = FileSteeringChannel(tmp_path / "ctrl", "run-alpha")

    cmd1 = SteerCommand(
        command_id="cmd-001",
        run_id="run-alpha",
        action=SteerActionKind.EXTEND_TOKENS,
        payload={"extra_tokens": 50_000_000},
    )
    cmd2 = SteerCommand(
        command_id="cmd-002",
        run_id="run-alpha",
        action=SteerActionKind.FORK_WSD_COOLDOWN,
        payload={"cooldown_steps": 500},
    )
    p1 = orch.send_command(cmd1)
    # Use a fresh instance to verify sequence monotonicity persists on disk.
    orch2 = FileSteeringChannel(tmp_path / "ctrl", "run-alpha")
    p2 = orch2.send_command(cmd2)
    assert p1.name < p2.name

    polled = worker.poll_commands()
    assert [c.command_id for c in polled] == ["cmd-001", "cmd-002"]
    assert polled[0].action is SteerActionKind.EXTEND_TOKENS
    assert polled[1].action is SteerActionKind.FORK_WSD_COOLDOWN

    # At-most-once consumption: polling again returns nothing.
    assert worker.poll_commands() == []

    # Ack round-trip
    worker.write_ack(
        SteerAck(
            command_id="cmd-001",
            run_id="run-alpha",
            action=SteerActionKind.EXTEND_TOKENS,
            accepted=True,
            step=120,
            detail="extended horizon",
        )
    )
    acks = orch.read_acks()
    assert len(acks) == 1
    assert acks[0].command_id == "cmd-001"
    assert acks[0].accepted is True
    assert acks[0].step == 120

    # Simulate Windows where signal.SIGUSR1 does not exist.
    monkeypatch.setattr(signal, "SIGUSR1", None, raising=False)
    assert register_wakeup_handler(lambda: None, signal_name="SIGUSR1") is False
    cmd3 = SteerCommand(
        command_id="cmd-003",
        run_id="run-alpha",
        action=SteerActionKind.PRUNE,
    )
    orch.send_command(cmd3, target_pid=999_999)
    assert [c.command_id for c in worker.poll_commands()] == ["cmd-003"]

    # Nonexistent signal name never raises.
    assert register_wakeup_handler(lambda: None, signal_name="SIG_DOES_NOT_EXIST") is False


def test_weight_nudge_guard_rollback_and_washout(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    guard = WeightNudgeGuard(store, rollback_bpb_spike=0.05)

    orig_weights = b"original-checkpoint-weights-v1"
    rec = guard.snapshot_pre_nudge("run-nudge", 400, orig_weights, metadata={"note": "spectral"})
    assert rec.kind == "pre_nudge_checkpoint"
    assert rec.run_id == "run-nudge"
    assert rec.step == 400

    # Spike above threshold -> rollback and exact original bytes restored
    rolled_back, restored = guard.evaluate_post_0step(
        pre_val_bpb=0.60,
        post_0step_val_bpb=0.68,
        rollback_key=rec.key,
    )
    assert rolled_back is True
    assert restored == orig_weights

    # NaN BPB -> rollback triggered
    rolled_back_nan, restored_nan = guard.evaluate_post_0step(
        pre_val_bpb=0.60,
        post_0step_val_bpb=float("nan"),
        rollback_key=rec.key,
    )
    assert rolled_back_nan is True
    assert restored_nan == orig_weights

    # Small increase within tolerance or improvement -> kept
    kept, none_bytes = guard.evaluate_post_0step(
        pre_val_bpb=0.60,
        post_0step_val_bpb=0.58,
        rollback_key=rec.key,
    )
    assert kept is False
    assert none_bytes is None

    # Washout survival checks
    assert guard.evaluate_washout_survival(0.60, 0.56, 0.57) is True  # retained 75%
    assert guard.evaluate_washout_survival(0.60, 0.56, 0.595) is False  # retained 12.5% < 25%
    assert guard.evaluate_washout_survival(0.60, 0.56, 0.61) is False  # worse than pre
    assert guard.evaluate_washout_survival(0.60, 0.62, 0.55) is False  # no initial step-0 gain


# ---------------------------------------------------------------------------
# AsyncTelemetryFlusher & TrainingTelemetrySession End-to-End
# ---------------------------------------------------------------------------


def test_async_telemetry_flusher_backoff_and_clean_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flusher = TelemetrySpoolFlusher(tmp_path / "spool", tmp_path / "parquet")
    calls = 0

    def _flaky_flush() -> FlushReport:
        nonlocal calls
        calls += 1
        if calls == 1:
            return FlushReport(files_flushed=0, bytes_flushed=0, failed_files=["seg.parquet"])
        return FlushReport(files_flushed=1, bytes_flushed=128, failed_files=[])

    monkeypatch.setattr(flusher, "flush_once", _flaky_flush)
    bg = AsyncTelemetryFlusher(flusher, flush_interval_sec=0.05, retry_backoff_max_sec=0.1)
    bg.start()
    try:
        deadline = time.monotonic() + 2.0
        while calls < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert calls >= 2
        assert bg.consecutive_failures == 0
    finally:
        bg.stop(flush_final=False)

    assert bg.is_running is False


def test_training_telemetry_session_end_to_end_duckdb(tmp_path: Path) -> None:
    cfg = _build_temp_cfg(tmp_path, flush_interval_sec=1)
    frontier = PowerLawFrontier(irreducible_e=0.20, scale_a=10.0, alpha=0.25)
    run_id = "run-e2e-01"
    rng = np.random.default_rng(123)
    control_dir = tmp_path / "control"

    orch_channel = FileSteeringChannel(control_dir, run_id)
    orch_channel.send_command(
        SteerCommand(
            command_id="steer-1",
            run_id=run_id,
            action=SteerActionKind.APPLY_WEIGHT_NUDGE,
            payload={"layer": 0},
        )
    )

    last_row: dict[str, Any] = {}
    with TrainingTelemetrySession(
        cfg,
        run_id=run_id,
        node_id="node-cpu-01",
        hardware_sku="CPU-TEST",
        frontier=frontier,
        bpb_stderr=0.01,
        control_dir=control_dir,
        auto_flush=True,
        flush_interval_sec=0.1,
        spike_window_size=15,
        spike_z_threshold=3.5,
        spike_min_warmup_steps=5,
        probe_gpu=False,
    ) as sess:
        # 6 steady steps + 1 spike step + 1 NaN step
        losses = [2.00, 1.99, 2.01, 2.00, 1.99, 2.00, 6.50, float("nan")]
        for step, loss in enumerate(losses):
            direct_flops = 1e6 * float(step + 1)
            bpb = 0.50 if not math.isfinite(loss) else 0.50 - 0.005 * step
            last_row = sess.log_step(
                step,
                tokens_seen=1024 * (step + 1),
                direct_flops=direct_flops,
                all_in_flops=direct_flops * 1.1,
                wallclock_gpu_hours=0.01 * float(step + 1),
                lr=3e-4,
                train_loss=loss,
                train_bpb=bpb,
                val_bpb_overall=bpb + 0.01,
                ts=datetime(2026, 12, 23, 12, 0, step, tzinfo=UTC),
            )

        assert last_row["nan_inf_count"] == 1
        # Verify frontier metrics computed on finite step
        sample_row = sess.log_step(
            8,
            tokens_seen=1024 * 9,
            direct_flops=1e6 * 9,
            all_in_flops=1.1e6 * 9,
            wallclock_gpu_hours=0.09,
            lr=3e-4,
            train_loss=2.0,
            train_bpb=0.45,
            val_bpb_overall=0.46,
            ts=datetime(2026, 12, 23, 12, 0, 8, tzinfo=UTC),
        )
        assert sample_row["frontier_ref_bpb"] == pytest.approx(frontier.predict_bpb(9e6), rel=1e-12)
        assert sample_row["frontier_delta_bpb"] == pytest.approx(
            0.46 - frontier.predict_bpb(9e6), rel=1e-12
        )
        assert sample_row["frontier_delta_slope"] is not None
        assert sample_row["frontier_z_score"] == pytest.approx(
            sample_row["frontier_delta_bpb"] / 0.01, rel=1e-12
        )
        assert sample_row["live_m_flop_est"] == pytest.approx(
            frontier.invert_compute(0.46) / 9e6, rel=1e-12
        )

        # Protected provenance keys cannot be overwritten via extra_fields.
        for bad_extra in ({"run_id": "spoof"}, {"step": 999}, {"ts": datetime.now(UTC)}):
            with pytest.raises(ValueError, match="protected provenance"):
                sess.log_step(
                    9,
                    tokens_seen=1024 * 10,
                    direct_flops=1e7,
                    all_in_flops=1.1e7,
                    wallclock_gpu_hours=0.10,
                    lr=3e-4,
                    train_loss=2.0,
                    train_bpb=0.45,
                    extra_fields=bad_extra,
                )

        # Log weight spectrum, precision, optimizer, layer, resource, and eval
        w = rng.standard_normal((8, 8))
        g = rng.standard_normal((8, 8))
        q, _ = np.linalg.qr(rng.standard_normal((8, 6)))
        sess.log_weight_spectrum(0, 0, "mlp_up", w, g)
        sess.log_precision(0, 0, "weights", "fp8_e4m3", w)
        sess.log_optimizer(
            0,
            "2d_hidden",
            "muon",
            0.02,
            weight=w,
            grad=g,
            update=g * 0.01,
            momentum=g * 0.5,
            second_moment=np.abs(g) + 1e-3,
            ortho_update_matrix=q,
            opt_step_ms=2.0,
            opt_vram_gb=1.5,
            opt_flops_per_step=5e6,
        )
        sess.log_layer(
            0,
            0,
            "attn_o",
            weight=w,
            grad=g,
            update=g * 0.01,
            activations=rng.standard_normal((4, 8)),
            residual_in=rng.standard_normal((4, 8)),
            branch_out=rng.standard_normal((4, 8)) * 0.1,
            attn_probs=np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float64),
        )
        sess.log_resource(0, step_time_ms=10.0, fwd_ms=3.0, bwd_ms=5.0, opt_ms=2.0)
        sess.log_eval(
            8,
            tokens_seen=1024 * 9,
            direct_flops=9e6,
            all_in_flops=9.9e6,
            wallclock_gpu_hours=0.09,
            eval_suite_id="uncheatable_v1",
            domain="code",
            metric_name="bpb",
            value=0.46,
        )

        # Steering poll + ack
        cmds = sess.poll_steering()
        assert [c.command_id for c in cmds] == ["steer-1"]
        sess.ack_steering(cmds[0], accepted=True, step=8, detail="applied")

    # No leaked background flusher threads after context exit.
    active_flusher_threads = [
        t for t in threading.enumerate() if t.name == "reishi-telemetry-flusher" and t.is_alive()
    ]
    assert active_flusher_threads == []

    # Ack persisted cleanly.
    acks = orch_channel.read_acks()
    assert len(acks) == 1
    assert acks[0].command_id == "steer-1"
    assert acks[0].accepted is True

    # Query all published Parquet tables & analytical view via DuckDBTelemetryReader.
    parquet_root = tmp_path / "parquet"
    with DuckDBTelemetryReader(parquet_root) as reader:
        counts = reader.get_table_row_counts()
        assert counts["step_metrics"] == 9
        assert counts["weight_spectrum_metrics"] == 1
        assert counts["precision_metrics"] == 1
        assert counts["optimizer_metrics"] == 1
        assert counts["layer_metrics"] == 1
        assert counts["resource_profiles"] == 1
        assert counts["eval_results"] == 1
        assert counts["loss_anomalies"] == 2  # 1 loss_spike + 1 nan_inf

        anomalies = reader.query_metrics_sql(
            "SELECT step, anomaly_type FROM loss_anomalies ORDER BY step ASC"
        )
        assert anomalies.rows == [[6, "loss_spike"], [7, "nan_inf"]]

        opt_view = reader.query_metrics_sql(
            "SELECT run_id, optimizer_name, param_group, max_ortho_residual_err, total_opt_flops "
            "FROM v_optimizer_efficiency_summary"
        )
        assert opt_view.row_count == 1
        assert opt_view.rows[0][0] == run_id
        assert opt_view.rows[0][1] == "muon"
        assert opt_view.rows[0][2] == "2d_hidden"
        assert opt_view.rows[0][3] == pytest.approx(0.0, abs=1e-12)
        assert opt_view.rows[0][4] == pytest.approx(5e6, rel=1e-12)


def test_training_telemetry_session_registers_and_restores_wakeup_signal(tmp_path: Path) -> None:
    cfg = _build_temp_cfg(tmp_path)
    sig_name = cfg.runner.bare_metal_torchrun.posix_wakeup_signal
    posix_sig = getattr(signal, sig_name, None)
    if not isinstance(posix_sig, int):
        pytest.skip(f"{sig_name} not available on this OS")

    prev_handler = signal.getsignal(posix_sig)
    control_dir = tmp_path / "control"
    run_id = "run-wakeup-01"
    orch_channel = FileSteeringChannel(control_dir, run_id, signal_name=sig_name)

    with TrainingTelemetrySession(
        cfg,
        run_id=run_id,
        control_dir=control_dir,
        auto_flush=False,
        probe_gpu=False,
    ) as sess:
        assert sess.wakeup_event.is_set() is False
        orch_channel.send_command(
            SteerCommand(
                command_id="wake-1",
                run_id=run_id,
                action=SteerActionKind.EXTEND_TOKENS,
                payload={"extra_tokens": 1000},
            ),
            target_pid=os.getpid(),
        )
        assert sess.wakeup_event.wait(timeout=1.0) is True
        cmds = sess.poll_steering()
        assert [c.command_id for c in cmds] == ["wake-1"]
        assert sess.wakeup_event.is_set() is False

    assert signal.getsignal(posix_sig) == prev_handler
