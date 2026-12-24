"""CPU-only tests for executable SweepCoordinator and ReishiDaemon autopilot extensions."""

from __future__ import annotations

import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import sqlalchemy as sa

from reishi.common.config import (
    ArtifactStoreConfig,
    BareMetalTorchrunConfig,
    BudgetConfig,
    ReishiConfig,
    RSIConfig,
    RunnerConfig,
    TelemetrySyncConfig,
)
from reishi.common.enums import (
    ExperimentAxis,
    HardwareValidityFlag,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.connectors.literature_feed import ExternalLiteratureIngester
from reishi.orchestrator import (
    BareMetalRunnerAdapter,
    ReishiDaemon,
    SearchDimension,
    SweepAdvanceReport,
    SweepCoordinator,
    SweepState,
)
from reishi.sdk.steering import FileSteeringChannel, SteerAck, SteerActionKind
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    FrontierAnchorCreate,
    IdeaCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    AgentReview,
    ApprovalRequest,
    ClusterNode,
    ExternalLiteratureFeed,
    IdeaInbox,
    OperatorJournal,
    Run,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2612.10001v1</id>
    <published>2026-12-22T12:00:00Z</published>
    <title>Muon-FP8 Orthogonalized Pretraining at Scale</title>
    <summary>
      Combining Newton-Schulz Muon updates with FP8 mixed precision and QK-norm
      accelerates pretraining scaling laws without loss spikes.
    </summary>
    <author><name>Ada Lovelace</name></author>
    <link href="https://arxiv.org/abs/2612.10001" rel="alternate" type="text/html"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.10002v1</id>
    <published>2026-12-21T09:30:00Z</published>
    <title>Fused Triton RoPE and RMSNorm Kernels for Long-Context Attention</title>
    <summary>
      A fused Triton kernel removes HBM round-trips for rotary embeddings and
      RMSNorm, improving wallclock MFU on H100 GPUs.
    </summary>
    <author><name>Grace Hopper</name></author>
    <link href="https://arxiv.org/abs/2612.10002" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""


def _base_ts(offset_sec: int = 0) -> datetime:
    return datetime(2026, 12, 24, 12, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_sec)


def _seed_archive(
    tmp_path: Path,
    *,
    role: DatabaseRole = DatabaseRole.ORCHESTRATOR,
) -> tuple[DatabaseManager, ArchiveRepository, str, str, str]:
    db_path = tmp_path / "archive.db"
    db = DatabaseManager.from_url(f"sqlite:///{db_path}", role=role)
    db.create_schema()
    archive = ArchiveRepository(db)

    suite_id = "uncheatable_v1"
    snap_id = "snap_v1"
    fp_hash = "fp_h100_001"
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id=suite_id,
            suite_kind="uncheatable",
            manifest_sha256="sha256:manifest_proxy",
        )
    )
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="exec_code_math_v1",
            suite_kind="execution_verified",
            manifest_sha256="sha256:manifest_exec",
        )
    )
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id=snap_id,
            name="pretrain_v1",
            tokenizer_id="tok_v1",
            tokenizer_hash="tok_sha",
            total_tokens=10_000_000,
            mixture_spec={"code": 0.5, "math": 0.5},
        )
    )
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash=fp_hash,
            hardware_sku="8xH100-SXM5-80GB",
            gpu_count=8,
            interconnect="nvlink",
            container_digest="sha256:img",
            framework_version="2.6.0",
            driver_or_runtime_version="560",
            dataset_snapshot_id=snap_id,
            tokenizer_hash="tok_sha",
            eval_harness_sha="sha_eval",
            dataloader_seed=42,
            is_calibrated=True,
        )
    )
    return db, archive, suite_id, snap_id, fp_hash


def _create_exp_and_run(
    archive: ArchiveRepository,
    *,
    run_id: str,
    title: str,
    axis: ExperimentAxis,
    fp_hash: str,
    snap_id: str,
    tier: RunTier = RunTier.T2_SWEEP,
    status: RunStatus = RunStatus.COMPLETED,
    hw_flag: HardwareValidityFlag = HardwareValidityFlag.CLEAN,
    config_json: dict[str, object] | None = None,
    preflight_report: dict[str, object] | None = None,
    m_flop: float | None = None,
    m_wallclock: float | None = None,
    direct_flops: float = 1e16,
    all_in_flops: float = 1.1e16,
    wallclock_gpu_hours: float = 0.5,
    causality_check_passed: bool | None = True,
    is_pareto_frontier: bool = False,
    compared_anchor_id: str | None = None,
) -> tuple[str, str]:
    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title=title,
            axis=axis,
            hypothesis=f"Hypothesis for {title}",
            minimal_diff_summary=f"Minimal diff for {title}",
            base_git_sha="a" * 40,
            config_json=dict(config_json) if config_json is not None else {"title": title},
        )
    )
    archive.create_run(
        RunCreate(
            run_id=run_id,
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            compared_anchor_id=compared_anchor_id,
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=tier,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000,
            status=status,
            hardware_validity_flag=hw_flag,
            preflight_report=dict(preflight_report) if preflight_report is not None else {},
        )
    )
    archive.update_run(
        run_id,
        RunSummaryUpdate(
            direct_flops=direct_flops,
            all_in_flops=all_in_flops,
            wallclock_gpu_hours=wallclock_gpu_hours,
            m_flop=m_flop,
            m_wallclock=m_wallclock,
            causality_check_passed=causality_check_passed,
            is_pareto_frontier=is_pareto_frontier,
        ),
    )
    return exp.experiment_id, run_id


def _make_cfg(tmp_path: Path, *, budget: BudgetConfig | None = None) -> ReishiConfig:
    return ReishiConfig(
        artifact_store=ArtifactStoreConfig(
            local_root=str(tmp_path / "artifacts"),
            min_free_disk_gb=0.01,
        ),
        telemetry_sync=TelemetrySyncConfig(spool_dir=str(tmp_path / "spool")),
        budget=budget if budget is not None else BudgetConfig(),
        runner=RunnerConfig(
            worktree_root=str(tmp_path / "worktrees"),
            bare_metal_torchrun=BareMetalTorchrunConfig(
                cuda_visible_devices="0",
                deadlock_hang_timeout_sec=300,
            ),
        ),
        rsi=RSIConfig(
            enable_adversarial_skeptic=True,
            enable_external_literature_feed=True,
            export_verified_rl_trajectories=True,
            transfer_drift_check_every_n_promotions=3,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Executable SweepCoordinator: BO/Surrogate + ASHA + FileSteeringChannel
# ---------------------------------------------------------------------------


def test_sweep_coordinator_plan_surrogate_budget_and_asha_lifecycle(tmp_path: Path) -> None:
    db, archive, _suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    parquet_root.mkdir()
    control_root = tmp_path / "control"
    state_dir = tmp_path / "sweeps"
    cfg = _make_cfg(
        tmp_path,
        budget=BudgetConfig(
            max_daily_gpu_hours=50.0,
            max_weekly_gpu_hours=200.0,
            max_single_run_gpu_hours=24.0,
            max_sweep_gpu_hours=16.0,
            max_parallel_arms=8,
        ),
    )

    try:
        # Seed 5 historical completed runs so ArchiveSurrogatePrior fits
        hist_lrs = [1e-4, 3e-4, 1e-3, 3e-3, 8e-3]
        hist_ms = [1.05, 1.18, 1.32, 1.24, 1.02]
        for idx, (lr, m_val) in enumerate(zip(hist_lrs, hist_ms, strict=True)):
            _create_exp_and_run(
                archive,
                run_id=f"hist_r_{idx}",
                title=f"Historical opt run {idx}",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                fp_hash=fp_hash,
                snap_id=snap_id,
                config_json={"lr": lr, "weight_decay": 0.05 + 0.02 * idx},
                m_flop=m_val,
                wallclock_gpu_hours=1.0,
            )

        target_exp, _ = archive.create_experiment(
            ExperimentCreate(
                title="Muon LR and WD sweep",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Optimal Muon LR lies in [1e-4, 1e-2] with wide basin.",
                minimal_diff_summary="Tune lr and weight_decay",
                base_git_sha="b" * 40,
                config_json={"optimizer": "muon"},
            )
        )

        dims = [
            SearchDimension(name="lr", low=1e-4, high=1e-2, log_scale=True),
            SearchDimension(name="weight_decay", low=0.01, high=0.20, log_scale=False),
        ]

        with DuckDBTelemetryReader(parquet_root) as reader:
            coord = SweepCoordinator(
                cfg,
                db,
                archive=archive,
                telemetry_reader=reader,
                control_root=control_root,
                state_dir=state_dir,
                base_dir=tmp_path,
            )

            # Missing experiment fails cleanly
            with pytest.raises(LookupError, match="not found"):
                coord.plan_sweep("nonexistent-exp", dims)

            # Exceeding max_sweep_gpu_hours raises ValueError
            with pytest.raises(ValueError, match="single sweep cap"):
                coord.plan_sweep(
                    target_exp.experiment_id,
                    dims,
                    n_arms=6,
                    budget_cap_gpu_hours=20.0,
                )

            # Plan 6-arm sweep with auto-resolved fingerprint + snapshot and surrogate prior
            state: SweepState = coord.plan_sweep(
                target_exp.experiment_id,
                dims,
                n_arms=6,
                min_resource=100_000.0,
                max_resource=900_000.0,
                reduction_factor=3,
                tier=RunTier.OPT_LR_SWEEP,
                budget_cap_gpu_hours=12.0,
                use_surrogate=True,
                enqueue_runs=True,
                seed=42,
                sweep_id="sweep_muon_01",
            )
            assert state.sweep_id == "sweep_muon_01"
            assert state.status == "active"
            assert state.rungs == [100_000.0, 300_000.0, 900_000.0]
            assert len(state.arms) == 6
            assert (state_dir / "sweep_muon_01.json").is_file()

            # Surrogate predictions + queued runs with preflight metadata populated
            for arm in state.arms:
                assert arm.run_id is not None
                assert arm.predicted_m_flop is not None and arm.predicted_m_flop > 0.0
                assert arm.expected_improvement is not None and arm.expected_improvement >= 0.0
                db_run = archive.get_run(arm.run_id)
                assert db_run is not None
                assert db_run.status == RunStatus.QUEUED.value
                assert db_run.preflight_report["sweep_id"] == "sweep_muon_01"
                assert db_run.preflight_report["arm_id"] == arm.arm_id
                assert db_run.preflight_report["rungs"] == [100_000.0, 300_000.0, 900_000.0]
                assert "lr" in db_run.preflight_report["sweep_arm_config"]

            assert len(coord.list_sweeps(status="active")) == 1
            assert coord.get_sweep("sweep_muon_01").sweep_id == "sweep_muon_01"
            with pytest.raises(LookupError):
                coord.get_sweep("missing_sweep")

            # Feed first 3 arms via real Parquet step_metrics and remaining 3 via observations
            # Assign lowest losses to arms 0 and 1 (both within 2% of min_loss for basin width > 0)
            writer = ParquetTelemetryWriter(parquet_root)
            rung0_losses = [1.50, 1.52, 2.10, 2.30, 2.45, 2.80]
            ts = _base_ts()
            for idx in range(3):
                arm = state.arms[idx]
                assert arm.run_id is not None
                writer.write_row(
                    "step_metrics",
                    {
                        "run_id": arm.run_id,
                        "step": 100,
                        "ts": ts,
                        "tokens_seen": 100_000,
                        "direct_flops": 1e15,
                        "all_in_flops": 1e15,
                        "wallclock_gpu_hours": 0.1,
                        "train_loss": rung0_losses[idx] + 0.1,
                        "train_bpb": rung0_losses[idx] + 0.05,
                        "val_bpb_overall": rung0_losses[idx],
                        "lr": arm.config["lr"],
                    },
                )
            writer.flush()

            explicit_obs = {
                state.arms[idx].arm_id: (100_000.0, rung0_losses[idx]) for idx in range(3, 6)
            }
            rep1: SweepAdvanceReport = coord.advance_sweep(
                "sweep_muon_01",
                observations=explicit_obs,
                issue_prune_commands=True,
            )
            assert rep1.status == "active"
            assert sorted(rep1.newly_promoted_arms) == ["arm_00", "arm_01"]
            assert sorted(rep1.newly_pruned_arms) == ["arm_02", "arm_03", "arm_04", "arm_05"]
            assert len(rep1.steering_commands_sent) == 4
            assert rep1.best_arm_id == "arm_00"
            assert rep1.best_loss == pytest.approx(1.50)
            assert rep1.lr_basin_width_log10 > 0.0

            # Verify real PRUNE SteerCommands written over FileSteeringChannel for pruned arms
            for idx in range(2, 6):
                arm = state.arms[idx]
                assert arm.run_id is not None
                channel = FileSteeringChannel(control_root, arm.run_id)
                cmds = channel.poll_commands()
                assert len(cmds) == 1
                assert cmds[0].action == SteerActionKind.PRUNE
                assert cmds[0].payload["sweep_id"] == "sweep_muon_01"
                # Write ack so a fresh advance never duplicates
                channel.write_ack(
                    SteerAck(
                        command_id=cmds[0].command_id,
                        run_id=arm.run_id,
                        action=SteerActionKind.PRUNE,
                        accepted=True,
                        step=100,
                    )
                )

            # Promoted arms did NOT get PRUNE commands
            for idx in range(2):
                arm = state.arms[idx]
                assert arm.run_id is not None
                assert FileSteeringChannel(control_root, arm.run_id).poll_commands() == []

            # Advance surviving arms to max_resource -> sweep completes cleanly
            rep2 = coord.advance_sweep(
                "sweep_muon_01",
                observations={
                    "arm_00": (900_000.0, 1.31),
                    "arm_01": (900_000.0, 1.24),
                },
            )
            assert rep2.status == "completed"
            assert rep2.newly_pruned_arms == []
            assert rep2.steering_commands_sent == []
            assert sorted(rep2.completed_arms) == ["arm_00", "arm_01"]
            assert rep2.best_arm_id == "arm_01"
            assert rep2.best_loss == pytest.approx(1.24)

            final_state = coord.get_sweep("sweep_muon_01")
            assert final_state.status == "completed"
            assert final_state.best_arm_id == "arm_01"
            assert final_state.best_config == state.arms[1].config
            assert coord.list_sweeps(status="active") == []
            assert len(coord.list_sweeps(status="completed")) == 1

            # Re-advancing a completed sweep is a clean idempotent no-op
            rep3 = coord.advance_sweep("sweep_muon_01")
            assert rep3.status == "completed"
            assert rep3.newly_pruned_arms == []
            assert rep3.steering_commands_sent == []

            # Verify journal entries logged for planning + pruning
            with db.session() as sess:
                journals = list(sess.execute(sa.select(OperatorJournal)).scalars())
            assert any(j.action_type == "run_submitted" for j in journals)
            assert sum(1 for j in journals if j.action_type == "run_steered") == 4

            # Budget check when daily budget is nearly exhausted:
            # enqueue_runs=True fails, enqueue_runs=False succeeds (requested_gpu_hours=0.0)
            _create_exp_and_run(
                archive,
                run_id="big_spend_run",
                title="Heavy daily spend",
                axis=ExperimentAxis.ARCHITECTURE,
                fp_hash=fp_hash,
                snap_id=snap_id,
                wallclock_gpu_hours=42.0,
            )
            with pytest.raises(ValueError, match="Budget check failed"):
                coord.plan_sweep(
                    target_exp.experiment_id,
                    dims,
                    n_arms=3,
                    budget_cap_gpu_hours=10.0,
                    enqueue_runs=True,
                    sweep_id="sweep_over_daily",
                )
            dry_state = coord.plan_sweep(
                target_exp.experiment_id,
                dims,
                n_arms=3,
                budget_cap_gpu_hours=10.0,
                enqueue_runs=False,
                sweep_id="sweep_dry_plan",
            )
            assert dry_state.sweep_id == "sweep_dry_plan"
            assert all(a.run_id is None for a in dry_state.arms)
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 2. ReishiDaemon End-to-End: Autopilot + Dispatch + Sweeps + Promotion
# ---------------------------------------------------------------------------


def test_reishi_daemon_autopilot_dispatch_sweep_and_promotion_orchestrator(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    artifact_root = tmp_path / "artifacts"
    control_root = tmp_path / "control"
    sweep_state_dir = tmp_path / "sweeps"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(artifact_root)
    cfg = _make_cfg(tmp_path)
    now = _base_ts()

    try:
        # 1. Register ClusterNodes (bare_metal push + colab_pull ephemeral)
        with db.session() as sess:
            sess.add(
                ClusterNode(
                    node_id="h100-node-01",
                    connector_kind="bare_metal",
                    dispatch_mode="push",
                    hardware_sku="8xH100-SXM5-80GB",
                    allowed_tiers=["T2_sweep", "T3_validation", "opt_lr_sweep"],
                    total_gpus=8,
                    free_gpus=8,
                    gpu_cost_per_hour_usd=2.50,
                    free_disk_gb=500.0,
                    health_status="healthy",
                    last_heartbeat_at=now,
                )
            )
            sess.add(
                ClusterNode(
                    node_id="colab-t4-01",
                    connector_kind="colab_pull",
                    dispatch_mode="pull_ephemeral",
                    hardware_sku="1xT4-16GB",
                    allowed_tiers=["T0_probe", "T1_proxy"],
                    total_gpus=1,
                    free_gpus=1,
                    gpu_cost_per_hour_usd=0.20,
                    free_disk_gb=200.0,
                    session_expires_at=now + timedelta(hours=6),
                    health_status="healthy",
                    last_heartbeat_at=now,
                )
            )

        # 2. Seed active FrontierAnchor
        _, anchor_run_id = _create_exp_and_run(
            archive,
            run_id="run_frontier_base",
            title="Baseline frontier",
            axis=ExperimentAxis.ARCHITECTURE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.0,
            m_wallclock=1.0,
            is_pareto_frontier=True,
        )
        base_anchor = archive.promote_frontier_anchor(
            FrontierAnchorCreate(
                version_tag="frontier-v001",
                fingerprint_hash=fp_hash,
                hardware_sku="8xH100-SXM5-80GB",
                eval_suite_id=suite_id,
                axis_type="direct_flops",
                schedule_phase="decayed",
                promoted_from_run_id=anchor_run_id,
                curve_fit_params={"irreducible_e": 0.20, "scale_a": 10.0, "alpha": 0.10},
                interpolated_surface={},
                noise_model_params={"bpb_stderr": 0.005},
            )
        )

        # 3. Seed IdeaInbox (1 novel idea + 1 duplicate idea)
        archive.enqueue_idea(
            IdeaCreate(
                title="Test QK-Norm with Spectral Clamping",
                description="Apply spectral clamping alongside QK-Norm to prevent attention logit growth.",
                axis=ExperimentAxis.PRECISION_STABILITY,
                priority=95,
            )
        )
        archive.enqueue_idea(
            IdeaCreate(
                title="Test QK-Norm with Spectral Clamping",
                description="Apply spectral clamping alongside QK-Norm to prevent attention logit growth.",
                axis=ExperimentAxis.PRECISION_STABILITY,
                priority=80,
            )
        )

        # 4. Seed two queued runs: one real launch_command (bare_metal), one pull-routed
        marker_file = tmp_path / "launched_ok.txt"
        launch_cmd = [
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker_file)!r}).write_text('ran', encoding='utf-8')",
        ]
        _, launch_run_id = _create_exp_and_run(
            archive,
            run_id="run_queued_launch",
            title="Queued bare-metal launch run",
            axis=ExperimentAxis.KERNELS,
            fp_hash=fp_hash,
            snap_id=snap_id,
            tier=RunTier.T2_SWEEP,
            status=RunStatus.QUEUED,
            preflight_report={
                "launch_command": launch_cmd,
                "working_dir": str(tmp_path),
            },
        )
        cfg.runner.zone_c_immutable_paths.append("protected/")
        blocked_marker = tmp_path / "should_not_run"
        _, blocked_run_id = _create_exp_and_run(
            archive,
            run_id="run_protected",
            title="Protected launch",
            axis=ExperimentAxis.KERNELS,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.QUEUED,
            preflight_report={
                "changed_paths": ["protected/eval.py"],
                "launch_command": [
                    sys.executable, "-c", f"from pathlib import Path; Path({str(blocked_marker)!r}).touch()"
                ],
            },
        )
        _, routed_run_id = _create_exp_and_run(
            archive,
            run_id="run_queued_pull",
            title="Queued pull-worker probe",
            axis=ExperimentAxis.ATTENTION,
            fp_hash=fp_hash,
            snap_id=snap_id,
            tier=RunTier.T0_PROBE,
            status=RunStatus.QUEUED,
            preflight_report={},
        )

        # 5. Seed a clean winning candidate + a confounded candidate (Skeptic must block)
        winner_exp_id, winner_run_id = _create_exp_and_run(
            archive,
            run_id="run_winner_clean",
            title="Clean winning fused kernel",
            axis=ExperimentAxis.KERNELS,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.COMPLETED,
            m_flop=1.35,
            m_wallclock=1.28,
            causality_check_passed=True,
            is_pareto_frontier=False,
            compared_anchor_id=base_anchor.anchor_id,
        )
        _, confounded_run_id = _create_exp_and_run(
            archive,
            run_id="run_winner_leaky",
            title="Leaky confounded run",
            axis=ExperimentAxis.ATTENTION,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.COMPLETED,
            m_flop=1.55,
            m_wallclock=1.50,
            causality_check_passed=False,
            is_pareto_frontier=False,
            compared_anchor_id=base_anchor.anchor_id,
        )

        # 6. Plan an active 3-arm sweep and write rung-0 Parquet metrics
        sweep_exp, _ = archive.create_experiment(
            ExperimentCreate(
                title="Daemon-managed LR sweep",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Find optimal LR for daemon sweep test",
                minimal_diff_summary="Sweep LR",
                base_git_sha="c" * 40,
                config_json={"sweep": True},
            )
        )
        with DuckDBTelemetryReader(parquet_root) as reader:
            coord = SweepCoordinator(
                cfg,
                db,
                archive=archive,
                telemetry_reader=reader,
                control_root=control_root,
                state_dir=sweep_state_dir,
                base_dir=tmp_path,
            )
            sweep_state = coord.plan_sweep(
                sweep_exp.experiment_id,
                [SearchDimension(name="lr", low=1e-4, high=1e-2, log_scale=True)],
                n_arms=3,
                min_resource=50_000.0,
                max_resource=450_000.0,
                reduction_factor=3,
                use_surrogate=False,
                enqueue_runs=True,
                sweep_id="sweep_daemon_01",
            )
            writer = ParquetTelemetryWriter(parquet_root)
            for idx, loss_val in enumerate([1.40, 2.20, 2.50]):
                arm = sweep_state.arms[idx]
                assert arm.run_id is not None
                # Mark sweep arm runs as already running so dispatcher focuses on queued runs
                archive.update_run(arm.run_id, RunSummaryUpdate(status=RunStatus.RUNNING))
                with db.session() as sess:
                    r_obj = sess.get(Run, arm.run_id)
                    assert r_obj is not None
                    r_obj.started_at = now
                    r_obj.heartbeat_at = now
                writer.write_row(
                    "step_metrics",
                    {
                        "run_id": arm.run_id,
                        "step": 50,
                        "ts": now,
                        "tokens_seen": 50_000,
                        "direct_flops": 1e15,
                        "all_in_flops": 1e15,
                        "wallclock_gpu_hours": 0.05,
                        "train_loss": loss_val + 0.1,
                        "train_bpb": loss_val,
                        "val_bpb_overall": loss_val,
                        "lr": arm.config["lr"],
                    },
                )
            writer.flush()

            runner = BareMetalRunnerAdapter(
                cfg,
                target_repo_path=tmp_path,
                control_root=control_root,
                base_dir=tmp_path,
            )
            daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                control_root=control_root,
                enable_autopilot=True,
                auto_dispatch_queued_runs=True,
                auto_advance_sweeps=True,
                auto_promote_winners=True,
                runner_adapter=runner,
                sweep_state_dir=sweep_state_dir,
            )

            tick1 = daemon.run_once(now=now, current_free_disk_gb=200.0)
            assert tick1.errors == []

            # Autopilot picked up novel idea from inbox
            assert tick1.autopilot_cycle is not None
            assert tick1.autopilot_cycle["action_taken"] == "queued_experiment"
            assert tick1.autopilot_cycle["experiment_id"] is not None

            # Dispatcher launched bare_metal command and routed pull-ephemeral run
            assert launch_run_id in tick1.dispatched_runs
            assert routed_run_id in tick1.dispatched_runs

            launched_row = archive.get_run(launch_run_id)
            assert launched_row is not None
            assert launched_row.status == RunStatus.RUNNING.value
            gate = launched_row.preflight_report["dispatch_preflight"]
            assert gate["passed"] and gate["checks"][0]["name"] == "three_zone_governance"
            assert launched_row.preflight_report["launch_command"] == launch_cmd
            blocked = archive.get_run(blocked_run_id)
            assert blocked is not None and blocked.status == "failed"
            assert blocked.preflight_report["dispatch_preflight"]["passed"] is False
            assert blocked.exit_classification == "protected_path_blocked"
            assert blocked_run_id not in tick1.dispatched_runs
            assert not blocked_marker.exists()
            assert launched_row.node_id == "h100-node-01"
            assert launched_row.started_at is not None
            assert launched_row.heartbeat_at is not None
            if os.name != "nt":
                assert launched_row.worker_pgid is not None and launched_row.worker_pgid > 0

            # Wait briefly for tiny Python subprocess to write marker & finish cleanly
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = runner.status(launch_run_id)
                if snap.status == RunStatus.COMPLETED:
                    break
                time.sleep(0.05)
            assert runner.status(launch_run_id).status == RunStatus.COMPLETED
            assert marker_file.read_text(encoding="utf-8") == "ran"

            routed_row = archive.get_run(routed_run_id)
            assert routed_row is not None
            assert routed_row.status == RunStatus.QUEUED.value
            assert routed_row.node_id == "colab-t4-01"

            # Sweep advanced & pruned bottom 2 arms with real PRUNE steering commands
            assert "sweep_daemon_01" in tick1.sweeps_advanced
            after_sweep = coord.get_sweep("sweep_daemon_01")
            assert after_sweep.arms[0].status == "promoted"
            assert after_sweep.arms[1].status == "pruned"
            assert after_sweep.arms[2].status == "pruned"
            assert after_sweep.arms[1].run_id is not None
            prune_cmds = FileSteeringChannel(control_root, after_sweep.arms[1].run_id).poll_commands()
            assert len(prune_cmds) == 1
            assert prune_cmds[0].action == SteerActionKind.PRUNE

            # Auto-promoter audited & promoted clean winner, blocked leaky run
            assert tick1.promoted_runs == [winner_run_id]
            assert confounded_run_id not in tick1.promoted_runs
            assert tick1.promotion_requests_created == []

            promoted_run = archive.get_run(winner_run_id)
            promoted_exp = archive.get_experiment(winner_exp_id)
            assert promoted_run is not None and promoted_run.is_pareto_frontier is True
            assert promoted_exp is not None and promoted_exp.verdict == Verdict.CONFIRMED.value
            assert len(archive.get_multiplier_waterfall()) == 1

            with db.session() as sess:
                reviews = list(sess.execute(sa.select(AgentReview)).scalars())
            verdicts_by_run = {r.run_id: r.verdict for r in reviews}
            assert verdicts_by_run[winner_run_id] == "approve_promotion"
            assert verdicts_by_run[confounded_run_id] == "reject_confounded"

            # Tick 2: duplicate idea skipped, routed run NOT re-dispatched, winner NOT re-promoted
            tick2 = daemon.run_once(now=now + timedelta(seconds=10), current_free_disk_gb=200.0)
            assert tick2.errors == []
            assert tick2.autopilot_cycle is not None
            assert tick2.autopilot_cycle["action_taken"] == "skipped_duplicate"
            assert routed_run_id not in tick2.dispatched_runs
            assert tick2.promoted_runs == []
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 3. 3-Tier Role Isolation under MCP_OPERATOR & No-Anchor Fallback
# ---------------------------------------------------------------------------


def test_reishi_daemon_auto_promote_role_isolation_and_no_anchor_fallback(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    artifact_root = tmp_path / "artifacts"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(artifact_root)
    cfg = _make_cfg(tmp_path)
    now = _base_ts()

    try:
        # Case A: ORCHESTRATOR with NO active FrontierAnchor yet -> creates ApprovalRequest
        _, no_anchor_run_id = _create_exp_and_run(
            archive,
            run_id="run_win_no_anchor",
            title="Winner before initial frontier anchor",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.25,
            m_wallclock=1.20,
        )
        with DuckDBTelemetryReader(parquet_root) as reader:
            orch_daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                auto_promote_winners=True,
            )
            tick_no_anchor = orch_daemon.run_once(now=now, current_free_disk_gb=200.0)
            assert tick_no_anchor.errors == []
            assert tick_no_anchor.promoted_runs == []
            assert len(tick_no_anchor.promotion_requests_created) == 1

            # Seed an active FrontierAnchor + a second winning run
            _, anchor_run_id = _create_exp_and_run(
                archive,
                run_id="run_base_anchor",
                title="Base frontier anchor",
                axis=ExperimentAxis.ARCHITECTURE,
                fp_hash=fp_hash,
                snap_id=snap_id,
                m_flop=1.0,
                is_pareto_frontier=True,
            )
            archive.promote_frontier_anchor(
                FrontierAnchorCreate(
                    version_tag="frontier-v001",
                    fingerprint_hash=fp_hash,
                    hardware_sku="8xH100-SXM5-80GB",
                    eval_suite_id=suite_id,
                    axis_type="direct_flops",
                    schedule_phase="decayed",
                    promoted_from_run_id=anchor_run_id,
                    curve_fit_params={"e": 0.20, "a": 10.0, "alpha": 0.10},
                    interpolated_surface={},
                    noise_model_params={"stderr": 0.005},
                )
            )
            _, op_winner_run_id = _create_exp_and_run(
                archive,
                run_id="run_win_mcp_op",
                title="Winning run evaluated under MCP_OPERATOR",
                axis=ExperimentAxis.KERNELS,
                fp_hash=fp_hash,
                snap_id=snap_id,
                m_flop=1.40,
                m_wallclock=1.30,
            )

            # Case B: MCP_OPERATOR role NEVER triggers RolePermissionError; creates ApprovalRequest
            op_db = DatabaseManager.from_url(
                f"sqlite:///{tmp_path / 'archive.db'}",
                role=DatabaseRole.MCP_OPERATOR,
            )
            try:
                op_daemon = ReishiDaemon(
                    cfg,
                    base_dir=tmp_path,
                    db=op_db,
                    telemetry_reader=reader,
                    artifact_store=artifact_store,
                    auto_promote_winners=True,
                )
                tick_op1 = op_daemon.run_once(now=now + timedelta(seconds=5), current_free_disk_gb=200.0)
                assert tick_op1.errors == []
                assert tick_op1.promoted_runs == []
                # no_anchor_run_id already has a pending request (deduplicated!),
                # so only op_winner_run_id creates a new ApprovalRequest.
                assert len(tick_op1.promotion_requests_created) == 1

                # Re-running under MCP_OPERATOR deduplicates pending ApprovalRequests cleanly
                tick_op2 = op_daemon.run_once(now=now + timedelta(seconds=10), current_free_disk_gb=200.0)
                assert tick_op2.errors == []
                assert tick_op2.promoted_runs == []
                assert tick_op2.promotion_requests_created == []
            finally:
                op_db.dispose()

        with db.session() as sess:
            reqs = list(
                sess.execute(
                    sa.select(ApprovalRequest).where(
                        ApprovalRequest.request_kind == "frontier_promotion",
                        ApprovalRequest.status == "pending",
                    )
                ).scalars()
            )
        req_run_ids = {r.run_id for r in reqs}
        assert req_run_ids == {no_anchor_run_id, op_winner_run_id}
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 4. External Literature Sync with Injectable httpx.MockTransport
# ---------------------------------------------------------------------------


def test_reishi_daemon_literature_sync_with_mock_transport(tmp_path: Path) -> None:
    db, _archive, _suite_id, _snap_id, _fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    artifact_root = tmp_path / "artifacts"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(artifact_root)
    cfg = _make_cfg(tmp_path)
    now = _base_ts()

    seen_queries: list[str] = []

    def arxiv_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "export.arxiv.org"
        assert request.url.path == "/api/query"
        seen_queries.append(str(request.url.params.get("search_query", "")))
        return httpx.Response(200, text=_SAMPLE_ARXIV_ATOM)

    try:
        with (
            ExternalLiteratureIngester(transport=httpx.MockTransport(arxiv_handler)) as ingester,
            DuckDBTelemetryReader(parquet_root) as reader,
        ):
            daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                enable_literature_sync=True,
                enable_autopilot=True,
                literature_queries=("cat:cs.LG AND pretraining",),
                literature_ingester=ingester,
            )

            tick1 = daemon.run_once(now=now, current_free_disk_gb=200.0)
            assert tick1.errors == []
            assert tick1.literature_items_ingested == 2
            assert seen_queries == ["cat:cs.LG AND pretraining"]

            # Autopilot picked up one of the newly ingested ideas in the same tick
            assert tick1.autopilot_cycle is not None
            assert tick1.autopilot_cycle["action_taken"] == "queued_experiment"
            assert tick1.autopilot_cycle["experiment_id"] is not None

            with db.session() as sess:
                feeds = list(sess.execute(sa.select(ExternalLiteratureFeed)).scalars())
                ideas = list(sess.execute(sa.select(IdeaInbox)).scalars())
            assert len(feeds) == 2
            assert len(ideas) == 2
            assert all(i.source == "external_literature" for i in ideas)

            # Second tick with identical arXiv response deduplicates ExternalLiteratureFeed rows
            tick2 = daemon.run_once(now=now + timedelta(seconds=30), current_free_disk_gb=200.0)
            assert tick2.errors == []
            assert tick2.literature_items_ingested == 0
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 5. Transfer-Drift Alert Emission on Due Promotions
# ---------------------------------------------------------------------------


def test_reishi_daemon_transfer_drift_alert_on_due_promotion(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    artifact_root = tmp_path / "artifacts"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(artifact_root)
    cfg = ReishiConfig(
        artifact_store=ArtifactStoreConfig(local_root=str(artifact_root), min_free_disk_gb=0.01),
        telemetry_sync=TelemetrySyncConfig(spool_dir=str(tmp_path / "spool")),
        rsi=RSIConfig(
            enable_adversarial_skeptic=True,
            export_verified_rl_trajectories=False,
            transfer_drift_check_every_n_promotions=1,
        ),
    )
    now = _base_ts()

    try:
        # Seed active anchor
        _, base_run_id = _create_exp_and_run(
            archive,
            run_id="run_drift_base",
            title="Drift base anchor",
            axis=ExperimentAxis.ARCHITECTURE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.0,
            is_pareto_frontier=True,
        )
        base_anchor = archive.promote_frontier_anchor(
            FrontierAnchorCreate(
                version_tag="frontier-v001",
                fingerprint_hash=fp_hash,
                hardware_sku="8xH100-SXM5-80GB",
                eval_suite_id=suite_id,
                axis_type="direct_flops",
                schedule_phase="decayed",
                promoted_from_run_id=base_run_id,
                curve_fit_params={"e": 0.20, "a": 10.0, "alpha": 0.10},
                interpolated_surface={},
                noise_model_params={"stderr": 0.005},
            )
        )

        # Seed 3 completed runs where lower proxy BPB correlates with WORSE RLVR pass rate (Goodhart drift!)
        for idx, (bpb, rlvr) in enumerate([(0.80, 0.70), (0.70, 0.55), (0.60, 0.40)]):
            _, rid = _create_exp_and_run(
                archive,
                run_id=f"run_hist_drift_{idx}",
                title=f"Historical drift point {idx}",
                axis=ExperimentAxis.CORPUS,
                fp_hash=fp_hash,
                snap_id=snap_id,
                m_flop=1.01,
                is_pareto_frontier=True,
            )
            archive.update_run(
                rid,
                RunSummaryUpdate(
                    final_uncheatable_bpb=bpb,
                    rlvr_verified_pass_rate=rlvr,
                    ended_at=now + timedelta(seconds=idx),
                ),
            )

        # Seed a clean winner that triggers promotion (generation_seq=1, due every 1 promotion)
        _, win_run_id = _create_exp_and_run(
            archive,
            run_id="run_drift_winner",
            title="Drifting proxy winner",
            axis=ExperimentAxis.CORPUS,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.30,
            m_wallclock=1.25,
            is_pareto_frontier=False,
            compared_anchor_id=base_anchor.anchor_id,
        )
        archive.update_run(
            win_run_id,
            RunSummaryUpdate(
                final_uncheatable_bpb=0.4447,
                rlvr_verified_pass_rate=0.25,
                ended_at=now + timedelta(seconds=10),
            ),
        )

        with DuckDBTelemetryReader(parquet_root) as reader:
            daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                auto_promote_winners=True,
            )
            tick = daemon.run_once(now=now + timedelta(seconds=20), current_free_disk_gb=200.0)
            assert tick.errors == []
            assert tick.promoted_runs == [win_run_id]
            assert len(tick.transfer_drift_alerts) == 1
            assert tick.transfer_drift_alerts[0] in tick.watchdog_alerts
    finally:
        db.dispose()
