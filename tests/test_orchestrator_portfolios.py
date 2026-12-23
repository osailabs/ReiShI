"""CPU-only tests for Wave 4 orchestrator modules: surrogate, sweeps, pool_router, lifecycle."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from reishi.common.config import BudgetConfig, ReishiConfig
from reishi.common.enums import (
    ConnectorKind,
    DispatchMode,
    ExecutionLane,
    ExitClassification,
    ExperimentAxis,
    RunStatus,
    RunTier,
    SchedulePhase,
)
from reishi.common.flops import compute_all_in_flops
from reishi.orchestrator.lifecycle import (
    audit_baseline_fairness,
    plan_capability_lifecycle_stage,
    plan_execution_lane,
)
from reishi.orchestrator.pool_router import (
    CalibrationCanaryManager,
    HeterogeneousPoolRouter,
)
from reishi.orchestrator.surrogate import (
    ArchiveSurrogatePrior,
    SurrogateTrainingRecord,
    compute_thread_saturation,
)
from reishi.orchestrator.sweeps import (
    AsyncSuccessiveHalvingScheduler,
    OptLrSweepController,
    PortfolioCoordinator,
    SearchDimension,
    SweepArmState,
    compute_lr_basin_width_log10,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    ClusterNode,
    DatasetSnapshot,
    EnvFingerprint,
    EvalSuite,
    Experiment,
    ResearchThread,
    Run,
)


def _make_memory_db() -> DatabaseManager:
    db = DatabaseManager.from_url("sqlite:///:memory:", role=DatabaseRole.ORCHESTRATOR)
    db.create_schema()
    return db


def _seed_prereqs(db: DatabaseManager, *, fp_hash: str = "fp-h100-v1", sku: str = "8xH100-SXM5-80GB") -> None:
    with db.session() as session:
        session.add(
            EvalSuite(
                eval_suite_id="uncheatable-v1",
                suite_kind="uncheatable",
                manifest_sha256="abc123",
            )
        )
        session.add(
            DatasetSnapshot(
                snapshot_id="snap-v1",
                name="pretrain-v1",
                tokenizer_id="tok-v1",
                tokenizer_hash="tokhash",
                total_tokens=1_000_000_000,
                mixture_spec={"web": 1.0},
            )
        )
        session.add(
            EnvFingerprint(
                fingerprint_hash=fp_hash,
                hardware_sku=sku,
                gpu_count=8,
                interconnect="nvlink",
                container_digest="sha256:deadbeef",
                framework_version="2.5.0",
                driver_or_runtime_version="cuda12.6",
                dataset_snapshot_id="snap-v1",
                tokenizer_hash="tokhash",
                eval_harness_sha="evalsha",
                dataloader_seed=42,
                is_calibrated=False,
            )
        )


def _add_exp_and_run(
    db: DatabaseManager,
    *,
    short_code: str,
    run_id: str,
    axis: str,
    thread_id: str | None = None,
    fp_hash: str = "fp-h100-v1",
    hardware_sku: str = "8xH100-SXM5-80GB",
    config_json: dict[str, object] | None = None,
    status: str = RunStatus.COMPLETED.value,
    exit_classification: str | None = ExitClassification.CLEAN.value,
    direct_flops: float = 1e18,
    n_active_params: int = 100_000_000,
    wallclock_gpu_hours: float = 2.0,
    m_flop: float | None = 1.1,
    mean_mfu: float | None = 0.48,
    ended_at: datetime | None = None,
) -> str:
    with db.session() as session:
        exp = Experiment(
            short_code=short_code,
            thread_id=thread_id,
            title=f"Experiment {short_code}",
            axis=axis,
            hypothesis="Test hypothesis",
            minimal_diff_summary="minimal diff",
            base_git_sha="deadbeef",
            config_hash=f"cfg-{short_code}",
            config_json=config_json or {"lr": 3e-4, "weight_decay": 0.1},
        )
        session.add(exp)
        session.flush()
        exp_id = exp.experiment_id
        session.add(
            Run(
                run_id=run_id,
                experiment_id=exp_id,
                fingerprint_hash=fp_hash,
                dataset_snapshot_id="snap-v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku=hardware_sku,
                tier=RunTier.T1_PROXY.value,
                n_active_params=n_active_params,
                n_total_params=n_active_params,
                target_tokens=1_000_000,
                realized_tokens=1_000_000,
                direct_flops=direct_flops,
                all_in_flops=direct_flops,
                wallclock_gpu_hours=wallclock_gpu_hours,
                status=status,
                exit_classification=exit_classification,
                m_flop=m_flop,
                mean_mfu=mean_mfu,
                ended_at=ended_at or datetime.now(UTC),
            )
        )
        return exp_id


# ---------------------------------------------------------------------------
# 1. Surrogate Meta-Model & Saturation Detector
# ---------------------------------------------------------------------------


def test_surrogate_cold_start_unfitted() -> None:
    surrogate = ArchiveSurrogatePrior(ridge_alpha=1.0, min_runs_to_fit=4)
    records = [
        SurrogateTrainingRecord(
            experiment_id="e1",
            run_id="r1",
            axis="architecture",
            hardware_sku="H100",
            direct_flops=1e18,
            n_active_params=100_000_000,
            config_features={"lr": 3e-4},
            observed_m_flop=1.2,
            observed_mfu=0.45,
            stable=True,
        ),
        SurrogateTrainingRecord(
            experiment_id="e2",
            run_id="r2",
            axis="architecture",
            hardware_sku="H100",
            direct_flops=2e18,
            n_active_params=200_000_000,
            config_features={"lr": 1e-3},
            observed_m_flop=1.1,
            observed_mfu=0.50,
            stable=False,
        ),
    ]
    surrogate.fit(records)
    pred = surrogate.predict(
        axis="architecture",
        direct_flops=1e18,
        n_active_params=100_000_000,
        config_features={"lr": 3e-4},
    )
    assert pred.is_fitted is False
    assert pred.predicted_m_flop is None
    assert pred.m_flop_std is None
    assert pred.predicted_mfu is None
    assert pred.expected_improvement is None
    assert pred.n_training_runs == 2
    # Beta(1,1)-smoothed stability: (1 + 1) / (2 + 2) = 0.5
    assert pred.stability_prob == pytest.approx(0.5)


def test_surrogate_recovers_known_log_linear_function_and_uncertainty() -> None:
    rng = np.random.default_rng(7)
    records: list[SurrogateTrainingRecord] = []
    # True relationship: log(M) = 0.1 + 0.35 * (log10(lr) + 3.5) + 0.25 * (axis == "optimizer_schedule")
    for idx in range(30):
        lr = float(10.0 ** rng.uniform(-4.5, -2.5))
        wd = float(rng.uniform(0.0, 0.2))
        axis = "optimizer_schedule" if idx % 2 == 0 else "architecture"
        log_flops = float(rng.uniform(17.5, 19.5))
        direct_flops = 10.0**log_flops
        log_m = 0.1 + 0.35 * (math.log10(lr) + 3.5) + (0.25 if axis == "optimizer_schedule" else 0.0)
        log_m += float(rng.normal(0.0, 0.02))
        mfu = float(np.clip(0.45 + 0.04 * (log_flops - 18.5), 0.1, 0.8))
        records.append(
            SurrogateTrainingRecord(
                experiment_id=f"e-{idx}",
                run_id=f"r-{idx}",
                axis=axis,
                hardware_sku="H100",
                direct_flops=direct_flops,
                n_active_params=120_000_000,
                config_features={"lr": lr, "weight_decay": wd},
                observed_m_flop=math.exp(log_m),
                observed_mfu=mfu,
                stable=(lr < 1.5e-3),
            )
        )

    surrogate = ArchiveSurrogatePrior(ridge_alpha=0.1, min_runs_to_fit=5)
    surrogate.fit(records)
    assert surrogate.is_fitted is True
    assert surrogate.n_training_runs == 30

    pred_low_lr = surrogate.predict(
        axis="optimizer_schedule",
        direct_flops=1e18,
        n_active_params=120_000_000,
        config_features={"lr": 1e-4, "weight_decay": 0.1},
        incumbent_best_m_flop=1.2,
    )
    pred_high_lr = surrogate.predict(
        axis="optimizer_schedule",
        direct_flops=1e18,
        n_active_params=120_000_000,
        config_features={"lr": 3e-3, "weight_decay": 0.1},
        incumbent_best_m_flop=1.2,
    )
    pred_ood = surrogate.predict(
        axis="optimizer_schedule",
        direct_flops=1e23,
        n_active_params=10_000_000_000,
        config_features={"lr": 3e-3, "weight_decay": 0.1},
        incumbent_best_m_flop=1.2,
    )

    assert pred_low_lr.predicted_m_flop is not None
    assert pred_high_lr.predicted_m_flop is not None
    assert pred_low_lr.m_flop_std is not None and pred_low_lr.m_flop_std > 0.0
    assert pred_high_lr.m_flop_std is not None and pred_high_lr.m_flop_std > 0.0
    assert pred_ood.m_flop_std is not None

    # Verify accuracy against ground truth
    expected_low = math.exp(0.1 + 0.35 * (math.log10(1e-4) + 3.5) + 0.25)
    expected_high = math.exp(0.1 + 0.35 * (math.log10(3e-3) + 3.5) + 0.25)
    assert pred_low_lr.predicted_m_flop == pytest.approx(expected_low, rel=0.12)
    assert pred_high_lr.predicted_m_flop == pytest.approx(expected_high, rel=0.12)
    assert pred_high_lr.predicted_m_flop > pred_low_lr.predicted_m_flop

    # EI strictly higher for higher predicted M_FLOP
    assert pred_high_lr.expected_improvement is not None
    assert pred_low_lr.expected_improvement is not None
    assert pred_high_lr.expected_improvement > pred_low_lr.expected_improvement >= 0.0

    # Higher incumbent lowers EI
    pred_harder = surrogate.predict(
        axis="optimizer_schedule",
        direct_flops=1e18,
        n_active_params=120_000_000,
        config_features={"lr": 3e-3, "weight_decay": 0.1},
        incumbent_best_m_flop=5.0,
    )
    assert pred_harder.expected_improvement is not None
    assert pred_harder.expected_improvement < pred_high_lr.expected_improvement

    # Extrapolation uncertainty > in-distribution uncertainty
    assert pred_ood.m_flop_std > pred_high_lr.m_flop_std

    # Stability classifier detects unstable high-LR regime
    assert pred_low_lr.stability_prob > pred_high_lr.stability_prob
    assert pred_low_lr.predicted_mfu is not None and 0.0 <= pred_low_lr.predicted_mfu <= 1.0


def test_surrogate_fit_from_archive_and_thread_saturation() -> None:
    db = _make_memory_db()
    with db:
        _seed_prereqs(db)
        with db.session() as session:
            t_sat = ResearchThread(
                title="Saturated Attention Thread",
                axis=ExperimentAxis.ATTENTION.value,
                conjecture="Minor softmax tweaks",
            )
            t_hot = ResearchThread(
                title="Active Optimizer Thread",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE.value,
                conjecture="Muon LR scaling",
            )
            session.add_all([t_sat, t_hot])
            session.flush()
            tid_sat = t_sat.thread_id
            tid_hot = t_hot.thread_id

        base_time = datetime(2026, 12, 1, tzinfo=UTC)
        # 4 runs on saturated thread: early win then 3 flat runs (< 1.02)
        for i, m in enumerate([1.20, 1.005, 1.001, 0.998]):
            _add_exp_and_run(
                db,
                short_code=f"EXP-000{i + 1}",
                run_id=f"run-sat-{i}",
                axis=ExperimentAxis.ATTENTION.value,
                thread_id=tid_sat,
                config_json={"lr": 2e-4 * (i + 1), "dropout": 0.05},
                direct_flops=1e18 * (i + 1),
                wallclock_gpu_hours=5.0,
                m_flop=m,
                mean_mfu=0.45,
                ended_at=base_time + timedelta(hours=i),
            )
        # 1 unstable failed run + 3 healthy runs on hot thread
        _add_exp_and_run(
            db,
            short_code="EXP-0005",
            run_id="run-hot-fail",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE.value,
            thread_id=tid_hot,
            config_json={"lr": 1e-2, "dropout": 0.0},
            status=RunStatus.FAILED.value,
            exit_classification=ExitClassification.NAN_DIVERGENCE.value,
            m_flop=None,
            mean_mfu=0.40,
            wallclock_gpu_hours=1.0,
            ended_at=base_time + timedelta(hours=1),
        )
        _add_exp_and_run(
            db,
            short_code="EXP-0006",
            run_id="run-hot-win",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE.value,
            thread_id=tid_hot,
            config_json={"lr": 1e-3, "dropout": 0.0},
            m_flop=1.45,
            mean_mfu=0.52,
            wallclock_gpu_hours=4.0,
            ended_at=base_time + timedelta(hours=2),
        )

        surrogate = ArchiveSurrogatePrior(ridge_alpha=0.5, min_runs_to_fit=3)
        surrogate.fit_from_archive(db)
        assert surrogate.is_fitted is True
        assert surrogate.n_training_runs == 6

        pred = surrogate.predict(
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE.value,
            direct_flops=2e18,
            n_active_params=100_000_000,
            config_features={"lr": 1e-3, "dropout": 0.0},
        )
        assert pred.predicted_m_flop is not None and pred.predicted_m_flop > 0.0
        assert pred.m_flop_std is not None and pred.m_flop_std > 0.0
        assert pred.predicted_mfu is not None and 0.0 <= pred.predicted_mfu <= 1.0

        report = compute_thread_saturation(db, zero_gain_threshold=1.02, streak_limit=3)
        assert report.axis_counts == {
            ExperimentAxis.ATTENTION.value: 4,
            ExperimentAxis.OPTIMIZER_SCHEDULE.value: 2,
        }
        p1, p2 = 4.0 / 6.0, 2.0 / 6.0
        expected_entropy = -(p1 * math.log2(p1) + p2 * math.log2(p2))
        assert report.axis_entropy_bits == pytest.approx(expected_entropy, rel=1e-6)
        assert report.exploration_ratio == pytest.approx(expected_entropy / math.log2(2), rel=1e-6)

        by_id = {t.thread_id: t for t in report.saturated_threads}
        sat_status = by_id[tid_sat]
        assert sat_status.should_pivot is True
        assert sat_status.consecutive_zero_gain_runs == 3
        assert sat_status.saturation_score >= 0.80
        assert sat_status.marginal_log_m_per_gpu_hr is not None
        assert sat_status.marginal_log_m_per_gpu_hr < 0.01

        assert by_id[tid_hot].should_pivot is False
        assert by_id[tid_hot].consecutive_zero_gain_runs == 0
        assert ExperimentAxis.ATTENTION.value not in report.recommended_pivot_axes
        assert len(report.recommended_pivot_axes) == 3


# ---------------------------------------------------------------------------
# 2. Inner-Loop BO/ASHA Sweeps & Parallel Portfolios
# ---------------------------------------------------------------------------


def test_asha_promotes_top_third_and_prunes_bottom_two_thirds() -> None:
    sched = AsyncSuccessiveHalvingScheduler(
        min_resource=10.0,
        max_resource=90.0,
        reduction_factor=3,
    )
    assert sched.rungs == [10.0, 30.0, 90.0]
    assert sched.decide_arm("missing") == "wait"

    # Fewer than eta=3 arms -> wait
    sched.record_observation("arm-0", 10.0, 1.50)
    assert sched.decide_arm("arm-0") == "wait"

    # Record 9 arms with distinct losses: arm-0 best (1.0), arm-8 worst (1.8)
    for i in range(9):
        sched.record_observation(f"arm-{i}", 10.0, 1.0 + 0.1 * i)

    decisions = {f"arm-{i}": sched.decide_arm(f"arm-{i}") for i in range(9)}
    promoted = sorted(aid for aid, d in decisions.items() if d == "promote")
    pruned = sorted(aid for aid, d in decisions.items() if d == "prune")
    assert promoted == ["arm-0", "arm-1", "arm-2"]
    assert pruned == ["arm-3", "arm-4", "arm-5", "arm-6", "arm-7", "arm-8"]

    # Completing at max_resource returns "complete"
    sched.record_observation("arm-0", 90.0, 0.85)
    assert sched.decide_arm("arm-0") == "complete"


def test_opt_lr_sweep_basin_width_and_surrogate_ranking() -> None:
    # Exact log10(1e-3) - log10(1e-4) = 1.0
    pairs = [
        (1e-5, 2.00),
        (1e-4, 1.015),  # within 2% of min 1.00 (threshold = 1.02)
        (3e-4, 1.00),
        (1e-3, 1.02),   # exactly at threshold
        (3e-3, 1.15),
    ]
    width = compute_lr_basin_width_log10(pairs, tolerance_rel=0.02)
    assert width == pytest.approx(1.0, abs=1e-9)
    assert OptLrSweepController.compute_lr_basin_width_log10(pairs, tolerance_rel=0.02) == pytest.approx(1.0)
    # Tight tolerance leaves only 1 LR -> width 0.0
    assert compute_lr_basin_width_log10(pairs, tolerance_rel=0.005) == pytest.approx(0.0)

    dims = [
        SearchDimension(name="lr", low=1e-5, high=1e-2, log_scale=True),
        SearchDimension(name="weight_decay", low=0.0, high=0.2, log_scale=False),
    ]
    ctrl_a = OptLrSweepController(dims, seed=123)
    ctrl_b = OptLrSweepController(dims, seed=123)
    blind_a = ctrl_a.suggest_configs(6)
    blind_b = ctrl_b.suggest_configs(6)
    assert blind_a == blind_b
    for cfg in blind_a:
        assert 1e-5 <= cfg["lr"] <= 1e-2
        assert 0.0 <= cfg["weight_decay"] <= 0.2

    # Fit surrogate where higher LR (~1e-2) yields strongly higher M_FLOP
    surrogate = ArchiveSurrogatePrior(ridge_alpha=0.1, min_runs_to_fit=3)
    train_records = [
        SurrogateTrainingRecord(
            experiment_id=f"e{i}",
            run_id=f"r{i}",
            axis="optimizer_schedule",
            hardware_sku="H100",
            direct_flops=1e18,
            n_active_params=100_000_000,
            config_features={"lr": lr, "weight_decay": 0.1},
            observed_m_flop=m,
        )
        for i, (lr, m) in enumerate([(1e-5, 0.7), (1e-4, 0.9), (1e-3, 1.3), (1e-2, 2.0)])
    ]
    surrogate.fit(train_records)

    ranked = OptLrSweepController(dims, seed=99).suggest_configs(
        4,
        surrogate=surrogate,
        axis="optimizer_schedule",
        direct_flops=1e18,
        n_active_params=100_000_000,
    )
    blind_same_seed = OptLrSweepController(dims, seed=99).suggest_configs(4)
    mean_log_lr_ranked = sum(math.log10(c["lr"]) for c in ranked) / len(ranked)
    mean_log_lr_blind = sum(math.log10(c["lr"]) for c in blind_same_seed) / len(blind_same_seed)
    assert mean_log_lr_ranked > mean_log_lr_blind

    # Report summary
    arm_states = [
        SweepArmState(arm_id="a1", config={"lr": 1e-4, "weight_decay": 0.1}, latest_loss=1.01, status="pruned"),
        SweepArmState(arm_id="a2", config={"lr": 3e-4, "weight_decay": 0.1}, latest_loss=1.00, status="completed"),
        SweepArmState(arm_id="a3", config={"lr": 1e-3, "weight_decay": 0.1}, latest_loss=1.018, status="promoted"),
        SweepArmState(arm_id="a4", config={"lr": 1e-2, "weight_decay": 0.1}, latest_loss=1.35, status="pruned"),
    ]
    report = ctrl_a.summarize_sweep(
        optimizer_name="muon",
        arm_states=arm_states,
        mup_width_checked=True,
    )
    assert report.optimizer_name == "muon"
    assert report.best_lr == pytest.approx(3e-4)
    assert report.best_loss == pytest.approx(1.00)
    assert report.lr_basin_width_log10 == pytest.approx(1.0, abs=1e-9)
    assert report.evaluated_arms == 4
    assert report.pruned_arms == 2
    assert report.mup_width_checked is True


def test_portfolio_coordinator_caps_and_orthogonality() -> None:
    cfg = ReishiConfig(
        budget=BudgetConfig(
            max_parallel_arms=3,
            max_sweep_gpu_hours=10.0,
        )
    )
    coord = PortfolioCoordinator(cfg)
    candidates = [
        {"arm_id": "c1", "estimated_gpu_hours": 4.0},
        {"arm_id": "c2", "estimated_gpu_hours": 4.0},
        {"arm_id": "c3", "estimated_gpu_hours": 4.0},  # skipped: would hit 12 > 10
        {"arm_id": "c4", "estimated_gpu_hours": 2.0},  # fits: 4 + 4 + 2 = 10
        {"arm_id": "c5", "estimated_gpu_hours": 0.5},  # skipped: max_parallel_arms=3
    ]
    plan = coord.plan_portfolio(
        candidates,
        min_tokens=1_000_000,
        max_tokens=9_000_000,
        reduction_factor=3,
        portfolio_id="pf-test",
    )
    assert plan.portfolio_id == "pf-test"
    assert [a["arm_id"] for a in plan.arms] == ["c1", "c2", "c4"]
    assert plan.max_parallel_arms == 3
    assert plan.budget_cap_gpu_hours == pytest.approx(10.0)
    assert plan.rung_tokens == [1_000_000, 3_000_000, 9_000_000]

    ortho = coord.plan_orthogonal_batch_integration(
        [("r1", "corpus", 1.2), ("r2", "optimizer_schedule", 1.3), ("r3", "kernels", 1.1)]
    )
    assert ortho.orthogonal is True
    assert ortho.expected_product_m_flop == pytest.approx(1.2 * 1.3 * 1.1)

    non_ortho = coord.plan_orthogonal_batch_integration(
        [("r1", "architecture", 1.2), ("r2", "architecture", 1.25)]
    )
    assert non_ortho.orthogonal is False
    assert non_ortho.expected_product_m_flop == pytest.approx(1.5)
    assert "architecture" in non_ortho.rationale


# ---------------------------------------------------------------------------
# 3. Heterogeneous GPU Pool Router & Calibration Canary Manager
# ---------------------------------------------------------------------------


def test_heterogeneous_pool_router_tier_routing_and_rejections() -> None:
    cfg = ReishiConfig()
    db = _make_memory_db()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    with db:
        with db.session() as session:
            session.add_all(
                [
                    ClusterNode(
                        node_id="h100-node",
                        connector_kind=ConnectorKind.BARE_METAL.value,
                        dispatch_mode=DispatchMode.PUSH.value,
                        hardware_sku="8xH100-SXM5-80GB",
                        gpu_cost_per_hour_usd=2.50,
                        allowed_tiers=[
                            RunTier.T0_PROBE.value,
                            RunTier.T1_PROXY.value,
                            RunTier.T2_SWEEP.value,
                            RunTier.T3_VALIDATION.value,
                            RunTier.WSD_COOLDOWN.value,
                        ],
                        total_gpus=8,
                        free_gpus=8,
                        free_disk_gb=500.0,
                        health_status="healthy",
                    ),
                    ClusterNode(
                        node_id="colab-t4",
                        connector_kind=ConnectorKind.COLAB_PULL.value,
                        dispatch_mode=DispatchMode.PULL_EPHEMERAL.value,
                        hardware_sku="1xT4-16GB",
                        gpu_cost_per_hour_usd=0.20,
                        allowed_tiers=[
                            RunTier.T0_PROBE.value,
                            RunTier.OPT_LR_SWEEP.value,
                            RunTier.T1_PROXY.value,
                        ],
                        total_gpus=1,
                        free_gpus=1,
                        session_expires_at=now + timedelta(hours=3),
                        free_disk_gb=150.0,
                        health_status="healthy",
                    ),
                    ClusterNode(
                        node_id="kaggle-expiring",
                        connector_kind=ConnectorKind.KAGGLE_PULL.value,
                        dispatch_mode=DispatchMode.PULL_EPHEMERAL.value,
                        hardware_sku="2xT4-16GB",
                        gpu_cost_per_hour_usd=0.0,
                        allowed_tiers=[RunTier.T0_PROBE.value],
                        total_gpus=2,
                        free_gpus=2,
                        session_expires_at=now + timedelta(minutes=5),  # <= 600s margin
                        weekly_quota_hours=30.0,
                        weekly_quota_used_hours=5.0,
                        free_disk_gb=150.0,
                        health_status="healthy",
                    ),
                    ClusterNode(
                        node_id="kaggle-quota-out",
                        connector_kind=ConnectorKind.KAGGLE_PULL.value,
                        dispatch_mode=DispatchMode.PULL_EPHEMERAL.value,
                        hardware_sku="1xP100-16GB",
                        gpu_cost_per_hour_usd=0.0,
                        allowed_tiers=[RunTier.T0_PROBE.value],
                        total_gpus=1,
                        free_gpus=1,
                        session_expires_at=now + timedelta(hours=4),
                        weekly_quota_hours=30.0,
                        weekly_quota_used_hours=29.5,
                        free_disk_gb=150.0,
                        health_status="healthy",
                    ),
                    ClusterNode(
                        node_id="disk-low-node",
                        connector_kind=ConnectorKind.BARE_METAL.value,
                        dispatch_mode=DispatchMode.PUSH.value,
                        hardware_sku="8xA100-80GB",
                        gpu_cost_per_hour_usd=1.50,
                        allowed_tiers=[RunTier.T0_PROBE.value, RunTier.T3_VALIDATION.value],
                        total_gpus=8,
                        free_gpus=8,
                        free_disk_gb=20.0,  # < min_free_disk_gb=100.0
                        health_status="healthy",
                    ),
                    ClusterNode(
                        node_id="unhealthy-node",
                        connector_kind=ConnectorKind.BARE_METAL.value,
                        dispatch_mode=DispatchMode.PUSH.value,
                        hardware_sku="8xH100-SXM5-80GB",
                        gpu_cost_per_hour_usd=2.50,
                        allowed_tiers=[RunTier.T3_VALIDATION.value],
                        total_gpus=8,
                        free_gpus=8,
                        free_disk_gb=500.0,
                        health_status="degraded",
                    ),
                ]
            )

        router = HeterogeneousPoolRouter(cfg, db)

        # T0_probe prefers cheap/ephemeral colab-t4 and rejects expiring/quota-out/disk-low/unhealthy
        t0_dec = router.select_node(
            RunTier.T0_PROBE,
            requested_gpus=1,
            estimated_gpu_hours=1.0,
            now=now,
        )
        assert t0_dec.assigned is True
        assert t0_dec.node_id == "colab-t4"
        assert t0_dec.connector_kind == ConnectorKind.COLAB_PULL.value
        assert t0_dec.estimated_cost_usd == pytest.approx(0.20)
        assert "TTL" in t0_dec.rejected_nodes["kaggle-expiring"]
        assert "quota" in t0_dec.rejected_nodes["kaggle-quota-out"]
        assert "disk" in t0_dec.rejected_nodes["disk-low-node"]
        assert "unhealthy" in t0_dec.rejected_nodes["unhealthy-node"]

        # T3_validation routes to persistent flagship h100-node
        t3_dec = router.select_node(
            RunTier.T3_VALIDATION,
            requested_gpus=8,
            estimated_gpu_hours=4.0,
            sku_hourly_rates={"8xH100-SXM5-80GB": 3.00},
            now=now,
        )
        assert t3_dec.assigned is True
        assert t3_dec.node_id == "h100-node"
        assert t3_dec.connector_kind == ConnectorKind.BARE_METAL.value
        assert t3_dec.estimated_cost_usd == pytest.approx(12.00)
        assert "insufficient free GPUs" in t3_dec.rejected_nodes["colab-t4"]

        # With requested_gpus=1, colab-t4 is specifically rejected by disallowed tier
        t3_one_gpu = router.select_node(
            RunTier.T3_VALIDATION,
            requested_gpus=1,
            estimated_gpu_hours=4.0,
            now=now,
        )
        assert t3_one_gpu.assigned is True
        assert t3_one_gpu.node_id == "h100-node"
        assert "tier" in t3_one_gpu.rejected_nodes["colab-t4"]


def test_calibration_canary_manager() -> None:
    db = _make_memory_db()
    with db:
        _seed_prereqs(db, fp_hash="fp-v1", sku="8xH100-SXM5-80GB")
        mgr = CalibrationCanaryManager(db)

        unknown = mgr.check_fingerprint("fp-unknown")
        assert unknown.canary_required is True
        assert unknown.existing_calibrated_hash is None

        uncal = mgr.check_fingerprint("fp-v1")
        assert uncal.canary_required is True

        mgr.mark_calibrated("fp-v1")
        cal = mgr.check_fingerprint("fp-v1", hardware_sku="8xH100-SXM5-80GB")
        assert cal.canary_required is False
        assert cal.existing_calibrated_hash == "fp-v1"

        sku_drift = mgr.check_fingerprint("fp-v1", hardware_sku="8xB200")
        assert sku_drift.canary_required is True

        new_fp = mgr.check_fingerprint("fp-v2", hardware_sku="8xH100-SXM5-80GB")
        assert new_fp.canary_required is True
        assert new_fp.existing_calibrated_hash == "fp-v1"

        with pytest.raises(KeyError):
            mgr.mark_calibrated("fp-does-not-exist")


# ---------------------------------------------------------------------------
# 4. Two-Lane Execution, Fairness Audit & Capability Lifecycle
# ---------------------------------------------------------------------------


def test_baseline_fairness_and_two_lane_planning() -> None:
    fair = audit_baseline_fairness(
        candidate_tokens=2_000_000_000,
        reference_tokens=2_050_000_000,
        candidate_n_active=100_000_000,
        candidate_schedule_phase=SchedulePhase.DECAYED,
        reference_schedule_phase="decayed",
        lr_tuned=True,
    )
    assert fair.passed is True
    assert fair.matched_lr_tuning is True
    assert fair.matched_token_horizon is True
    assert fair.matched_schedule_phase is True
    assert fair.compute_optimality_ratio_d_over_n == pytest.approx(20.0)
    assert fair.blocking_issues == []
    assert fair.warnings == []

    unfair = audit_baseline_fairness(
        candidate_tokens=300_000_000,
        reference_tokens=2_000_000_000,
        candidate_n_active=100_000_000,
        candidate_schedule_phase=SchedulePhase.STABLE_TRUNK,
        reference_schedule_phase=SchedulePhase.DECAYED,
        lr_tuned=False,
    )
    assert unfair.passed is False
    assert unfair.matched_lr_tuning is False
    assert unfair.matched_token_horizon is False
    assert unfair.matched_schedule_phase is False
    assert len(unfair.blocking_issues) == 3
    assert unfair.compute_optimality_ratio_d_over_n == pytest.approx(3.0)
    assert len(unfair.warnings) == 1  # under-trained warning

    exp_plan = plan_execution_lane(RunTier.T0_PROBE, in_ambiguity_band=False)
    assert exp_plan.lane == ExecutionLane.EXPLORATORY
    assert exp_plan.preflight_timeout_sec <= 60
    assert exp_plan.require_skeptic_audit is False
    assert exp_plan.require_confirmation_seed is False
    assert exp_plan.require_multi_length_audit is False

    promo_plan = plan_execution_lane(
        RunTier.T3_VALIDATION,
        in_ambiguity_band=True,
        is_attention_or_arch_change=True,
        fairness_audit=fair,
    )
    assert promo_plan.lane == ExecutionLane.PROMOTION
    assert promo_plan.require_skeptic_audit is True
    assert promo_plan.require_multi_length_audit is True
    assert promo_plan.require_confirmation_seed is True
    assert promo_plan.fairness_audit == fair


def test_capability_lifecycle_stage_flops_and_flywheel_guard() -> None:
    diverse_texts = [
        "Gradient clipping stabilizes deep transformer optimization during long context pretraining annealing.",
        "Verified theorem proving generates reliable mathematical reasoning traces for reinforcement learning.",
        "Sparse mixture routing balances expert capacity while minimizing inter-node communication overhead.",
    ]
    good_plan = plan_capability_lifecycle_stage(
        "posttrain_rlvr",
        base_run_id="run-base-01",
        direct_flops=5e19,
        upstream_prep_flops=1e19,
        target_tokens=1_000_000_000,
        target_context_len=32768,
        synthetic_samples=diverse_texts,
        recursion_depth=2,
        verifier_type="execution_verified",
        real_token_frac=0.40,
    )
    expected_all_in = compute_all_in_flops(
        direct_flops=5e19,
        tokens_seen=1_000_000_000,
        upstream_corpus_prep_flops=1e19,
        corpus_total_tokens=1_000_000_000,
    )
    assert good_plan.stage == "posttrain_rlvr"
    assert good_plan.amortized_all_in_flops == pytest.approx(expected_all_in)
    assert good_plan.flywheel_passed is True
    assert good_plan.flywheel_reasons == []

    blocked_plan = plan_capability_lifecycle_stage(
        "midtrain_anneal",
        base_run_id="run-base-01",
        direct_flops=5e19,
        upstream_prep_flops=2e19,
        target_tokens=500_000_000,
        target_context_len=65536,
        synthetic_samples=diverse_texts,
        recursion_depth=2,
        verifier_type="unverified",
        real_token_frac=0.10,
    )
    assert blocked_plan.flywheel_passed is False
    assert any("unverified" in r.lower() for r in blocked_plan.flywheel_reasons)
    assert any("real_token_frac" in r for r in blocked_plan.flywheel_reasons)

    # Policy also blocks when synthetic_samples is omitted
    blocked_no_samples = plan_capability_lifecycle_stage(
        "posttrain_rlvr",
        base_run_id="run-base-01",
        direct_flops=5e19,
        upstream_prep_flops=0.0,
        target_tokens=500_000_000,
        target_context_len=16384,
        synthetic_samples=None,
        recursion_depth=2,
        verifier_type="unverified",
        real_token_frac=0.50,
    )
    assert blocked_no_samples.flywheel_passed is False
    assert any("unverified" in r.lower() for r in blocked_no_samples.flywheel_reasons)
