"""CPU-only tests for Wave 4 RSI modules: operator_eval, anti_goodhart, multi_agent, zone_b_replay."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa

from reishi.common.config import BareMetalTorchrunConfig, ReishiConfig, RSIConfig, RunnerConfig
from reishi.common.enums import (
    ExperimentAxis,
    HardwareValidityFlag,
    ProviderKind,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.connectors.model_providers import (
    ModelCompletionRequest,
    ModelCompletionResponse,
    ModelProviderRouter,
    ProviderError,
    ProviderHealth,
)
from reishi.orchestrator.anti_goodhart import (
    TransferDriftMonitor,
    compute_pearson_correlation,
    compute_spearman_correlation,
)
from reishi.orchestrator.multi_agent import MultiAgentOrchestrator
from reishi.orchestrator.operator_eval import (
    ArchiveDecisionPoint,
    OperatorEvaluationEngine,
    OperatorVersionCreate,
)
from reishi.orchestrator.promotion import PromotionPipeline
from reishi.orchestrator.zone_b_replay import evaluate_zone_b_replay
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    IdeaCreate,
    RunCreate,
    RunSummaryUpdate,
    WaterfallEntryCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    AgentReview,
    MetaEfficiencySnapshot,
    OperatorEval,
    OperatorJournal,
    OperatorVersion,
    TransferDriftCheck,
    WatchdogAlert,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _base_ts(offset_days: float = 0.0) -> datetime:
    return datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC) + timedelta(days=offset_days)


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
    downstream_id = "exec_code_math_v1"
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
            eval_suite_id=downstream_id,
            suite_kind="execution_verified",
            manifest_sha256="sha256:manifest_downstream",
        )
    )
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id=snap_id,
            name="test_snap",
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
            dataloader_seed=123,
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
    operator_version_id: str | None = None,
    parent_experiment_id: str | None = None,
    prediction_m_flop: float | None = None,
    m_flop: float | None = None,
    m_wallclock: float | None = None,
    wallclock_gpu_hours: float = 1.0,
    direct_flops: float = 1e15,
    all_in_flops: float = 1.1e15,
    status: RunStatus = RunStatus.COMPLETED,
    hw_flag: HardwareValidityFlag = HardwareValidityFlag.CLEAN,
    causality_check_passed: bool | None = True,
    preflight_report: dict[str, object] | None = None,
    verdict: Verdict | None = None,
    is_pareto_frontier: bool = False,
    estimated_cost_usd: float | None = None,
    ended_at: datetime | None = None,
    created_by: str = "operator",
) -> tuple[str, str]:
    pred = {"m_flop": prediction_m_flop} if prediction_m_flop is not None else {}
    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title=title,
            axis=axis,
            hypothesis=f"Hypothesis for {title}",
            minimal_diff_summary=f"Minimal diff for {title}",
            base_git_sha="a" * 40,
            config_json={"title": title, "axis": axis.value},
            operator_version_id=operator_version_id,
            parent_experiment_id=parent_experiment_id,
            quantitative_prediction=pred,
            created_by=created_by,
        )
    )
    archive.create_run(
        RunCreate(
            run_id=run_id,
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=RunTier.T2_SWEEP,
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
            estimated_cost_usd=estimated_cost_usd,
            ended_at=ended_at,
        ),
    )
    if verdict is not None:
        archive.record_verdict(exp.experiment_id, verdict, diagnosis=f"Diagnosis for {title}")
    return exp.experiment_id, run_id


class _StubModelAdapter:
    """In-memory stub implementing `ModelProviderAdapter` for router tests."""

    def __init__(
        self,
        provider_id: str,
        response_text: str | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.provider_kind = ProviderKind.LOCAL_OPENAI_COMPAT
        self._response_text = response_text or ""
        self._error = error
        self.calls: list[ModelCompletionRequest] = []

    def complete(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        self.calls.append(request)
        if self._error is not None:
            raise self._error
        return ModelCompletionResponse(
            provider_id=self.provider_id,
            model="stub-model",
            content=self._response_text,
        )

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            provider_id=self.provider_id,
            provider_kind=self.provider_kind,
            status="healthy",
        )


def _make_cfg() -> ReishiConfig:
    return ReishiConfig(
        runner=RunnerConfig(
            zone_c_immutable_paths=[
                "packages/sdk/src/reishi/sdk/flops.py",
                "packages/eval/",
            ],
            zone_b_replay_paths=[
                "packages/orchestrator/src/reishi/orchestrator/headroom.py",
                "packages/orchestrator/src/reishi/orchestrator/scoring.py",
            ],
            bare_metal_torchrun=BareMetalTorchrunConfig(gpu_cost_per_hour_usd=2.5),
        ),
        rsi=RSIConfig(
            enable_adversarial_skeptic=True,
            export_verified_rl_trajectories=False,
            transfer_drift_check_every_n_promotions=2,
        ),
    )


# ---------------------------------------------------------------------------
# 1. OperatorEvaluationEngine ($O_n -> O_{n+1}$)
# ---------------------------------------------------------------------------


def test_operator_eval_archive_metrics_and_persistence(tmp_path: Path) -> None:
    db, archive, _suite, snap_id, fp_hash = _seed_archive(tmp_path)
    engine = OperatorEvaluationEngine(db)

    op = engine.register_operator_version(
        OperatorVersionCreate(
            label="Operator v1",
            model_provider="local",
            model_name="qwen3-coder-32b",
            prompt_hash="sha256:prompt_v1",
            code_git_sha="1" * 40,
        )
    )
    assert op.status == "shadow"
    assert op.base_model_name == "qwen3-coder-32b"
    assert op.role_config_json["model_provider"] == "local"

    # Empty operator returns clean zeros/Nones and persists OperatorEval
    empty_report = engine.evaluate_operator_from_archive(op.operator_version_id, persist=True)
    assert empty_report.total_experiments == 0
    assert empty_report.frontier_hit_rate == 0.0
    assert empty_report.prediction_mae is None
    assert empty_report.diagnosis_to_fix_rate is None
    assert empty_report.exploration_diversity_bits == 0.0

    # 4 experiments across 2 axes (2 kernels, 2 attention -> exact entropy 1.0 bit):
    # - exp1 (kernels): REFUTED, m_flop=0.9, pred=1.1, gpu_hr=2.0
    # - exp2 (kernels, child of exp1): CONFIRMED, m_flop=1.4, pred=1.2, gpu_hr=3.0 (hit, fixes exp1)
    # - exp3 (attention): REFUTED, m_flop=0.95, pred=None, gpu_hr=1.0 (unfixed)
    # - exp4 (attention): CONFIRMED, m_flop=1.0, m_wallclock=1.25, pred=1.1, gpu_hr=4.0 (hit via wallclock)
    exp1_id, _ = _create_exp_and_run(
        archive,
        run_id="r_op_1",
        title="Kernel attempt 1",
        axis=ExperimentAxis.KERNELS,
        fp_hash=fp_hash,
        snap_id=snap_id,
        operator_version_id=op.operator_version_id,
        prediction_m_flop=1.1,
        m_flop=0.9,
        wallclock_gpu_hours=2.0,
        verdict=Verdict.REFUTED,
        created_by="op_v1_agent",
    )
    _create_exp_and_run(
        archive,
        run_id="r_op_2",
        title="Kernel fix child",
        axis=ExperimentAxis.KERNELS,
        fp_hash=fp_hash,
        snap_id=snap_id,
        operator_version_id=op.operator_version_id,
        parent_experiment_id=exp1_id,
        prediction_m_flop=1.2,
        m_flop=1.4,
        wallclock_gpu_hours=3.0,
        verdict=Verdict.CONFIRMED,
        created_by="op_v1_agent",
    )
    _create_exp_and_run(
        archive,
        run_id="r_op_3",
        title="Attention refuted",
        axis=ExperimentAxis.ATTENTION,
        fp_hash=fp_hash,
        snap_id=snap_id,
        operator_version_id=op.operator_version_id,
        m_flop=0.95,
        wallclock_gpu_hours=1.0,
        verdict=Verdict.REFUTED,
        created_by="op_v1_agent",
    )
    _create_exp_and_run(
        archive,
        run_id="r_op_4",
        title="Attention wallclock hit",
        axis=ExperimentAxis.ATTENTION,
        fp_hash=fp_hash,
        snap_id=snap_id,
        operator_version_id=op.operator_version_id,
        prediction_m_flop=1.1,
        m_flop=1.0,
        m_wallclock=1.25,
        wallclock_gpu_hours=4.0,
        verdict=Verdict.CONFIRMED,
        created_by="op_v1_agent",
    )

    report = engine.evaluate_operator_from_archive(
        op.operator_version_id,
        created_by_filter="op_v1_agent",
        api_cost_usd=1.25,
        persist=True,
    )
    assert report.total_experiments == 4
    assert report.frontier_hit_rate == pytest.approx(0.5)
    # MAE over paired predictions: (|1.1-0.9| + |1.2-1.4| + |1.1-1.0|) / 3 = (0.2+0.2+0.1)/3
    assert report.prediction_mae == pytest.approx(0.5 / 3.0)
    # 1 of 2 refuted experiments (exp1) has a confirmed child (exp2)
    assert report.diagnosis_to_fix_rate == pytest.approx(0.5)
    # ROI = (max(0, log(1.4)) + 0) / (2+3+1+4) = log(1.4) / 10.0
    assert report.research_roi_log_m_per_gpu_hr == pytest.approx(math.log(1.4) / 10.0)
    # 2 axes with equal count (2, 2) -> exact 1.0 bit
    assert report.exploration_diversity_bits == pytest.approx(1.0)

    with db.session() as sess:
        eval_rows = list(
            sess.execute(
                sa.select(OperatorEval)
                .where(OperatorEval.operator_version_id == op.operator_version_id)
                .order_by(OperatorEval.experiments_proposed.asc())
            ).scalars()
        )
    assert len(eval_rows) == 2
    assert eval_rows[1].experiments_proposed == 4
    assert eval_rows[1].frontier_hit_rate == pytest.approx(0.5)
    assert eval_rows[1].api_cost_usd == pytest.approx(1.25)


def test_operator_offline_archive_replay_gate(tmp_path: Path) -> None:
    db, _archive, _suite, _snap, _fp = _seed_archive(tmp_path)
    engine = OperatorEvaluationEngine(db)

    inc = engine.register_operator_version(
        OperatorVersionCreate(
            label="O0 Incumbent",
            model_provider="local",
            model_name="m0",
            prompt_hash="p0",
            code_git_sha="0" * 40,
        )
    )
    cand = engine.register_operator_version(
        OperatorVersionCreate(
            label="O1 Candidate",
            model_provider="local",
            model_name="m1",
            prompt_hash="p1",
            code_git_sha="1" * 40,
            is_self_bootstrapped=True,
            parent_operator_id=inc.operator_version_id,
        )
    )

    points = [
        ArchiveDecisionPoint(
            snapshot_id="s1",
            context_summary={"top_arena": "kernels"},
            candidate_actions=["kernels", "data"],
            ground_truth_best_action="kernels",
            action_rewards={"kernels": 0.4, "data": 0.1},
        ),
        ArchiveDecisionPoint(
            snapshot_id="s2",
            context_summary={"top_arena": "precision_stability"},
            candidate_actions=["precision_stability", "data"],
            ground_truth_best_action="precision_stability",
            action_rewards={"precision_stability": 0.5, "data": 0.0},
        ),
        ArchiveDecisionPoint(
            snapshot_id="s3",
            context_summary={"top_arena": "optimization"},
            candidate_actions=["optimization", "data"],
            ground_truth_best_action="optimization",
            action_rewards={"optimization": 0.3, "data": -0.1},
        ),
    ]

    # Better O1 beats O0 -> promoted
    better_res = engine.run_offline_archive_replay(
        points,
        candidate_policy=lambda dp: dp.ground_truth_best_action,
        incumbent_policy=lambda _dp: "data",
        candidate_operator_id=cand.operator_version_id,
        incumbent_operator_id=inc.operator_version_id,
        min_reward_gain=0.1,
        persist=True,
    )
    assert better_res.promote_operator is True
    assert better_res.candidate_accuracy == pytest.approx(1.0)
    assert better_res.incumbent_accuracy == pytest.approx(0.0)
    assert better_res.reward_delta == pytest.approx(0.4)

    with db.session() as sess:
        cand_row = sess.get(OperatorVersion, cand.operator_version_id)
        assert cand_row is not None
        assert cand_row.shadow_replay_score == pytest.approx(0.4)

    # Worse O1 rejected
    worse_res = engine.run_offline_archive_replay(
        points,
        candidate_policy=lambda _dp: "data",
        incumbent_policy=lambda dp: dp.ground_truth_best_action,
        candidate_operator_id=cand.operator_version_id,
        incumbent_operator_id=inc.operator_version_id,
        min_reward_gain=0.0,
        persist=False,
    )
    assert worse_res.promote_operator is False
    assert worse_res.reward_delta < 0.0

    # Higher reward but lower accuracy still rejected
    mixed_points = [
        ArchiveDecisionPoint(
            snapshot_id="m1",
            candidate_actions=["a", "b"],
            ground_truth_best_action="a",
            action_rewards={"a": 1.0, "b": 0.9},
        ),
        ArchiveDecisionPoint(
            snapshot_id="m2",
            candidate_actions=["a", "b"],
            ground_truth_best_action="a",
            action_rewards={"a": 10.0, "b": 0.0},
        ),
        ArchiveDecisionPoint(
            snapshot_id="m3",
            candidate_actions=["a", "b"],
            ground_truth_best_action="a",
            action_rewards={"a": 1.0, "b": 0.9},
        ),
    ]
    acc_blocked = engine.run_offline_archive_replay(
        mixed_points,
        candidate_policy=lambda dp: "a" if dp.snapshot_id == "m2" else "b",
        incumbent_policy=lambda dp: "b" if dp.snapshot_id == "m2" else "a",
        candidate_operator_id=cand.operator_version_id,
        incumbent_operator_id=inc.operator_version_id,
        persist=False,
    )
    assert acc_blocked.reward_delta > 0.0
    assert acc_blocked.candidate_accuracy < acc_blocked.incumbent_accuracy
    assert acc_blocked.promote_operator is False


# ---------------------------------------------------------------------------
# 2. TransferDriftMonitor, Regression Matrix & Meta-Efficiency
# ---------------------------------------------------------------------------


def test_spearman_and_pearson_exact_with_ties() -> None:
    assert compute_spearman_correlation([1.0, 2.0], [2.0, 1.0]) is None
    assert compute_pearson_correlation([1.0, 2.0], [2.0, 1.0]) is None
    assert compute_spearman_correlation([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None
    assert compute_pearson_correlation([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None

    with pytest.raises(ValueError, match="lengths"):
        compute_spearman_correlation([1.0, 2.0, 3.0], [1.0, 2.0])

    # Tie handling: x = [1, 2, 2, 4] -> ranks [1, 2.5, 2.5, 4]
    # y = [10, 20, 30, 40] -> ranks [1, 2, 3, 4]
    # Manual Pearson on [1, 2.5, 2.5, 4] vs [1, 2, 3, 4]:
    # dx = [-1.5, 0, 0, 1.5], dy = [-1.5, -0.5, 0.5, 1.5]
    # sum(dx*dy) = 4.5, ss_x = 4.5, ss_y = 5.0 -> r = 4.5 / sqrt(22.5) = 3 / sqrt(10)
    expected_r = 3.0 / math.sqrt(10.0)
    got_r = compute_spearman_correlation([1.0, 2.0, 2.0, 4.0], [10.0, 20.0, 30.0, 40.0])
    assert got_r == pytest.approx(expected_r, abs=1e-12)

    assert compute_pearson_correlation([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(
        1.0, abs=1e-12
    )
    assert compute_pearson_correlation([1.0, 2.0, 3.0, 4.0], [8.0, 6.0, 4.0, 2.0]) == pytest.approx(
        -1.0, abs=1e-12
    )


def test_transfer_drift_monitor_clean_vs_goodhart_alert(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    _create_exp_and_run(
        archive,
        run_id="r_frontier_1",
        title="Frontier baseline",
        axis=ExperimentAxis.ARCHITECTURE,
        fp_hash=fp_hash,
        snap_id=snap_id,
    )
    monitor = TransferDriftMonitor(db)

    # Healthy inverse relation: lower BPB -> higher downstream accuracy
    clean = monitor.evaluate_transfer_drift(
        proxy_values=[1.20, 1.15, 1.10, 1.05, 1.00],
        downstream_values=[0.30, 0.42, 0.50, 0.61, 0.72],
        proxy_metric=suite_id,
        downstream_suite="exec_code_math_v1",
        lower_proxy_means_higher_downstream=True,
        min_abs_spearman=0.60,
        persist=True,
    )
    assert clean.drift_detected is False
    assert clean.alert_id is None
    assert clean.spearman_r == pytest.approx(-1.0, abs=1e-12)

    # Goodhart drift: lower BPB now correlates with WORSE downstream score (flipped sign!)
    drift = monitor.evaluate_transfer_drift(
        proxy_values=[1.20, 1.15, 1.10, 1.05, 1.00],
        downstream_values=[0.70, 0.62, 0.55, 0.41, 0.30],
        proxy_metric=suite_id,
        downstream_suite="exec_code_math_v1",
        lower_proxy_means_higher_downstream=True,
        min_abs_spearman=0.60,
        persist=True,
    )
    assert drift.drift_detected is True
    assert drift.alert_id is not None
    assert drift.spearman_r == pytest.approx(1.0, abs=1e-12)

    # Positive-sign mode check
    pos_clean = monitor.evaluate_transfer_drift(
        proxy_values=[0.2, 0.4, 0.6, 0.8],
        downstream_values=[0.25, 0.45, 0.65, 0.85],
        lower_proxy_means_higher_downstream=False,
        min_abs_spearman=0.60,
        persist=False,
    )
    assert pos_clean.drift_detected is False

    with db.session() as sess:
        checks = list(sess.execute(sa.select(TransferDriftCheck)).scalars())
        alerts = list(sess.execute(sa.select(WatchdogAlert)).scalars())
    assert len(checks) == 2
    assert sum(1 for c in checks if c.drift_detected) == 1
    assert len(alerts) == 1
    assert alerts[0].severity == "critical"
    assert alerts[0].category == "transfer_drift"
    assert alerts[0].alert_id == drift.alert_id


def test_capability_regression_matrix_and_meta_efficiency(tmp_path: Path) -> None:
    db, archive, _suite, snap_id, fp_hash = _seed_archive(tmp_path)
    cfg = _make_cfg()
    monitor = TransferDriftMonitor(db)

    # Passing within tolerance (0.80 -> 0.79 at max 0.01)
    ok_matrix = monitor.check_capability_regression_matrix(
        {"code": 0.80, "math": 0.60, "general": 0.70},
        {"code": 0.79, "math": 0.65, "general": 0.72},
        default_max_regression=0.01,
    )
    assert ok_matrix.passed is True
    assert ok_matrix.regressed_domains == []

    # Blocking single-domain cannibalization (math improves, code drops 0.08)
    bad_matrix = monitor.check_capability_regression_matrix(
        {"code": 0.80, "math": 0.60},
        {"code": 0.72, "math": 0.75},
        max_regression_by_domain={"code": 0.02},
        default_max_regression=0.01,
    )
    assert bad_matrix.passed is False
    assert bad_matrix.regressed_domains == ["code"]

    # Meta-efficiency compounding math
    now = _base_ts(0.0)
    exp1_id, run1_id = _create_exp_and_run(
        archive,
        run_id="r_meta_frontier",
        title="Frontier win",
        axis=ExperimentAxis.KERNELS,
        fp_hash=fp_hash,
        snap_id=snap_id,
        wallclock_gpu_hours=4.0,
        is_pareto_frontier=True,
        estimated_cost_usd=100.0,
        ended_at=now - timedelta(days=2),
    )
    _create_exp_and_run(
        archive,
        run_id="r_meta_explore",
        title="Exploratory probe",
        axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
        fp_hash=fp_hash,
        snap_id=snap_id,
        wallclock_gpu_hours=6.0,
        is_pareto_frontier=False,
        estimated_cost_usd=150.0,
        ended_at=now - timedelta(days=1),
    )
    # Outside window (should be excluded)
    _create_exp_and_run(
        archive,
        run_id="r_meta_old",
        title="Old run",
        axis=ExperimentAxis.CORPUS,
        fp_hash=fp_hash,
        snap_id=snap_id,
        wallclock_gpu_hours=100.0,
        is_pareto_frontier=False,
        estimated_cost_usd=900.0,
        ended_at=now - timedelta(days=30),
    )
    archive.append_waterfall_entry(
        WaterfallEntryCreate(
            promoted_run_id=run1_id,
            experiment_id=exp1_id,
            axis=ExperimentAxis.KERNELS,
            label="Win 1",
            incremental_m_flop=2.0,
            incremental_m_wallclock=1.5,
            cumulative_m_flop=2.0,
            cumulative_m_wallclock=1.5,
            promoted_at=now - timedelta(days=2),
        )
    )

    meta = monitor.compute_meta_efficiency_snapshot(
        cfg,
        window_days=7,
        operator_api_cost_usd=50.0,
        now=now,
        persist=True,
    )
    expected_log_m = math.log(2.0)
    assert meta.rsi_log_m_flop_per_week == pytest.approx(expected_log_m)
    assert meta.rsi_log_m_wallclock_per_week == pytest.approx(math.log(1.5))
    assert meta.total_gpu_hours == pytest.approx(10.0)
    assert meta.frontier_gpu_hours == pytest.approx(4.0)
    assert meta.research_overhead_ratio == pytest.approx(0.6)
    # total_spend = 100 + 150 + 50 = 300 USD = 0.3 * 1k USD
    assert meta.rsi_log_m_dollar_per_1k_usd == pytest.approx(expected_log_m / 0.3)
    assert meta.operator_cost_per_unit_log_m == pytest.approx(50.0 / expected_log_m)

    with db.session() as sess:
        snaps = list(sess.execute(sa.select(MetaEfficiencySnapshot)).scalars())
    assert len(snaps) == 1
    assert snaps[0].total_gpu_cost_usd == pytest.approx(250.0)


# ---------------------------------------------------------------------------
# 3. MultiAgentOrchestrator (Skeptic Audit + Autonomous Cycle)
# ---------------------------------------------------------------------------


def test_skeptic_audit_unlocks_promotion_and_blocks_bad_runs(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    cfg = _make_cfg()
    orch = MultiAgentOrchestrator(cfg, db, archive)
    promo = PromotionPipeline(cfg, db, archive)

    # Clean run -> Skeptic approves -> PromotionPipeline promotes!
    _, clean_run_id = _create_exp_and_run(
        archive,
        run_id="r_clean",
        title="Clean kernel speedup",
        axis=ExperimentAxis.KERNELS,
        fp_hash=fp_hash,
        snap_id=snap_id,
        direct_flops=1e15,
        all_in_flops=1.05e15,
    )
    audit_ok = orch.run_adversarial_skeptic_audit(clean_run_id)
    assert audit_ok.verdict == "approve_promotion"
    assert all(audit_ok.checks_json.values())

    outcome = promo.promote_candidate(
        clean_run_id,
        eval_suite_id=suite_id,
        curve_fit_params={"a": 1.0},
        interpolated_surface={"points": []},
        noise_model_params={"sigma": 0.01},
        incremental_m_flop=1.35,
        incremental_m_wallclock=1.30,
    )
    assert outcome.promoted is True

    # Hardware-throttled run -> rejected as confounded
    _, throttled_run_id = _create_exp_and_run(
        archive,
        run_id="r_throttled",
        title="Throttled run",
        axis=ExperimentAxis.KERNELS,
        fp_hash=fp_hash,
        snap_id=snap_id,
        hw_flag=HardwareValidityFlag.DEGRADED_THROTTLED,
    )
    audit_hw = orch.run_adversarial_skeptic_audit(throttled_run_id)
    assert audit_hw.verdict == "reject_confounded"
    assert audit_hw.checks_json["hardware_clean"] is False

    # Hidden FLOPs / causality failure -> rejected as confounded
    _, bad_flop_id = _create_exp_and_run(
        archive,
        run_id="r_bad_flops",
        title="Hidden flops run",
        axis=ExperimentAxis.ARCHITECTURE,
        fp_hash=fp_hash,
        snap_id=snap_id,
        direct_flops=2e15,
        all_in_flops=1e15,
        causality_check_passed=False,
    )
    audit_flop = orch.run_adversarial_skeptic_audit(bad_flop_id)
    assert audit_flop.verdict == "reject_confounded"
    assert audit_flop.checks_json["no_hidden_flops"] is False
    assert audit_flop.checks_json["causality_passed"] is False

    # Low SQNR in DuckDB precision_metrics -> request_follow_up
    parquet_root = tmp_path / "parquet_sqnr"
    writer = ParquetTelemetryWriter(parquet_root)
    writer.write_row(
        "precision_metrics",
        {
            "run_id": "r_low_sqnr",
            "step": 100,
            "layer_idx": 2,
            "tensor_role": "weights",
            "numeric_format": "fp8_e4m3",
            "sqnr_db": 12.5,
            "clip_saturation_frac": 0.02,
            "underflow_zero_frac": 0.01,
            "update_swamping_frac": 0.0,
            "precision_gap_bpb": 0.01,
        },
    )
    writer.flush()
    _, sqnr_run_id = _create_exp_and_run(
        archive,
        run_id="r_low_sqnr",
        title="Low SQNR fp8 run",
        axis=ExperimentAxis.PRECISION_STABILITY,
        fp_hash=fp_hash,
        snap_id=snap_id,
    )
    with DuckDBTelemetryReader(parquet_root) as reader:
        audit_sqnr = orch.run_adversarial_skeptic_audit(
            sqnr_run_id, telemetry_reader=reader, min_sqnr_db=18.0
        )
    assert audit_sqnr.verdict == "request_follow_up"
    assert audit_sqnr.checks_json["precision_healthy"] is False

    # Domain regression matrix failure -> reject_confounded
    monitor = TransferDriftMonitor(db)
    reg_report = monitor.check_capability_regression_matrix(
        {"code": 0.80, "math": 0.70},
        {"code": 0.65, "math": 0.85},
    )
    audit_reg = orch.run_adversarial_skeptic_audit(
        clean_run_id, domain_regression_report=reg_report
    )
    assert audit_reg.verdict == "reject_confounded"
    assert audit_reg.checks_json["no_domain_cherry_picking"] is False

    # Verify AgentReview rows persisted
    with db.session() as sess:
        reviews = list(sess.execute(sa.select(AgentReview)).scalars())
    assert len(reviews) == 5


def test_skeptic_llm_review_and_fallback(tmp_path: Path) -> None:
    db, archive, _suite, snap_id, fp_hash = _seed_archive(tmp_path)
    cfg = _make_cfg()
    _, run_id = _create_exp_and_run(
        archive,
        run_id="r_llm_check",
        title="Suspect gain run",
        axis=ExperimentAxis.ATTENTION,
        fp_hash=fp_hash,
        snap_id=snap_id,
    )

    reject_adapter = _StubModelAdapter(
        "skeptic-llm",
        json.dumps(
            {
                "verdict": "reject_confounded",
                "objections": ["Tokenizer boundary artifact suspected"],
            }
        ),
    )
    router = ModelProviderRouter(
        providers={"skeptic-llm": reject_adapter},
        role_routing={"skeptic": ["skeptic-llm"]},
    )
    orch = MultiAgentOrchestrator(cfg, db, archive, router=router)
    res = orch.run_adversarial_skeptic_audit(run_id, use_llm_review=True)
    assert res.verdict == "reject_confounded"
    assert res.llm_provider_used == "skeptic-llm"
    assert any("Tokenizer boundary artifact" in o for o in res.objections)
    assert len(reject_adapter.calls) == 1

    # Provider error falls back cleanly to deterministic checks
    failing_adapter = _StubModelAdapter(
        "skeptic-llm",
        error=ProviderError("skeptic-llm", "offline"),
    )
    failing_router = ModelProviderRouter(
        providers={"skeptic-llm": failing_adapter},
        role_routing={"skeptic": ["skeptic-llm"]},
    )
    orch_fallback = MultiAgentOrchestrator(cfg, db, archive, router=failing_router)
    res_fb = orch_fallback.run_adversarial_skeptic_audit(run_id, use_llm_review=True)
    assert res_fb.verdict == "approve_promotion"
    assert res_fb.llm_provider_used is None


def test_autonomous_cycle_inbox_duplicate_and_headroom(tmp_path: Path) -> None:
    db, archive, _suite, _snap, _fp = _seed_archive(tmp_path)
    cfg = _make_cfg()
    orch = MultiAgentOrchestrator(cfg, db, archive)

    empty_parquet = tmp_path / "parquet_empty"
    empty_parquet.mkdir()
    with DuckDBTelemetryReader(empty_parquet) as reader:
        idle = orch.run_autonomous_cycle(reader)
    assert idle.action_taken == "idle_no_opportunity"
    assert idle.proposal is None

    # 1. Novel idea from idea_inbox -> queued_experiment
    idea1 = archive.enqueue_idea(
        IdeaCreate(
            title="Test Muon orthogonalizer on attention projections",
            description="Replace AdamW on QKV projections with Newton-Schulz Muon updates.",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            priority=90,
        )
    )
    with DuckDBTelemetryReader(empty_parquet) as reader:
        res1 = orch.run_autonomous_cycle(reader, session_id="sess-1")
    assert res1.action_taken == "queued_experiment"
    assert res1.prior_art_classification == "novel"
    assert res1.experiment_id is not None
    assert res1.journal_decision_id is not None
    assert archive.list_idea_inbox(status="accepted")[0].idea_id == idea1.idea_id

    # 2. Exact duplicate idea in idea_inbox -> skipped_duplicate
    archive.enqueue_idea(
        IdeaCreate(
            title="Test Muon orthogonalizer on attention projections",
            description="Replace AdamW on QKV projections with Newton-Schulz Muon updates.",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            priority=80,
        )
    )
    with DuckDBTelemetryReader(empty_parquet) as reader:
        res2 = orch.run_autonomous_cycle(reader, session_id="sess-1")
    assert res2.action_taken == "skipped_duplicate"
    assert res2.prior_art_classification == "already_done"
    assert res2.experiment_id is None
    assert len(archive.list_idea_inbox(status="skipped_duplicate")) == 1

    # 3. Headroom-driven proposal when inbox is empty
    parquet_hr = tmp_path / "parquet_hr"
    writer = ParquetTelemetryWriter(parquet_hr)
    writer.write_row(
        "resource_profiles",
        {
            "run_id": "r_hr_1",
            "step": 100,
            "ts": _base_ts(0.0),
            "node_id": "node0",
            "hardware_sku": "8xH100-SXM5-80GB",
            "rank": 0,
            "gpu_sm_util_pct": 40.0,
            "tensor_core_util_pct": 30.0,
            "mfu": 0.22,
            "roofline_regime": "memory",
            "step_time_ms": 1000.0,
            "comm_wait_ms": 50.0,
            "dataloader_stall_ms": 20.0,
            "checkpoint_pause_ms": 5.0,
        },
    )
    writer.flush()
    with DuckDBTelemetryReader(parquet_hr) as reader:
        res3 = orch.run_autonomous_cycle(reader, session_id="sess-2")
    assert res3.action_taken == "queued_experiment"
    assert res3.proposal is not None
    assert res3.proposal.source == "headroom_engine"
    assert res3.proposal.axis == ExperimentAxis.KERNELS.value
    assert res3.experiment_id is not None

    # 4. Verify OperatorJournal entries logged
    with db.session() as sess:
        entries = list(sess.execute(sa.select(OperatorJournal)).scalars())
    assert len(entries) == 3


# ---------------------------------------------------------------------------
# 4. Zone B Replay Gate
# ---------------------------------------------------------------------------


def test_zone_b_replay_gate_zones_and_scores() -> None:
    cfg = _make_cfg()

    # Zone C path is ALWAYS blocked, even with huge improvement
    blocked = evaluate_zone_b_replay(
        ["packages/sdk/src/reishi/sdk/flops.py"],
        cfg,
        baseline_scores=[0.5, 0.5],
        candidate_scores=[0.9, 0.95],
    )
    assert blocked.passed is False
    assert "Zone C" in blocked.reason

    # Improved Zone B tooling passes
    passed = evaluate_zone_b_replay(
        ["packages/orchestrator/src/reishi/orchestrator/headroom.py"],
        cfg,
        baseline_scores=[0.60, 0.65, 0.70],
        candidate_scores=[0.70, 0.75, 0.80],
        higher_is_better=True,
        min_improvement=0.05,
    )
    assert passed.passed is True
    assert passed.improvement == pytest.approx(0.10)

    # Lower-is-better metric (e.g., MAE) passes when candidate mean < baseline mean
    mae_passed = evaluate_zone_b_replay(
        ["packages/orchestrator/src/reishi/orchestrator/scoring.py"],
        cfg,
        baseline_scores=[0.20, 0.30],
        candidate_scores=[0.10, 0.14],
        higher_is_better=False,
        min_improvement=0.10,
    )
    assert mae_passed.passed is True
    assert mae_passed.improvement == pytest.approx(0.13)

    # Regressed Zone B tooling rejected
    regressed = evaluate_zone_b_replay(
        ["packages/orchestrator/src/reishi/orchestrator/headroom.py"],
        cfg,
        baseline_scores=[0.75, 0.80],
        candidate_scores=[0.70, 0.72],
    )
    assert regressed.passed is False
    assert regressed.improvement < 0.0

    # Zero improvement rejected when min_improvement=0.0
    tied = evaluate_zone_b_replay(
        ["packages/orchestrator/src/reishi/orchestrator/headroom.py"],
        cfg,
        baseline_scores=[0.70, 0.70],
        candidate_scores=[0.70, 0.70],
        min_improvement=0.0,
    )
    assert tied.passed is False
