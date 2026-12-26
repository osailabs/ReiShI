"""ReiShI MCP service layer implementing all Layer 0-3 read and control tools.

Enforces strict 3-tier DB role separation (``MCP_READONLY`` + ``MCP_OPERATOR`` only),
read-only DuckDB Parquet sandboxing, idempotency keys, Three-Zone path blocking,
and honest empty/bootstrap outputs.
"""

from __future__ import annotations

import contextlib
import math
import secrets
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import sqlalchemy as sa

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    CodeZone,
    ConnectorKind,
    DispatchMode,
    ExitClassification,
    ExperimentAxis,
    HardwareValidityFlag,
    IncidentCategory,
    IncidentStatus,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.common.flops import (
    ModelFlopSpec,
    PowerLawFrontier,
    compute_multiplier_with_ci,
    direct_flops_per_token,
    should_prune_in_flight,
    total_direct_flops,
)
from reishi.common.paths import classify_code_zone, resolve_path
from reishi.common.provenance import compute_config_hash
from reishi.connectors.auto_ingest import IngestArtifactInput, UniversalAutoIngester
from reishi.connectors.colab_cli import ColabCliManager
from reishi.connectors.github_connector import GitHubConnector
from reishi.connectors.lightning_cli import LightningCliManager
from reishi.connectors.literature_feed import (
    ARXIV_FOCUS_PRESETS,
    ArxivFocusPreset,
    ArxivSortBy,
    ExternalLiteratureIngester,
    LiteratureIngestBatch,
    LiteratureItem,
)
from reishi.connectors.ssh_host import RemoteSshHostManager
from reishi.connectors.webhooks import (
    WebhookEventKind,
    WebhookNotifier,
    WebhookSeverity,
)
from reishi.corpus.dataset_export import DatasetExportOptions, ExportFormat, RsiDatasetExporter
from reishi.eval.metrics import ArchiveNoiseModel
from reishi.mcp.charts import ChartRenderResult, ChartView, FrontierXAxis, render_frontier_chart
from reishi.mcp.context import build_research_context
from reishi.orchestrator.anti_goodhart import TransferDriftMonitor
from reishi.orchestrator.approvals import (
    ApprovalDecision,
    ApprovalKind,
    ApprovalService,
    ApprovalStatus,
)
from reishi.orchestrator.budget_and_reaper import BudgetEnforcer
from reishi.orchestrator.daemon import ReishiDaemon
from reishi.orchestrator.harness_evolution import (
    GateMetricObservation,
    HarnessEvolutionService,
)
from reishi.orchestrator.headroom import compute_headroom_attribution
from reishi.orchestrator.integrity import (
    CustomIntegrityRule,
    EntityIntegritySummary,
    FeedbackVerdict,
    IntegrityAuditor,
)
from reishi.orchestrator.integrity_learner import (
    CustomRuleOperator,
    CustomRuleTarget,
)
from reishi.orchestrator.lifecycle import plan_execution_lane
from reishi.orchestrator.literature_recommender import LiteratureRecommender
from reishi.orchestrator.multi_agent import (
    LiteraturePersistenceSummary,
    MultiAgentOrchestrator,
    ingest_literature_batch_to_archive,
)
from reishi.orchestrator.operator_eval import OperatorEvaluationEngine
from reishi.orchestrator.pool_router import CalibrationCanaryManager, HeterogeneousPoolRouter
from reishi.orchestrator.preflight import check_three_zone_governance
from reishi.orchestrator.promotion import (
    plan_wsd_cooldown_branch,
    trigger_wsd_cooldown_via_steering,
)
from reishi.orchestrator.recursion import (
    RecursionCycleOptions,
    RecursiveFeedbackEngine,
)
from reishi.orchestrator.surrogate import ArchiveSurrogatePrior, compute_thread_saturation
from reishi.orchestrator.sweep_runner import SweepCoordinator
from reishi.orchestrator.sweeps import SearchDimension
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import (
    ArchiveRepository,
    ExperimentCreate,
    ExperimentUpdate,
    IdeaCreate,
    IdeaSource,
    IdeaStatus,
    JournalEntryCreate,
    PriorArtQuery,
    RunCreate,
    RunSummaryUpdate,
    ThreadStatus,
)
from reishi.storage.artifacts import create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.harness_store import (
    ChangeManifest,
    GateExpectation,
    HarnessScope,
    ZoneBHarnessStore,
)
from reishi.storage.incident_repo import (
    ErrorEventCreate,
    ErrorPhase,
    IncidentRepository,
    IncidentResolution,
    IncidentSeverity,
    IncidentUpsert,
)
from reishi.storage.lineage import CptFrontierPolicy, assess_run_lineage
from reishi.storage.literature_store import LiteratureKnowledgeStore
from reishi.storage.models import (
    AgentReview,
    ApprovalRequest,
    ClusterNode,
    DatasetSnapshot,
    EnvFingerprint,
    EvalSuite,
    Experiment,
    ExternalLiteratureFeed,
    FrontierAnchor,
    ModelProvider,
    Run,
)
from reishi.storage.run_evidence import RUN_TABLES, RunTable, load_run_evidence
from reishi.storage.telemetry_query import DuckDBTelemetryReader
from reishi.storage.verification import manifest_digest, recorded_checks, run_provenance

_ALLOWED_READ_ROLES = frozenset({DatabaseRole.MCP_READONLY})
_ALLOWED_WRITE_ROLES = frozenset({DatabaseRole.MCP_OPERATOR})

_IDEA_SOURCE_MAP: dict[str, IdeaSource] = {
    "agent": "operator",
    "operator": "operator",
    "human": "human",
    "headroom_engine": "headroom_engine",
    "archive_synthesis": "archive_synthesis",
    "external_literature": "external_literature",
}
_VALID_IDEA_STATUSES: frozenset[str] = frozenset(
    {"queued", "vetting", "accepted", "skipped_duplicate", "deferred"}
)
_VALID_THREAD_STATUSES: frozenset[str] = frozenset(
    {"active", "saturated", "paused", "completed", "abandoned"}
)
_VALID_NODE_HEALTH_STATUSES: frozenset[str] = frozenset(
    {"healthy", "degraded", "draining", "offline"}
)
_DEFAULT_LITERATURE_QUERIES: tuple[str, ...] = (
    "cat:cs.LG AND (pretraining OR optimizer OR scaling laws)",
)

_PRECISION_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "tf32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "mxfp8": 1.0,
    "nvfp4": 0.5,
    "int8": 1.0,
    "int4": 0.5,
}


def _escape_sql(value: str) -> str:
    return value.replace("'", "''")


def _rows_as_dicts(columns: list[str], rows: list[list[Any]]) -> list[dict[str, Any]]:
    return [dict(zip(columns, row, strict=True)) for row in rows]


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _require_idempotency_key(key: str | None) -> str:
    cleaned = (key or "").strip()
    if not cleaned:
        raise ValueError("Mutating MCP tool calls require a non-empty 'idempotency_key'.")
    return cleaned


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


def _frontier_from_anchor(anchor: FrontierAnchor | None) -> PowerLawFrontier | None:
    if anchor is None:
        return None
    params = anchor.curve_fit_params or {}
    e_val = _finite(_first_present(params, "irreducible_e", "e", "E"))
    a_val = _finite(_first_present(params, "scale_a", "a", "A"))
    alpha_val = _finite(params.get("alpha"))
    if (
        e_val is None
        or e_val < 0.0
        or a_val is None
        or a_val <= 0.0
        or alpha_val is None
        or alpha_val <= 0.0
    ):
        return None
    return PowerLawFrontier(irreducible_e=e_val, scale_a=a_val, alpha=alpha_val)


def _scale_bucket(direct_flops: float) -> str:
    if direct_flops <= 0.0:
        return "unknown"
    return f"1e{math.floor(math.log10(direct_flops))}"


def _build_noise_model(read_db: DatabaseManager, eval_suite_id: str | None = None) -> ArchiveNoiseModel:
    model = ArchiveNoiseModel(prior_var=1e-4, prior_dof=5.0, min_runs_no_shrinkage=10)
    with read_db.session() as session:
        anchors = list(
            session.execute(
                sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            ).scalars()
        )
        runs = list(
            session.execute(
                sa.select(Run).where(
                    Run.status == RunStatus.COMPLETED.value,
                    Run.final_uncheatable_bpb.is_not(None),
                    Run.direct_flops > 0,
                )
            ).scalars()
        )
        for anchor in anchors:
            if eval_suite_id and anchor.eval_suite_id != eval_suite_id:
                continue
            frontier = _frontier_from_anchor(anchor)
            if frontier is None:
                continue
            for run in runs:
                if run.final_uncheatable_bpb is None:
                    continue
                pred = frontier.predict_bpb(float(run.direct_flops))
                residual = float(run.final_uncheatable_bpb) - pred
                if math.isfinite(residual):
                    model.add_observation(
                        anchor.eval_suite_id,
                        "overall",
                        _scale_bucket(float(run.direct_flops)),
                        residual,
                    )
    return model


def _build_run_filter_sql(run_ids: list[str] | None, col: str = "run_id") -> str:
    if not run_ids:
        return ""
    quoted = ", ".join(f"'{_escape_sql(r)}'" for r in run_ids if r)
    return f"{col} IN ({quoted})" if quoted else ""


class ReishiMcpService:
    """Unified Layer 0-3 read/analytics/control service backing the MCP server."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        read_db: DatabaseManager | None = None,
        write_db: DatabaseManager | None = None,
        telemetry: DuckDBTelemetryReader | None = None,
        colab_manager: ColabCliManager | None = None,
        ssh_host_manager: RemoteSshHostManager | None = None,
        lightning_manager: LightningCliManager | None = None,
        webhook_notifier: WebhookNotifier | None = None,
        github_connector: GitHubConnector | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_dir = base_dir
        self._owns_read_db = read_db is None
        self._owns_write_db = write_db is None
        self._owns_telemetry = telemetry is None
        self._colab_manager: ColabCliManager | None = colab_manager
        self._colab_lock = threading.Lock()
        self._ssh_host_manager: RemoteSshHostManager | None = ssh_host_manager
        self._ssh_host_lock = threading.Lock()
        self._lightning_manager: LightningCliManager | None = lightning_manager
        self._lightning_lock = threading.Lock()
        self._webhook_notifier: WebhookNotifier | None = webhook_notifier
        self._github_connector: GitHubConnector | None = github_connector

        if read_db is not None and read_db.role not in _ALLOWED_READ_ROLES:
            raise RolePermissionError(
                f"ReishiMcpService read_db must use MCP_READONLY role, got '{read_db.role.value}'."
            )
        if write_db is not None and write_db.role not in _ALLOWED_WRITE_ROLES:
            raise RolePermissionError(
                f"ReishiMcpService write_db must use MCP_OPERATOR role, got '{write_db.role.value}'."
            )

        self.read_db = (
            read_db
            if read_db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_READONLY, base_dir=base_dir)
        )
        self.write_db = (
            write_db
            if write_db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_OPERATOR, base_dir=base_dir)
        )
        self.telemetry = (
            telemetry
            if telemetry is not None
            else DuckDBTelemetryReader.from_config(cfg, base_dir=base_dir)
        )

        self.archive_read = ArchiveRepository(self.read_db)
        self.archive_write = ArchiveRepository(self.write_db)
        self.incidents_read = IncidentRepository(self.read_db)
        self.incidents_write = IncidentRepository(self.write_db)

        self.control_dir = resolve_path(cfg.telemetry_sync.spool_dir, base_dir).parent / "control"
        self._idem_lock = threading.Lock()
        self._idem_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _refresh_telemetry(self) -> None:
        self.telemetry.refresh()

    def _get_integrity_auditor(self, write: bool = False) -> IntegrityAuditor:
        return IntegrityAuditor(
            self.write_db if write else self.read_db,
            telemetry_reader=self.telemetry,
            cfg=self.cfg,
            base_dir=self.base_dir,
        )

    @staticmethod
    def _compact_integrity_summary(summary: EntityIntegritySummary) -> dict[str, Any]:
        return {
            "telemetry_evidence": (
                summary.telemetry_evidence.model_dump(mode="json")
                if summary.telemetry_evidence is not None else None
            ),
            "trust_status": summary.trust_status,
            "trust_score": summary.trust_score,
            "critical_count": summary.critical_count,
            "warning_count": summary.warning_count,
            "top_findings": [
                {
                    "finding_id": f.finding_id,
                    "rule_id": f.rule_id,
                    "category": f.category,
                    "layer": f.layer,
                    "severity": f.severity,
                    "title": f.title,
                    "summary": f.summary,
                    "claimed_value": f.claimed_value,
                    "observed_value": f.observed_value,
                    "remediation": f.remediation,
                }
                for f in summary.findings[:5]
            ],
        }

    def _inline_audit(
        self, entity: Literal["run", "experiment"], entity_id: str,
    ) -> dict[str, Any]:
        """Keep a missing audit distinguishable from a clean result without exposing SQL errors."""
        try:
            self._refresh_telemetry()
            with contextlib.closing(self._get_integrity_auditor(write=False)) as auditor:
                summary = (
                    auditor.audit_run(entity_id, include_info=False)
                    if entity == "run" else auditor.audit_experiment(entity_id, include_info=False)
                )
                return self._compact_integrity_summary(summary)
        except Exception as exc:
            return {"trust_status": "unavailable", "error_type": type(exc).__name__}

    def _get_colab_manager(self) -> ColabCliManager:
        if self._colab_manager is None:
            with self._colab_lock:
                if self._colab_manager is None:
                    self._colab_manager = ColabCliManager(
                        self.cfg,
                        base_dir=self.base_dir,
                        db=self.write_db,
                        artifact_store=create_artifact_store(self.cfg, base_dir=self.base_dir),
                    )
        return self._colab_manager

    def _get_ssh_host_manager(self) -> RemoteSshHostManager:
        if self._ssh_host_manager is None:
            with self._ssh_host_lock:
                if self._ssh_host_manager is None:
                    self._ssh_host_manager = RemoteSshHostManager(
                        self.cfg,
                        base_dir=self.base_dir,
                        db=self.write_db,
                        artifact_store=create_artifact_store(self.cfg, base_dir=self.base_dir),
                    )
        return self._ssh_host_manager

    def _get_lightning_manager(self) -> LightningCliManager:
        if self._lightning_manager is None:
            with self._lightning_lock:
                if self._lightning_manager is None:
                    self._lightning_manager = LightningCliManager(
                        self.cfg,
                        base_dir=self.base_dir,
                        db=self.write_db,
                        artifact_store=create_artifact_store(self.cfg, base_dir=self.base_dir),
                    )
        return self._lightning_manager

    def _get_cached_idem(self, op: str, key: str) -> dict[str, Any] | None:
        with self._idem_lock:
            hit = self._idem_cache.get((op, key))
            return dict(hit) if hit is not None else None

    def _store_idem(self, op: str, key: str, result: dict[str, Any]) -> dict[str, Any]:
        with self._idem_lock:
            self._idem_cache[(op, key)] = dict(result)
        return result

    def close(self) -> None:
        if self._owns_telemetry:
            self.telemetry.close()
        if self._owns_read_db:
            self.read_db.dispose()
        if self._owns_write_db:
            self.write_db.dispose()

    def __enter__(self) -> ReishiMcpService:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Layer 0 — Decision-Ready Context Snapshot
    # ------------------------------------------------------------------

    def get_research_context(
        self,
        *,
        eval_suite_id: str | None = None,
        include_frontier_chart: bool = False,
        max_tokens: int | None = None,
    ) -> tuple[dict[str, Any], ChartRenderResult | None]:
        self._refresh_telemetry()
        probe_path = resolve_path(self.cfg.artifact_store.local_root, self.base_dir)
        if not probe_path.exists():
            probe_path = self.base_dir or Path.cwd()
        payload = build_research_context(
            self.cfg,
            self.read_db,
            self.telemetry,
            eval_suite_id=eval_suite_id,
            max_tokens=max_tokens,
            disk_probe_path=probe_path,
            base_dir=self.base_dir,
        )
        chart: ChartRenderResult | None = None
        if include_frontier_chart:
            chart = render_frontier_chart(
                "bpb_vs_flops",
                telemetry=self.telemetry,
                read_db=self.read_db,
                dpi=self.cfg.mcp.chart_render_dpi,
                eval_suite_id=eval_suite_id,
                include_external_models=True,
            )
        return payload, chart

    # ------------------------------------------------------------------
    # Layer 1 — Digests, Archive Search & Visual Mirrors
    # ------------------------------------------------------------------

    def get_frontier_state(
        self,
        *,
        eval_suite_id: str | None = None,
        axis_type: str | None = None,
        schedule_phase: str | None = None,
    ) -> dict[str, Any]:
        with self.read_db.session() as session:
            completed_count = int(
                session.execute(
                    sa.select(sa.func.count())
                    .select_from(Run)
                    .where(Run.status == RunStatus.COMPLETED.value)
                ).scalar_one()
            )
            anchor_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            if eval_suite_id:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
            if axis_type:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.axis_type == axis_type)
            if schedule_phase:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.schedule_phase == schedule_phase)
            anchors = list(
                session.execute(anchor_stmt.order_by(FrontierAnchor.promoted_at.desc())).scalars()
            )
            all_runs = list(session.execute(sa.select(Run)).scalars())
            all_exps = {e.experiment_id: e for e in session.execute(sa.select(Experiment)).scalars()}
            runs_by_id = {r.run_id: r for r in all_runs}
            pareto_runs_raw = [r for r in all_runs if r.is_pareto_frontier]
            pareto_runs_raw.sort(key=lambda r: float(r.direct_flops or 0.0))

        pareto_entries: list[dict[str, Any]] = []
        excluded_unaccounted_cpt_runs: list[str] = []
        for r in pareto_runs_raw:
            lin = assess_run_lineage(r, all_exps.get(r.experiment_id), runs_by_id)
            if not lin.eligible_for_cumulative_frontier:
                excluded_unaccounted_cpt_runs.append(r.run_id)
                continue
            pareto_entries.append(
                {
                    "run_id": r.run_id,
                    "experiment_id": r.experiment_id,
                    "tier": r.tier,
                    "schedule_phase": r.schedule_phase,
                    "training_origin": lin.origin,
                    "is_continued_pretrain": lin.is_continued_pretrain,
                    "upstream_flops_accounted": lin.upstream_flops_accounted,
                    "direct_flops": r.direct_flops,
                    "all_in_flops": r.all_in_flops,
                    "effective_cumulative_flops": lin.effective_cumulative_flops,
                    "wallclock_gpu_hours": r.wallclock_gpu_hours,
                    "final_uncheatable_bpb": r.final_uncheatable_bpb,
                    "m_flop": r.m_flop,
                    "m_wallclock": r.m_wallclock,
                }
            )
        pareto_entries.sort(key=lambda item: float(item["effective_cumulative_flops"] or 0.0))

        wf_rows = self.archive_read.get_multiplier_waterfall()
        return {
            "bootstrap_mode": completed_count < self.cfg.scaling.bootstrap_min_historical_runs,
            "completed_run_count": completed_count,
            "bootstrap_min_historical_runs": self.cfg.scaling.bootstrap_min_historical_runs,
            "active_anchors": [
                {
                    "anchor_id": a.anchor_id,
                    "version_tag": a.version_tag,
                    "eval_suite_id": a.eval_suite_id,
                    "axis_type": a.axis_type,
                    "schedule_phase": a.schedule_phase,
                    "hardware_sku": a.hardware_sku,
                    "promoted_from_run_id": a.promoted_from_run_id,
                    "curve_fit_params": a.curve_fit_params,
                    "noise_model_params": a.noise_model_params,
                    "promoted_at": a.promoted_at.isoformat(),
                }
                for a in anchors
            ],
            "pareto_runs": pareto_entries,
            "excluded_unaccounted_cpt_runs": excluded_unaccounted_cpt_runs,
            "multiplier_waterfall": [
                {
                    "generation_seq": w.generation_seq,
                    "promoted_run_id": w.promoted_run_id,
                    "experiment_id": w.experiment_id,
                    "axis": w.axis,
                    "label": w.label,
                    "incremental_m_flop": w.incremental_m_flop,
                    "incremental_m_wallclock": w.incremental_m_wallclock,
                    "incremental_m_dollar": w.incremental_m_dollar,
                    "cumulative_m_flop": w.cumulative_m_flop,
                    "cumulative_m_wallclock": w.cumulative_m_wallclock,
                    "cumulative_m_dollar": w.cumulative_m_dollar,
                    "stacking_efficiency": w.stacking_efficiency,
                    "promoted_at": w.promoted_at.isoformat(),
                }
                for w in wf_rows
            ],
        }

    def get_run_digest(
        self,
        run_id: str,
        *,
        reference_anchor_id: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            exp = session.get(Experiment, run.experiment_id)
            anchor: FrontierAnchor | None = None
            if reference_anchor_id:
                anchor = session.get(FrontierAnchor, reference_anchor_id)
            elif run.compared_anchor_id:
                anchor = session.get(FrontierAnchor, run.compared_anchor_id)
            else:
                anchor = session.execute(
                    sa.select(FrontierAnchor)
                    .where(
                        FrontierAnchor.is_active.is_(True),
                        FrontierAnchor.schedule_phase == run.schedule_phase,
                    )
                    .order_by(FrontierAnchor.promoted_at.desc())
                ).scalars().first()
                if anchor is None:
                    anchor = session.execute(
                        sa.select(FrontierAnchor)
                        .where(FrontierAnchor.is_active.is_(True))
                        .order_by(FrontierAnchor.promoted_at.desc())
                    ).scalars().first()

            fp_match: bool | None = None
            if anchor is not None:
                fp_match = run.fingerprint_hash == anchor.fingerprint_hash

        esc = _escape_sql(run_id)
        step_q = self.telemetry.query_metrics_sql(
            f"SELECT step, tokens_seen, direct_flops, all_in_flops, wallclock_gpu_hours, "
            f"train_loss, train_bpb, val_bpb_overall, mfu, frontier_delta_bpb, frontier_delta_slope, "
            f"frontier_z_score, live_m_flop_est FROM step_metrics WHERE run_id = '{esc}' "
            f"ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        latest_step = (
            dict(zip(step_q.columns, step_q.rows[0], strict=True)) if step_q.rows else None
        )
        res_q = self.telemetry.query_metrics_sql(
            f"SELECT avg_mfu, avg_sm_util_pct, comm_wait_frac, dataloader_stall_frac, "
            f"p95_straggler_skew_ms, degraded_samples FROM v_run_resource_summary "
            f"WHERE run_id = '{esc}' LIMIT 1",
            limit=1,
        )
        resource_summary = (
            dict(zip(res_q.columns, res_q.rows[0], strict=True)) if res_q.rows else None
        )
        anom_q = self.telemetry.query_metrics_sql(
            f"SELECT step, anomaly_type, delta_loss, suspected_cause, first_bad_tensor "
            f"FROM loss_anomalies WHERE run_id = '{esc}' "
            f"ORDER BY ABS(COALESCE(delta_loss, 0)) DESC, step DESC LIMIT 3",
            limit=3,
        )
        top_anomalies = _rows_as_dicts(anom_q.columns, anom_q.rows)

        mono_q = self.telemetry.query_metrics_sql(
            f"SELECT step, pretrain_log_ppl, eval_log_ppl, generalization_gap_log_ppl, "
            f"pretrain_bpb, eval_bpb FROM v_monorepo_progression "
            f"WHERE run_id = '{esc}' ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        monorepo = (
            dict(zip(mono_q.columns, mono_q.rows[0], strict=True)) if mono_q.rows else None
        )

        frontier = _frontier_from_anchor(anchor)
        iso_flop_delta: float | None = None
        if (
            frontier is not None
            and run.final_uncheatable_bpb is not None
            and run.direct_flops > 0.0
        ):
            iso_flop_delta = float(run.final_uncheatable_bpb) - frontier.predict_bpb(
                float(run.direct_flops)
            )
        wallclock_confounded = run.hardware_validity_flag != HardwareValidityFlag.CLEAN.value

        out: dict[str, Any] = {
            "run_id": run.run_id,
            "experiment": {
                "experiment_id": exp.experiment_id if exp else run.experiment_id,
                "short_code": exp.short_code if exp else None,
                "title": exp.title if exp else None,
                "axis": exp.axis if exp else None,
                "verdict": exp.verdict if exp else None,
            },
            "status": run.status,
            "tier": run.tier,
            "schedule_phase": run.schedule_phase,
            "provenance": {
                "base_git_sha": exp.base_git_sha if exp else None,
                "candidate_git_sha": exp.candidate_git_sha if exp else None,
                "config_hash": exp.config_hash if exp else None,
                "fingerprint_hash": run.fingerprint_hash,
                "reference_anchor_id": anchor.anchor_id if anchor else None,
                "env_fingerprint_match": fp_match,
            },
            "recorded_checks": recorded_checks(run),
            "preflight_flags": {
                "layering_dag_passed": run.layering_dag_passed,
                "causality_check_passed": run.causality_check_passed,
                "gradcheck_passed": run.gradcheck_passed,
                "mup_check_passed": run.mup_check_passed,
                "kernel_equiv_passed": run.kernel_equiv_passed,
                "touches_protected_paths": exp.touches_protected_paths if exp else False,
            },
            "hardware_validity_flag": run.hardware_validity_flag,
            "wallclock_confounded": wallclock_confounded,
            "metrics": {
                "realized_tokens": run.realized_tokens,
                "direct_flops": run.direct_flops,
                "all_in_flops": run.all_in_flops,
                "wallclock_gpu_hours": run.wallclock_gpu_hours,
                "final_uncheatable_bpb": run.final_uncheatable_bpb,
                "iso_flop_delta_bpb": iso_flop_delta,
                "m_flop": {
                    "point": run.m_flop,
                    "ci_low": run.m_flop_ci_low,
                    "ci_high": run.m_flop_ci_high,
                },
                "m_wallclock": {
                    "point": run.m_wallclock,
                    "ci_low": run.m_wallclock_ci_low,
                    "ci_high": run.m_wallclock_ci_high,
                    "confounded": wallclock_confounded,
                },
                "multiplier_trend": run.multiplier_trend,
            },
            "latest_step": latest_step,
            "resource_summary": resource_summary,
            "top_anomalies": top_anomalies,
            "monorepo": monorepo,
        }
        out["integrity_audit"] = self._inline_audit("run", run.run_id)
        return out

    def get_run_evidence(
        self,
        run_id: str,
        *,
        table: RunTable = "eval_results",
        eval_suite_id: str | None = None,
        domain: str | None = None,
        issues_only: bool = False,
        start_step: int | None = None,
        end_step: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Full coverage and a bounded page of observations, including SDK-only runs."""
        if table not in RUN_TABLES:
            raise ValueError("Unsupported evidence table")
        source = "v_eval_evidence" if table == "eval_results" else table
        newest = "step"
        if table == "kernel_benchmarks":
            if start_step is not None or end_step is not None:
                raise ValueError("Kernel benchmarks have timestamps but no training step")
            newest = "ts"
        elif table == "corpus_windows":
            newest = "step_end"
        if table != "eval_results" and (eval_suite_id is not None or domain is not None or issues_only):
            raise ValueError("Suite, domain and issue filters require eval_results")
        if start_step is not None and end_step is not None and start_step > end_step:
            raise ValueError("start_step must not exceed end_step")
        if limit < 1 or limit > 100 or offset < 0:
            raise ValueError("Use limit 1 to 100 and a nonnegative offset")
        self._refresh_telemetry()
        facts = load_run_evidence(self.telemetry, [run_id])[run_id]
        filters = [f"run_id = '{_escape_sql(run_id)}'"]
        for column, value in (("eval_suite_id", eval_suite_id), ("domain", domain)):
            if value is not None:
                filters.append(f"{column} = '{_escape_sql(value)}'")
        if issues_only:
            filters.append(
                "(arithmetic_status IN ('mismatch', 'invalid') OR invalid_metadata OR conflicting_values)"
            )
        if start_step is not None:
            filters.append(f"{newest} >= {int(start_step)}")
        if end_step is not None:
            earliest = "step_start" if table == "corpus_windows" else "step"
            filters.append(f"{earliest} <= {int(end_step)}")
        # Use every column to break ties, so pages are stable for unchanged data.
        result = self.telemetry.query_metrics_sql(
            f"SELECT * FROM {source} AS observations WHERE {' AND '.join(filters)} "
            f"ORDER BY {newest} DESC, hash(observations) OFFSET {int(offset)}",
            limit=min(limit, self.cfg.mcp.sql_max_rows),
            max_bytes=self.cfg.mcp.sql_max_bytes,
        )
        rows = _rows_as_dicts(result.columns, result.rows)
        provenance: dict[str, Any] | None = None
        suites: dict[str, Any] = {}
        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is not None:
                fp = session.get(EnvFingerprint, run.fingerprint_hash)
                exp = session.get(Experiment, run.experiment_id)
                provenance = run_provenance(run, exp, fp)
            elif not any(facts.rows_by_table.values()):
                raise LookupError(f"Run '{run_id}' not found in archive or telemetry.")
            if table == "eval_results" and rows:
                ids = {row["eval_suite_id"] for row in rows}
                suites = {
                    suite.eval_suite_id: {
                        "kind": suite.suite_kind, "manifest_sha256": manifest_digest(suite),
                        "is_active": suite.is_active,
                    }
                    for suite in session.scalars(sa.select(EvalSuite).where(EvalSuite.eval_suite_id.in_(ids)))
                }
        actions = facts.next_actions()
        if provenance and False in provenance["recorded_checks"].values():
            actions.insert(0, "Resolve failed preflight checks before scaling or promoting the run.")
        return {
            "run_id": run_id,
            "provenance": provenance,
            "registered_suites_on_page": suites,
            "coverage": facts.model_dump(mode="json"),
            "next_actions": actions,
            "source": source,
            "rows": rows,
            "row_count": len(rows),
            "truncated": result.truncated,
            "next_offset": offset + len(rows) if rows and result.truncated else None,
            "page_byte_limit_exceeded": result.truncated and not rows,
            "refreshed_at": self.telemetry.get_lifecycle_stats()["last_refresh_at"],
        }

    def check_idea_prior_art(
        self,
        *,
        title: str,
        hypothesis: str,
        axis: str | None = None,
        diff_categories: list[str] | None = None,
        config_diff: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        report = self.archive_read.check_idea_prior_art(
            PriorArtQuery(
                title=title,
                hypothesis=hypothesis,
                axis=axis,
                diff_categories=list(diff_categories or []),
                config_diff=dict(config_diff or {}),
                top_k=top_k,
                duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
            )
        )
        return report.model_dump(mode="json")

    def search_archive(
        self,
        *,
        query: str = "",
        axis: str | None = None,
        verdicts: list[str] | None = None,
        failure_mode_tags: list[str] | None = None,
        include_negative_results: bool = True,
        limit: int = 15,
    ) -> dict[str, Any]:
        results = self.archive_read.search_archive(
            query,
            axis=axis,
            verdicts=verdicts,
            failure_mode_tags=failure_mode_tags,
            include_negative_results=include_negative_results,
            limit=limit,
        )
        return {
            "count": len(results),
            "results": [r.model_dump(mode="json") for r in results],
        }

    def search_incidents(
        self,
        *,
        query: str = "",
        error_fingerprint: str | None = None,
        category: str | None = None,
        affected_components: list[str] | None = None,
        status: list[str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        matches = self.incidents_read.search_incidents(
            query,
            error_fingerprint=error_fingerprint,
            category=category,
            affected_components=affected_components,
            statuses=status,
            limit=limit,
        )
        return {
            "count": len(matches),
            "matches": [m.model_dump(mode="json") for m in matches],
        }

    def render_frontier_chart(
        self,
        *,
        view: ChartView = "bpb_vs_flops",
        run_ids: list[str] | None = None,
        x_axis: FrontierXAxis = "direct_flops",
        eval_suite_id: str | None = None,
        include_external_models: bool = True,
        cpt_policy: CptFrontierPolicy = "accounted_only",
        base_checkpoint: str | None = None,
    ) -> ChartRenderResult:
        self._refresh_telemetry()
        return render_frontier_chart(
            view,
            telemetry=self.telemetry,
            read_db=self.read_db,
            dpi=self.cfg.mcp.chart_render_dpi,
            run_ids=run_ids,
            x_axis=x_axis,
            eval_suite_id=eval_suite_id,
            include_external_models=include_external_models,
            cpt_policy=cpt_policy,
            base_checkpoint=base_checkpoint,
        )

    # ------------------------------------------------------------------
    # Layer 2 — Targeted Analytical Drill-Downs
    # ------------------------------------------------------------------

    def compare_runs(
        self,
        *,
        run_ids: list[str] | None = None,
        x_axis: Literal["direct_flops", "all_in_flops", "wallclock", "tokens", "step"] = "direct_flops",
        eval_suite_id: str | None = None,
        schedule_phase: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        x_col_map = {
            "direct_flops": "direct_flops",
            "all_in_flops": "all_in_flops",
            "wallclock": "wallclock_gpu_hours",
            "tokens": "tokens_seen",
            "step": "step",
        }
        x_col = x_col_map[x_axis]
        where: list[str] = ["bpb IS NOT NULL"]
        if eval_suite_id:
            where.append(f"eval_suite_id = '{_escape_sql(eval_suite_id)}'")
        if schedule_phase:
            where.append(f"schedule_phase = '{_escape_sql(schedule_phase)}'")
        rf = _build_run_filter_sql(run_ids)
        if rf:
            where.append(rf)

        qres = self.telemetry.query_metrics_sql(
            f"SELECT run_id, step, eval_suite_id, schedule_phase, {x_col} AS x_val, bpb, "
            f"ci_low, ci_high FROM v_frontier_bpb_vs_flops WHERE {' AND '.join(where)} "
            f"ORDER BY {x_col} ASC, run_id ASC",
            limit=500,
        )
        rows = _rows_as_dicts(qres.columns, qres.rows)
        phases_seen = sorted({str(r["schedule_phase"]) for r in rows if r.get("schedule_phase")})

        with self.read_db.session() as session:
            anchor_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            if eval_suite_id:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
            if schedule_phase:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.schedule_phase == schedule_phase)
            anchor = session.execute(
                anchor_stmt.order_by(FrontierAnchor.promoted_at.desc())
            ).scalars().first()
            frontier = _frontier_from_anchor(anchor)

            r_stmt = sa.select(Run)
            if run_ids:
                r_stmt = r_stmt.where(Run.run_id.in_(run_ids))
            db_runs = {r.run_id: r for r in session.execute(r_stmt).scalars()}

        deltas: list[dict[str, Any]] = []
        for r in rows:
            xv = _finite(r.get("x_val"))
            bpb = _finite(r.get("bpb"))
            delta: float | None = None
            if (
                frontier is not None
                and x_axis in ("direct_flops", "all_in_flops")
                and xv is not None
                and xv > 0.0
                and bpb is not None
            ):
                delta = bpb - frontier.predict_bpb(xv)
            deltas.append({**r, "delta_vs_anchor_bpb": delta})

        run_summaries = [
            {
                "run_id": rid,
                "schedule_phase": r.schedule_phase,
                "direct_flops": r.direct_flops,
                "all_in_flops": r.all_in_flops,
                "wallclock_gpu_hours": r.wallclock_gpu_hours,
                "final_uncheatable_bpb": r.final_uncheatable_bpb,
                "m_flop": r.m_flop,
                "multiplier_trend": r.multiplier_trend,
            }
            for rid, r in sorted(db_runs.items())
        ]
        return {
            "x_axis": x_axis,
            "schedule_phase_filter": schedule_phase,
            "phases_present": phases_seen,
            "phase_fairness_ok": len(phases_seen) <= 1,
            "anchor_version_tag": anchor.version_tag if anchor else None,
            "aligned_points": deltas,
            "run_summaries": run_summaries,
        }

    def inspect_resource_profile(
        self,
        run_id: str,
        *,
        window: Literal["full", "last_15m", "step_range"] = "full",
        step_start: int | None = None,
        step_end: int | None = None,
        group_by: Literal["step", "node", "rank"] = "step",
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        esc = _escape_sql(run_id)
        where = [f"run_id = '{esc}'"]
        if window == "step_range":
            if step_start is not None:
                where.append(f"step >= {int(step_start)}")
            if step_end is not None:
                where.append(f"step <= {int(step_end)}")
        elif window == "last_15m":
            where.append("ts >= (SELECT MAX(ts) - INTERVAL '15 minutes' FROM resource_profiles "
                         f"WHERE run_id = '{esc}')")

        group_col = {"step": "step", "node": "node_id", "rank": "rank"}[group_by]
        qres = self.telemetry.query_metrics_sql(
            f"SELECT {group_col} AS group_key, COUNT(*) AS samples, "
            f"AVG(gpu_sm_util_pct) AS avg_sm_util_pct, "
            f"AVG(tensor_core_util_pct) AS avg_tensor_core_util_pct, "
            f"AVG(mfu) AS avg_mfu, "
            f"MAX(hbm_alloc_gb) AS peak_hbm_alloc_gb, "
            f"AVG(hbm_read_gbps + hbm_write_gbps) AS avg_hbm_total_gbps, "
            f"AVG(l2_hit_rate_pct) AS avg_l2_hit_rate_pct, "
            f"AVG(pcie_h2d_gbps) AS avg_pcie_h2d_gbps, "
            f"AVG(comm_busbw_gbps) AS avg_comm_busbw_gbps, "
            f"AVG(comm_hidden_overlap_frac) AS avg_comm_overlap_frac, "
            f"AVG(nvme_read_mbps) AS avg_nvme_read_mbps, "
            f"AVG(wan_tailscale_mbps) AS avg_wan_mbps, "
            f"AVG(step_time_ms) AS avg_step_time_ms, "
            f"AVG(straggler_skew_ms) AS avg_straggler_skew_ms, "
            f"AVG(tflops_per_watt) AS avg_tflops_per_watt, "
            f"ANY_VALUE(roofline_regime) AS roofline_regime, "
            f"ANY_VALUE(hardware_validity_flag) AS hardware_validity_flag "
            f"FROM resource_profiles WHERE {' AND '.join(where)} "
            f"GROUP BY {group_col} ORDER BY {group_col} ASC",
            limit=500,
        )
        summary_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_run_resource_summary WHERE run_id = '{esc}' LIMIT 1",
            limit=1,
        )
        goodput_q = self.telemetry.query_metrics_sql(
            "SELECT node_id, AVG(effective_goodput_pct) AS avg_effective_goodput_pct, "
            "AVG(useful_train_frac) AS avg_useful_train_frac "
            "FROM cluster_goodput_windows GROUP BY node_id ORDER BY node_id ASC",
            limit=50,
        )
        return {
            "run_id": run_id,
            "window": window,
            "group_by": group_by,
            "summary": (
                dict(zip(summary_q.columns, summary_q.rows[0], strict=True))
                if summary_q.rows
                else None
            ),
            "series": _rows_as_dicts(qres.columns, qres.rows),
            "cluster_goodput": _rows_as_dicts(goodput_q.columns, goodput_q.rows),
        }

    def inspect_inference_ptq(
        self,
        run_id: str,
        *,
        serving_engine: str | None = None,
        context_len: int | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if serving_engine:
            where.append(f"serving_engine = '{_escape_sql(serving_engine)}'")
        if context_len is not None:
            where.append(f"context_len = {int(context_len)}")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_inference_ptq_summary WHERE {' AND '.join(where)} "
            f"ORDER BY context_len ASC, ptq_format ASC",
            limit=200,
        )
        raw_q = self.telemetry.query_metrics_sql(
            f"SELECT context_len, ptq_format, prefill_ttft_ms, decode_tpot_ms, decode_tok_per_s, "
            f"decode_arith_intensity, kv_cache_gb, ptq_bpb_delta, ptq_nll_delta "
            f"FROM inference_benchmarks WHERE {' AND '.join(where)} ORDER BY step DESC",
            limit=200,
        )
        return {
            "run_id": run_id,
            "summary": _rows_as_dicts(qres.columns, qres.rows),
            "benchmarks": _rows_as_dicts(raw_q.columns, raw_q.rows),
        }

    def inspect_kernel_benchmark(
        self,
        run_id: str,
        *,
        kernel_name: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if kernel_name:
            where.append(f"kernel_name = '{_escape_sql(kernel_name)}'")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM kernel_benchmarks WHERE {' AND '.join(where)} "
            f"ORDER BY kernel_name ASC, ts DESC",
            limit=200,
        )
        return {
            "run_id": run_id,
            "count": qres.row_count,
            "benchmarks": _rows_as_dicts(qres.columns, qres.rows),
        }

    def inspect_precision_health(
        self,
        run_id: str,
        *,
        step_range: list[int] | None = None,
        tensor_role: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if step_range and len(step_range) == 2:
            where.append(f"step BETWEEN {int(step_range[0])} AND {int(step_range[1])}")
        if tensor_role:
            where.append(f"tensor_role = '{_escape_sql(tensor_role)}'")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM precision_metrics WHERE {' AND '.join(where)} "
            f"ORDER BY step ASC, layer_idx ASC",
            limit=300,
        )
        summary_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_precision_health_summary WHERE run_id = '{_escape_sql(run_id)}'",
            limit=100,
        )
        return {
            "run_id": run_id,
            "summary": _rows_as_dicts(summary_q.columns, summary_q.rows),
            "samples": _rows_as_dicts(qres.columns, qres.rows),
        }

    def inspect_weight_space(
        self,
        run_id: str,
        *,
        step_range: list[int] | None = None,
        layers: list[int] | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if step_range and len(step_range) == 2:
            where.append(f"step BETWEEN {int(step_range[0])} AND {int(step_range[1])}")
        if layers:
            layer_list = ", ".join(str(int(idx)) for idx in layers)
            where.append(f"layer_idx IN ({layer_list})")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM weight_spectrum_metrics WHERE {' AND '.join(where)} "
            f"ORDER BY step ASC, layer_idx ASC",
            limit=300,
        )
        grok_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_weight_grokking_signals WHERE run_id = '{_escape_sql(run_id)}' "
            f"ORDER BY step ASC",
            limit=200,
        )
        from reishi.storage.models import WeightIntervention

        with self.read_db.session() as session:
            interventions = list(
                session.execute(
                    sa.select(WeightIntervention)
                    .where(WeightIntervention.run_id == run_id)
                    .order_by(WeightIntervention.step.asc())
                ).scalars()
            )
        return {
            "run_id": run_id,
            "grokking_signals": _rows_as_dicts(grok_q.columns, grok_q.rows),
            "layer_spectra": _rows_as_dicts(qres.columns, qres.rows),
            "interventions": [
                {
                    "intervention_id": wi.intervention_id,
                    "step": wi.step,
                    "intervention_kind": wi.intervention_kind,
                    "opt_state_policy": wi.opt_state_policy,
                    "nudge_rel_norm": wi.nudge_rel_norm,
                    "pre_val_bpb": wi.pre_val_bpb,
                    "post_0step_val_bpb": wi.post_0step_val_bpb,
                    "post_kstep_val_bpb": wi.post_kstep_val_bpb,
                    "survived_opt_washout": wi.survived_opt_washout,
                    "rolled_back": wi.rolled_back,
                }
                for wi in interventions
            ],
        }

    def inspect_optimizer_dynamics(
        self,
        run_id: str,
        *,
        step_range: list[int] | None = None,
        param_group: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if step_range and len(step_range) == 2:
            where.append(f"step BETWEEN {int(step_range[0])} AND {int(step_range[1])}")
        if param_group:
            where.append(f"param_group = '{_escape_sql(param_group)}'")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM optimizer_metrics WHERE {' AND '.join(where)} "
            f"ORDER BY step ASC, param_group ASC",
            limit=300,
        )
        summary_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_optimizer_efficiency_summary WHERE run_id = '{_escape_sql(run_id)}'",
            limit=100,
        )
        return {
            "run_id": run_id,
            "summary": _rows_as_dicts(summary_q.columns, summary_q.rows),
            "samples": _rows_as_dicts(qres.columns, qres.rows),
        }

    def inspect_anomaly(self, run_id: str, step: int) -> dict[str, Any]:
        self._refresh_telemetry()
        esc = _escape_sql(run_id)
        lo = max(0, int(step) - 5)
        hi = int(step) + 5
        anom_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM loss_anomalies WHERE run_id = '{esc}' AND step = {int(step)} LIMIT 10",
            limit=10,
        )
        step_q = self.telemetry.query_metrics_sql(
            f"SELECT step, train_loss, train_bpb, val_bpb_overall, grad_norm_global, lr, "
            f"fp8_overflow_count, nan_inf_count FROM step_metrics "
            f"WHERE run_id = '{esc}' AND step BETWEEN {lo} AND {hi} ORDER BY step ASC",
            limit=20,
        )
        layer_q = self.telemetry.query_metrics_sql(
            f"SELECT layer_idx, component, grad_norm, act_max, outlier_kurtosis, max_attn_logit "
            f"FROM layer_metrics WHERE run_id = '{esc}' AND step = {int(step)} "
            f"ORDER BY COALESCE(grad_norm, 0) DESC LIMIT 20",
            limit=20,
        )
        res_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM resource_profiles WHERE run_id = '{esc}' "
            f"AND step BETWEEN {lo} AND {hi} ORDER BY step ASC",
            limit=20,
        )
        return {
            "run_id": run_id,
            "step": int(step),
            "anomalies": _rows_as_dicts(anom_q.columns, anom_q.rows),
            "surrounding_steps": _rows_as_dicts(step_q.columns, step_q.rows),
            "layer_state": _rows_as_dicts(layer_q.columns, layer_q.rows),
            "hardware_state": _rows_as_dicts(res_q.columns, res_q.rows),
        }

    def query_corpus(
        self,
        *,
        dataset_snapshot_id: str | None = None,
        run_id: str | None = None,
        breakdown: Literal["mixture", "quality", "tokenizer", "loss_attribution", "packing"] = "mixture",
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where: list[str] = []
        if dataset_snapshot_id:
            where.append(f"dataset_snapshot_id = '{_escape_sql(dataset_snapshot_id)}'")
        if run_id:
            where.append(f"run_id = '{_escape_sql(run_id)}'")
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        col_map = {
            "mixture": "domain, AVG(realized_token_share) AS realized_share, "
                       "AVG(nominal_token_share) AS nominal_share, MAX(epoch_num) AS max_epoch",
            "quality": "domain, AVG(quality_score_p50) AS quality_p50, "
                       "AVG(ref_ppl_p50) AS ref_ppl_p50, AVG(dedup_rate) AS dedup_rate",
            "tokenizer": "domain, AVG(tokenizer_fertility) AS tokenizer_fertility",
            "loss_attribution": "domain, AVG(val_loss_slope) AS avg_val_loss_slope, "
                                "MIN(val_loss_slope) AS steepest_val_loss_slope",
            "packing": "domain, AVG(truncation_rate) AS avg_truncation_rate, "
                       "MAX(CASE WHEN cross_doc_leakage_flag THEN 1 ELSE 0 END) AS leakage_flagged",
        }
        cols = col_map[breakdown]
        qres = self.telemetry.query_metrics_sql(
            f"SELECT {cols} FROM corpus_windows {where_sql} GROUP BY domain ORDER BY domain ASC",
            limit=200,
        )
        snapshot_meta: dict[str, Any] | None = None
        if dataset_snapshot_id:
            with self.read_db.session() as session:
                snap = session.get(DatasetSnapshot, dataset_snapshot_id)
                if snap is not None:
                    snapshot_meta = {
                        "snapshot_id": snap.snapshot_id,
                        "name": snap.name,
                        "tokenizer_id": snap.tokenizer_id,
                        "total_tokens": snap.total_tokens,
                        "real_token_frac": snap.real_token_frac,
                        "recursion_depth": snap.recursion_depth,
                        "verifier_type": snap.verifier_type,
                    }
        return {
            "dataset_snapshot_id": dataset_snapshot_id,
            "run_id": run_id,
            "breakdown": breakdown,
            "snapshot": snapshot_meta,
            "rows": _rows_as_dicts(qres.columns, qres.rows),
        }

    def evaluate_scaling_decision(self, run_id: str) -> dict[str, Any]:
        self._refresh_telemetry()
        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            anchor = (
                session.get(FrontierAnchor, run.compared_anchor_id)
                if run.compared_anchor_id
                else None
            )
            if anchor is None:
                anchor = session.execute(
                    sa.select(FrontierAnchor)
                    .where(
                        FrontierAnchor.is_active.is_(True),
                        FrontierAnchor.axis_type == "direct_flops",
                    )
                    .order_by(FrontierAnchor.promoted_at.desc())
                ).scalars().first()
            completed_count = int(
                session.execute(
                    sa.select(sa.func.count())
                    .select_from(Run)
                    .where(Run.status == RunStatus.COMPLETED.value)
                ).scalar_one()
            )

        esc = _escape_sql(run_id)
        step_q = self.telemetry.query_metrics_sql(
            f"SELECT step, tokens_seen, direct_flops, val_bpb_overall, "
            f"frontier_delta_bpb, frontier_delta_slope, frontier_z_score "
            f"FROM step_metrics WHERE run_id = '{esc}' ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        latest = dict(zip(step_q.columns, step_q.rows[0], strict=True)) if step_q.rows else {}

        tokens_seen = _finite(latest.get("tokens_seen")) or float(run.realized_tokens or 0)
        progress_frac = (
            min(1.0, tokens_seen / float(run.target_tokens)) if run.target_tokens > 0 else 0.0
        )
        within_grace = progress_frac < run.grace_period_pct
        frontier = _frontier_from_anchor(anchor)
        noise_model = _build_noise_model(
            self.read_db, eval_suite_id=anchor.eval_suite_id if anchor else None
        )
        cand_compute = _finite(latest.get("direct_flops")) or float(run.direct_flops or 0.0)
        cand_bpb = (
            run.final_uncheatable_bpb
            if run.final_uncheatable_bpb is not None
            else _finite(latest.get("val_bpb_overall"))
        )
        facts = load_run_evidence(self.telemetry, [run_id])[run_id]
        slope = _finite(latest.get("frontier_delta_slope"))
        z_score = _finite(latest.get("frontier_z_score"))

        m_flop_dict: dict[str, float | None] = {"point": None, "ci_low": None, "ci_high": None}
        in_ambiguity_band = True
        bpb_stderr = 0.0
        if frontier is not None and cand_bpb is not None and cand_compute > 0.0:
            suite_key = anchor.eval_suite_id if anchor else "default"
            noise_est = noise_model.estimate(suite_key, "overall", _scale_bucket(cand_compute))
            bpb_stderr = noise_est.stderr
            if cand_bpb > frontier.irreducible_e:
                m_est = compute_multiplier_with_ci(
                    frontier,
                    candidate_bpb=float(cand_bpb),
                    candidate_compute=cand_compute,
                    bpb_stderr=bpb_stderr,
                )
                m_flop_dict = {
                    "point": m_est.point,
                    "ci_low": m_est.ci_low,
                    "ci_high": m_est.ci_high,
                }
                in_ambiguity_band = m_est.in_ambiguity_band
            if z_score is None and bpb_stderr > 0.0:
                z_score = (float(cand_bpb) - frontier.predict_bpb(cand_compute)) / bpb_stderr

        m_wall_dict = {
            "point": run.m_wallclock,
            "ci_low": run.m_wallclock_ci_low,
            "ci_high": run.m_wallclock_ci_high,
        }
        m_dollar_dict = {
            "point": run.m_dollar,
            "ci_low": run.m_dollar_ci_low,
            "ci_high": run.m_dollar_ci_high,
        }
        hw_clean = run.hardware_validity_flag == HardwareValidityFlag.CLEAN.value
        baseline_fairness_ok = (
            anchor is None or run.schedule_phase == anchor.schedule_phase
        )

        # Decision policy
        confidence = 0.5
        failed_checks = sorted(name for name, ok in recorded_checks(run).items() if not ok)
        if failed_checks:
            rec = "review_preflight"
            confidence = 0.0
            rationale = f"Resolve failed verification checks before scaling ({', '.join(failed_checks)})."
        elif not hw_clean:
            rec = "rebenchmark_clean_hw"
            confidence = 0.90
            rationale = f"Hardware flagged '{run.hardware_validity_flag}'; re-run on clean hardware before deciding."
        elif facts.has_eval_conflicts:
            rec = "review_evaluation"
            confidence = 0.0
            rationale = "Evaluation evidence conflicts. Inspect get_run_evidence with issues_only=true."
        elif run.status not in (RunStatus.RUNNING.value, RunStatus.COMPLETED.value):
            rec = "review_status"
            confidence = 0.0
            rationale = f"Run status is {run.status}. Scaling requires a running or completed run."
        elif frontier is None or cand_bpb is None or cand_compute <= 0.0:
            rec = "continue"
            confidence = 0.35
            rationale = (
                "Insufficient active frontier anchor or BPB observations "
                f"(bootstrap={completed_count < self.cfg.scaling.bootstrap_min_historical_runs})."
            )
        elif run.status == RunStatus.RUNNING.value:
            eff_z = z_score if z_score is not None else 0.0
            eff_slope = slope if slope is not None else 0.0
            if should_prune_in_flight(
                progress_frac=progress_frac,
                grace_period_frac=run.grace_period_pct,
                frontier_z_score=eff_z,
                frontier_delta_slope=eff_slope,
            ):
                rec = "kill"
                confidence = min(0.99, 0.75 + 0.05 * min(eff_z, 5.0))
                rationale = (
                    f"Past grace ({progress_frac * 100:.1f}% >= {run.grace_period_pct * 100:.1f}%), "
                    f"z={eff_z:.2f} > 2.0, slope={eff_slope:.4f} >= 0."
                )
            elif eff_z < -2.0 and baseline_fairness_ok:
                rec = "extend_in_flight"
                confidence = min(0.95, 0.70 + 0.05 * min(abs(eff_z), 5.0))
                rationale = f"Outperforming frontier with z={eff_z:.2f} and slope={eff_slope:.4f}."
            else:
                rec = "continue"
                confidence = 0.65
                rationale = f"Within expected band (z={eff_z:.2f}, grace={within_grace})."
        else:
            ci_low = m_flop_dict["ci_low"]
            ci_high = m_flop_dict["ci_high"]
            if ci_low is not None and ci_low > 1.0 and baseline_fairness_ok:
                if run.tier == RunTier.T3_VALIDATION.value:
                    rec = "promote"
                    confidence = 0.92
                    rationale = f"Completed T3 run beats frontier with CI low={ci_low:.3f} > 1.0."
                else:
                    rec = "scale_next_tier"
                    confidence = 0.85
                    rationale = f"Verified win (CI low={ci_low:.3f} > 1.0); scale to next tier."
            elif ci_high is not None and ci_high < 1.0:
                rec = "kill"
                confidence = 0.88
                rationale = f"Clear loss against frontier (CI high={ci_high:.3f} < 1.0)."
            else:
                rec = "confirm_seed"
                confidence = 0.55
                rationale = "Multiplier CI overlaps 1.0 ambiguity band; run confirmation seed."

        return {
            "recommendation": rec,
            "failed_checks": failed_checks,
            "confidence": round(confidence, 4),
            "within_grace_period": within_grace,
            "frontier_delta_slope": slope,
            "hardware_validity_flag": run.hardware_validity_flag,
            "m_flop": m_flop_dict,
            "m_wallclock": m_wall_dict,
            "m_dollar": m_dollar_dict,
            "multiplier_trend": run.multiplier_trend or "single_point",
            "in_ambiguity_band": in_ambiguity_band,
            "baseline_fairness_ok": baseline_fairness_ok,
            "bpb_stderr_used": bpb_stderr,
            "rationale": rationale,
        }

    # ------------------------------------------------------------------
    # Layer 3 — Read-Only DuckDB SQL Escape Hatch
    # ------------------------------------------------------------------

    def query_metrics_sql(self, sql: str, *, limit: int | None = None) -> dict[str, Any]:
        self._refresh_telemetry()
        eff_limit = (
            min(limit, self.cfg.mcp.sql_max_rows)
            if limit is not None
            else self.cfg.mcp.sql_max_rows
        )
        res = self.telemetry.query_metrics_sql(
            sql,
            limit=eff_limit,
            max_bytes=self.cfg.mcp.sql_max_bytes,
            timeout_sec=float(self.cfg.mcp.sql_query_timeout_sec),
        )
        return res.model_dump(mode="json")

    # ------------------------------------------------------------------
    # Write, Archive CRUD, Continuity & Orchestration Tools
    # ------------------------------------------------------------------

    def archive_create_experiment(
        self,
        *,
        idempotency_key: str,
        title: str,
        axis: str,
        hypothesis: str,
        minimal_diff_summary: str,
        base_git_sha: str,
        config_json: dict[str, Any],
        diff_categories: list[str] | None = None,
        thread_id: str | None = None,
        parent_experiment_id: str | None = None,
        baseline_anchor_id: str | None = None,
        quantitative_prediction: dict[str, Any] | None = None,
        changed_paths: list[str] | None = None,
        created_by: str = "operator",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        prior_art = self.archive_read.check_idea_prior_art(
            PriorArtQuery(
                title=title,
                hypothesis=hypothesis,
                axis=axis,
                diff_categories=list(diff_categories or []),
                config_diff=config_json,
                top_k=5,
                duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
            )
        )
        zone, matched_paths = classify_code_zone(
            changed_paths or [],
            self.cfg.runner.zone_c_immutable_paths,
            self.cfg.runner.zone_b_replay_paths,
        )
        exp, report = self.archive_write.create_experiment(
            ExperimentCreate(
                title=title,
                axis=ExperimentAxis(axis),
                hypothesis=hypothesis,
                minimal_diff_summary=minimal_diff_summary,
                base_git_sha=base_git_sha,
                config_json=config_json,
                idempotency_key=idem_key,
                thread_id=thread_id,
                parent_experiment_id=parent_experiment_id,
                baseline_anchor_id=baseline_anchor_id,
                code_zone=zone,
                quantitative_prediction=dict(quantitative_prediction or {}),
                novelty_status=prior_art.recommended_novelty_status,
                closest_precedent_ids=[p.experiment_id for p in prior_art.closest_precedents],
                prior_art_delta_summary=prior_art.suggested_action,
                diff_categories=list(diff_categories or []),
                touches_protected_paths=(zone == CodeZone.ZONE_C_BLOCKED),
                created_by=created_by,
            ),
            duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
        )
        return {
            "experiment_id": exp.experiment_id,
            "short_code": exp.short_code,
            "config_hash": exp.config_hash,
            "base_git_sha": exp.base_git_sha,
            "code_zone": exp.code_zone,
            "matched_paths": matched_paths,
            "novelty_status": exp.novelty_status,
            "duplicate_warning": report.duplicate_warning if report is not None else prior_art.duplicate_warning,
            "prior_art": (report or prior_art).model_dump(mode="json"),
        }

    def archive_update_experiment(
        self,
        *,
        idempotency_key: str,
        experiment_id: str,
        title: str | None = None,
        hypothesis: str | None = None,
        quantitative_prediction: dict[str, Any] | None = None,
        human_notes: str | None = None,
        failure_mode_tags: list[str] | None = None,
        diagnosis: str | None = None,
        candidate_git_sha: str | None = None,
        git_patch_uri: str | None = None,
        is_confounded: bool | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("archive_update_experiment", idem_key)
        if cached is not None:
            return cached
        raw_patch: dict[str, Any] = {
            "title": title,
            "hypothesis": hypothesis,
            "quantitative_prediction": quantitative_prediction,
            "human_notes": human_notes,
            "failure_mode_tags": failure_mode_tags,
            "diagnosis": diagnosis,
            "candidate_git_sha": candidate_git_sha,
            "git_patch_uri": git_patch_uri,
            "is_confounded": is_confounded,
        }
        patch_kwargs = {k: v for k, v in raw_patch.items() if v is not None}
        exp = self.archive_write.update_experiment(
            experiment_id,
            ExperimentUpdate(**patch_kwargs),
        )
        out = {
            "experiment_id": exp.experiment_id,
            "short_code": exp.short_code,
            "title": exp.title,
            "verdict": exp.verdict,
            "diagnosis": exp.diagnosis,
            "is_confounded": exp.is_confounded,
        }
        return self._store_idem("archive_update_experiment", idem_key, out)

    def archive_record_verdict(
        self,
        *,
        idempotency_key: str,
        experiment_id: str,
        verdict: str,
        diagnosis: str,
        failure_mode_tags: list[str] | None = None,
        failed_scale_regime: str | None = None,
        force_override: bool = False,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("archive_record_verdict", idem_key)
        if cached is not None:
            return cached
        verdict_enum = Verdict(verdict)
        if (
            verdict_enum == Verdict.CONFIRMED
            and self.cfg.rsi.strict_integrity_verdict_gate
            and not force_override
        ):
            self._refresh_telemetry()
            auditor = self._get_integrity_auditor(write=False)
            try:
                pre_summary = auditor.audit_experiment(
                    experiment_id,
                    include_info=False,
                    log_events=False,
                )
            finally:
                auditor.close()
            with self.read_db.session() as session:
                completed_count = int(
                    session.execute(
                        sa.select(sa.func.count())
                        .select_from(Run)
                        .where(
                            Run.experiment_id == pre_summary.entity_id,
                            Run.status == RunStatus.COMPLETED.value,
                        )
                    ).scalar_one()
                )
            blocking_rules = [
                f.rule_id
                for f in pre_summary.findings
                if f.severity == "critical" and f.dismissed_as is None
            ]
            if completed_count == 0 and "CLAIM_CONFIRMED_WITHOUT_WINNING_RUN" not in blocking_rules:
                blocking_rules.append("CLAIM_CONFIRMED_WITHOUT_WINNING_RUN")
            if pre_summary.critical_count > 0 or completed_count == 0:
                unique_rules = list(dict.fromkeys(blocking_rules))
                rules_txt = ", ".join(unique_rules) if unique_rules else "INTEGRITY_CRITICAL"
                raise ValueError(
                    f"Strict integrity verdict gate blocked confirming experiment "
                    f"'{pre_summary.short_code or experiment_id}' due to blocking rule(s): "
                    f"[{rules_txt}] (critical_count={pre_summary.critical_count}, "
                    f"completed_runs={completed_count}). Fix the underlying integrity issue "
                    f"or pass force_override=True with an explicit justification in diagnosis."
                )

        exp = self.archive_write.record_verdict(
            experiment_id,
            verdict=verdict_enum,
            diagnosis=diagnosis,
            failure_mode_tags=failure_mode_tags,
            failed_scale_regime=failed_scale_regime,
        )
        out: dict[str, Any] = {
            "experiment_id": exp.experiment_id,
            "short_code": exp.short_code,
            "verdict": exp.verdict,
            "diagnosis": exp.diagnosis,
            "failure_mode_tags": exp.failure_mode_tags,
            "decided_at": exp.decided_at.isoformat() if exp.decided_at else None,
        }
        out["integrity_audit"] = self._inline_audit("experiment", exp.experiment_id)
        return self._store_idem("archive_record_verdict", idem_key, out)

    def log_error_event(
        self,
        *,
        idempotency_key: str,
        phase: ErrorPhase,
        error_type: str,
        error_message: str,
        stack_trace: str | None = None,
        run_id: str | None = None,
        experiment_id: str | None = None,
        hardware_sku: str | None = None,
        git_sha: str | None = None,
        context_metrics_json: dict[str, Any] | None = None,
        raw_log_uri: str | None = None,
        auto_link_incident: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("log_error_event", idem_key)
        if cached is not None:
            return cached
        event, linked_inc = self.incidents_write.log_error_event(
            ErrorEventCreate(
                phase=phase,
                error_type=error_type,
                error_message=error_message,
                stack_trace=stack_trace,
                run_id=run_id,
                experiment_id=experiment_id,
                hardware_sku=hardware_sku,
                git_sha=git_sha,
                context_metrics_json=dict(context_metrics_json or {}),
                raw_log_uri=raw_log_uri,
                auto_link_incident=auto_link_incident,
            )
        )
        out = {
            "event_id": event.event_id,
            "error_fingerprint": event.error_fingerprint,
            "linked_incident_id": linked_inc.incident_id if linked_inc else None,
            "linked_incident_short_code": linked_inc.short_code if linked_inc else None,
        }
        return self._store_idem("log_error_event", idem_key, out)

    def upsert_incident(
        self,
        *,
        idempotency_key: str,
        title: str,
        category: str,
        symptoms_summary: str,
        severity: IncidentSeverity = "medium",
        status: str = "open",
        short_code: str | None = None,
        symptom_metrics_json: dict[str, Any] | None = None,
        exception_type: str | None = None,
        error_signature_regex: str | None = None,
        hardware_skus: list[str] | None = None,
        framework_backends: list[str] | None = None,
        affected_components: list[str] | None = None,
        first_seen_git_sha: str | None = None,
        investigation_notes: str | None = None,
        discovered_by: str = "operator",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("upsert_incident", idem_key)
        if cached is not None:
            return cached
        inc = self.incidents_write.upsert_incident(
            IncidentUpsert(
                title=title,
                category=IncidentCategory(category),
                symptoms_summary=symptoms_summary,
                severity=severity,
                status=IncidentStatus(status),
                short_code=short_code,
                symptom_metrics_json=dict(symptom_metrics_json or {}),
                exception_type=exception_type,
                error_signature_regex=error_signature_regex,
                hardware_skus=list(hardware_skus or []),
                framework_backends=list(framework_backends or []),
                affected_components=list(affected_components or []),
                first_seen_git_sha=first_seen_git_sha,
                investigation_notes=investigation_notes,
                discovered_by=discovered_by,
            )
        )
        out = {
            "incident_id": inc.incident_id,
            "short_code": inc.short_code,
            "status": inc.status,
            "category": inc.category,
            "severity": inc.severity,
            "occurrence_count": inc.occurrence_count,
        }
        return self._store_idem("upsert_incident", idem_key, out)

    def resolve_incident(
        self,
        *,
        idempotency_key: str,
        incident_id: str,
        root_cause: str,
        resolution_summary: str,
        fixed_in_git_sha: str | None = None,
        fix_patch_uri: str | None = None,
        verified_impact_json: dict[str, Any] | None = None,
        prevention_guard: str | None = None,
        resolved_by: str = "operator",
        status: str = "resolved",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("resolve_incident", idem_key)
        if cached is not None:
            return cached
        inc = self.incidents_write.resolve_incident(
            incident_id,
            IncidentResolution(
                root_cause=root_cause,
                resolution_summary=resolution_summary,
                fixed_in_git_sha=fixed_in_git_sha,
                fix_patch_uri=fix_patch_uri,
                verified_impact_json=dict(verified_impact_json or {}),
                prevention_guard=prevention_guard,
                resolved_by=resolved_by,
                status=IncidentStatus(status),
            ),
        )
        out = {
            "incident_id": inc.incident_id,
            "short_code": inc.short_code,
            "status": inc.status,
            "root_cause": inc.root_cause,
            "resolution_summary": inc.resolution_summary,
            "fixed_in_git_sha": inc.fixed_in_git_sha,
            "resolved_at": inc.resolved_at.isoformat() if inc.resolved_at else None,
        }
        return self._store_idem("resolve_incident", idem_key, out)

    def record_journal_entry(
        self,
        *,
        idempotency_key: str,
        session_id: str,
        action_type: str,
        summary: str,
        rationale: str,
        agent_role: str = "orchestrator",
        pending_followups: list[Any] | None = None,
        related_experiment_ids: list[str] | None = None,
        related_run_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("record_journal_entry", idem_key)
        if cached is not None:
            return cached
        entry = self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type=action_type,  # type: ignore[arg-type]
                summary=summary,
                rationale=rationale,
                agent_role=agent_role,  # type: ignore[arg-type]
                pending_followups=list(pending_followups or []),
                related_experiment_ids=list(related_experiment_ids or []),
                related_run_ids=list(related_run_ids or []),
            )
        )
        out = {
            "decision_id": entry.decision_id,
            "session_id": entry.session_id,
            "action_type": entry.action_type,
            "summary": entry.summary,
            "created_at": entry.created_at.isoformat(),
        }
        return self._store_idem("record_journal_entry", idem_key, out)

    def run_zero_cost_probe(
        self,
        *,
        idempotency_key: str,
        n_active_non_embed_params: int,
        n_layers: int,
        d_attn: int,
        effective_context_len: int,
        n_total_params: int | None = None,
        tokens_seen: int = 0,
        precision: str = "bf16",
        optimizer_state_bytes_per_param: float = 8.0,
        loop_recurrence_factor: float = 1.0,
        router_flops_per_token: float = 0.0,
        mtp_flops_per_token: float = 0.0,
        optimizer_flops_per_token: float = 0.0,
        peak_tflops: float = 989.0,
        hbm_bw_gbps: float = 3350.0,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("run_zero_cost_probe", idem_key)
        if cached is not None:
            return cached

        spec = ModelFlopSpec(
            n_active_non_embed_params=n_active_non_embed_params,
            n_layers=n_layers,
            d_attn=d_attn,
            effective_context_len=effective_context_len,
            loop_recurrence_factor=loop_recurrence_factor,
            router_flops_per_token=router_flops_per_token,
            mtp_flops_per_token=mtp_flops_per_token,
            optimizer_flops_per_token=optimizer_flops_per_token,
        )
        flops_per_tok = direct_flops_per_token(spec)
        tot_flops = total_direct_flops(spec, tokens_seen)
        elem_bytes = _PRECISION_BYTES.get(precision.lower(), 2.0)
        tot_params = n_total_params if n_total_params is not None else n_active_non_embed_params
        gib = float(1024**3)
        param_gb = (tot_params * elem_bytes) / gib
        grad_gb = (tot_params * max(elem_bytes, 2.0)) / gib
        opt_gb = (tot_params * optimizer_state_bytes_per_param) / gib
        kv_bytes_per_tok = int(2 * n_layers * d_attn * elem_bytes)
        kv_ctx_gb = (kv_bytes_per_tok * effective_context_len) / gib

        ridge_flops_per_byte = (peak_tflops * 1e12) / (hbm_bw_gbps * 1e9) if hbm_bw_gbps > 0 else 0.0
        # Approximate training arithmetic intensity per token (weight-read amortized at microbatch=1 vs ridge)
        bytes_per_tok_approx = max(1.0, tot_params * elem_bytes)
        arith_intensity = flops_per_tok / bytes_per_tok_approx
        out = {
            "flops_per_token": flops_per_tok,
            "total_direct_flops": tot_flops,
            "tokens_seen": tokens_seen,
            "precision": precision,
            "vram_estimate_gb": {
                "parameters": round(param_gb, 4),
                "gradients": round(grad_gb, 4),
                "optimizer_state": round(opt_gb, 4),
                "kv_cache_per_seq": round(kv_ctx_gb, 4),
                "total_static": round(param_gb + grad_gb + opt_gb, 4),
            },
            "kv_bytes_per_token": kv_bytes_per_tok,
            "roofline": {
                "peak_tflops": peak_tflops,
                "hbm_bw_gbps": hbm_bw_gbps,
                "ridge_point_flops_per_byte": round(ridge_flops_per_byte, 2),
                "batch1_arith_intensity": round(arith_intensity, 4),
                "regime_hint": (
                    "compute_bound" if arith_intensity >= ridge_flops_per_byte else "memory_bound"
                ),
            },
            "gpu_launched": False,
        }
        return self._store_idem("run_zero_cost_probe", idem_key, out)

    def submit_experiment(
        self,
        *,
        idempotency_key: str,
        experiment_id: str,
        fingerprint_hash: str,
        dataset_snapshot_id: str,
        tier: str,
        n_active_params: int,
        n_total_params: int,
        target_tokens: int,
        changed_paths: list[str] | None = None,
        runner_adapter: str | None = None,
        hardware_sku: str | None = None,
        schedule_phase: str = "decayed",
        config_json: dict[str, Any] | None = None,
        run_id: str | None = None,
        session_id: str = "mcp-session",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        zone, matched_paths = classify_code_zone(
            changed_paths or [],
            self.cfg.runner.zone_c_immutable_paths,
            self.cfg.runner.zone_b_replay_paths,
        )
        if zone == CodeZone.ZONE_C_BLOCKED:
            return {
                "accepted": False,
                "blocked_reason": "zone_c_immutable_path",
                "code_zone": zone.value,
                "matched_paths": matched_paths,
            }

        with self.read_db.session() as session:
            exp = session.get(Experiment, experiment_id)
            if exp is None:
                raise LookupError(f"Experiment '{experiment_id}' not found.")
            if session.get(EnvFingerprint, fingerprint_hash) is None:
                raise LookupError(f"EnvFingerprint '{fingerprint_hash}' not found.")
            if session.get(DatasetSnapshot, dataset_snapshot_id) is None:
                raise LookupError(f"DatasetSnapshot '{dataset_snapshot_id}' not found.")
            base_git_sha = exp.base_git_sha
            exp_config_hash = exp.config_hash

        eff_config_hash = (
            compute_config_hash(config_json) if config_json is not None else exp_config_hash
        )
        eff_run_id = (
            run_id
            if run_id
            else f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
        )
        run = self.archive_write.create_run(
            RunCreate(
                run_id=eff_run_id,
                idempotency_key=idem_key,
                experiment_id=experiment_id,
                fingerprint_hash=fingerprint_hash,
                dataset_snapshot_id=dataset_snapshot_id,
                runner_adapter=runner_adapter or self.cfg.runner.adapter,
                hardware_sku=hardware_sku or self.cfg.runner.bare_metal_torchrun.hardware_sku,
                tier=RunTier(tier),
                schedule_phase=SchedulePhase(schedule_phase),
                n_active_params=n_active_params,
                n_total_params=n_total_params,
                target_tokens=target_tokens,
                status=RunStatus.QUEUED,
                preflight_report={
                    "code_zone": zone.value,
                    "matched_paths": matched_paths,
                    "changed_paths": list(changed_paths or []),
                    "config_hash": eff_config_hash,
                    "base_git_sha": base_git_sha,
                },
            )
        )
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type="run_submitted",
                summary=f"Queued {run.run_id} ({tier}) for experiment {experiment_id}",
                rationale=f"Submitted via MCP under code zone '{zone.value}' (idempotency_key={idem_key}).",
                related_experiment_ids=[experiment_id],
                related_run_ids=[run.run_id],
            )
        )
        return {
            "accepted": True,
            "run_id": run.run_id,
            "experiment_id": run.experiment_id,
            "status": run.status,
            "tier": run.tier,
            "code_zone": zone.value,
            "matched_paths": matched_paths,
            "config_hash": eff_config_hash,
            "base_git_sha": base_git_sha,
        }

    def steer_run(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
        session_id: str = "mcp-session",
        rationale: str = "Issued via MCP steer_run.",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("steer_run", idem_key)
        if cached is not None:
            return cached

        action_enum = SteerActionKind(action)
        cmd_id = f"cmd_{secrets.token_hex(6)}"
        cmd = SteerCommand(
            command_id=cmd_id,
            run_id=run_id,
            action=action_enum,
            payload=dict(payload or {}),
        )
        channel = FileSteeringChannel(
            self.control_dir,
            run_id,
            signal_name=self.cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
        )
        cmd_path = channel.send_command(cmd)
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type="run_steered",
                summary=f"Steered {run_id}: {action_enum.value}",
                rationale=rationale,
                related_run_ids=[run_id],
            )
        )
        out = {
            "command_id": cmd_id,
            "run_id": run_id,
            "action": action_enum.value,
            "command_path": str(cmd_path),
            "issued_at": cmd.issued_at.isoformat(),
        }
        return self._store_idem("steer_run", idem_key, out)

    def submit_skeptic_review(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        experiment_id: str,
        verdict: Literal["approve_promotion", "request_follow_up", "reject_confounded"],
        checks_json: dict[str, Any],
        summary: str,
        objections: list[str] | None = None,
        operator_version_id: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("submit_skeptic_review", idem_key)
        if cached is not None:
            return cached
        with self.write_db.session() as session:
            review = AgentReview(
                run_id=run_id,
                experiment_id=experiment_id,
                reviewer_role="skeptic",
                operator_version_id=operator_version_id,
                verdict=verdict,
                checks_json=dict(checks_json),
                objections=list(objections or []),
                summary=summary,
            )
            session.add(review)
            session.flush()
            session.refresh(review)
            review_id = review.review_id
            created_at = review.created_at.isoformat()
        out = {
            "review_id": review_id,
            "run_id": run_id,
            "experiment_id": experiment_id,
            "reviewer_role": "skeptic",
            "verdict": verdict,
            "objections": list(objections or []),
            "created_at": created_at,
        }
        return self._store_idem("submit_skeptic_review", idem_key, out)

    def query_literature_feed(
        self,
        *,
        source_kind: str | None = None,
        axis_tag: str | None = None,
        unprocessed_only: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        with self.read_db.session() as session:
            stmt = sa.select(ExternalLiteratureFeed).order_by(
                ExternalLiteratureFeed.ingested_at.desc()
            )
            if source_kind:
                stmt = stmt.where(ExternalLiteratureFeed.source_kind == source_kind)
            if unprocessed_only:
                stmt = stmt.where(ExternalLiteratureFeed.processed.is_(False))
            rows = list(session.execute(stmt.limit(max(limit * 2, 20))).scalars())
        if axis_tag:
            rows = [r for r in rows if axis_tag in (r.axis_tags or [])]
        rows = rows[:limit]
        return {
            "count": len(rows),
            "items": [
                {
                    "source_id": r.source_id,
                    "source_kind": r.source_kind,
                    "external_url": r.external_url,
                    "title": r.title,
                    "published_at": r.published_at.isoformat() if r.published_at else None,
                    "distilled_hypotheses": r.distilled_hypotheses,
                    "axis_tags": r.axis_tags,
                    "processed": r.processed,
                }
                for r in rows
            ],
        }

    def list_compute_connectors(self) -> dict[str, Any]:
        with self.read_db.session() as session:
            nodes = list(
                session.execute(sa.select(ClusterNode).order_by(ClusterNode.node_id.asc())).scalars()
            )
        return {
            "configured_pools": {
                "bare_metal_torchrun": {
                    "hardware_sku": self.cfg.runner.bare_metal_torchrun.hardware_sku,
                    "allowed_tiers": [t.value for t in self.cfg.runner.bare_metal_torchrun.allowed_tiers],
                    "gpu_cost_per_hour_usd": self.cfg.runner.bare_metal_torchrun.gpu_cost_per_hour_usd,
                },
                "colab": {
                    "enabled": self.cfg.connectors.colab.enabled,
                    "allowed_tiers": [t.value for t in self.cfg.connectors.colab.allowed_tiers],
                },
                "kaggle": {
                    "enabled": self.cfg.connectors.kaggle.enabled,
                    "allowed_tiers": [t.value for t in self.cfg.connectors.kaggle.allowed_tiers],
                    "default_weekly_gpu_quota_hours": self.cfg.connectors.kaggle.default_weekly_gpu_quota_hours,
                },
            },
            "cluster_nodes": [
                {
                    "node_id": n.node_id,
                    "connector_kind": n.connector_kind,
                    "dispatch_mode": n.dispatch_mode,
                    "hardware_sku": n.hardware_sku,
                    "total_gpus": n.total_gpus,
                    "free_gpus": n.free_gpus,
                    "health_status": n.health_status,
                    "free_disk_gb": n.free_disk_gb,
                    "weekly_quota_hours": n.weekly_quota_hours,
                    "weekly_quota_used_hours": n.weekly_quota_used_hours,
                    "session_expires_at": (
                        n.session_expires_at.isoformat() if n.session_expires_at else None
                    ),
                    "active_run_ids": n.active_run_ids,
                }
                for n in nodes
            ],
        }

    def list_model_providers(self) -> dict[str, Any]:
        configured = {
            name: entry.model_dump(mode="json")
            for name, entry in self.cfg.model_providers.providers().items()
        }
        with self.read_db.session() as session:
            db_providers = list(
                session.execute(
                    sa.select(ModelProvider).order_by(ModelProvider.priority.asc())
                ).scalars()
            )
        return {
            "configured_providers": configured,
            "role_routing": dict(self.cfg.model_providers.role_routing),
            "live_providers": [
                {
                    "provider_id": p.provider_id,
                    "provider_kind": p.provider_kind,
                    "default_model": p.default_model,
                    "assigned_roles": p.assigned_roles,
                    "billing_mode": p.billing_mode,
                    "status": p.status,
                    "quota_window_reset_at": (
                        p.quota_window_reset_at.isoformat() if p.quota_window_reset_at else None
                    ),
                }
                for p in db_providers
            ],
        }

    def request_promotion(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        summary: str,
        evidence_json: dict[str, Any] | None = None,
        session_id: str = "mcp-session",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("request_promotion", idem_key)
        if cached is not None:
            return cached

        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            experiment_id = run.experiment_id
            est_gpu_hours = float(run.wallclock_gpu_hours or 0.0)
            latest_review = session.execute(
                sa.select(AgentReview)
                .where(
                    AgentReview.run_id == run_id,
                    AgentReview.experiment_id == experiment_id,
                    AgentReview.reviewer_role == "skeptic",
                )
                .order_by(AgentReview.created_at.desc())
            ).scalars().first()

        def blocked(reason: str) -> dict[str, Any]:
            return {
                "accepted": False,
                "blocked_reason": reason,
                "run_id": run_id,
                "experiment_id": experiment_id,
            }

        approved_review = (
            latest_review if latest_review and latest_review.verdict == "approve_promotion" else None
        )
        if self.cfg.rsi.enable_adversarial_skeptic and approved_review is None:
            return blocked("missing_skeptic_approval" if latest_review is None else "skeptic_objection")
        if False in recorded_checks(run).values():
            return blocked("failed_preflight")
        self._refresh_telemetry()
        if load_run_evidence(self.telemetry, [run_id])[run_id].has_eval_conflicts:
            return blocked("conflicting_evaluation")

        with self.write_db.session() as session:
            req = ApprovalRequest(
                request_kind="frontier_promotion",
                experiment_id=experiment_id,
                run_id=run_id,
                estimated_gpu_hours=est_gpu_hours,
                summary=summary,
                evidence_json={
                    **dict(evidence_json or {}),
                    "skeptic_review_id": approved_review.review_id if approved_review else None,
                    "idempotency_key": idem_key,
                },
                status="pending",
            )
            session.add(req)
            session.flush()
            session.refresh(req)
            approval_id = req.approval_id
            status = req.status
            created_at = req.created_at.isoformat()

        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type="handoff_note",
                summary=f"Requested frontier promotion for {run_id}",
                rationale=summary,
                related_experiment_ids=[experiment_id],
                related_run_ids=[run_id],
            )
        )
        out = {
            "accepted": True,
            "approval_id": approval_id,
            "run_id": run_id,
            "experiment_id": experiment_id,
            "status": status,
            "skeptic_review_id": approved_review.review_id if approved_review else None,
            "created_at": created_at,
        }
        return self._store_idem("request_promotion", idem_key, out)

    def auto_ingest_artifacts(
        self,
        *,
        idempotency_key: str,
        files: list[dict[str, Any]] | None = None,
        scan_path: str | None = None,
        scan_s3: bool = False,
        s3_prefix: str = "runs/",
        sync_error_events: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        axis: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Auto-ingest logs, JSON/JSONL, YAML, TOML, CSV, or remote S3 run logs into archive & Parquet telemetry."""
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("auto_ingest_artifacts", idem_key)
        if cached is not None:
            return cached

        axis_enum = ExperimentAxis(axis) if axis else None
        ingester = UniversalAutoIngester(self.cfg, base_dir=self.base_dir, db=self.write_db)
        if scan_s3:
            report = ingester.scan_s3_artifacts(
                prefix=s3_prefix,
                dry_run=dry_run,
                sync_error_events=sync_error_events,
            )
        elif scan_path:
            report = ingester.scan_path(
                resolve_path(scan_path, self.base_dir),
                dry_run=dry_run,
                eval_suite_id=eval_suite_id,
                axis=axis_enum,
            )
        elif files:
            inputs = [
                IngestArtifactInput(
                    filename=str(item["filename"]),
                    content=str(item["content"]),
                    format=item.get("format", "auto"),
                )
                for item in files
            ]
            report = ingester.ingest_artifacts(
                inputs,
                run_id=run_id,
                eval_suite_id=eval_suite_id,
                axis=axis_enum,
                dry_run=dry_run,
            )
        else:
            report = ingester.scan_configured_watch_dirs(dry_run=dry_run)

        if not dry_run:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        out = report.model_dump(mode="json")
        return self._store_idem("auto_ingest_artifacts", idem_key, out)

    def export_rsi_dataset(
        self,
        *,
        output_path: str | None = None,
        fmt: ExportFormat = "zip",
        include_positive: bool = True,
        include_negative: bool = True,
        include_neutral: bool = True,
        include_raw: bool = True,
        axis: str | None = None,
        max_raw_rows_per_table: int = 5000,
    ) -> dict[str, Any]:
        """Return live RSI signal counts and optionally export a labelled dataset bundle (excludes sealed_audit)."""
        opts = DatasetExportOptions(
            include_positive=include_positive,
            include_negative=include_negative,
            include_neutral=include_neutral,
            include_raw=include_raw,
            axis=axis,
            max_raw_rows_per_table=max_raw_rows_per_table,
        )
        exporter = RsiDatasetExporter(
            self.cfg,
            base_dir=self.base_dir,
            db=self.read_db,
            telemetry_reader=self.telemetry,
        )
        if not output_path:
            summary = exporter.get_summary(opts)
            return {
                "exported": False,
                "summary": summary.model_dump(mode="json"),
            }
        written_path, summary, sha256 = exporter.write_export_to_path(
            resolve_path(output_path, self.base_dir),
            fmt=fmt,
            options=opts,
        )
        return {
            "exported": True,
            "output_path": str(written_path),
            "format": fmt,
            "sha256": sha256,
            "summary": summary.model_dump(mode="json"),
        }

    # ------------------------------------------------------------------
    # Idea Inbox & Research Threads
    # ------------------------------------------------------------------

    def enqueue_idea(
        self,
        idempotency_key: str,
        title: str,
        description: str,
        axis: str | None = None,
        priority: int = 50,
        source: str = "agent",
        check_prior_art: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("enqueue_idea", idem_key)
        if cached is not None:
            return cached

        canonical_source = _IDEA_SOURCE_MAP.get(source.strip())
        if canonical_source is None:
            allowed = ", ".join(sorted(_IDEA_SOURCE_MAP))
            raise ValueError(f"Unsupported idea source {source!r}; expected one of: {allowed}.")

        axis_enum = ExperimentAxis(axis) if axis is not None else None
        prior_art_dict: dict[str, Any] = {}
        if check_prior_art:
            prior_report = self.archive_read.check_idea_prior_art(
                PriorArtQuery(
                    title=title,
                    hypothesis=description,
                    axis=axis_enum,
                    top_k=5,
                    duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
                )
            )
            prior_art_dict = prior_report.model_dump(mode="json")

        idea = self.archive_write.enqueue_idea(
            IdeaCreate(
                title=title,
                description=description,
                source=canonical_source,
                axis=axis_enum,
                priority=priority,
                prior_art_report=prior_art_dict,
            )
        )
        out = {
            "idea_id": idea.idea_id,
            "title": idea.title,
            "axis": idea.axis,
            "status": idea.status,
            "priority": idea.priority,
            "source": idea.source,
            "prior_art_report": idea.prior_art_report,
            "created_at": idea.created_at.isoformat(),
        }
        return self._store_idem("enqueue_idea", idem_key, out)

    def list_ideas(
        self,
        status: str | None = None,
        axis: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        if limit <= 0:
            return {"count": 0, "ideas": []}
        fetch_limit = max(limit * 10, 500) if axis is not None else limit
        rows = self.archive_read.list_idea_inbox(status=status, limit=fetch_limit)
        if axis is not None:
            rows = [item for item in rows if item.axis == axis]
        rows = rows[:limit]
        return {
            "count": len(rows),
            "ideas": [
                {
                    "idea_id": item.idea_id,
                    "title": item.title,
                    "description": item.description,
                    "source": item.source,
                    "axis": item.axis,
                    "priority": item.priority,
                    "status": item.status,
                    "prior_art_report": item.prior_art_report,
                    "spawned_experiment_id": item.spawned_experiment_id,
                    "created_at": item.created_at.isoformat(),
                    "processed_at": (
                        item.processed_at.isoformat() if item.processed_at is not None else None
                    ),
                }
                for item in rows
            ],
        }

    def update_idea_status(
        self,
        idempotency_key: str,
        idea_id: str,
        status: str,
        spawned_experiment_id: str | None = None,
        prior_art_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("update_idea_status", idem_key)
        if cached is not None:
            return cached
        if status not in _VALID_IDEA_STATUSES:
            allowed = ", ".join(sorted(_VALID_IDEA_STATUSES))
            raise ValueError(f"Invalid idea status {status!r}; expected one of: {allowed}.")
        idea = self.archive_write.update_idea_status(
            idea_id,
            cast(IdeaStatus, status),
            prior_art_report=prior_art_report,
            spawned_experiment_id=spawned_experiment_id,
        )
        out = {
            "idea_id": idea.idea_id,
            "title": idea.title,
            "axis": idea.axis,
            "status": idea.status,
            "spawned_experiment_id": idea.spawned_experiment_id,
            "prior_art_report": idea.prior_art_report,
            "processed_at": (
                idea.processed_at.isoformat() if idea.processed_at is not None else None
            ),
        }
        return self._store_idem("update_idea_status", idem_key, out)

    def create_research_thread(
        self,
        idempotency_key: str,
        title: str,
        axis: str,
        goal_description: str,
        status: str = "active",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("create_research_thread", idem_key)
        if cached is not None:
            return cached
        if status not in _VALID_THREAD_STATUSES:
            allowed = ", ".join(sorted(_VALID_THREAD_STATUSES))
            raise ValueError(f"Invalid thread status {status!r}; expected one of: {allowed}.")
        thread = self.archive_write.create_thread(
            title=title,
            axis=ExperimentAxis(axis),
            conjecture=goal_description,
            status=cast(ThreadStatus, status),
        )
        out = {
            "thread_id": thread.thread_id,
            "title": thread.title,
            "axis": thread.axis,
            "conjecture": thread.conjecture,
            "goal_description": thread.conjecture,
            "status": thread.status,
            "priority_rank": thread.priority_rank,
            "created_at": thread.created_at.isoformat(),
        }
        return self._store_idem("create_research_thread", idem_key, out)

    def list_research_threads(
        self,
        status: str | None = None,
        axis: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        if limit <= 0:
            return {"count": 0, "threads": []}
        threads = self.archive_read.list_threads(status=status)
        if axis is not None:
            threads = [t for t in threads if t.axis == axis]
        threads = threads[:limit]
        return {
            "count": len(threads),
            "threads": [
                {
                    "thread_id": t.thread_id,
                    "title": t.title,
                    "axis": t.axis,
                    "status": t.status,
                    "conjecture": t.conjecture,
                    "goal_description": t.conjecture,
                    "gpu_hours_spent": t.gpu_hours_spent,
                    "marginal_gain_per_gpu_hr": t.marginal_gain_per_gpu_hr,
                    "saturation_score": t.saturation_score,
                    "priority_rank": t.priority_rank,
                    "created_at": t.created_at.isoformat(),
                    "updated_at": t.updated_at.isoformat(),
                }
                for t in threads
            ],
        }

    def check_thread_saturation(
        self,
        zero_gain_threshold: float = 1.02,
        streak_limit: int = 3,
    ) -> dict[str, Any]:
        report = compute_thread_saturation(
            self.read_db,
            zero_gain_threshold=zero_gain_threshold,
            streak_limit=streak_limit,
        )
        return report.model_dump(mode="json")

    # ------------------------------------------------------------------
    # Headroom, Budget, Pool, Preflight & Run Lifecycle
    # ------------------------------------------------------------------

    def get_headroom_attribution(self, run_id: str | None = None) -> dict[str, Any]:
        self._refresh_telemetry()
        report = compute_headroom_attribution(
            self.telemetry,
            self.archive_read,
            run_id=run_id,
        )
        return report.model_dump(mode="json")

    def get_budget_and_pool_status(
        self,
        requested_gpu_hours: float = 0.0,
        requested_arms: int = 0,
        tier: str | None = None,
        requested_gpus: int = 1,
        preferred_hardware_sku: str | None = None,
    ) -> dict[str, Any]:
        budget = BudgetEnforcer(self.cfg, self.read_db).check_launch(
            requested_gpu_hours=requested_gpu_hours,
            requested_arms=requested_arms,
        )
        routing = (
            HeterogeneousPoolRouter(self.cfg, self.read_db).select_node(
                RunTier(tier),
                requested_gpus=requested_gpus,
                estimated_gpu_hours=requested_gpu_hours,
                preferred_hardware_sku=preferred_hardware_sku,
            )
            if tier is not None
            else None
        )
        with self.read_db.session() as session:
            nodes = list(
                session.execute(
                    sa.select(ClusterNode).order_by(ClusterNode.node_id.asc())
                ).scalars()
            )
        return {
            "budget": budget.model_dump(mode="json"),
            "routing_decision": routing.model_dump(mode="json") if routing is not None else None,
            "cluster_summary": {
                "node_count": len(nodes),
                "healthy_nodes": sum(1 for n in nodes if n.health_status == "healthy"),
                "total_gpus": sum(n.total_gpus for n in nodes),
                "free_gpus": sum(n.free_gpus for n in nodes),
            },
            "cluster_nodes": [
                {
                    "node_id": n.node_id,
                    "connector_kind": n.connector_kind,
                    "dispatch_mode": n.dispatch_mode,
                    "hardware_sku": n.hardware_sku,
                    "total_gpus": n.total_gpus,
                    "free_gpus": n.free_gpus,
                    "allowed_tiers": list(n.allowed_tiers or []),
                    "gpu_cost_per_hour_usd": n.gpu_cost_per_hour_usd,
                    "free_disk_gb": n.free_disk_gb,
                    "health_status": n.health_status,
                }
                for n in nodes
            ],
        }

    def list_runs(
        self,
        experiment_id: str | None = None,
        status: str | None = None,
        tier: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        if limit <= 0:
            return {"count": 0, "runs": []}
        runs = self.archive_read.list_runs(
            experiment_id=experiment_id,
            status=status,
            tier=tier,
            limit=limit,
        )
        return {
            "count": len(runs),
            "runs": [
                {
                    "run_id": r.run_id,
                    "experiment_id": r.experiment_id,
                    "status": r.status,
                    "tier": r.tier,
                    "schedule_phase": r.schedule_phase,
                    "hardware_sku": r.hardware_sku,
                    "node_id": r.node_id,
                    "hardware_validity_flag": r.hardware_validity_flag,
                    "exit_classification": r.exit_classification,
                    "exit_reason": r.exit_reason,
                    "n_active_params": r.n_active_params,
                    "n_total_params": r.n_total_params,
                    "target_tokens": r.target_tokens,
                    "realized_tokens": r.realized_tokens,
                    "direct_flops": r.direct_flops,
                    "all_in_flops": r.all_in_flops,
                    "wallclock_gpu_hours": r.wallclock_gpu_hours,
                    "final_uncheatable_bpb": r.final_uncheatable_bpb,
                    "final_monorepo_pretrain_log_ppl": r.final_monorepo_pretrain_log_ppl,
                    "final_monorepo_eval_log_ppl": r.final_monorepo_eval_log_ppl,
                    "m_flop": r.m_flop,
                    "m_wallclock": r.m_wallclock,
                    "is_pareto_frontier": r.is_pareto_frontier,
                    "checkpoint_uri": r.checkpoint_uri,
                    "created_at": r.created_at.isoformat(),
                    "started_at": r.started_at.isoformat() if r.started_at is not None else None,
                    "ended_at": r.ended_at.isoformat() if r.ended_at is not None else None,
                }
                for r in runs
            ],
        }

    def update_run_summary(
        self,
        idempotency_key: str,
        run_id: str,
        status: str | None = None,
        exit_classification: str | None = None,
        exit_reason: str | None = None,
        realized_tokens: int | None = None,
        direct_flops: float | None = None,
        all_in_flops: float | None = None,
        wallclock_gpu_hours: float | None = None,
        final_uncheatable_bpb: float | None = None,
        final_monorepo_pretrain_log_ppl: float | None = None,
        final_monorepo_eval_log_ppl: float | None = None,
        m_flop: float | None = None,
        m_wallclock: float | None = None,
        checkpoint_uri: str | None = None,
        checkpoint_sha256: str | None = None,
        hardware_validity_flag: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("update_run_summary", idem_key)
        if cached is not None:
            return cached

        raw_patch: dict[str, Any] = {
            "status": RunStatus(status) if status is not None else None,
            "exit_classification": (
                ExitClassification(exit_classification)
                if exit_classification is not None
                else None
            ),
            "exit_reason": exit_reason,
            "realized_tokens": realized_tokens,
            "direct_flops": direct_flops,
            "all_in_flops": all_in_flops,
            "wallclock_gpu_hours": wallclock_gpu_hours,
            "final_uncheatable_bpb": final_uncheatable_bpb,
            "final_monorepo_pretrain_log_ppl": final_monorepo_pretrain_log_ppl,
            "final_monorepo_eval_log_ppl": final_monorepo_eval_log_ppl,
            "m_flop": m_flop,
            "m_wallclock": m_wallclock,
            "checkpoint_uri": checkpoint_uri,
            "checkpoint_sha256": checkpoint_sha256,
            "hardware_validity_flag": (
                HardwareValidityFlag(hardware_validity_flag)
                if hardware_validity_flag is not None
                else None
            ),
        }
        patch_kwargs = {k: v for k, v in raw_patch.items() if v is not None}
        run = self.archive_write.update_run(run_id, RunSummaryUpdate(**patch_kwargs))
        out: dict[str, Any] = {
            "run_id": run.run_id,
            "experiment_id": run.experiment_id,
            "status": run.status,
            "exit_classification": run.exit_classification,
            "exit_reason": run.exit_reason,
            "hardware_validity_flag": run.hardware_validity_flag,
            "realized_tokens": run.realized_tokens,
            "direct_flops": run.direct_flops,
            "all_in_flops": run.all_in_flops,
            "wallclock_gpu_hours": run.wallclock_gpu_hours,
            "final_uncheatable_bpb": run.final_uncheatable_bpb,
            "final_monorepo_pretrain_log_ppl": run.final_monorepo_pretrain_log_ppl,
            "final_monorepo_eval_log_ppl": run.final_monorepo_eval_log_ppl,
            "m_flop": run.m_flop,
            "m_wallclock": run.m_wallclock,
            "checkpoint_uri": run.checkpoint_uri,
            "checkpoint_sha256": run.checkpoint_sha256,
            "is_pareto_frontier": run.is_pareto_frontier,
        }
        out["integrity_audit"] = self._inline_audit("run", run.run_id)
        return self._store_idem("update_run_summary", idem_key, out)

    def register_cluster_node(
        self,
        idempotency_key: str,
        node_id: str,
        connector_kind: str,
        dispatch_mode: str,
        hardware_sku: str,
        total_gpus: int,
        free_gpus: int | None = None,
        allowed_tiers: list[str] | None = None,
        gpu_cost_per_hour_usd: float | None = None,
        free_disk_gb: float | None = None,
        health_status: str = "healthy",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("register_cluster_node", idem_key)
        if cached is not None:
            return cached

        cleaned_node_id = node_id.strip()
        if not cleaned_node_id:
            raise ValueError("node_id must be non-empty.")
        cleaned_sku = hardware_sku.strip()
        if not cleaned_sku:
            raise ValueError("hardware_sku must be non-empty.")
        conn_val = ConnectorKind(connector_kind).value
        disp_val = DispatchMode(dispatch_mode).value
        if total_gpus <= 0:
            raise ValueError(f"total_gpus must be > 0, got {total_gpus}.")
        eff_free = total_gpus if free_gpus is None else int(free_gpus)
        if eff_free < 0 or eff_free > total_gpus:
            raise ValueError(f"free_gpus ({eff_free}) must be between 0 and total_gpus ({total_gpus}).")
        if health_status not in _VALID_NODE_HEALTH_STATUSES:
            allowed = ", ".join(sorted(_VALID_NODE_HEALTH_STATUSES))
            raise ValueError(f"Invalid health_status {health_status!r}; expected one of: {allowed}.")
        if gpu_cost_per_hour_usd is not None and gpu_cost_per_hour_usd < 0.0:
            raise ValueError("gpu_cost_per_hour_usd must be >= 0.")
        if free_disk_gb is not None and free_disk_gb < 0.0:
            raise ValueError("free_disk_gb must be >= 0.")
        validated_tiers = (
            [RunTier(t).value for t in allowed_tiers] if allowed_tiers is not None else None
        )

        now = datetime.now(UTC)
        with self.write_db.session() as session:
            node = session.get(ClusterNode, cleaned_node_id)
            created = node is None
            if node is None:
                node_kwargs: dict[str, Any] = {
                    "node_id": cleaned_node_id,
                    "connector_kind": conn_val,
                    "dispatch_mode": disp_val,
                    "hardware_sku": cleaned_sku,
                    "total_gpus": total_gpus,
                    "free_gpus": eff_free,
                    "gpu_cost_per_hour_usd": gpu_cost_per_hour_usd,
                    "free_disk_gb": free_disk_gb,
                    "health_status": health_status,
                    "last_heartbeat_at": now,
                }
                if validated_tiers is not None:
                    node_kwargs["allowed_tiers"] = validated_tiers
                node = ClusterNode(**node_kwargs)
                session.add(node)
            else:
                node.connector_kind = conn_val
                node.dispatch_mode = disp_val
                node.hardware_sku = cleaned_sku
                node.total_gpus = total_gpus
                node.free_gpus = eff_free
                if validated_tiers is not None:
                    node.allowed_tiers = validated_tiers
                if gpu_cost_per_hour_usd is not None:
                    node.gpu_cost_per_hour_usd = gpu_cost_per_hour_usd
                if free_disk_gb is not None:
                    node.free_disk_gb = free_disk_gb
                node.health_status = health_status
                node.last_heartbeat_at = now
            session.flush()
            session.refresh(node)
            out = {
                "created": created,
                "node_id": node.node_id,
                "connector_kind": node.connector_kind,
                "dispatch_mode": node.dispatch_mode,
                "hardware_sku": node.hardware_sku,
                "total_gpus": node.total_gpus,
                "free_gpus": node.free_gpus,
                "allowed_tiers": list(node.allowed_tiers or []),
                "gpu_cost_per_hour_usd": node.gpu_cost_per_hour_usd,
                "free_disk_gb": node.free_disk_gb,
                "health_status": node.health_status,
                "last_heartbeat_at": node.last_heartbeat_at.isoformat(),
            }
        return self._store_idem("register_cluster_node", idem_key, out)

    def check_calibration_canary(
        self,
        fingerprint_hash: str,
        hardware_sku: str | None = None,
    ) -> dict[str, Any]:
        decision = CalibrationCanaryManager(self.read_db).check_fingerprint(
            fingerprint_hash,
            hardware_sku=hardware_sku,
        )
        return decision.model_dump(mode="json")

    def check_code_zone_and_preflight(
        self,
        changed_paths: list[str],
        tier: str | None = None,
        has_kernel_changes: bool = False,
    ) -> dict[str, Any]:
        zone, matched_paths = check_three_zone_governance(changed_paths, self.cfg)
        allowed_autonomous_edit = zone != CodeZone.ZONE_C_BLOCKED

        lane_plan: dict[str, Any] | None = None
        if tier is not None:
            lane_plan = plan_execution_lane(RunTier(tier), cfg=self.cfg).model_dump(mode="json")
        elif zone == CodeZone.ZONE_B:
            lane_plan = plan_execution_lane(RunTier.ZONE_B_REPLAY, cfg=self.cfg).model_dump(
                mode="json"
            )
        elif has_kernel_changes:
            lane_plan = plan_execution_lane(RunTier.T0_KERNEL_BENCH, cfg=self.cfg).model_dump(
                mode="json"
            )

        required_checks = ["three_zone_governance", "layering_dag"]
        if zone == CodeZone.ZONE_B:
            required_checks.append("zone_b_replay")
        if has_kernel_changes:
            required_checks.extend(
                ["T0_kernel_bench", "kernel_numerical_equiv", "compute_sanitizer"]
            )
        if lane_plan is not None and lane_plan.get("require_skeptic_audit"):
            required_checks.append("adversarial_skeptic_audit")

        return {
            "code_zone": zone.value,
            "matched_paths": matched_paths,
            "allowed_autonomous_edit": allowed_autonomous_edit,
            "requires_zone_b_replay": zone == CodeZone.ZONE_B,
            "blocked_reason": "zone_c_immutable_path" if not allowed_autonomous_edit else None,
            "has_kernel_changes": has_kernel_changes,
            "execution_lane_plan": lane_plan,
            "required_preflight_checks": required_checks,
        }

    # ------------------------------------------------------------------
    # Surrogate Meta-Model, Sweeps & WSD Forks
    # ------------------------------------------------------------------

    def predict_with_surrogate(
        self,
        axis: str,
        direct_flops: float,
        n_active_params: int,
        config_features: dict[str, float] | None = None,
        incumbent_best_m_flop: float | None = None,
    ) -> dict[str, Any]:
        eff_incumbent = incumbent_best_m_flop
        if eff_incumbent is None:
            with self.read_db.session() as session:
                best_raw = session.execute(
                    sa.select(sa.func.max(Run.m_flop)).where(Run.m_flop.is_not(None))
                ).scalar_one_or_none()
            eff_incumbent = (
                float(best_raw)
                if best_raw is not None and math.isfinite(float(best_raw)) and float(best_raw) > 0.0
                else 1.0
            )
        feats = {str(k): float(v) for k, v in (config_features or {}).items()}
        surrogate = ArchiveSurrogatePrior().fit_from_archive(self.read_db)
        pred = surrogate.predict(
            axis=axis,
            direct_flops=direct_flops,
            n_active_params=n_active_params,
            config_features=feats,
            incumbent_best_m_flop=eff_incumbent,
        )
        return {
            **pred.model_dump(mode="json"),
            "axis": axis,
            "incumbent_best_m_flop": eff_incumbent,
        }

    def plan_sweep(
        self,
        idempotency_key: str,
        experiment_id: str,
        dimensions: list[dict[str, Any]],
        n_arms: int = 6,
        min_resource: float = 100000.0,
        max_resource: float = 900000.0,
        reduction_factor: int = 3,
        tier: str = "opt_lr_sweep",
        fingerprint_hash: str | None = None,
        dataset_snapshot_id: str | None = None,
        n_active_params: int = 10000000,
        n_total_params: int | None = None,
        budget_cap_gpu_hours: float | None = None,
        use_surrogate: bool = True,
        enqueue_runs: bool = True,
        seed: int = 42,
        title: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("plan_sweep", idem_key)
        if cached is not None:
            return cached
        dims = [SearchDimension.model_validate(d) for d in dimensions]
        coordinator = SweepCoordinator(
            self.cfg,
            self.write_db,
            archive=self.archive_write,
            telemetry_reader=self.telemetry,
            control_root=self.control_dir,
            base_dir=self.base_dir,
        )
        state = coordinator.plan_sweep(
            experiment_id=experiment_id,
            dimensions=dims,
            n_arms=n_arms,
            min_resource=min_resource,
            max_resource=max_resource,
            reduction_factor=reduction_factor,
            tier=RunTier(tier),
            fingerprint_hash=fingerprint_hash,
            dataset_snapshot_id=dataset_snapshot_id,
            n_active_params=n_active_params,
            n_total_params=n_total_params,
            budget_cap_gpu_hours=budget_cap_gpu_hours,
            use_surrogate=use_surrogate,
            enqueue_runs=enqueue_runs,
            seed=seed,
            title=title,
        )
        return self._store_idem("plan_sweep", idem_key, state.model_dump(mode="json"))

    def list_sweeps(self, status: str | None = None) -> dict[str, Any]:
        coordinator = SweepCoordinator(self.cfg, self.read_db, base_dir=self.base_dir)
        sweeps = coordinator.list_sweeps(status=status)
        return {
            "count": len(sweeps),
            "sweeps": [sw.model_dump(mode="json") for sw in sweeps],
        }

    def advance_sweep(
        self,
        idempotency_key: str,
        sweep_id: str,
        observations: dict[str, list[float]] | None = None,
        issue_prune_commands: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("advance_sweep", idem_key)
        if cached is not None:
            return cached

        parsed_obs: dict[str, tuple[float, float]] | None = None
        if observations is not None:
            parsed_obs = {}
            for arm_id, pair in observations.items():
                if len(pair) != 2:
                    raise ValueError(
                        f"Observation for arm '{arm_id}' must be a 2-element [resource, loss] list."
                    )
                parsed_obs[str(arm_id)] = (float(pair[0]), float(pair[1]))

        coordinator = SweepCoordinator(
            self.cfg,
            self.write_db,
            archive=self.archive_write,
            telemetry_reader=self.telemetry,
            control_root=self.control_dir,
            base_dir=self.base_dir,
        )
        report = coordinator.advance_sweep(
            sweep_id,
            observations=parsed_obs,
            issue_prune_commands=issue_prune_commands,
        )
        return self._store_idem("advance_sweep", idem_key, report.model_dump(mode="json"))

    def plan_wsd_cooldown_fork(
        self,
        idempotency_key: str,
        parent_run_id: str,
        fork_step: int,
        checkpoint_uri: str,
        total_trunk_tokens: int,
        cooldown_frac: float = 0.12,
        decay_schedule: str = "linear",
        trigger_steering: bool = False,
        session_id: str = "mcp-session",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("plan_wsd_cooldown_fork", idem_key)
        if cached is not None:
            return cached

        spec = plan_wsd_cooldown_branch(
            parent_run_id,
            fork_step,
            checkpoint_uri,
            total_trunk_tokens,
            cooldown_frac=cooldown_frac,
            decay_schedule=decay_schedule,
        )
        command_path: str | None = None
        if trigger_steering:
            channel = FileSteeringChannel(
                self.control_dir,
                parent_run_id,
                signal_name=self.cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
            )
            cmd_file = trigger_wsd_cooldown_via_steering(channel, spec)
            command_path = str(cmd_file)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id,
                    action_type="run_steered",
                    summary=(
                        f"Triggered WSD cooldown fork '{spec.branch_run_id}' from "
                        f"'{parent_run_id}' at step {fork_step}."
                    ),
                    rationale=(
                        f"Forked {spec.cooldown_tokens} cooldown tokens ({decay_schedule}) "
                        f"from checkpoint {checkpoint_uri}."
                    ),
                    related_run_ids=[parent_run_id],
                )
            )

        out = {
            **spec.model_dump(mode="json"),
            "steering_triggered": trigger_steering,
            "command_path": command_path,
        }
        return self._store_idem("plan_wsd_cooldown_fork", idem_key, out)

    # ------------------------------------------------------------------
    # Autopilot, Daemon, Skeptic, Literature, Drift & Second-Order RSI
    # ------------------------------------------------------------------

    def run_daemon_tick(
        self,
        idempotency_key: str,
        enable_autopilot: bool = False,
        auto_dispatch_queued_runs: bool = False,
        auto_advance_sweeps: bool = False,
        auto_promote_winners: bool = False,
        enable_literature_sync: bool = False,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("run_daemon_tick", idem_key)
        if cached is not None:
            return cached

        daemon = ReishiDaemon(
            self.cfg,
            base_dir=self.base_dir,
            db=self.write_db,
            telemetry_reader=self.telemetry,
            control_root=self.control_dir,
            enable_autopilot=enable_autopilot,
            auto_dispatch_queued_runs=auto_dispatch_queued_runs,
            auto_advance_sweeps=auto_advance_sweeps,
            auto_promote_winners=auto_promote_winners,
            enable_literature_sync=enable_literature_sync,
        )
        report = daemon.run_once()
        return self._store_idem("run_daemon_tick", idem_key, report.model_dump(mode="json"))

    def run_autopilot_cycle(
        self,
        idempotency_key: str,
        base_git_sha: str = "0" * 40,
        session_id: str = "mcp-autopilot",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("run_autopilot_cycle", idem_key)
        if cached is not None:
            return cached

        self._refresh_telemetry()
        orchestrator = MultiAgentOrchestrator(self.cfg, self.write_db, self.archive_write)
        result = orchestrator.run_autonomous_cycle(
            self.telemetry,
            base_git_sha=base_git_sha,
            session_id=session_id,
        )
        return self._store_idem("run_autopilot_cycle", idem_key, result.model_dump(mode="json"))

    def run_skeptic_audit(
        self,
        idempotency_key: str,
        run_id: str,
        min_sqnr_db: float = 18.0,
        use_llm_review: bool = False,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("run_skeptic_audit", idem_key)
        if cached is not None:
            return cached

        self._refresh_telemetry()
        orchestrator = MultiAgentOrchestrator(self.cfg, self.write_db, self.archive_write)
        result = orchestrator.run_adversarial_skeptic_audit(
            run_id,
            telemetry_reader=self.telemetry,
            min_sqnr_db=min_sqnr_db,
            use_llm_review=use_llm_review,
        )
        return self._store_idem("run_skeptic_audit", idem_key, result.model_dump(mode="json"))

    def sync_literature_feed(
        self,
        idempotency_key: str,
        queries: list[str] | None = None,
        max_results_per_query: int = 10,
        *,
        _ingester: ExternalLiteratureIngester | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("sync_literature_feed", idem_key)
        if cached is not None:
            return cached

        if max_results_per_query < 1:
            raise ValueError(
                f"max_results_per_query must be >= 1, got {max_results_per_query}."
            )
        eff_queries = (
            [q.strip() for q in queries if q.strip()]
            if queries is not None
            else list(_DEFAULT_LITERATURE_QUERIES)
        )

        def _fetch_and_persist(
            ingester: ExternalLiteratureIngester,
        ) -> tuple[LiteratureIngestBatch, LiteraturePersistenceSummary]:
            items: list[LiteratureItem] = []
            seen_urls: set[str] = set()
            for q in eff_queries:
                for item in ingester.fetch_arxiv_feed(q, max_results=max_results_per_query):
                    if item.external_url not in seen_urls:
                        seen_urls.add(item.external_url)
                        items.append(item)
            batch = ingester.distill_items(items, use_llm=False)
            summary = ingest_literature_batch_to_archive(
                self.write_db,
                self.archive_write,
                batch,
                literature_store=LiteratureKnowledgeStore(self.cfg, base_dir=self.base_dir),
            )
            return batch, summary

        if _ingester is not None:
            batch, summary = _fetch_and_persist(_ingester)
        else:
            with ExternalLiteratureIngester() as ingester:
                batch, summary = _fetch_and_persist(ingester)

        out = {
            "queries": eff_queries,
            "items_fetched": len(batch.items),
            "hypotheses_distilled": len(batch.distilled_hypotheses),
            **summary.model_dump(mode="json"),
        }
        return self._store_idem("sync_literature_feed", idem_key, out)

    def _build_literature_recommender(
        self,
        *,
        write: bool = False,
        ingester: ExternalLiteratureIngester | None = None,
    ) -> LiteratureRecommender:
        return LiteratureRecommender(
            self.cfg,
            self.write_db if write else self.read_db,
            self.archive_write if write else self.archive_read,
            telemetry_reader=self.telemetry,
            literature_store=LiteratureKnowledgeStore(self.cfg, base_dir=self.base_dir),
            ingester=ingester,
            base_dir=self.base_dir,
        )

    def search_arxiv_papers(
        self,
        *,
        query: str = "",
        focus: ArxivFocusPreset | None = "compute_multipliers",
        categories: list[str] | None = None,
        arxiv_ids: list[str] | None = None,
        include_hf_daily: bool = False,
        max_results: int = 10,
        sort_by: ArxivSortBy = "relevance",
        min_multiplier_score: float = 0.0,
        persist: bool = True,
        _ingester: ExternalLiteratureIngester | None = None,
    ) -> dict[str, Any]:
        """Search live arXiv / HF Daily Papers for compute multipliers or specific ML techniques."""
        if max_results < 1 or max_results > 50:
            raise ValueError("max_results must be between 1 and 50.")
        recommender = self._build_literature_recommender(write=persist, ingester=_ingester)
        try:
            res = recommender.search_and_ingest_arxiv(
                query=query,
                focus=focus,
                categories=categories,
                arxiv_ids=arxiv_ids,
                include_hf_daily=include_hf_daily,
                max_results=max_results,
                sort_by=sort_by,
                persist=persist,
                min_multiplier_score=min_multiplier_score,
            )
            return {
                **res.model_dump(mode="json"),
                "available_focus_presets": sorted(ARXIV_FOCUS_PRESETS.keys()),
            }
        finally:
            recommender.close()

    def fetch_arxiv_paper_details(
        self,
        paper_id_or_arxiv_id: str,
        *,
        fetch_sections: bool = True,
        persist: bool = True,
        _ingester: ExternalLiteratureIngester | None = None,
    ) -> dict[str, Any]:
        """Fetch full paper metadata, compute-multiplier signals, and ar5iv Method/Experiments sections."""
        recommender = self._build_literature_recommender(write=persist, ingester=_ingester)
        try:
            paper = recommender.fetch_paper_details(
                paper_id_or_arxiv_id,
                fetch_sections=fetch_sections,
                persist=persist,
            )
            return paper.model_dump(mode="json")
        finally:
            recommender.close()

    def recommend_from_literature(
        self,
        *,
        goal: str = "",
        focus: ArxivFocusPreset | None = "compute_multipliers",
        target_axis: str | None = None,
        include_live_search: bool = False,
        max_live_results: int = 10,
        top_k: int = 8,
        persist: bool = True,
        _ingester: ExternalLiteratureIngester | None = None,
    ) -> dict[str, Any]:
        """Recommend ranked papers tailored to live headroom bottlenecks, novelty, and compute multipliers."""
        self._refresh_telemetry()
        recommender = self._build_literature_recommender(write=persist, ingester=_ingester)
        try:
            batch = recommender.recommend_papers(
                goal=goal,
                focus=focus,
                target_axis=target_axis,
                include_live_search=include_live_search,
                max_live_results=max_live_results,
                top_k=max(1, min(top_k, 25)),
                persist=persist,
            )
            return batch.model_dump(mode="json")
        finally:
            recommender.close()

    def synthesize_paper_combo(
        self,
        idempotency_key: str,
        *,
        paper_ids: list[str] | None = None,
        goal: str = "",
        target_axes: list[str] | None = None,
        combine_with_archive: bool = True,
        max_combos: int = 4,
        use_llm: bool = False,
        enqueue_to_inbox: bool = False,
        _ingester: ExternalLiteratureIngester | None = None,
    ) -> dict[str, Any]:
        """Mix complementary ideas across arXiv papers and/or confirmed frontier archive experiments."""
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("synthesize_paper_combo", idem_key)
        if cached is not None:
            return cached

        self._refresh_telemetry()
        recommender = self._build_literature_recommender(write=True, ingester=_ingester)
        try:
            batch = recommender.synthesize_cross_paper_recommendations(
                paper_ids=paper_ids,
                goal=goal,
                target_axes=target_axes,
                combine_with_archive=combine_with_archive,
                max_combos=max(1, min(max_combos, 10)),
                use_llm=use_llm,
                enqueue_to_inbox=enqueue_to_inbox,
                persist=True,
                created_by="mcp_synthesizer",
            )
            out = batch.model_dump(mode="json")
        finally:
            recommender.close()
        return self._store_idem("synthesize_paper_combo", idem_key, out)

    def check_transfer_drift(
        self,
        idempotency_key: str,
        proxy_values: list[float],
        downstream_values: list[float],
        proxy_metric: str = "uncheatable_bpb",
        downstream_suite: str = "exec_code_math_v1",
        lower_proxy_means_higher_downstream: bool = True,
        min_abs_spearman: float = 0.60,
        frontier_run_id: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("check_transfer_drift", idem_key)
        if cached is not None:
            return cached

        report = TransferDriftMonitor(self.write_db).evaluate_transfer_drift(
            proxy_values,
            downstream_values,
            proxy_metric=proxy_metric,
            downstream_suite=downstream_suite,
            lower_proxy_means_higher_downstream=lower_proxy_means_higher_downstream,
            min_abs_spearman=min_abs_spearman,
            frontier_run_id=frontier_run_id,
            persist=persist,
        )
        return self._store_idem("check_transfer_drift", idem_key, report.model_dump(mode="json"))

    def evaluate_operator_metrics(
        self,
        idempotency_key: str,
        operator_version_id: str,
        created_by_filter: str | None = None,
        api_cost_usd: float = 0.0,
        persist: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("evaluate_operator_metrics", idem_key)
        if cached is not None:
            return cached

        report = OperatorEvaluationEngine(self.write_db).evaluate_operator_from_archive(
            operator_version_id,
            created_by_filter=created_by_filter,
            api_cost_usd=api_cost_usd,
            persist=persist,
        )
        return self._store_idem(
            "evaluate_operator_metrics",
            idem_key,
            report.model_dump(mode="json"),
        )

    # ------------------------------------------------------------------
    # Telemetry Lifecycle Control
    # ------------------------------------------------------------------

    def refresh_telemetry_cache(self, force: bool = True) -> dict[str, Any]:
        if force:
            self.telemetry.invalidate()
        refreshed = self.telemetry.refresh(force=force)
        return {
            "refreshed": refreshed,
            **self.telemetry.get_lifecycle_stats(),
        }

    # ------------------------------------------------------------------
    # Google Colab CLI Runtime, SSH ProxyCommand & Notebook Control
    # ------------------------------------------------------------------

    def colab_auth_status(self, *, include_usage: bool = True) -> dict[str, Any]:
        status = self._get_colab_manager().get_auth_status(include_usage=include_usage)
        return status.model_dump(mode="json")

    def colab_start_session(
        self,
        *,
        idempotency_key: str,
        session_name: str,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        experiment_id: str | None = None,
        run_id: str | None = None,
        configure_ssh: bool | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        session_id: str = "mcp-colab",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("colab_start_session", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_colab_manager()
        info = mgr.start_session(
            session_name,
            gpu=gpu,
            tpu=tpu,
            high_mem=high_mem,
            experiment_id=experiment_id,
            run_id=run_id,
            configure_ssh=configure_ssh,
            bootstrap_export_cell=bootstrap_export_cell,
            create_notebook=create_notebook,
            created_by="operator",
        )
        hw_label = f"{info.hardware}, high-mem" if info.high_mem else info.hardware
        rationale_parts = ["Provisioned Google Colab runtime via MCP"]
        if info.notebook_id:
            rationale_parts.append(f"notebook_id={info.notebook_id}")
        if info.ssh_command:
            rationale_parts.append(f"ssh={info.ssh_command}")
        if info.bootstrap_ok is not None:
            rationale_parts.append(f"bootstrap_ok={info.bootstrap_ok}")
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id.strip() or "mcp-colab",
                action_type="handoff_note",
                summary=f"Started Google Colab session '{info.session_name}' ({hw_label}).",
                rationale="; ".join(rationale_parts) + ".",
                related_experiment_ids=[experiment_id] if experiment_id else [],
                related_run_ids=[run_id] if run_id else [],
            )
        )
        return self._store_idem("colab_start_session", idem_key, info.model_dump(mode="json"))

    def colab_list_sessions(self) -> dict[str, Any]:
        return self._get_colab_manager().list_sessions()

    def colab_run_cell(
        self,
        *,
        idempotency_key: str,
        session_name: str,
        code: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 120.0,
        env: dict[str, str] | None = None,
        capture_image: bool = False,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("colab_run_cell", idem_key)
        if cached is not None:
            return cached

        result = self._get_colab_manager().exec_kernel(
            session_name,
            code,
            timeout_sec=timeout_sec,
            env=env,
            capture_image=capture_image,
            notebook_id=notebook_id,
            append_to_notebook=append_to_notebook,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        if result.ingested_steps > 0 or result.ingested_evals > 0:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem("colab_run_cell", idem_key, result.model_dump(mode="json"))

    def colab_ssh_exec(
        self,
        *,
        idempotency_key: str,
        session_name: str,
        command: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 120.0,
        fallback_to_kernel: bool = True,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("colab_ssh_exec", idem_key)
        if cached is not None:
            return cached

        result = self._get_colab_manager().exec_ssh(
            session_name,
            command,
            timeout_sec=timeout_sec,
            fallback_to_kernel=fallback_to_kernel,
            notebook_id=notebook_id,
            append_to_notebook=append_to_notebook,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        if result.ingested_steps > 0 or result.ingested_evals > 0:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem("colab_ssh_exec", idem_key, result.model_dump(mode="json"))

    def colab_sync_files(
        self,
        *,
        idempotency_key: str,
        session_name: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("colab_sync_files", idem_key)
        if cached is not None:
            return cached

        result = self._get_colab_manager().sync_files(
            session_name,
            direction,
            local_path,
            remote_path,
        )
        return self._store_idem("colab_sync_files", idem_key, result.model_dump(mode="json"))

    def colab_stop_session(
        self,
        *,
        idempotency_key: str,
        session_name: str,
        restart_only: bool = False,
        remove_ssh_config: bool = True,
        session_id: str = "mcp-colab",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("colab_stop_session", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_colab_manager()
        if restart_only:
            out = mgr.restart_kernel(session_name)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id.strip() or "mcp-colab",
                    action_type="handoff_note",
                    summary=f"Restarted kernel for Google Colab session '{out['session_name']}'.",
                    rationale="Restarted Colab Python kernel via MCP colab_stop_session(restart_only=True).",
                )
            )
        else:
            out = mgr.stop_session(session_name, remove_ssh_config=remove_ssh_config)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id.strip() or "mcp-colab",
                    action_type="handoff_note",
                    summary=f"Stopped Google Colab session '{out['session_name']}'.",
                    rationale=(
                        f"Terminated Google Colab runtime via MCP "
                        f"(ssh_config_removed={out['ssh_config_removed']}, "
                        f"cluster_node_offline={out['cluster_node_offline']})."
                    ),
                )
            )
        return self._store_idem("colab_stop_session", idem_key, out)

    # ------------------------------------------------------------------
    # Tailscale / OpenSSH Remote Accelerator & Persistent Notebook Hosts
    # ------------------------------------------------------------------

    def remote_host_probe(self, *, host_id: str | None = None) -> dict[str, Any]:
        mgr = self._get_ssh_host_manager()
        if host_id is not None:
            return mgr.probe_host(host_id).model_dump(mode="json")
        probes = [mgr.probe_host(hid) for hid in sorted(mgr.configured_hosts())]
        return {
            "count": len(probes),
            "hosts": [p.model_dump(mode="json") for p in probes],
        }

    def remote_host_list_sessions(self, *, host_id: str | None = None) -> dict[str, Any]:
        return self._get_ssh_host_manager().list_sessions(host_id=host_id)

    def remote_host_start_session(
        self,
        *,
        idempotency_key: str,
        host_id: str,
        session_name: str,
        runtime_mode: Literal["auto", "host", "docker"] = "auto",
        docker_image: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        session_id: str = "mcp-remote-ssh",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("remote_host_start_session", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_ssh_host_manager()
        info = mgr.start_session(
            host_id,
            session_name,
            runtime_mode=runtime_mode,
            docker_image=docker_image,
            experiment_id=experiment_id,
            run_id=run_id,
            bootstrap_export_cell=bootstrap_export_cell,
            create_notebook=create_notebook,
            created_by="operator",
        )
        rationale_parts = [
            f"Provisioned remote SSH runtime via MCP (mode={info.runtime_mode}, ssh={info.ssh_command})"
        ]
        if info.docker_container:
            rationale_parts.append(f"container={info.docker_container}")
        if info.notebook_id:
            rationale_parts.append(f"notebook_id={info.notebook_id}")
        if info.bootstrap_ok is not None:
            rationale_parts.append(f"bootstrap_ok={info.bootstrap_ok}")
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id.strip() or "mcp-remote-ssh",
                action_type="handoff_note",
                summary=(
                    f"Started remote SSH session '{info.host_id}:{info.session_name}' "
                    f"({info.hardware_sku}, {info.runtime_mode})."
                ),
                rationale="; ".join(rationale_parts) + ".",
                related_experiment_ids=[experiment_id] if experiment_id else [],
                related_run_ids=[run_id] if run_id else [],
            )
        )
        return self._store_idem(
            "remote_host_start_session", idem_key, info.model_dump(mode="json")
        )

    def remote_host_run_cell(
        self,
        *,
        idempotency_key: str,
        host_id: str,
        session_name: str,
        code: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        env: dict[str, str] | None = None,
        capture_image: bool = True,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("remote_host_run_cell", idem_key)
        if cached is not None:
            return cached

        result = self._get_ssh_host_manager().exec_cell(
            host_id,
            session_name,
            code,
            timeout_sec=timeout_sec,
            env=env,
            capture_image=capture_image,
            notebook_id=notebook_id,
            append_to_notebook=append_to_notebook,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        if result.ingested_steps > 0 or result.ingested_evals > 0:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem(
            "remote_host_run_cell", idem_key, result.model_dump(mode="json")
        )

    def remote_host_ssh_exec(
        self,
        *,
        idempotency_key: str,
        host_id: str,
        session_name: str,
        command: str,
        in_container: bool | None = None,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("remote_host_ssh_exec", idem_key)
        if cached is not None:
            return cached

        result = self._get_ssh_host_manager().exec_shell(
            host_id,
            session_name,
            command,
            in_container=in_container,
            timeout_sec=timeout_sec,
            notebook_id=notebook_id,
            append_to_notebook=append_to_notebook,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        if result.ingested_steps > 0 or result.ingested_evals > 0:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem(
            "remote_host_ssh_exec", idem_key, result.model_dump(mode="json")
        )

    def remote_host_sync_files(
        self,
        *,
        idempotency_key: str,
        host_id: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("remote_host_sync_files", idem_key)
        if cached is not None:
            return cached

        result = self._get_ssh_host_manager().sync_files(
            host_id,
            direction,
            local_path,
            remote_path,
        )
        return self._store_idem(
            "remote_host_sync_files", idem_key, result.model_dump(mode="json")
        )

    def remote_host_stop_session(
        self,
        *,
        idempotency_key: str,
        host_id: str,
        session_name: str,
        restart_only: bool = False,
        session_id: str = "mcp-remote-ssh",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("remote_host_stop_session", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_ssh_host_manager()
        if restart_only:
            out = mgr.restart_kernel(host_id, session_name)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id.strip() or "mcp-remote-ssh",
                    action_type="handoff_note",
                    summary=(
                        f"Restarted kernel for remote SSH session "
                        f"'{out['host_id']}:{out['session_name']}'."
                    ),
                    rationale=(
                        f"Restarted persistent {out['runtime_mode']} kernel via MCP "
                        f"remote_host_stop_session(restart_only=True)."
                    ),
                )
            )
        else:
            out = mgr.stop_session(host_id, session_name)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id.strip() or "mcp-remote-ssh",
                    action_type="handoff_note",
                    summary=(
                        f"Stopped remote SSH session "
                        f"'{out['host_id']}:{out['session_name']}'."
                    ),
                    rationale=(
                        f"Stopped remote SSH session via MCP "
                        f"(runtime_mode={out['runtime_mode']}, "
                        f"docker_container_removed={out['docker_container_removed']})."
                    ),
                )
            )
        return self._store_idem("remote_host_stop_session", idem_key, out)

    # ------------------------------------------------------------------
    # Lightning.ai Studio CLI, OpenSSH & Persistent Notebook Kernel Control
    # ------------------------------------------------------------------

    def lightning_auth_status(self) -> dict[str, Any]:
        status = self._get_lightning_manager().get_auth_status()
        return status.model_dump(mode="json")

    def lightning_list_studios(self, *, teamspace: str | None = None) -> dict[str, Any]:
        return self._get_lightning_manager().list_studios(teamspace=teamspace)

    def lightning_start_studio(
        self,
        *,
        idempotency_key: str,
        studio_name: str,
        machine: str | None = None,
        teamspace: str | None = None,
        interruptible: bool | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        configure_ssh: bool | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        session_id: str = "mcp-lightning",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("lightning_start_studio", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_lightning_manager()
        info = mgr.start_studio(
            studio_name,
            machine=machine,
            teamspace=teamspace,
            interruptible=interruptible,
            experiment_id=experiment_id,
            run_id=run_id,
            configure_ssh=configure_ssh,
            bootstrap_export_cell=bootstrap_export_cell,
            create_notebook=create_notebook,
            created_by="operator",
        )
        hw_label = f"{info.machine}, interruptible" if info.interruptible else info.machine
        rationale_parts = ["Provisioned Lightning.ai Studio via MCP"]
        if info.teamspace:
            rationale_parts.append(f"teamspace={info.teamspace}")
        if info.notebook_id:
            rationale_parts.append(f"notebook_id={info.notebook_id}")
        if info.ssh_command:
            rationale_parts.append(f"ssh={info.ssh_command}")
        if info.bootstrap_ok is not None:
            rationale_parts.append(f"bootstrap_ok={info.bootstrap_ok}")
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id.strip() or "mcp-lightning",
                action_type="handoff_note",
                summary=f"Started Lightning.ai Studio '{info.studio_name}' ({hw_label}).",
                rationale="; ".join(rationale_parts) + ".",
                related_experiment_ids=[experiment_id] if experiment_id else [],
                related_run_ids=[run_id] if run_id else [],
            )
        )
        return self._store_idem(
            "lightning_start_studio", idem_key, info.model_dump(mode="json")
        )

    def lightning_switch_machine(
        self,
        *,
        idempotency_key: str,
        studio_name: str,
        machine: str,
        interruptible: bool = False,
        session_id: str = "mcp-lightning",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("lightning_switch_machine", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_lightning_manager()
        info = mgr.switch_machine(
            studio_name,
            machine,
            interruptible=interruptible,
        )
        hw_label = f"{info.machine}, interruptible" if info.interruptible else info.machine
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id.strip() or "mcp-lightning",
                action_type="handoff_note",
                summary=f"Switched Lightning.ai Studio '{info.studio_name}' to {hw_label}.",
                rationale=(
                    f"Hot-switched Lightning.ai Studio machine via MCP "
                    f"(machine={info.machine}, interruptible={info.interruptible})."
                ),
                related_experiment_ids=(
                    [info.linked_experiment_id] if info.linked_experiment_id else []
                ),
                related_run_ids=[info.linked_run_id] if info.linked_run_id else [],
            )
        )
        return self._store_idem(
            "lightning_switch_machine", idem_key, info.model_dump(mode="json")
        )

    def lightning_run_cell(
        self,
        *,
        idempotency_key: str,
        studio_name: str,
        code: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        env: dict[str, str] | None = None,
        capture_image: bool = True,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("lightning_run_cell", idem_key)
        if cached is not None:
            return cached

        result = self._get_lightning_manager().exec_kernel(
            studio_name,
            code,
            timeout_sec=timeout_sec,
            env=env,
            capture_image=capture_image,
            notebook_id=notebook_id,
            append_to_notebook=append_to_notebook,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        if result.ingested_steps > 0 or result.ingested_evals > 0:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem(
            "lightning_run_cell", idem_key, result.model_dump(mode="json")
        )

    def lightning_exec(
        self,
        *,
        idempotency_key: str,
        studio_name: str,
        command: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("lightning_exec", idem_key)
        if cached is not None:
            return cached

        result = self._get_lightning_manager().exec_shell(
            studio_name,
            command,
            timeout_sec=timeout_sec,
            notebook_id=notebook_id,
            append_to_notebook=append_to_notebook,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        if result.ingested_steps > 0 or result.ingested_evals > 0:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem("lightning_exec", idem_key, result.model_dump(mode="json"))

    def lightning_sync_files(
        self,
        *,
        idempotency_key: str,
        studio_name: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
        teamspace: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("lightning_sync_files", idem_key)
        if cached is not None:
            return cached

        result = self._get_lightning_manager().sync_files(
            studio_name,
            direction,
            local_path,
            remote_path,
            teamspace=teamspace,
        )
        return self._store_idem(
            "lightning_sync_files", idem_key, result.model_dump(mode="json")
        )

    def lightning_stop_studio(
        self,
        *,
        idempotency_key: str,
        studio_name: str,
        restart_only: bool = False,
        remove_ssh_config: bool = True,
        session_id: str = "mcp-lightning",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("lightning_stop_studio", idem_key)
        if cached is not None:
            return cached

        mgr = self._get_lightning_manager()
        if restart_only:
            out = mgr.restart_kernel(studio_name)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id.strip() or "mcp-lightning",
                    action_type="handoff_note",
                    summary=f"Restarted kernel for Lightning.ai Studio '{out['studio_name']}'.",
                    rationale=(
                        "Restarted persistent Lightning Studio Python kernel via MCP "
                        "lightning_stop_studio(restart_only=True)."
                    ),
                )
            )
        else:
            out = mgr.stop_studio(studio_name, remove_ssh_config=remove_ssh_config)
            self.archive_write.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id.strip() or "mcp-lightning",
                    action_type="handoff_note",
                    summary=f"Stopped Lightning.ai Studio '{out['studio_name']}'.",
                    rationale=(
                        f"Stopped Lightning.ai Studio via MCP "
                        f"(ssh_config_removed={out['ssh_config_removed']}, "
                        f"cluster_node_offline={out['cluster_node_offline']})."
                    ),
                )
            )
        return self._store_idem("lightning_stop_studio", idem_key, out)

    # ------------------------------------------------------------------
    # Deterministic Integrity Linter & Adaptive Learning Engine
    # ------------------------------------------------------------------

    def audit_archive_integrity(
        self,
        *,
        include_info: bool = False,
        include_dismissed: bool = False,
        persist_alerts: bool = False,
        learn: bool = False,
        limit_findings: int = 200,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        auditor = self._get_integrity_auditor(write=persist_alerts)
        report = auditor.audit_archive(
            include_info=include_info,
            include_dismissed=include_dismissed,
            persist_alerts=persist_alerts,
            learn=learn,
            limit_findings=limit_findings,
        )
        return report.model_dump(mode="json")

    def audit_run_integrity(
        self,
        *,
        run_id: str,
        include_info: bool = True,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        auditor = self._get_integrity_auditor(write=False)
        summary = auditor.audit_run(run_id, include_info=include_info)
        return summary.model_dump(mode="json")

    def audit_experiment_integrity(
        self,
        *,
        experiment_id_or_code: str,
        include_info: bool = True,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        target_id = experiment_id_or_code.strip()
        try:
            uuid.UUID(target_id)
        except ValueError:
            with self.read_db.session() as session:
                exp = session.execute(
                    sa.select(Experiment).where(Experiment.short_code == target_id)
                ).scalars().first()
                if exp is None:
                    raise LookupError(
                        f"Experiment '{experiment_id_or_code}' not found."
                    ) from None
                target_id = exp.experiment_id
        auditor = self._get_integrity_auditor(write=False)
        summary = auditor.audit_experiment(target_id, include_info=include_info)
        return summary.model_dump(mode="json")

    def record_integrity_feedback(
        self,
        *,
        idempotency_key: str,
        finding_id: str,
        rule_id: str,
        entity_type: Literal["run", "experiment", "archive"],
        entity_id: str,
        verdict: FeedbackVerdict,
        note: str = "",
        recorded_by: str = "operator",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("record_integrity_feedback", idem_key)
        if cached is not None:
            return cached

        auditor = self._get_integrity_auditor(write=False)
        model, rec = auditor.record_feedback(
            finding_id=finding_id,
            rule_id=rule_id,
            entity_type=entity_type,
            entity_id=entity_id,
            verdict=verdict,
            note=note,
            recorded_by=recorded_by,
        )
        cal = model.rule_calibrations.get(rec.rule_id)
        out = {
            "feedback": rec.model_dump(mode="json"),
            "rule_calibration": cal.model_dump(mode="json") if cal is not None else None,
            "dismissed_findings_count": len(model.dismissed_finding_ids),
        }
        return self._store_idem("record_integrity_feedback", idem_key, out)

    def teach_integrity_rule(
        self,
        *,
        idempotency_key: str,
        rule_id: str,
        title: str,
        field_name: str,
        operator: CustomRuleOperator,
        threshold_value: float | str | bool,
        target: CustomRuleTarget = "run",
        severity: Literal["critical", "warning", "info"] = "warning",
        when_axis: str | None = None,
        when_verdict: str | None = None,
        when_tier: str | None = None,
        rationale: str = "",
        created_by: str = "operator",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("teach_integrity_rule", idem_key)
        if cached is not None:
            return cached

        rule = CustomIntegrityRule(
            rule_id=rule_id,
            title=title,
            target=target,
            field_name=field_name,
            operator=operator,
            threshold_value=threshold_value,
            severity=severity,
            when_axis=when_axis,
            when_verdict=when_verdict,
            when_tier=when_tier,
            rationale=rationale,
            created_by=created_by,
        )
        auditor = self._get_integrity_auditor(write=False)
        model = auditor.teach_rule(rule)
        out = {
            "rule": rule.model_dump(mode="json"),
            "total_custom_rules": len(model.custom_rules),
        }
        return self._store_idem("teach_integrity_rule", idem_key, out)

    # ------------------------------------------------------------------
    # Approvals Inbox, Graduation PRs & Push Webhook Notifications
    # ------------------------------------------------------------------

    def list_approval_requests(
        self,
        status: ApprovalStatus | None = "pending",
        request_kind: ApprovalKind | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        svc = ApprovalService(
            self.cfg,
            self.read_db,
            archive=self.archive_read,
            telemetry_reader=self.telemetry,
            base_dir=self.base_dir,
        )
        pending_count, items = svc.list_approvals(
            status=status,
            request_kind=request_kind,
            limit=limit,
        )
        return {
            "pending_count": pending_count,
            "approvals": [item.model_dump(mode="json") for item in items],
        }

    def decide_approval_request(
        self,
        idempotency_key: str,
        approval_id: str,
        decision: ApprovalDecision,
        note: str = "",
        decided_by: str = "operator",
        execute_action: bool = True,
        open_graduation_pr: bool = False,
        head_branch: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("decide_approval_request", idem_key)
        if cached is not None:
            return cached

        self._refresh_telemetry()
        with contextlib.ExitStack() as stack:
            notifier = self._webhook_notifier
            if notifier is None:
                notifier = stack.enter_context(
                    WebhookNotifier(self.cfg, base_dir=self.base_dir)
                )
            auditor = self._get_integrity_auditor(write=False)
            stack.callback(auditor.close)
            svc = ApprovalService(
                self.cfg,
                self.write_db,
                archive=self.archive_write,
                telemetry_reader=self.telemetry,
                integrity_auditor=auditor,
                webhook_notifier=notifier,
                github_connector=self._github_connector,
                base_dir=self.base_dir,
            )
            outcome = svc.decide_approval(
                approval_id,
                decision,
                decided_by=decided_by,
                note=note,
                execute_action=execute_action,
                open_graduation_pr=open_graduation_pr,
                head_branch=head_branch,
            )
        out = outcome.model_dump(mode="json")
        return self._store_idem("decide_approval_request", idem_key, out)

    def open_graduation_pr(
        self,
        idempotency_key: str,
        run_id: str,
        experiment_id_or_code: str | None = None,
        head_branch: str | None = None,
        base_branch: str | None = None,
        draft: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("open_graduation_pr", idem_key)
        if cached is not None:
            return cached

        self._refresh_telemetry()
        with contextlib.ExitStack() as stack:
            notifier = self._webhook_notifier
            if notifier is None:
                notifier = stack.enter_context(
                    WebhookNotifier(self.cfg, base_dir=self.base_dir)
                )
            auditor = self._get_integrity_auditor(write=False)
            stack.callback(auditor.close)
            svc = ApprovalService(
                self.cfg,
                self.read_db,
                archive=self.archive_read,
                telemetry_reader=self.telemetry,
                integrity_auditor=auditor,
                webhook_notifier=notifier,
                github_connector=self._github_connector,
                base_dir=self.base_dir,
            )
            outcome = svc.open_graduation_pr_for_run(
                run_id=run_id,
                experiment_id_or_code=experiment_id_or_code,
                head_branch=head_branch,
                base_branch=base_branch,
                draft=draft,
            )
        out = outcome.model_dump(mode="json")
        return self._store_idem("open_graduation_pr", idem_key, out)

    def send_notification_webhook(
        self,
        idempotency_key: str,
        event_kind: WebhookEventKind,
        title: str,
        message: str,
        severity: WebhookSeverity = "info",
        metadata: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("send_notification_webhook", idem_key)
        if cached is not None:
            return cached

        with contextlib.ExitStack() as stack:
            notifier = self._webhook_notifier
            if notifier is None:
                notifier = stack.enter_context(
                    WebhookNotifier(self.cfg, base_dir=self.base_dir)
                )
            result = notifier.send_event(
                event_kind,
                title=title,
                message=message,
                severity=severity,
                metadata=metadata,
                force=force,
            )
        out = result.model_dump(mode="json")
        return self._store_idem("send_notification_webhook", idem_key, out)

    # ------------------------------------------------------------------
    # Zone-B Recursive Self-Improving Harness, Guard, Replay & Protocols
    # ------------------------------------------------------------------

    def _get_harness_service(self, *, write: bool = False) -> HarnessEvolutionService:
        db = self.write_db if write else self.read_db
        artifact_store = None
        with contextlib.suppress(Exception):
            artifact_store = create_artifact_store(self.cfg, base_dir=self.base_dir)
        store = ZoneBHarnessStore(
            self.cfg,
            base_dir=self.base_dir,
            artifact_store=artifact_store,
        )
        return HarnessEvolutionService(
            self.cfg,
            db,
            telemetry_reader=self.telemetry,
            base_dir=self.base_dir,
            harness_store=store,
            artifact_store=artifact_store,
        )

    def get_harness_state(self, *, branch_limit: int = 30) -> dict[str, Any]:
        self._refresh_telemetry()
        return self._get_harness_service(write=False).get_state(branch_limit=branch_limit)

    def package_harness_evidence(
        self,
        *,
        max_branches: int = 12,
        max_experiments: int = 20,
        max_traces: int = 40,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        bundle = self._get_harness_service(write=False).package_allowlisted_evidence(
            max_branches=max_branches,
            max_experiments=max_experiments,
            max_traces=max_traces,
        )
        return bundle.model_dump(mode="json")

    def propose_harness_edit(
        self,
        *,
        idempotency_key: str,
        scope: HarnessScope,
        file_updates: dict[str, str],
        mechanism: str,
        change: str,
        expected: dict[str, dict[str, Any]],
        components: list[str] | None = None,
        deleted_files: list[str] | None = None,
        created_by: str = "agent",
        parent_version_id: str | None = None,
        forbidden_tokens: list[str] | None = None,
        run_shuffled_audit: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("propose_harness_edit", idem_key)
        if cached is not None:
            return cached

        del_list = list(deleted_files or [])
        comp_list = (
            list(components)
            if components
            else sorted(set(file_updates.keys()) | set(del_list))
        )
        parsed_expected = {
            gate: GateExpectation.model_validate(spec)
            for gate, spec in expected.items()
        }
        manifest = ChangeManifest(
            mechanism=mechanism,
            change=change,
            components=comp_list,
            expected=parsed_expected,
        )
        outcome = self._get_harness_service(write=True).propose_edit(
            scope=scope,
            file_updates=file_updates,
            deleted_files=del_list,
            change_manifest=manifest,
            created_by=created_by,
            parent_version_id=parent_version_id,
            forbidden_tokens=forbidden_tokens or (),
            run_shuffled_audit=run_shuffled_audit,
        )
        out = outcome.model_dump(mode="json")
        if "branch" in out and isinstance(out["branch"], dict):
            out["branch"].pop("candidate_files", None)
        return self._store_idem("propose_harness_edit", idem_key, out)

    def replay_harness_candidate(
        self,
        *,
        idempotency_key: str,
        branch_id: str,
        observations: list[dict[str, Any]] | None = None,
        primary_gate: str | None = None,
        min_se_multiple: float = 1.0,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("replay_harness_candidate", idem_key)
        if cached is not None:
            return cached

        parsed_obs = [
            GateMetricObservation.model_validate(item) for item in (observations or [])
        ]
        verdict, branch = self._get_harness_service(write=True).replay_candidate(
            branch_id,
            observations=parsed_obs or None,
            primary_gate=primary_gate,
            min_se_multiple=min_se_multiple,
        )
        out = {
            "verdict": verdict.model_dump(mode="json"),
            "branch": branch.model_dump(mode="json", exclude={"candidate_files"}),
        }
        return self._store_idem("replay_harness_candidate", idem_key, out)

    def promote_harness_branch(
        self,
        *,
        idempotency_key: str,
        branch_id: str,
        actor: str = "agent",
        force: bool = False,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("promote_harness_branch", idem_key)
        if cached is not None:
            return cached

        version, branch = self._get_harness_service(write=True).promote_candidate(
            branch_id,
            actor=actor,
            force=force,
        )
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id="mcp-harness",
                action_type="handoff_note",
                summary=f"Promoted Zone-B harness branch {branch.branch_id} to active {version.version_id}.",
                rationale=branch.decision_reason,
            )
        )
        out = {
            "version": version.model_dump(mode="json", exclude={"files"}),
            "branch": branch.model_dump(mode="json", exclude={"candidate_files"}),
        }
        return self._store_idem("promote_harness_branch", idem_key, out)

    def rollback_harness_version(
        self,
        *,
        idempotency_key: str,
        target_version_id: str,
        reason: str,
        actor: str = "agent",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("rollback_harness_version", idem_key)
        if cached is not None:
            return cached

        version, branch = self._get_harness_service(write=True).rollback(
            target_version_id,
            reason=reason,
            actor=actor,
        )
        out = {
            "version": version.model_dump(mode="json", exclude={"files"}),
            "branch": branch.model_dump(mode="json", exclude={"candidate_files"}),
        }
        return self._store_idem("rollback_harness_version", idem_key, out)

    def graft_harness_branches(
        self,
        *,
        idempotency_key: str,
        branch_a_id: str,
        branch_b_id: str,
        actor: str = "composer",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("graft_harness_branches", idem_key)
        if cached is not None:
            return cached

        res = self._get_harness_service(write=True).graft_branches(
            branch_a_id,
            branch_b_id,
            actor=actor,
        )
        out = res.model_dump(mode="json")
        if out.get("branch") and isinstance(out["branch"], dict):
            out["branch"].pop("candidate_files", None)
        return self._store_idem("graft_harness_branches", idem_key, out)

    def freeze_campaign_protocol(
        self,
        *,
        idempotency_key: str,
        campaign_id: str,
        action: Literal["freeze", "verify"] = "freeze",
        extra_files: list[str] | None = None,
        notes: str = "",
        allow_protocol_change: bool = False,
        created_by: str = "agent",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("freeze_campaign_protocol", idem_key)
        if cached is not None:
            return cached

        svc = self._get_harness_service(write=(action == "freeze"))
        if action == "verify":
            out = svc.verify_protocol(
                campaign_id,
                extra_files=extra_files or (),
                allow_protocol_change=allow_protocol_change,
            ).model_dump(mode="json")
        else:
            out = svc.freeze_protocol(
                campaign_id,
                extra_files=extra_files or (),
                notes=notes,
                created_by=created_by,
            ).model_dump(mode="json")
        return self._store_idem("freeze_campaign_protocol", idem_key, out)

    def check_lookahead_budget(
        self,
        *,
        candidate_gpu_hours: float,
        confirmation_runs: int = 1,
        eval_gpu_hours_per_run: float = 0.0,
        estimated_api_cost_usd: float = 0.0,
        daily_api_cost_used_usd: float = 0.0,
        requested_arms: int = 1,
    ) -> dict[str, Any]:
        enforcer = BudgetEnforcer(self.cfg, self.read_db)
        return enforcer.check_lookahead_affordability(
            candidate_gpu_hours=candidate_gpu_hours,
            confirmation_runs=confirmation_runs,
            eval_gpu_hours_per_run=eval_gpu_hours_per_run,
            estimated_api_cost_usd=estimated_api_cost_usd,
            daily_api_cost_used_usd=daily_api_cost_used_usd,
            requested_arms=requested_arms,
        ).model_dump(mode="json")

    def _get_recursion_engine(self, *, write: bool = False) -> RecursiveFeedbackEngine:
        return RecursiveFeedbackEngine(
            self.cfg,
            self.write_db if write else self.read_db,
            telemetry_reader=self.telemetry,
            base_dir=self.base_dir,
        )

    def get_recursion_status(
        self,
        *,
        cycle_limit: int = 15,
        verify_determinism: bool = False,
    ) -> dict[str, Any]:
        """Inspect closed-loop recursion signals, ledger chain, and optional 2-pass determinism audit."""
        engine = self._get_recursion_engine(write=False)
        payload = engine.get_status(cycle_limit=max(1, min(cycle_limit, 100))).model_dump(
            mode="json"
        )
        if verify_determinism:
            payload["determinism_audit"] = engine.verify_determinism().model_dump(mode="json")
        return payload

    def run_recursion_cycle(
        self,
        *,
        idempotency_key: str,
        dry_run: bool = False,
        promotion_mode: Literal["auto_quorum", "stage_only"] | None = None,
        skip_if_unchanged: bool = False,
        auto_ingest: bool = True,
        close_runs: bool = True,
        synthesize_ideas: bool = True,
        distill_memory: bool = True,
        distill_guardrails: bool = True,
        evolve_ranker: bool = True,
        calibrate_integrity: bool = True,
        rerank_inbox: bool = True,
        sync_literature: bool = False,
        rollback_watchdog: bool = True,
        max_skeptic_backfill: int | None = None,
        max_ideas_to_spawn: int | None = None,
        k_folds: int = 5,
        max_overfit_gap: float | None = None,
    ) -> dict[str, Any]:
        """Run one deterministic, quorum-guarded closed-loop RSI recursion cycle."""
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("run_recursion_cycle", idem_key)
        if cached is not None:
            return cached

        opts = RecursionCycleOptions(
            trigger="mcp",
            dry_run=dry_run,
            promotion_mode=promotion_mode,
            skip_if_unchanged=skip_if_unchanged,
            auto_ingest=auto_ingest,
            close_runs=close_runs,
            synthesize_ideas=synthesize_ideas,
            distill_memory=distill_memory,
            distill_guardrails=distill_guardrails,
            evolve_ranker=evolve_ranker,
            calibrate_integrity=calibrate_integrity,
            rerank_inbox=rerank_inbox,
            sync_literature=sync_literature,
            rollback_watchdog=rollback_watchdog,
            max_skeptic_backfill=max_skeptic_backfill,
            max_ideas_to_spawn=max_ideas_to_spawn,
            k_folds=k_folds,
            max_overfit_gap=max_overfit_gap,
        )
        rec = self._get_recursion_engine(write=not dry_run).run_cycle(opts)
        if not dry_run:
            self.telemetry.invalidate()
            self.telemetry.refresh(force=True)
        return self._store_idem("run_recursion_cycle", idem_key, rec.model_dump(mode="json"))


__all__ = ["ReishiMcpService"]
