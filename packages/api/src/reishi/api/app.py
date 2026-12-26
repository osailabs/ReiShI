"""Layer 3 thin FastAPI application factory for ReiShI REST/SSE, relay, and notebook workbench."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import os
import shutil
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import psutil
import sqlalchemy as sa
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi import Path as FastAPIPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from reishi.api.cache import (
    ResponseTtlCache,
    is_readonly_post,
    resolve_cache_ttl,
)
from reishi.api.notebooks import (
    NotebookNotFoundError,
    NotebookValidationError,
    NotebookWorkbenchService,
)
from reishi.api.relay import (
    EphemeralWorkerRelay,
    RelayAuthError,
    RelayNotFoundError,
    RelayQuotaError,
    RelayValidationError,
)
from reishi.api.schemas import (
    ActiveAnchorItem,
    AnomalyForensicsResponse,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalListResponse,
    ApprovalRequestItem,
    ArxivSearchRequest,
    ArxivSearchResponse,
    AuthStatusResponse,
    AutoIngestFileResultItem,
    AutoIngestResponse,
    AutoIngestScanPathRequest,
    AutoIngestScanS3Request,
    AutoIngestStatusResponse,
    AutoIngestUploadRequest,
    BaseCheckpointItem,
    CapabilityThresholdItem,
    ColabAuthStatusResponse,
    ColabExecRequest,
    ColabExecResponse,
    ColabOAuthStartResponse,
    ColabSessionItem,
    ColabSessionListResponse,
    ColabSessionStartRequest,
    ColabStopRequest,
    ColabStopResponse,
    ComparePointItem,
    CompareRunsResponse,
    CompareSeriesItem,
    CompareXAxisType,
    ConnectorItem,
    ConnectorsResponse,
    CredentialStatusItem,
    CustomIntegrityRuleCreateRequest,
    CustomIntegrityRuleDeleteResponse,
    CustomIntegrityRuleItem,
    CustomIntegrityRuleMutationResponse,
    DatasetExportSummaryResponse,
    DivergenceAlertItem,
    DivergenceAlertListResponse,
    EntityIntegritySummaryResponse,
    ExperimentCreateRequest,
    ExperimentItem,
    ExperimentListResponse,
    ExternalModelItem,
    FeedbackRecordItem,
    FrontierPointItem,
    FrontierSeriesItem,
    FrontierViewResponse,
    GatewayStatusResponse,
    GraduationPrRequest,
    GraduationPrResponse,
    HarnessGraftRequest,
    HarnessPromoteRequest,
    HarnessProposeRequest,
    HarnessReplayRequest,
    HarnessRollbackRequest,
    HeadroomOverviewResponse,
    HealthResponse,
    IdeaCreateRequest,
    IdeaItem,
    IdeaListResponse,
    IdeaPatchRequest,
    IncidentCreateRequest,
    IncidentItem,
    IncidentListResponse,
    IncidentMatchItem,
    IncidentMatchRequest,
    IncidentMatchResponse,
    IncidentResolveRequest,
    IntegrityFeedbackRequest,
    IntegrityFeedbackResponse,
    IntegrityReportResponse,
    IntegrityScanRequest,
    LearnedProjectModelResponse,
    LightningAuthStatusResponse,
    LightningExecRequest,
    LightningExecResponse,
    LightningOAuthCompleteRequest,
    LightningOAuthStartResponse,
    LightningStopRequest,
    LightningStopResponse,
    LightningStudioItem,
    LightningStudioListResponse,
    LightningStudioStartRequest,
    LightningSwitchMachineRequest,
    LiteraturePresetItem,
    LiteraturePresetsResponse,
    LocalHostStats,
    LookaheadBudgetRequest,
    MetaEfficiencyItem,
    MonorepoPointItem,
    MonorepoViewResponse,
    NotebookCreateRequest,
    NotebookDetail,
    NotebookExecuteRequest,
    NotebookExecuteResult,
    NotebookItem,
    NotebookListResponse,
    NotificationStatusResponse,
    PaperListResponse,
    PaperRecommendationBatchResponse,
    PaperRecommendationListResponse,
    PaperRecommendRequest,
    PaperSynthesizeRequest,
    PriorArtCheckRequest,
    ProtocolFreezeRequest,
    ProtocolVerifyRequest,
    ProvidersResponse,
    ProviderStatusItem,
    QueueRecommendationRequest,
    RecursionRunCycleRequest,
    RecursionSchedulerConfigureRequest,
    RelayCheckpointRequest,
    RelayCheckpointResponse,
    RelayHandoffRequest,
    RelayHandoffResponse,
    RelayPollRequest,
    RelayPollResponse,
    RelayRegisterRequest,
    RelayRegisterResponse,
    RelayTelemetryRequest,
    RelayTelemetryResponse,
    RemoteExecRequest,
    RemoteExecResponse,
    RemoteHostConfigItem,
    RemoteHostListResponse,
    RemoteHostProbeResponse,
    RemoteSessionItem,
    RemoteSessionStartRequest,
    RemoteStopRequest,
    RemoteStopResponse,
    RunItem,
    RunListResponse,
    RunTelemetryResponse,
    SealedEvalItem,
    SealedEvalListResponse,
    TransferDriftCheckItem,
    WaterfallItem,
    WebhookDeliveryResponse,
    WebhookTestRequest,
    XAxisType,
)
from reishi.common.auth import (
    ADMIN_TOKEN_KEY,
    RELAY_SECRET_KEY,
    detect_tailscale_identity,
)
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    IncidentCategory,
    IncidentStatus,
    NoveltyStatus,
    StorageMode,
)
from reishi.common.flops import PowerLawFrontier
from reishi.common.paths import resolve_path
from reishi.connectors.auto_ingest import (
    IngestArtifactInput,
    UniversalAutoIngester,
)
from reishi.connectors.colab_cli import ColabCliError, ColabCliManager
from reishi.connectors.github_connector import GitHubConnector
from reishi.connectors.lightning_cli import LightningCliError, LightningCliManager
from reishi.connectors.literature_feed import ARXIV_FOCUS_PRESETS, LiteratureFeedError
from reishi.connectors.ssh_host import RemoteSshHostError, RemoteSshHostManager
from reishi.connectors.webhooks import WebhookNotifier
from reishi.corpus.dataset_export import (
    DatasetExportOptions,
    ExportFormat,
    RsiDatasetExporter,
)
from reishi.corpus.forensics import BadBatchForensicsIndex
from reishi.orchestrator.approvals import ApprovalKind, ApprovalService, ApprovalStatus
from reishi.orchestrator.budget_and_reaper import BudgetEnforcer
from reishi.orchestrator.harness_evolution import (
    GateMetricObservation,
    HarnessEvolutionService,
)
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.integrity_learner import CustomIntegrityRule
from reishi.orchestrator.literature_recommender import LiteratureRecommender
from reishi.orchestrator.recursion import (
    BackgroundRecursionScheduler,
    RecursionCycleOptions,
    RecursiveFeedbackEngine,
)
from reishi.storage.archive_repo import (
    ArchiveRepository,
    ExperimentCreate,
    IdeaCreate,
    PriorArtQuery,
)
from reishi.storage.artifacts import create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import ChangeManifest, GateExpectation, ZoneBHarnessStore
from reishi.storage.incident_repo import (
    IncidentRepository,
    IncidentResolution,
    IncidentUpsert,
)
from reishi.storage.lineage import (
    CptFrontierPolicy,
    assess_run_lineage,
    normalize_base_checkpoint_id,
    resolve_frontier_point_x,
    should_include_run_on_frontier,
)
from reishi.storage.literature_store import (
    AcademicPaperRecord,
    LiteratureKnowledgeStore,
    PaperRecommendationRecord,
    RecommendationKind,
    RecommendationStatus,
)
from reishi.storage.models import (
    ApprovalRequest,
    CapabilityThreshold,
    ClusterNode,
    EvalSuite,
    Experiment,
    ExternalReferenceModel,
    FrontierAnchor,
    IdeaInbox,
    Incident,
    MetaEfficiencySnapshot,
    ModelProvider,
    MultiplierWaterfall,
    Notebook,
    Run,
    SealedDivergenceAlert,
    SealedEvalResult,
    TransferDriftCheck,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader, QueryResult

_BYTES_PER_GB = float(1024**3)
_MUTATING_SQL_PREFIXES: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "CREATE",
        "ALTER",
        "DROP",
        "MERGE",
        "TRUNCATE",
        "UPSERT",
    }
)
_PENDING_OAUTH_MARKERS: tuple[bytes, ...] = (
    b'"oauth_flow_state":"pending_consent"',
    b'"oauth_flow_state": "pending_consent"',
)
_COMPARE_X_COLUMN: dict[CompareXAxisType, str] = {
    "step": "step",
    "tokens": "tokens_seen",
    "direct_flops": "direct_flops",
    "all_in_flops": "all_in_flops",
    "wallclock": "wallclock_gpu_hours",
}


def _meta_efficiency_to_item(snap: MetaEfficiencySnapshot) -> MetaEfficiencyItem:
    return MetaEfficiencyItem(
        snapshot_id=snap.snapshot_id,
        window_start=snap.window_start.isoformat(),
        window_end=snap.window_end.isoformat(),
        rsi_log_m_flop_per_week=snap.rsi_log_m_flop_per_week,
        rsi_log_m_wallclock_per_week=snap.rsi_log_m_wallclock_per_week,
        rsi_log_m_per_1k_usd=snap.rsi_log_m_per_1k_usd,
        research_overhead_ratio=snap.research_overhead_ratio,
        total_gpu_cost_usd=snap.total_gpu_cost_usd,
        operator_api_cost_usd=snap.operator_api_cost_usd,
        generated_at=snap.generated_at.isoformat(),
    )


def _transfer_drift_to_item(check: TransferDriftCheck) -> TransferDriftCheckItem:
    return TransferDriftCheckItem(
        check_id=check.check_id,
        frontier_run_id=check.frontier_run_id,
        proxy_suite_id=check.proxy_suite_id,
        downstream_suite_id=check.downstream_suite_id,
        spearman_corr_window=check.spearman_corr_window,
        regression_matrix_json=dict(check.regression_matrix_json or {}),
        drift_detected=check.drift_detected,
        checked_at=check.checked_at.isoformat(),
    )


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _query_result_to_dicts(result: QueryResult) -> list[dict[str, Any]]:
    return [dict(zip(result.columns, row, strict=True)) for row in result.rows]


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _extract_bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization bearer token.",
        )
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization header must use Bearer <token> format.",
        )
    return parts[1].strip()


def _float_curve_params(raw: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, val in raw.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            out[str(key)] = float(val)
    return out


def _try_build_frontier(curve_fit_params: dict[str, float]) -> PowerLawFrontier | None:
    try:
        e_val = (
            curve_fit_params["irreducible_e"]
            if "irreducible_e" in curve_fit_params
            else curve_fit_params.get("e")
        )
        a_val = (
            curve_fit_params["scale_a"]
            if "scale_a" in curve_fit_params
            else curve_fit_params.get("a")
        )
        alpha_val = curve_fit_params.get("alpha")
        if e_val is None or a_val is None or alpha_val is None:
            return None
        return PowerLawFrontier(irreducible_e=e_val, scale_a=a_val, alpha=alpha_val)
    except ValueError:
        return None


def _run_to_item(run: Run, short_code: str | None = None) -> RunItem:
    return RunItem(
        run_id=run.run_id,
        experiment_id=run.experiment_id,
        experiment_short_code=short_code,
        tier=run.tier,
        status=run.status,
        exit_classification=run.exit_classification,
        schedule_phase=run.schedule_phase,
        hardware_sku=run.hardware_sku,
        runner_adapter=run.runner_adapter,
        n_active_params=run.n_active_params,
        n_total_params=run.n_total_params,
        target_tokens=run.target_tokens,
        realized_tokens=run.realized_tokens,
        direct_flops=run.direct_flops,
        all_in_flops=run.all_in_flops,
        wallclock_gpu_hours=run.wallclock_gpu_hours,
        final_uncheatable_bpb=run.final_uncheatable_bpb,
        final_monorepo_pretrain_log_ppl=run.final_monorepo_pretrain_log_ppl,
        final_monorepo_eval_log_ppl=run.final_monorepo_eval_log_ppl,
        m_flop=run.m_flop,
        m_wallclock=run.m_wallclock,
        is_pareto_frontier=run.is_pareto_frontier,
        checkpoint_uri=run.checkpoint_uri,
        checkpoint_sha256=run.checkpoint_sha256,
        node_id=run.node_id,
        created_at=run.created_at.isoformat(),
        started_at=run.started_at.isoformat() if run.started_at else None,
        ended_at=run.ended_at.isoformat() if run.ended_at else None,
    )


def _idea_to_item(idea: IdeaInbox) -> IdeaItem:
    return IdeaItem(
        idea_id=idea.idea_id,
        title=idea.title,
        description=idea.description,
        axis=idea.axis,
        source=idea.source,
        priority=idea.priority,
        status=idea.status,
        prior_art_report=dict(idea.prior_art_report or {}),
        spawned_experiment_id=idea.spawned_experiment_id,
        created_at=idea.created_at.isoformat(),
        processed_at=idea.processed_at.isoformat() if idea.processed_at else None,
    )


def _incident_to_item(inc: Incident) -> IncidentItem:
    return IncidentItem(
        incident_id=inc.incident_id,
        short_code=inc.short_code,
        title=inc.title,
        category=inc.category,
        severity=inc.severity,
        status=inc.status,
        symptoms_summary=inc.symptoms_summary,
        symptom_metrics_json=dict(inc.symptom_metrics_json or {}),
        exception_type=inc.exception_type,
        affected_components=list(inc.affected_components),
        hardware_skus=list(inc.hardware_skus),
        root_cause=inc.root_cause,
        resolution_summary=inc.resolution_summary,
        prevention_guard=inc.prevention_guard,
        fixed_in_git_sha=inc.fixed_in_git_sha,
        occurrence_count=inc.occurrence_count,
        first_seen_at=inc.first_seen_at.isoformat(),
        last_seen_at=inc.last_seen_at.isoformat(),
        resolved_at=inc.resolved_at.isoformat() if inc.resolved_at else None,
    )


def _best_run_metrics(db: DatabaseManager, experiment_ids: list[str]) -> dict[str, tuple[float | None, float | None]]:
    if not experiment_ids:
        return {}
    with db.session() as sess:
        runs = list(
            sess.execute(sa.select(Run).where(Run.experiment_id.in_(experiment_ids))).scalars()
        )
    best_by_exp: dict[str, Run] = {}
    for run in runs:
        cur = best_by_exp.get(run.experiment_id)
        if cur is None:
            best_by_exp[run.experiment_id] = run
            continue
        cur_key = (
            cur.m_flop is not None,
            cur.m_flop if cur.m_flop is not None else float("-inf"),
            cur.m_wallclock is not None,
            cur.m_wallclock if cur.m_wallclock is not None else float("-inf"),
            cur.realized_tokens,
        )
        new_key = (
            run.m_flop is not None,
            run.m_flop if run.m_flop is not None else float("-inf"),
            run.m_wallclock is not None,
            run.m_wallclock if run.m_wallclock is not None else float("-inf"),
            run.realized_tokens,
        )
        if new_key > cur_key:
            best_by_exp[run.experiment_id] = run
    return {exp_id: (r.m_flop, r.m_wallclock) for exp_id, r in best_by_exp.items()}


def _experiment_to_item(
    exp: Experiment,
    *,
    best_m_flop: float | None = None,
    best_m_wallclock: float | None = None,
) -> ExperimentItem:
    return ExperimentItem(
        experiment_id=exp.experiment_id,
        short_code=exp.short_code,
        title=exp.title,
        axis=exp.axis,
        hypothesis=exp.hypothesis,
        verdict=exp.verdict,
        novelty_status=exp.novelty_status,
        best_m_flop=best_m_flop,
        best_m_wallclock=best_m_wallclock,
        diagnosis=exp.diagnosis,
        created_at=exp.created_at.isoformat(),
    )


def _local_host_stats(target_dir: Path) -> LocalHostStats:
    cpu_count = os.cpu_count() or 1
    try:
        ram_gb = round(psutil.virtual_memory().total / _BYTES_PER_GB, 2)
    except Exception:
        ram_gb = 0.0
    disk_target = target_dir if target_dir.exists() else Path.cwd()
    try:
        free_disk_gb = round(shutil.disk_usage(disk_target).free / _BYTES_PER_GB, 2)
    except OSError:
        free_disk_gb = 0.0
    return LocalHostStats(cpu_count=cpu_count, ram_gb=ram_gb, free_disk_gb=free_disk_gb)


def _build_health_snapshot(
    cfg: ReishiConfig,
    db: DatabaseManager,
    reader: DuckDBTelemetryReader,
    *,
    reader_lock: threading.Lock,
    human_admin_enabled: bool,
    force_refresh: bool = False,
) -> HealthResponse:
    row_count_ttl = 30.0 if cfg.profile.mode == StorageMode.REMOTE else 0.0
    with reader_lock:
        reader.refresh(force=force_refresh)
        table_counts = reader.get_table_row_counts(
            max_age_sec=0.0 if force_refresh else row_count_ttl
        )
    with db.session() as sess:
        exp_count = int(sess.execute(sa.select(sa.func.count()).select_from(Experiment)).scalar_one())
        run_count = int(sess.execute(sa.select(sa.func.count()).select_from(Run)).scalar_one())
        inc_count = int(sess.execute(sa.select(sa.func.count()).select_from(Incident)).scalar_one())
        nb_count = int(sess.execute(sa.select(sa.func.count()).select_from(Notebook)).scalar_one())
        pending_approvals_count = int(
            sess.execute(
                sa.select(sa.func.count())
                .select_from(ApprovalRequest)
                .where(ApprovalRequest.status == "pending")
            ).scalar_one()
        )

    return HealthResponse(
        status="ok",
        storage_mode=cfg.profile.mode.value,
        lab_name=cfg.profile.lab_name,
        autonomous_mode=cfg.profile.autonomous_mode,
        human_admin_enabled=human_admin_enabled,
        table_row_counts=table_counts,
        experiment_count=exp_count,
        run_count=run_count,
        incident_count=inc_count,
        notebook_count=nb_count,
        pending_approvals_count=pending_approvals_count,
        as_of=_utc_now_iso(),
    )


def _file_stat_stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _forensics_db_stamp(
    base_dir: Path | None,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    forensics_db = (base_dir or Path.cwd()) / "data" / "forensics" / "batch_forensics.db"
    wal_path = forensics_db.with_name(f"{forensics_db.name}-wal")
    return (_file_stat_stamp(forensics_db), _file_stat_stamp(wal_path))


async def _read_response_body(response: Response) -> bytes:
    body_iterator = getattr(response, "body_iterator", None)
    if body_iterator is not None:
        chunks: list[bytes] = []
        async for chunk in body_iterator:
            if isinstance(chunk, bytes):
                chunks.append(chunk)
            elif isinstance(chunk, bytearray):
                chunks.append(bytes(chunk))
            elif isinstance(chunk, memoryview):
                chunks.append(chunk.tobytes())
            else:
                chunks.append(str(chunk).encode("utf-8"))
        return b"".join(chunks)
    return response.body if isinstance(response.body, bytes) else bytes(response.body)


def create_app(
    cfg: ReishiConfig,
    *,
    base_dir: Path | None = None,
    enable_human_admin: bool = False,
    admin_token: str | None = None,
    relay_secret: str | None = None,
    static_dist_dir: Path | None = None,
    trusted_proxy_hosts: frozenset[str] = frozenset({"127.0.0.1", "::1"}),
    colab_manager: ColabCliManager | None = None,
    ssh_host_manager: RemoteSshHostManager | None = None,
    lightning_manager: LightningCliManager | None = None,
    literature_recommender: LiteratureRecommender | None = None,
    webhook_notifier: WebhookNotifier | None = None,
    github_connector: GitHubConnector | None = None,
    enable_response_cache: bool = True,
    response_cache_ttl_sec: float = 15.0,
) -> FastAPI:
    """Build and configure the Layer 3 FastAPI backend for ReiShI."""
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=base_dir)
    if cfg.profile.mode == StorageMode.LOCAL:
        db.create_schema()

    admin_db: DatabaseManager | None = None
    if enable_human_admin:
        admin_db = DatabaseManager.from_config(cfg, role=DatabaseRole.HUMAN_ADMIN, base_dir=base_dir)
        if cfg.profile.mode == StorageMode.LOCAL:
            admin_db.create_schema()

    api_cache = ResponseTtlCache(default_ttl_sec=response_cache_ttl_sec)
    cache_active = bool(enable_response_cache and response_cache_ttl_sec > 0.0)

    def _invalidate_cache_on_db_write(
        _conn: Any,
        _cursor: Any,
        statement: str,
        _parameters: Any,
        _context: Any,
        _executemany: bool,
    ) -> None:
        head = statement.lstrip()
        if not head:
            return
        first_word = head.split(None, 1)[0].upper()
        if first_word in _MUTATING_SQL_PREFIXES:
            api_cache.invalidate_all()

    if cache_active:
        sa.event.listen(db.engine, "after_cursor_execute", _invalidate_cache_on_db_write)

    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=base_dir)
    reader_lock = threading.Lock()
    artifact_store = create_artifact_store(cfg, base_dir=base_dir)
    archive_repo = ArchiveRepository(db)
    incident_repo = IncidentRepository(db)
    relay_service = EphemeralWorkerRelay(
        db,
        cfg,
        artifact_store=artifact_store,
        base_dir=base_dir,
        relay_secret=relay_secret,
    )
    colab_mgr = (
        colab_manager
        if colab_manager is not None
        else ColabCliManager(
            cfg,
            base_dir=base_dir,
            db=db,
            artifact_store=artifact_store,
        )
    )
    ssh_mgr = (
        ssh_host_manager
        if ssh_host_manager is not None
        else RemoteSshHostManager(
            cfg,
            base_dir=base_dir,
            db=db,
            artifact_store=artifact_store,
        )
    )
    lightning_mgr = (
        lightning_manager
        if lightning_manager is not None
        else LightningCliManager(
            cfg,
            base_dir=base_dir,
            db=db,
            artifact_store=artifact_store,
        )
    )

    def _invalidate_and_refresh_reader() -> None:
        with reader_lock:
            reader.invalidate()
            reader.refresh(force=True)
        api_cache.invalidate_all()

    notebook_service = NotebookWorkbenchService(
        db,
        cfg,
        artifact_store=artifact_store,
        base_dir=base_dir,
        colab_manager=colab_mgr,
        ssh_host_manager=ssh_mgr,
        lightning_manager=lightning_mgr,
        on_telemetry_ingested=_invalidate_and_refresh_reader,
    )
    integrity_auditor = IntegrityAuditor(
        db,
        telemetry_reader=reader,
        cfg=cfg,
        base_dir=base_dir,
        artifact_store=artifact_store,
    )
    owns_webhook_notifier = webhook_notifier is None
    notifier = (
        webhook_notifier
        if webhook_notifier is not None
        else WebhookNotifier(cfg, base_dir=base_dir)
    )
    approval_service = ApprovalService(
        cfg,
        db,
        archive=archive_repo,
        telemetry_reader=reader,
        integrity_auditor=integrity_auditor,
        webhook_notifier=notifier,
        github_connector=github_connector,
        base_dir=base_dir,
    )
    owns_lit_recommender = literature_recommender is None
    lit_store = (
        literature_recommender.store
        if literature_recommender is not None
        else LiteratureKnowledgeStore(cfg, base_dir=base_dir, artifact_store=artifact_store)
    )
    lit_recommender = (
        literature_recommender
        if literature_recommender is not None
        else LiteratureRecommender(
            cfg,
            db,
            archive_repo,
            telemetry_reader=reader,
            literature_store=lit_store,
            base_dir=base_dir,
        )
    )
    harness_store = ZoneBHarnessStore(cfg, base_dir=base_dir, artifact_store=artifact_store)
    harness_service = HarnessEvolutionService(
        cfg,
        db,
        telemetry_reader=reader,
        base_dir=base_dir,
        harness_store=harness_store,
        artifact_store=artifact_store,
        integrity_auditor=integrity_auditor,
    )
    recursion_engine = RecursiveFeedbackEngine(
        cfg,
        db,
        telemetry_reader=reader,
        base_dir=base_dir,
        artifact_store=artifact_store,
        harness_store=harness_store,
        integrity_auditor=integrity_auditor,
    )
    recursion_scheduler = BackgroundRecursionScheduler(
        lambda: recursion_engine,
        on_cycle_complete=lambda _rec: api_cache.invalidate_all(),
        default_interval_sec=cfg.rsi.auto_recursion_interval_sec,
    )
    budget_enforcer = BudgetEnforcer(cfg, db)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            recursion_scheduler.stop()
            if sa.event.contains(
                db.engine, "after_cursor_execute", _invalidate_cache_on_db_write
            ):
                sa.event.remove(
                    db.engine, "after_cursor_execute", _invalidate_cache_on_db_write
                )
            if owns_webhook_notifier:
                notifier.close()
            if owns_lit_recommender:
                lit_recommender.close()
            integrity_auditor.close()
            with reader_lock:
                reader.close()
            db.dispose()
            if admin_db is not None:
                admin_db.dispose()

    app = FastAPI(
        title="ReiShI API",
        version="0.1.0",
        description="Thin REST/SSE backend, ephemeral worker relay, and notebook workbench for ReiShI",
        lifespan=_lifespan,
    )
    app.state.cfg = cfg
    app.state.db = db
    app.state.admin_db = admin_db
    app.state.duckdb_reader = reader
    app.state.relay = relay_service
    app.state.notebooks = notebook_service
    app.state.colab_manager = colab_mgr
    app.state.ssh_host_manager = ssh_mgr
    app.state.lightning_manager = lightning_mgr
    app.state.integrity_auditor = integrity_auditor
    app.state.webhook_notifier = notifier
    app.state.approval_service = approval_service
    app.state.literature_recommender = lit_recommender
    app.state.harness_service = harness_service
    app.state.recursion_engine = recursion_engine
    app.state.recursion_scheduler = recursion_scheduler
    app.state.response_cache = api_cache

    if cache_active:
        forensics_stamp_lock = threading.Lock()
        last_forensics_stamp = _forensics_db_stamp(base_dir)

        @app.middleware("http")
        async def response_ttl_cache_middleware(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            nonlocal last_forensics_stamp
            method = request.method
            path = request.url.path

            if method in ("POST", "PUT", "PATCH", "DELETE"):
                try:
                    response = await call_next(request)
                finally:
                    if not (method == "POST" and is_readonly_post(path)):
                        api_cache.invalidate_all()
                return response

            if method != "GET":
                return await call_next(request)

            ttl = resolve_cache_ttl(path, base_ttl_sec=response_cache_ttl_sec)
            bypass = (
                ttl is None
                or bool(request.headers.get("x-reishi-admin-token"))
                or bool(request.headers.get("authorization"))
                or request.headers.get("x-reishi-no-cache") == "1"
                or "no-cache" in request.headers.get("cache-control", "").lower()
                or (request.query_params.get("fresh") or "").lower() in ("1", "true")
                or (request.query_params.get("force_refresh") or "").lower() in ("1", "true")
            )
            if bypass:
                response = await call_next(request)
                response.headers["X-Reishi-Cache"] = "BYPASS"
                return response

            is_anomalies_route = "/anomalies/" in path
            if is_anomalies_route:
                current_stamp = _forensics_db_stamp(base_dir)
                with forensics_stamp_lock:
                    if current_stamp != last_forensics_stamp:
                        last_forensics_stamp = current_stamp
                        api_cache.invalidate_all()

            cache_key = f"{path}?{request.url.query}"
            cached = api_cache.get(cache_key)
            if cached is not None:
                entry, age_sec = cached
                return Response(
                    content=entry.body,
                    status_code=entry.status_code,
                    media_type=entry.media_type,
                    headers={
                        "X-Reishi-Cache": "HIT",
                        "X-Reishi-Cache-Age": f"{age_sec:.2f}",
                    },
                )

            response = await call_next(request)
            if is_anomalies_route:
                after_stamp = _forensics_db_stamp(base_dir)
                with forensics_stamp_lock:
                    last_forensics_stamp = after_stamp

            content_type = response.media_type or response.headers.get("content-type", "")
            if response.status_code == 200 and "application/json" in content_type:
                body = await _read_response_body(response)
                media_type = response.media_type or "application/json"
                if not any(marker in body for marker in _PENDING_OAUTH_MARKERS):
                    api_cache.set(
                        cache_key,
                        body=body,
                        media_type=media_type,
                        status_code=200,
                        ttl_sec=ttl,
                    )
                preserved_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() != "content-length"
                }
                preserved_headers["X-Reishi-Cache"] = "MISS"
                return Response(
                    content=body,
                    status_code=response.status_code,
                    media_type=media_type,
                    headers=preserved_headers,
                    background=response.background,
                )

            response.headers["X-Reishi-Cache"] = "MISS"
            return response

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_sealed_admin(
        request: Request,
        x_reishi_admin_token: str | None,
    ) -> DatabaseManager:
        if not enable_human_admin or admin_db is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Sealed audit endpoints are disabled (enable_human_admin=False).",
            )

        # 1. Optional Tailscale reverse-proxy identity (strictly loopback proxy + allowlist).
        tailscale_gated = bool(
            cfg.auth.trust_tailscale_proxy_headers and cfg.auth.tailscale_admin_logins
        )
        if tailscale_gated:
            client_host = request.client.host if request.client is not None else ""
            ts_login = (request.headers.get("Tailscale-User-Login") or "").strip().lower()
            allowed_logins = {
                login.strip().lower()
                for login in cfg.auth.tailscale_admin_logins
                if login.strip()
            }
            if client_host in trusted_proxy_hosts and ts_login and ts_login in allowed_logins:
                return admin_db

        # 2. Constant-time admin token header check.
        if admin_token is not None:
            if x_reishi_admin_token and hmac.compare_digest(x_reishi_admin_token, admin_token):
                return admin_db
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing X-Reishi-Admin-Token header.",
            )

        if tailscale_gated:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing or unauthorized Tailscale-User-Login header from trusted proxy.",
            )

        return admin_db

    # -----------------------------------------------------------------------
    # 1. Health
    # -----------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    def get_health(
        force_refresh: Annotated[bool, Query()] = False,
    ) -> HealthResponse:
        return _build_health_snapshot(
            cfg,
            db,
            reader,
            reader_lock=reader_lock,
            human_admin_enabled=enable_human_admin,
            force_refresh=force_refresh,
        )

    @app.post("/api/telemetry/refresh")
    def force_telemetry_refresh() -> dict[str, Any]:
        with reader_lock:
            reader.invalidate()
            refreshed = reader.refresh(force=True)
            stats = reader.get_lifecycle_stats()
        api_cache.invalidate_all()
        return {"refreshed": refreshed, **stats}

    # -----------------------------------------------------------------------
    # 2. Centerpiece View 1: Frontier (BPB vs. FLOPs / Wallclock)
    # -----------------------------------------------------------------------

    @app.get("/api/views/frontier", response_model=FrontierViewResponse)
    def get_frontier_view(
        eval_suite_id: Annotated[str | None, Query()] = None,
        domain: Annotated[str | None, Query()] = None,
        x_axis: Annotated[XAxisType, Query()] = "direct_flops",
        cpt_policy: Annotated[CptFrontierPolicy, Query()] = "accounted_only",
        base_checkpoint: Annotated[str | None, Query()] = None,
        force_refresh: Annotated[bool, Query()] = False,
    ) -> FrontierViewResponse:
        explicit_suite = eval_suite_id.strip() if eval_suite_id and eval_suite_id.strip() else None
        explicit_domain = domain.strip() if domain and domain.strip() else None
        target_base_ckpt = normalize_base_checkpoint_id(base_checkpoint)
        effective_cpt_policy: CptFrontierPolicy = (
            "cpt_only" if target_base_ckpt is not None else cpt_policy
        )

        with db.session() as sess:
            runs = list(sess.execute(sa.select(Run)).scalars())
            exps = list(sess.execute(sa.select(Experiment)).scalars())
            anchors = list(
                sess.execute(
                    sa.select(FrontierAnchor)
                    .where(FrontierAnchor.is_active.is_(True))
                    .order_by(FrontierAnchor.promoted_at.desc())
                ).scalars()
            )
            ext_models = list(
                sess.execute(
                    sa.select(ExternalReferenceModel).order_by(
                        ExternalReferenceModel.estimated_pretraining_flops.asc()
                    )
                ).scalars()
            )
            waterfalls = list(
                sess.execute(
                    sa.select(MultiplierWaterfall).order_by(
                        MultiplierWaterfall.generation_seq.asc()
                    )
                ).scalars()
            )
            eval_suites = list(
                sess.execute(
                    sa.select(EvalSuite).where(EvalSuite.is_active.is_(True))
                ).scalars()
            )

        runs_by_id = {r.run_id: r for r in runs}
        exps_by_id = {e.experiment_id: e for e in exps}
        lineage_by_run = {
            r.run_id: assess_run_lineage(r, exps_by_id.get(r.experiment_id), runs_by_id)
            for r in runs
        }

        show_all_suites = explicit_suite == "__all__"

        # Discover which eval suites & base checkpoints actually have BPB points in Parquet telemetry.
        with reader_lock:
            reader.refresh(force=force_refresh)
            suites_q = reader.query_metrics_sql(
                "SELECT eval_suite_id, COUNT(*) AS n "
                "FROM v_frontier_bpb_vs_flops "
                "WHERE bpb IS NOT NULL "
                "GROUP BY eval_suite_id "
                "ORDER BY n DESC, eval_suite_id ASC",
                limit=200,
                max_bytes=256 * 1024,
            )
            run_suites_q = reader.query_metrics_sql(
                "SELECT run_id, eval_suite_id, COUNT(*) AS n, "
                "MIN(CASE WHEN domain = 'overall' OR domain IS NULL OR domain = '' THEN bpb END) AS overall_best_bpb, "
                "MIN(bpb) AS best_bpb "
                "FROM v_frontier_bpb_vs_flops "
                "WHERE bpb IS NOT NULL "
                "GROUP BY run_id, eval_suite_id",
                limit=2000,
                max_bytes=512 * 1024,
            )

        # Build canonical catalog of base checkpoints across all CPT runs (across ALL eval suites)
        # so users can jump straight to any pruned/continued base checkpoint regardless of default suite.
        bpb_by_run_suite: dict[str, list[tuple[str, int, float]]] = {}
        for rs in _query_result_to_dicts(run_suites_q):
            rid_s = str(rs.get("run_id") or "")
            sid_s = str(rs.get("eval_suite_id") or "")
            if not rid_s or not sid_s:
                continue
            raw_best = (
                rs.get("overall_best_bpb")
                if rs.get("overall_best_bpb") is not None
                else rs.get("best_bpb")
            )
            bpb_v = float(raw_best) if raw_best is not None else float("inf")
            bpb_by_run_suite.setdefault(rid_s, []).append((sid_s, int(rs.get("n") or 0), bpb_v))

        ckpt_buckets: dict[str, dict[str, Any]] = {}
        for r in runs:
            lin = lineage_by_run[r.run_id]
            cid = lin.base_checkpoint_id
            if not lin.is_continued_pretrain or not cid:
                continue
            run_suites_info = bpb_by_run_suite.get(r.run_id, [])
            is_active = r.status in {"queued", "preflight", "running"}
            if not run_suites_info and not is_active:
                continue
            bucket = ckpt_buckets.setdefault(
                cid,
                {
                    "checkpoint_id": cid,
                    "raw_ref": lin.init_checkpoint_ref or lin.parent_checkpoint_run_id,
                    "bpb_run_ids": set(),
                    "active_run_ids": set(),
                    "suite_counts": {},
                    "best_bpb": None,
                    "latest_ts": "",
                },
            )
            if lin.init_checkpoint_ref and not bucket["raw_ref"]:
                bucket["raw_ref"] = lin.init_checkpoint_ref
            if run_suites_info:
                bucket["bpb_run_ids"].add(r.run_id)
                for sid_s, n_rows, bpb_v in run_suites_info:
                    bucket["suite_counts"][sid_s] = bucket["suite_counts"].get(sid_s, 0) + n_rows
                    if math.isfinite(bpb_v) and (
                        bucket["best_bpb"] is None or bpb_v < bucket["best_bpb"]
                    ):
                        bucket["best_bpb"] = bpb_v
            if is_active:
                bucket["active_run_ids"].add(r.run_id)
            ts_candidate = (
                r.ended_at.isoformat()
                if r.ended_at is not None
                else (r.started_at.isoformat() if r.started_at is not None else "")
            )
            if ts_candidate > bucket["latest_ts"]:
                bucket["latest_ts"] = ts_candidate

        available_base_checkpoints = [
            BaseCheckpointItem(
                checkpoint_id=str(b["checkpoint_id"]),
                raw_ref=str(b["raw_ref"]) if b["raw_ref"] else None,
                run_count=len(b["bpb_run_ids"]),
                active_or_queued_count=len(b["active_run_ids"]),
                eval_suites=[
                    s
                    for s, _ in sorted(
                        b["suite_counts"].items(), key=lambda kv: (-kv[1], kv[0])
                    )
                ],
                best_bpb=b["best_bpb"],
            )
            for b in sorted(
                ckpt_buckets.values(),
                key=lambda item: (
                    len(item["bpb_run_ids"]) > 0,
                    str(item["latest_ts"]),
                    len(item["bpb_run_ids"]) + len(item["active_run_ids"]),
                    str(item["checkpoint_id"]),
                ),
                reverse=True,
            )
        ]

        matched_ckpt_run_ids: set[str] | None = None
        ckpt_suites_ordered: list[str] = []
        if target_base_ckpt is not None:
            matched_ckpt_run_ids = {
                rid
                for rid, lin in lineage_by_run.items()
                if lin.is_continued_pretrain
                and lin.base_checkpoint_id is not None
                and lin.base_checkpoint_id.lower() == target_base_ckpt.lower()
            }
            if target_base_ckpt in ckpt_buckets:
                ckpt_suites_ordered = [
                    s
                    for s, _ in sorted(
                        ckpt_buckets[target_base_ckpt]["suite_counts"].items(),
                        key=lambda kv: (-kv[1], kv[0]),
                    )
                ]
            else:
                for cid_k, b_val in ckpt_buckets.items():
                    if cid_k.lower() == target_base_ckpt.lower():
                        target_base_ckpt = cid_k
                        ckpt_suites_ordered = [
                            s
                            for s, _ in sorted(
                                b_val["suite_counts"].items(),
                                key=lambda kv: (-kv[1], kv[0]),
                            )
                        ]
                        break

        suite_counts: list[tuple[str, int]] = [
            (str(r["eval_suite_id"]), int(r["n"]))
            for r in _query_result_to_dicts(suites_q)
            if r.get("eval_suite_id") is not None
        ]
        suites_with_bpb = {s for s, _ in suite_counts}

        available_suites_ordered: list[str] = []
        seen_suites: set[str] = set()
        suite_candidates = (
            ckpt_suites_ordered
            if (target_base_ckpt is not None and ckpt_suites_ordered)
            else [
                *(s for s, _ in suite_counts),
                *(a.eval_suite_id for a in anchors),
                *(s.eval_suite_id for s in eval_suites if s.suite_kind == "uncheatable"),
                *(m.eval_suite_id for m in ext_models),
            ]
        )
        for suite_name in suite_candidates:
            if suite_name and suite_name not in seen_suites:
                seen_suites.add(suite_name)
                available_suites_ordered.append(suite_name)

        if explicit_suite is not None:
            resolved_suite = explicit_suite
        elif target_base_ckpt is not None and ckpt_suites_ordered:
            resolved_suite = ckpt_suites_ordered[0]
        else:
            anchor_for_axis_with_data = next(
                (
                    a.eval_suite_id
                    for a in anchors
                    if a.axis_type == x_axis and a.eval_suite_id in suites_with_bpb
                ),
                None,
            )
            any_anchor_with_data = next(
                (a.eval_suite_id for a in anchors if a.eval_suite_id in suites_with_bpb),
                None,
            )
            uncheatable_with_data = next(
                (
                    s.eval_suite_id
                    for s in eval_suites
                    if s.suite_kind == "uncheatable" and s.eval_suite_id in suites_with_bpb
                ),
                None,
            )
            uncheatable_any = next(
                (s.eval_suite_id for s in eval_suites if s.suite_kind == "uncheatable"),
                None,
            )
            if anchor_for_axis_with_data is not None:
                resolved_suite = anchor_for_axis_with_data
            elif any_anchor_with_data is not None:
                resolved_suite = any_anchor_with_data
            elif uncheatable_with_data is not None:
                resolved_suite = uncheatable_with_data
            elif suite_counts:
                resolved_suite = suite_counts[0][0]
            elif uncheatable_any is not None:
                resolved_suite = uncheatable_any
            elif anchors:
                resolved_suite = anchors[0].eval_suite_id
            elif ext_models:
                resolved_suite = ext_models[0].eval_suite_id
            else:
                resolved_suite = "uncheatable_v1"

        # Active anchor matching x_axis (and suite if available).
        selected_anchor: FrontierAnchor | None = None
        if not show_all_suites:
            for anchor in anchors:
                if anchor.axis_type == x_axis and anchor.eval_suite_id == resolved_suite:
                    selected_anchor = anchor
                    break
        if selected_anchor is None and (explicit_suite is None or show_all_suites):
            for anchor in anchors:
                if anchor.axis_type == x_axis:
                    selected_anchor = anchor
                    break

        active_anchor_item: ActiveAnchorItem | None = None
        frontier_curve: PowerLawFrontier | None = None
        if selected_anchor is not None:
            curve_params = _float_curve_params(dict(selected_anchor.curve_fit_params or {}))
            frontier_curve = _try_build_frontier(curve_params)
            active_anchor_item = ActiveAnchorItem(
                anchor_id=selected_anchor.anchor_id,
                version_tag=selected_anchor.version_tag,
                promoted_from_run_id=selected_anchor.promoted_from_run_id,
                curve_fit_params=curve_params,
                created_at=selected_anchor.promoted_at.isoformat(),
            )

        # Discover available domains for the resolved eval suite (and optional base checkpoint)
        show_all_domains = explicit_domain == "__all__"
        domain_where = ["bpb IS NOT NULL"]
        if not show_all_suites:
            domain_where.append(f"eval_suite_id = '{_escape_sql_literal(resolved_suite)}'")
        if matched_ckpt_run_ids is not None:
            if matched_ckpt_run_ids:
                quoted_ckpts = ", ".join(
                    f"'{_escape_sql_literal(rid)}'" for rid in sorted(matched_ckpt_run_ids)
                )
                domain_where.append(f"run_id IN ({quoted_ckpts})")
            else:
                domain_where.append("1 = 0")
        domains_sql = (
            "SELECT domain, COUNT(*) AS n "
            "FROM v_frontier_bpb_vs_flops "
            f"WHERE {' AND '.join(domain_where)} "
            "GROUP BY domain "
            "ORDER BY CASE WHEN domain = 'overall' THEN 0 ELSE 1 END, n DESC, domain ASC"
        )
        with reader_lock:
            domains_q = reader.query_metrics_sql(
                domains_sql,
                limit=100,
                max_bytes=128 * 1024,
            )
        available_domains_ordered: list[str] = [
            str(r["domain"])
            for r in _query_result_to_dicts(domains_q)
            if r.get("domain") is not None and str(r["domain"]).strip()
        ]
        if explicit_domain is not None:
            resolved_domain = explicit_domain
        elif "overall" in available_domains_ordered:
            resolved_domain = "overall"
        elif available_domains_ordered:
            resolved_domain = available_domains_ordered[0]
        else:
            resolved_domain = "overall"

        # Query DuckDB frontier view — isolate by resolved_suite AND resolved_domain by default
        # so incompatible eval suites or domains are never joined onto the same trajectory line.
        where_parts: list[str] = ["bpb IS NOT NULL"]
        if not show_all_suites:
            where_parts.append(f"eval_suite_id = '{_escape_sql_literal(resolved_suite)}'")
        if not show_all_domains:
            where_parts.append(f"domain = '{_escape_sql_literal(resolved_domain)}'")

        frontier_sql = (
            "SELECT run_id, step, ts, eval_suite_id, domain, schedule_phase, direct_flops, "
            "all_in_flops, wallclock_gpu_hours, tokens_seen, bpb "
            "FROM v_frontier_bpb_vs_flops "
            f"WHERE {' AND '.join(where_parts)} "
            "ORDER BY run_id ASC, eval_suite_id ASC, domain ASC, step ASC, ts ASC"
        )
        with reader_lock:
            q_res = reader.query_metrics_sql(
                frontier_sql,
                limit=2000,
                max_bytes=2 * 1024 * 1024,
            )

        grouped_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row_dict in _query_result_to_dicts(q_res):
            rid = str(row_dict["run_id"])
            sid = str(row_dict["eval_suite_id"])
            dom = str(row_dict.get("domain") or "overall")
            grouped_rows.setdefault((rid, sid, dom), []).append(row_dict)

        internal_series: list[FrontierSeriesItem] = []
        excluded_unaccounted_cpt_runs: list[str] = []
        excluded_seen: set[str] = set()
        cpt_run_ids_in_scope: set[str] = set()
        from_scratch_run_ids_in_scope: set[str] = set()
        for (rid, sid, dom), pts in grouped_rows.items():
            run_obj = runs_by_id.get(rid)
            exp_obj = exps_by_id.get(run_obj.experiment_id) if run_obj is not None else None
            lineage = lineage_by_run.get(rid)
            if lineage is not None and lineage.is_continued_pretrain:
                cpt_run_ids_in_scope.add(rid)
            else:
                from_scratch_run_ids_in_scope.add(rid)
            if matched_ckpt_run_ids is not None and rid not in matched_ckpt_run_ids:
                continue
            if lineage is not None and not should_include_run_on_frontier(
                lineage, effective_cpt_policy
            ):
                if lineage.origin == "continued_pretrain_unaccounted" and rid not in excluded_seen:
                    excluded_seen.add(rid)
                    excluded_unaccounted_cpt_runs.append(rid)
                continue
            # Deduplicate identical (step, x) rows within the same (run, suite, domain)
            # keeping the latest timestamp so duplicate eval flushes never draw vertical spikes.
            deduped_points: dict[tuple[int, float], FrontierPointItem] = {}
            baseline_step0_bpb: float | None = None
            for p in pts:
                direct_f = float(p["direct_flops"])
                all_in_f = float(p["all_in_flops"])
                wall_h = float(p["wallclock_gpu_hours"])
                step_int = int(p["step"])
                bpb_val = float(p["bpb"])
                if step_int == 0 or (direct_f <= 0.0 and wall_h <= 0.0):
                    baseline_step0_bpb = bpb_val
                x_val = resolve_frontier_point_x(
                    x_axis=x_axis,
                    direct_flops=direct_f,
                    all_in_flops=all_in_f,
                    wallclock_gpu_hours=wall_h,
                    assessment=lineage,
                    cpt_policy=effective_cpt_policy,
                )
                deduped_points[(step_int, x_val)] = FrontierPointItem(
                    step=step_int,
                    x=x_val,
                    bpb=bpb_val,
                    direct_flops=direct_f,
                    all_in_flops=all_in_f,
                    wallclock_gpu_hours=wall_h,
                    tokens_seen=int(p["tokens_seen"]),
                    ts=str(p["ts"]),
                    domain=dom,
                )
            points_out = sorted(deduped_points.values(), key=lambda item: (item.step, item.x))
            last_phase = str(pts[-1]["schedule_phase"]) if pts else "decayed"
            effective_pareto = (
                bool(run_obj.is_pareto_frontier)
                and (lineage is None or lineage.eligible_for_cumulative_frontier)
                if run_obj is not None
                else False
            )
            internal_series.append(
                FrontierSeriesItem(
                    run_id=rid,
                    eval_suite_id=sid,
                    domain=dom,
                    experiment_short_code=exp_obj.short_code if exp_obj is not None else None,
                    experiment_title=exp_obj.title if exp_obj is not None else None,
                    axis=exp_obj.axis if exp_obj is not None else None,
                    tier=run_obj.tier if run_obj is not None else "unknown",
                    status=run_obj.status if run_obj is not None else "unknown",
                    schedule_phase=run_obj.schedule_phase if run_obj is not None else last_phase,
                    hardware_sku=run_obj.hardware_sku if run_obj is not None else "unknown",
                    is_pareto_frontier=effective_pareto,
                    training_origin=lineage.origin if lineage is not None else "from_scratch",
                    is_continued_pretrain=lineage.is_continued_pretrain if lineage is not None else False,
                    upstream_flops_accounted=lineage.upstream_flops_accounted if lineage is not None else True,
                    parent_checkpoint_run_id=(
                        lineage.parent_checkpoint_run_id if lineage is not None else None
                    ),
                    base_checkpoint_id=lineage.base_checkpoint_id if lineage is not None else None,
                    baseline_step0_bpb=baseline_step0_bpb,
                    m_flop=run_obj.m_flop if run_obj is not None else None,
                    m_wallclock=run_obj.m_wallclock if run_obj is not None else None,
                    points=points_out,
                )
            )

        if effective_cpt_policy == "cpt_only":
            # In dedicated continued-pretrain checkpoint mode, hide from-scratch scaling anchors
            # and from-scratch external pretraining baselines so CPT checkpoints compare apples-to-apples.
            active_anchor_item = None
            frontier_curve = None
            filtered_ext = []
        elif show_all_suites:
            filtered_ext = ext_models
        elif explicit_suite is not None:
            filtered_ext = [m for m in ext_models if m.eval_suite_id == explicit_suite]
        else:
            matching_ext = [m for m in ext_models if m.eval_suite_id == resolved_suite]
            filtered_ext = matching_ext if matching_ext else ext_models
        external_items: list[ExternalModelItem] = []
        for ext in filtered_ext:
            rel_flops: float | None = None
            if (
                frontier_curve is not None
                and ext.bpb > frontier_curve.irreducible_e
                and ext.estimated_pretraining_flops > 0
            ):
                try:
                    c_eq = frontier_curve.invert_compute(ext.bpb)
                    rel_flops = c_eq / ext.estimated_pretraining_flops
                except ValueError:
                    rel_flops = None
            external_items.append(
                ExternalModelItem(
                    model_id=ext.model_id,
                    model_name=ext.display_name,
                    organization=ext.organization,
                    flops_source_type=ext.tokens_provenance,
                    pretrain_flops=ext.estimated_pretraining_flops,
                    bpb=ext.bpb,
                    log_ppl=ext.monorepo_eval_log_ppl,
                    relative_flops=rel_flops,
                )
            )

        waterfall_items = [
            WaterfallItem(
                generation_seq=wf.generation_seq,
                label=wf.label,
                axis=wf.axis,
                promoted_run_id=wf.promoted_run_id,
                incremental_m_flop=wf.incremental_m_flop,
                incremental_m_wallclock=wf.incremental_m_wallclock,
                cumulative_m_flop=wf.cumulative_m_flop,
                cumulative_m_wallclock=wf.cumulative_m_wallclock,
                created_at=wf.promoted_at.isoformat(),
            )
            for wf in waterfalls
        ]

        bootstrap_mode = len(runs) < cfg.scaling.bootstrap_min_historical_runs
        return FrontierViewResponse(
            eval_suite_id=resolved_suite,
            available_eval_suites=available_suites_ordered,
            domain=resolved_domain,
            available_domains=available_domains_ordered,
            x_axis=x_axis,
            cpt_policy=effective_cpt_policy,
            base_checkpoint=target_base_ckpt,
            available_base_checkpoints=available_base_checkpoints,
            cpt_run_count=len(cpt_run_ids_in_scope),
            from_scratch_run_count=len(from_scratch_run_ids_in_scope),
            excluded_unaccounted_cpt_runs=excluded_unaccounted_cpt_runs,
            bootstrap_mode=bootstrap_mode,
            active_anchor=active_anchor_item,
            internal_series=internal_series,
            external_models=external_items,
            waterfall=waterfall_items,
        )

    # -----------------------------------------------------------------------
    # 3. Centerpiece View 2: Monorepo Log-PPL Progression
    # -----------------------------------------------------------------------

    @app.get("/api/views/monorepo", response_model=MonorepoViewResponse)
    def get_monorepo_view() -> MonorepoViewResponse:
        with db.session() as sess:
            runs = list(sess.execute(sa.select(Run).order_by(Run.created_at.asc())).scalars())
            exps = list(sess.execute(sa.select(Experiment)).scalars())
            thresholds = list(
                sess.execute(
                    sa.select(CapabilityThreshold).order_by(
                        CapabilityThreshold.display_order.asc(),
                        CapabilityThreshold.threshold_value.desc(),
                    )
                ).scalars()
            )

        runs_by_id = {r.run_id: r for r in runs}
        exps_by_id = {e.experiment_id: e for e in exps}

        with reader_lock:
            reader.refresh()
            q_res = reader.query_metrics_sql(
                "SELECT run_id, ts, pretrain_log_ppl, eval_log_ppl, eval_bpb, "
                "generalization_gap_log_ppl "
                "FROM v_monorepo_progression "
                "ORDER BY ts ASC, run_id ASC",
                limit=2000,
                max_bytes=2 * 1024 * 1024,
            )

        points: list[MonorepoPointItem] = []
        seen_runs: set[str] = set()
        for row_dict in _query_result_to_dicts(q_res):
            rid = str(row_dict["run_id"])
            seen_runs.add(rid)
            run_obj = runs_by_id.get(rid)
            exp_obj = exps_by_id.get(run_obj.experiment_id) if run_obj is not None else None
            points.append(
                MonorepoPointItem(
                    run_id=rid,
                    experiment_short_code=exp_obj.short_code if exp_obj is not None else None,
                    ts=str(row_dict["ts"]),
                    status=run_obj.status if run_obj is not None else "completed",
                    is_pareto_frontier=run_obj.is_pareto_frontier if run_obj is not None else False,
                    pretrain_log_ppl=row_dict["pretrain_log_ppl"],
                    eval_log_ppl=row_dict["eval_log_ppl"],
                    eval_bpb=row_dict["eval_bpb"],
                    generalization_gap_log_ppl=row_dict["generalization_gap_log_ppl"],
                )
            )

        # Include runs that carry summary monorepo metrics even when Parquet view has no pairs yet.
        for run_obj in runs:
            if run_obj.run_id in seen_runs:
                continue
            pre_ppl = run_obj.final_monorepo_pretrain_log_ppl
            eval_ppl = run_obj.final_monorepo_eval_log_ppl
            if pre_ppl is None and eval_ppl is None:
                continue
            exp_obj = exps_by_id.get(run_obj.experiment_id)
            gap = (eval_ppl - pre_ppl) if (eval_ppl is not None and pre_ppl is not None) else None
            points.append(
                MonorepoPointItem(
                    run_id=run_obj.run_id,
                    experiment_short_code=exp_obj.short_code if exp_obj is not None else None,
                    ts=(run_obj.ended_at or run_obj.created_at).isoformat(),
                    status=run_obj.status,
                    is_pareto_frontier=run_obj.is_pareto_frontier,
                    pretrain_log_ppl=pre_ppl,
                    eval_log_ppl=eval_ppl,
                    eval_bpb=run_obj.final_monorepo_eval_bpb,
                    generalization_gap_log_ppl=gap,
                )
            )

        threshold_items = [
            CapabilityThresholdItem(
                threshold_id=t.threshold_id,
                label=t.label,
                metric_name=t.metric_name,
                target_value=t.threshold_value,
                suite_id=t.eval_suite_id,
            )
            for t in thresholds
        ]
        return MonorepoViewResponse(points=points, capability_thresholds=threshold_items)

    # -----------------------------------------------------------------------
    # 3b. Multi-Run Comparison & Headroom Overview
    # -----------------------------------------------------------------------

    @app.get("/api/views/compare", response_model=CompareRunsResponse)
    def get_compare_view(
        run_ids: Annotated[str, Query()] = "",
        x_axis: Annotated[CompareXAxisType, Query()] = "step",
    ) -> CompareRunsResponse:
        seen: set[str] = set()
        parsed_ids: list[str] = []
        for raw_id in run_ids.split(","):
            rid = raw_id.strip()
            if not rid or rid in seen:
                continue
            seen.add(rid)
            parsed_ids.append(rid)
            if len(parsed_ids) >= 10:
                break

        if not parsed_ids:
            return CompareRunsResponse(x_axis=x_axis, series=[])

        with db.session() as sess:
            runs = list(sess.execute(sa.select(Run).where(Run.run_id.in_(parsed_ids))).scalars())
            exp_ids = list({r.experiment_id for r in runs})
            short_codes: dict[str, str] = {}
            if exp_ids:
                for exp_id, sc in sess.execute(
                    sa.select(Experiment.experiment_id, Experiment.short_code).where(
                        Experiment.experiment_id.in_(exp_ids)
                    )
                ):
                    short_codes[str(exp_id)] = str(sc)

        runs_by_id = {r.run_id: r for r in runs}
        x_col = _COMPARE_X_COLUMN[x_axis]
        in_clause = ", ".join(f"'{_escape_sql_literal(rid)}'" for rid in parsed_ids)
        sql = (
            f"SELECT run_id, step, {x_col} AS x_val, train_loss, train_bpb, "
            "val_bpb_overall, lr, schedule_phase "
            "FROM step_metrics "
            f"WHERE run_id IN ({in_clause}) "
            "ORDER BY run_id ASC, step ASC"
        )
        with reader_lock:
            reader.refresh()
            q_res = reader.query_metrics_sql(
                sql,
                limit=5000,
                max_bytes=4 * 1024 * 1024,
            )

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row_dict in _query_result_to_dicts(q_res):
            grouped.setdefault(str(row_dict["run_id"]), []).append(row_dict)

        series_out: list[CompareSeriesItem] = []
        for rid in parsed_ids:
            run_obj = runs_by_id.get(rid)
            rows = grouped.get(rid, [])
            if run_obj is None and not rows:
                continue
            points_out: list[ComparePointItem] = []
            for row in rows:
                x_val = _opt_float(row.get("x_val"))
                if x_val is None:
                    continue
                points_out.append(
                    ComparePointItem(
                        step=int(row["step"]),
                        x=x_val,
                        train_loss=_opt_float(row.get("train_loss")),
                        train_bpb=_opt_float(row.get("train_bpb")),
                        val_bpb_overall=_opt_float(row.get("val_bpb_overall")),
                        lr=_opt_float(row.get("lr")),
                    )
                )
            last_phase = str(rows[-1]["schedule_phase"]) if rows else "unknown"
            series_out.append(
                CompareSeriesItem(
                    run_id=rid,
                    experiment_short_code=(
                        short_codes.get(run_obj.experiment_id) if run_obj is not None else None
                    ),
                    hardware_sku=run_obj.hardware_sku if run_obj is not None else "unknown",
                    schedule_phase=run_obj.schedule_phase if run_obj is not None else last_phase,
                    points=points_out,
                )
            )
        return CompareRunsResponse(x_axis=x_axis, series=series_out)

    @app.get("/api/views/headroom", response_model=HeadroomOverviewResponse)
    def get_headroom_overview() -> HeadroomOverviewResponse:
        with db.session() as sess:
            meta_rows = list(
                sess.execute(
                    sa.select(MetaEfficiencySnapshot)
                    .order_by(MetaEfficiencySnapshot.generated_at.desc())
                    .limit(20)
                ).scalars()
            )
            drift_rows = list(
                sess.execute(
                    sa.select(TransferDriftCheck)
                    .order_by(TransferDriftCheck.checked_at.desc())
                    .limit(20)
                ).scalars()
            )

        with reader_lock:
            reader.refresh()
            resource_summary = _query_result_to_dicts(
                reader.query_metrics_sql(
                    "SELECT * FROM v_run_resource_summary",
                    limit=100,
                    max_bytes=2 * 1024 * 1024,
                )
            )
            precision_summary = _query_result_to_dicts(
                reader.query_metrics_sql(
                    "SELECT * FROM v_precision_health_summary",
                    limit=100,
                    max_bytes=2 * 1024 * 1024,
                )
            )
            optimizer_summary = _query_result_to_dicts(
                reader.query_metrics_sql(
                    "SELECT * FROM v_optimizer_efficiency_summary",
                    limit=100,
                    max_bytes=2 * 1024 * 1024,
                )
            )
            corpus_windows = _query_result_to_dicts(
                reader.query_metrics_sql(
                    "SELECT * FROM corpus_windows ORDER BY step_end DESC",
                    limit=100,
                    max_bytes=2 * 1024 * 1024,
                )
            )

        meta_items = [_meta_efficiency_to_item(m) for m in meta_rows]
        drift_items = [_transfer_drift_to_item(d) for d in drift_rows]
        return HeadroomOverviewResponse(
            latest_meta_efficiency=meta_items[0] if meta_items else None,
            meta_efficiency_history=meta_items,
            latest_transfer_drift=drift_items[0] if drift_items else None,
            transfer_drift_checks=drift_items,
            resource_summary=resource_summary,
            precision_health_summary=precision_summary,
            optimizer_efficiency_summary=optimizer_summary,
            corpus_windows=corpus_windows,
        )

    # -----------------------------------------------------------------------
    # 4. Experiments & Prior-Art
    # -----------------------------------------------------------------------

    @app.get("/api/experiments", response_model=ExperimentListResponse)
    def list_experiments(
        axis: str | None = Query(default=None),
        verdict: str | None = Query(default=None),
        q: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> ExperimentListResponse:
        cleaned_axis = axis.strip() if axis and axis.strip() else None
        cleaned_verdict = verdict.strip() if verdict and verdict.strip() else None
        cleaned_q = q.strip() if q and q.strip() else None

        with db.session() as sess:
            stmt = sa.select(Experiment)
            if cleaned_axis:
                stmt = stmt.where(Experiment.axis == cleaned_axis)
            if cleaned_verdict:
                stmt = stmt.where(Experiment.verdict == cleaned_verdict)
            if cleaned_q:
                pattern = f"%{cleaned_q}%"
                stmt = stmt.where(
                    sa.or_(
                        Experiment.short_code.ilike(pattern),
                        Experiment.title.ilike(pattern),
                        Experiment.hypothesis.ilike(pattern),
                        Experiment.diagnosis.ilike(pattern),
                    )
                )
            total = int(
                sess.execute(sa.select(sa.func.count()).select_from(stmt.subquery())).scalar_one()
            )
            rows = list(
                sess.execute(
                    stmt.order_by(Experiment.created_at.desc(), Experiment.short_code.desc()).limit(
                        limit
                    )
                ).scalars()
            )

        best_metrics = _best_run_metrics(db, [exp.experiment_id for exp in rows])
        items = [
            _experiment_to_item(
                exp,
                best_m_flop=best_metrics.get(exp.experiment_id, (None, None))[0],
                best_m_wallclock=best_metrics.get(exp.experiment_id, (None, None))[1],
            )
            for exp in rows
        ]
        return ExperimentListResponse(items=items, total=total)

    @app.post(
        "/api/experiments",
        response_model=ExperimentItem,
        status_code=status.HTTP_201_CREATED,
    )
    def create_experiment(payload: ExperimentCreateRequest) -> ExperimentItem:
        try:
            axis_enum = ExperimentAxis(payload.axis)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid axis '{payload.axis}'.",
            ) from exc
        try:
            novelty_enum = NoveltyStatus(payload.novelty_status)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid novelty_status '{payload.novelty_status}'.",
            ) from exc

        exp_create = ExperimentCreate(
            title=payload.title,
            axis=axis_enum,
            hypothesis=payload.hypothesis,
            minimal_diff_summary=payload.minimal_diff_summary or payload.title,
            base_git_sha=payload.base_git_sha,
            config_json=payload.config_json,
            short_code=payload.short_code,
            idempotency_key=payload.idempotency_key,
            thread_id=payload.thread_id,
            parent_experiment_id=payload.parent_experiment_id,
            baseline_anchor_id=payload.baseline_anchor_id,
            source_origin=payload.source_origin,
            novelty_status=novelty_enum,
            closest_precedent_ids=payload.closest_precedent_ids,
            prior_art_delta_summary=payload.prior_art_delta_summary,
            diff_categories=payload.diff_categories,
            quantitative_prediction=payload.quantitative_prediction,
            created_by=payload.created_by,
        )
        exp, _report = archive_repo.create_experiment(
            exp_create,
            duplicate_cosine_threshold=cfg.mcp.max_duplicate_idea_cosine,
        )
        return _experiment_to_item(exp)

    @app.post("/api/experiments/prior-art")
    def check_prior_art(payload: PriorArtCheckRequest) -> dict[str, Any]:
        report = archive_repo.check_idea_prior_art(
            PriorArtQuery(
                title=payload.title,
                hypothesis=payload.hypothesis,
                axis=payload.axis,
                diff_categories=payload.diff_categories,
                config_diff=payload.config_diff,
                top_k=payload.top_k,
                duplicate_cosine_threshold=payload.duplicate_cosine_threshold,
            )
        )
        return report.model_dump(mode="json")

    @app.get("/api/experiments/{id_or_code}", response_model=ExperimentItem)
    def get_experiment(id_or_code: str) -> ExperimentItem:
        exp = archive_repo.get_experiment(id_or_code)
        if exp is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Experiment '{id_or_code}' not found.",
            )
        best_metrics = _best_run_metrics(db, [exp.experiment_id])
        best_flop, best_wall = best_metrics.get(exp.experiment_id, (None, None))
        return _experiment_to_item(exp, best_m_flop=best_flop, best_m_wallclock=best_wall)

    # -----------------------------------------------------------------------
    # 5. Runs & Telemetry
    # -----------------------------------------------------------------------

    @app.get("/api/runs", response_model=RunListResponse)
    def list_runs(
        status_filter: str | None = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> RunListResponse:
        cleaned_status = status_filter.strip() if status_filter and status_filter.strip() else None
        with db.session() as sess:
            stmt = sa.select(Run)
            if cleaned_status:
                stmt = stmt.where(Run.status == cleaned_status)
            total = int(
                sess.execute(sa.select(sa.func.count()).select_from(stmt.subquery())).scalar_one()
            )
            runs = list(
                sess.execute(
                    stmt.order_by(Run.created_at.desc(), Run.run_id.asc()).limit(limit)
                ).scalars()
            )
            exp_ids = list({r.experiment_id for r in runs})
            short_codes: dict[str, str] = {}
            if exp_ids:
                for exp_id, sc in sess.execute(
                    sa.select(Experiment.experiment_id, Experiment.short_code).where(
                        Experiment.experiment_id.in_(exp_ids)
                    )
                ):
                    short_codes[str(exp_id)] = str(sc)

        return RunListResponse(
            items=[_run_to_item(r, short_codes.get(r.experiment_id)) for r in runs],
            total=total,
        )

    @app.get("/api/runs/{run_id}", response_model=RunItem)
    def get_run(run_id: str) -> RunItem:
        run = archive_repo.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{run_id}' not found.",
            )
        exp = archive_repo.get_experiment(run.experiment_id)
        return _run_to_item(run, exp.short_code if exp is not None else None)

    @app.get("/api/runs/{run_id}/telemetry", response_model=RunTelemetryResponse)
    def get_run_telemetry(
        run_id: str,
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> RunTelemetryResponse:
        escaped = _escape_sql_literal(run_id)

        def _fetch_table(table_name: str, order_by: str = "step ASC") -> list[dict[str, Any]]:
            res = reader.query_metrics_sql(
                f"SELECT * FROM {table_name} WHERE run_id = '{escaped}' ORDER BY {order_by}",
                limit=limit,
                max_bytes=2 * 1024 * 1024,
            )
            return _query_result_to_dicts(res)

        with reader_lock:
            reader.refresh()
            return RunTelemetryResponse(
                run_id=run_id,
                step_metrics=_fetch_table("step_metrics"),
                resource_profiles=_fetch_table("resource_profiles", "step ASC, rank ASC"),
                optimizer_metrics=_fetch_table("optimizer_metrics", "step ASC, param_group ASC"),
                weight_spectrum_metrics=_fetch_table(
                    "weight_spectrum_metrics", "step ASC, layer_idx ASC"
                ),
                precision_metrics=_fetch_table("precision_metrics", "step ASC, layer_idx ASC"),
                loss_anomalies=_fetch_table("loss_anomalies"),
            )

    @app.get(
        "/api/runs/{run_id}/anomalies/{step}",
        response_model=AnomalyForensicsResponse,
    )
    def get_anomaly_forensics(
        run_id: str,
        step: Annotated[int, FastAPIPath(ge=0)],
    ) -> AnomalyForensicsResponse:
        escaped = _escape_sql_literal(run_id)
        win_start = max(0, step - 5)
        win_end = step + 5

        with reader_lock:
            reader.refresh()
            anomalies = _query_result_to_dicts(
                reader.query_metrics_sql(
                    f"SELECT * FROM loss_anomalies WHERE run_id = '{escaped}' "
                    f"AND step = {step} ORDER BY ts ASC",
                    limit=50,
                    max_bytes=2 * 1024 * 1024,
                )
            )
            step_window = _query_result_to_dicts(
                reader.query_metrics_sql(
                    f"SELECT * FROM step_metrics WHERE run_id = '{escaped}' "
                    f"AND step BETWEEN {win_start} AND {win_end} ORDER BY step ASC",
                    limit=50,
                    max_bytes=2 * 1024 * 1024,
                )
            )
            layer_metrics = _query_result_to_dicts(
                reader.query_metrics_sql(
                    f"SELECT * FROM layer_metrics WHERE run_id = '{escaped}' "
                    f"AND step = {step} ORDER BY grad_norm DESC NULLS LAST",
                    limit=50,
                    max_bytes=2 * 1024 * 1024,
                )
            )
            resource_profiles = _query_result_to_dicts(
                reader.query_metrics_sql(
                    f"SELECT * FROM resource_profiles WHERE run_id = '{escaped}' "
                    f"AND step = {step} ORDER BY rank ASC",
                    limit=50,
                    max_bytes=2 * 1024 * 1024,
                )
            )

        bad_batch_hash: str | None = None
        suspect_documents: list[dict[str, Any]] = []
        forensics_dir = (base_dir or Path.cwd()) / "data" / "forensics"
        if (forensics_dir / "batch_forensics.db").is_file():
            with BadBatchForensicsIndex(forensics_dir) as forensics_idx:
                manifest = forensics_idx.lookup_by_step(run_id, step)
                if manifest is not None:
                    bad_batch_hash = manifest.batch_hash
                    suspect_documents = [
                        doc.model_dump(mode="json")
                        for doc in forensics_idx.rank_suspect_documents(manifest, top_k=10)
                    ]

        return AnomalyForensicsResponse(
            run_id=run_id,
            step=step,
            anomalies=anomalies,
            step_window=step_window,
            layer_metrics=layer_metrics,
            resource_profiles=resource_profiles,
            bad_batch_hash=bad_batch_hash,
            suspect_documents=suspect_documents,
        )

    # -----------------------------------------------------------------------
    # 6. Idea Inbox
    # -----------------------------------------------------------------------

    @app.get("/api/idea-inbox", response_model=IdeaListResponse)
    def list_ideas(
        status_filter: str | None = Query(default=None, alias="status"),
    ) -> IdeaListResponse:
        cleaned_status = status_filter.strip() if status_filter and status_filter.strip() else None
        ideas = archive_repo.list_idea_inbox(status=cleaned_status, limit=200)
        return IdeaListResponse(items=[_idea_to_item(i) for i in ideas])

    @app.post(
        "/api/idea-inbox",
        response_model=IdeaItem,
        status_code=status.HTTP_201_CREATED,
    )
    def create_idea(payload: IdeaCreateRequest) -> IdeaItem:
        axis_enum: ExperimentAxis | None = None
        if payload.axis is not None and payload.axis.strip():
            try:
                axis_enum = ExperimentAxis(payload.axis.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Invalid axis '{payload.axis}'.",
                ) from exc
        idea = archive_repo.enqueue_idea(
            IdeaCreate(
                title=payload.title,
                description=payload.description,
                axis=axis_enum,
                source=payload.source,
                priority=payload.priority,
            )
        )
        return _idea_to_item(idea)

    @app.patch("/api/idea-inbox/{idea_id}", response_model=IdeaItem)
    def patch_idea(idea_id: str, payload: IdeaPatchRequest) -> IdeaItem:
        try:
            idea = archive_repo.update_idea_status(idea_id, payload.status)
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return _idea_to_item(idea)

    # -----------------------------------------------------------------------
    # 7. Incidents
    # -----------------------------------------------------------------------

    @app.get("/api/incidents", response_model=IncidentListResponse)
    def list_incidents(
        status_filter: str | None = Query(default=None, alias="status"),
        category: str | None = Query(default=None),
        q: str | None = Query(default=None),
    ) -> IncidentListResponse:
        cleaned_status = status_filter.strip() if status_filter and status_filter.strip() else None
        cleaned_cat = category.strip() if category and category.strip() else None
        cleaned_q = q.strip() if q and q.strip() else None

        if cleaned_q:
            matches = incident_repo.search_incidents(
                cleaned_q,
                category=cleaned_cat,
                statuses=[cleaned_status] if cleaned_status else None,
                limit=100,
            )
            ids = [m.incident_id for m in matches]
            if not ids:
                return IncidentListResponse(items=[])
            with db.session() as sess:
                rows_map = {
                    inc.incident_id: inc
                    for inc in sess.execute(
                        sa.select(Incident).where(Incident.incident_id.in_(ids))
                    ).scalars()
                }
            ordered = [rows_map[i] for i in ids if i in rows_map]
            return IncidentListResponse(items=[_incident_to_item(inc) for inc in ordered])

        with db.session() as sess:
            stmt = sa.select(Incident)
            if cleaned_status:
                stmt = stmt.where(Incident.status == cleaned_status)
            if cleaned_cat:
                stmt = stmt.where(Incident.category == cleaned_cat)
            rows = list(
                sess.execute(
                    stmt.order_by(Incident.last_seen_at.desc(), Incident.short_code.desc()).limit(
                        200
                    )
                ).scalars()
            )
        return IncidentListResponse(items=[_incident_to_item(inc) for inc in rows])

    @app.post(
        "/api/incidents",
        response_model=IncidentItem,
        status_code=status.HTTP_201_CREATED,
    )
    def create_incident(payload: IncidentCreateRequest) -> IncidentItem:
        try:
            cat_enum = IncidentCategory(payload.category)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid incident category '{payload.category}'.",
            ) from exc
        inc = incident_repo.upsert_incident(
            IncidentUpsert(
                title=payload.title,
                category=cat_enum,
                symptoms_summary=payload.symptoms_summary,
                severity=payload.severity,
                status=IncidentStatus(payload.status),
                short_code=payload.short_code,
                symptom_metrics_json=payload.symptom_metrics_json,
                exception_type=payload.exception_type,
                error_signature_regex=payload.error_signature_regex,
                hardware_skus=payload.hardware_skus,
                framework_backends=payload.framework_backends,
                affected_components=payload.affected_components,
                first_seen_git_sha=payload.first_seen_git_sha,
                investigation_notes=payload.investigation_notes,
                discovered_by=payload.discovered_by,
            )
        )
        return _incident_to_item(inc)

    @app.post("/api/incidents/match-symptoms", response_model=IncidentMatchResponse)
    def match_symptoms(payload: IncidentMatchRequest) -> IncidentMatchResponse:
        matches = incident_repo.match_live_telemetry_symptoms(
            payload.metrics,
            hardware_sku=payload.hardware_sku,
            limit=payload.limit,
        )
        return IncidentMatchResponse(
            matches=[
                IncidentMatchItem(
                    incident_id=m.incident_id,
                    short_code=m.short_code,
                    title=m.title,
                    category=m.category,
                    severity=m.severity,
                    status=m.status,
                    match_score=m.match_score,
                    matched_by=list(m.matched_by),
                    symptoms_summary=m.symptoms_summary,
                    root_cause=m.root_cause,
                    resolution_summary=m.resolution_summary,
                    prevention_guard=m.prevention_guard,
                    occurrence_count=m.occurrence_count,
                )
                for m in matches
            ]
        )

    @app.post("/api/incidents/{id_or_code}/resolve", response_model=IncidentItem)
    def resolve_incident(id_or_code: str, payload: IncidentResolveRequest) -> IncidentItem:
        try:
            inc = incident_repo.resolve_incident(
                id_or_code,
                IncidentResolution(
                    root_cause=payload.root_cause,
                    resolution_summary=payload.resolution_summary,
                    fixed_in_git_sha=payload.fixed_in_git_sha,
                    fix_patch_uri=payload.fix_patch_uri,
                    verified_impact_json=payload.verified_impact_json,
                    prevention_guard=payload.prevention_guard,
                    resolved_by=payload.resolved_by,
                    status=IncidentStatus(payload.status),
                ),
            )
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return _incident_to_item(inc)

    # -----------------------------------------------------------------------
    # 8. Connectors & Model Providers
    # -----------------------------------------------------------------------

    @app.get("/api/connectors", response_model=ConnectorsResponse)
    def list_connectors() -> ConnectorsResponse:
        with db.session() as sess:
            nodes = list(
                sess.execute(
                    sa.select(ClusterNode).order_by(ClusterNode.last_heartbeat_at.desc())
                ).scalars()
            )
        items = [
            ConnectorItem(
                node_id=n.node_id,
                connector_kind=n.connector_kind,
                dispatch_mode=n.dispatch_mode,
                hardware_sku=n.hardware_sku,
                total_gpus=n.total_gpus,
                free_gpus=n.free_gpus,
                allowed_tiers=list(n.allowed_tiers),
                health_status=n.health_status,
                weekly_quota_hours=n.weekly_quota_hours,
                weekly_quota_used_hours=n.weekly_quota_used_hours,
                session_expires_at=n.session_expires_at.isoformat() if n.session_expires_at else None,
                last_heartbeat_at=n.last_heartbeat_at.isoformat(),
            )
            for n in nodes
        ]
        target_dir = base_dir if base_dir is not None else Path.cwd()
        return ConnectorsResponse(connectors=items, local_host=_local_host_stats(target_dir))

    @app.get("/api/providers", response_model=ProvidersResponse)
    def list_providers() -> ProvidersResponse:
        with db.session() as sess:
            db_providers = {
                p.provider_id: p
                for p in sess.execute(
                    sa.select(ModelProvider).order_by(ModelProvider.priority.asc())
                ).scalars()
            }

        role_routing = {
            role: list(chain) for role, chain in cfg.model_providers.role_routing.items()
        }
        roles_by_provider: dict[str, list[str]] = {}
        for role, chain in role_routing.items():
            for pid in chain:
                roles_by_provider.setdefault(pid, []).append(role)

        items: list[ProviderStatusItem] = []
        seen_ids: set[str] = set()

        for pid, row in db_providers.items():
            seen_ids.add(pid)
            items.append(
                ProviderStatusItem(
                    provider_id=row.provider_id,
                    provider_kind=row.provider_kind,
                    billing_mode=row.billing_mode,
                    default_model=row.default_model,
                    endpoint_or_command=row.endpoint_or_command,
                    assigned_roles=list(row.assigned_roles) or roles_by_provider.get(pid, []),
                    status=row.status,
                    quota_window_reset_at=(
                        row.quota_window_reset_at.isoformat()
                        if row.quota_window_reset_at
                        else None
                    ),
                )
            )

        for pid, entry in cfg.model_providers.providers().items():
            if pid in seen_ids:
                continue
            items.append(
                ProviderStatusItem(
                    provider_id=pid,
                    provider_kind=entry.kind.value,
                    billing_mode=entry.billing_mode,
                    default_model=entry.default_model or "",
                    endpoint_or_command=entry.base_url or entry.command or "",
                    assigned_roles=roles_by_provider.get(pid, []),
                    status="healthy",
                    quota_window_reset_at=None,
                )
            )

        return ProvidersResponse(providers=items, role_routing=role_routing)

    # -----------------------------------------------------------------------
    # 9. Notebook Workbench (static `/gateway-status` registered BEFORE `/{notebook_id}`)
    # -----------------------------------------------------------------------

    @app.get("/api/notebooks", response_model=NotebookListResponse)
    def list_notebooks() -> NotebookListResponse:
        return NotebookListResponse(items=notebook_service.list_notebooks())

    @app.get("/api/notebooks/gateway-status", response_model=GatewayStatusResponse)
    def get_notebook_gateway_status() -> GatewayStatusResponse:
        return notebook_service.check_gateway_status()

    @app.post(
        "/api/notebooks",
        response_model=NotebookItem,
        status_code=status.HTTP_201_CREATED,
    )
    def create_notebook(payload: NotebookCreateRequest) -> NotebookItem:
        try:
            return notebook_service.create_notebook(
                title=payload.title,
                kernel_target=payload.kernel_target,
                experiment_id=payload.experiment_id,
                run_id=payload.run_id,
                thread_id=payload.thread_id,
                notebook_kind=payload.notebook_kind,
                created_by=payload.created_by,
                summary=payload.summary,
                cells=payload.cells,
            )
        except NotebookValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @app.get("/api/notebooks/{notebook_id}", response_model=NotebookDetail)
    def get_notebook(notebook_id: str) -> NotebookDetail:
        try:
            return notebook_service.get_notebook(notebook_id)
        except NotebookNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/api/notebooks/{notebook_id}/execute", response_model=NotebookExecuteResult)
    def execute_notebook_cell(
        notebook_id: str,
        payload: NotebookExecuteRequest,
    ) -> NotebookExecuteResult:
        try:
            return notebook_service.execute_cell(
                notebook_id,
                payload.cell_index,
                source=payload.source,
                timeout_sec=payload.timeout_sec,
            )
        except NotebookNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except NotebookValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    # -----------------------------------------------------------------------
    # 10. Sealed Audit (Hard HUMAN_ADMIN + optional token guard)
    # -----------------------------------------------------------------------

    @app.get("/api/auth/status", response_model=AuthStatusResponse)
    def get_auth_status() -> AuthStatusResponse:
        credential_names = [
            cfg.github.token_env,
            cfg.huggingface.token_env,
            ADMIN_TOKEN_KEY,
            RELAY_SECRET_KEY,
        ]
        statuses = [
            cfg.inspect_secret(name, base_dir=base_dir)
            for name in credential_names
            if name
        ]
        ts_identity = detect_tailscale_identity()
        return AuthStatusResponse(
            credentials=[
                CredentialStatusItem(
                    name=item.name,
                    configured=item.configured,
                    source=item.source,
                    detail=item.detail,
                )
                for item in statuses
            ],
            human_admin_enabled=enable_human_admin,
            tailscale_admin_enabled=bool(
                cfg.auth.trust_tailscale_proxy_headers and cfg.auth.tailscale_admin_logins
            ),
            tailscale_admin_logins=list(cfg.auth.tailscale_admin_logins),
            tailscale_login=ts_identity.login_name if ts_identity is not None else None,
            tailscale_dns_name=ts_identity.dns_name if ts_identity is not None else None,
        )

    @app.get("/api/sealed-audit/results", response_model=SealedEvalListResponse)
    def list_sealed_eval_results(
        request: Request,
        x_reishi_admin_token: str | None = Header(default=None, alias="X-Reishi-Admin-Token"),
    ) -> SealedEvalListResponse:
        mgr = _require_sealed_admin(request, x_reishi_admin_token)
        with mgr.sealed_session() as sess:
            rows = list(
                sess.execute(
                    sa.select(SealedEvalResult).order_by(SealedEvalResult.evaluated_at.desc())
                ).scalars()
            )
        return SealedEvalListResponse(
            items=[
                SealedEvalItem(
                    audit_id=r.audit_id,
                    run_id=r.run_id,
                    step=r.step,
                    sealed_suite_id=r.sealed_suite_id,
                    eval_harness_sha=r.eval_harness_sha,
                    trigger_reason=r.trigger_reason,
                    bpb=r.bpb,
                    log_ppl=r.log_ppl,
                    dev_vs_sealed_gap_bpb=r.dev_vs_sealed_gap_bpb,
                    evaluated_at=r.evaluated_at.isoformat(),
                )
                for r in rows
            ]
        )

    @app.get("/api/sealed-audit/alerts", response_model=DivergenceAlertListResponse)
    def list_sealed_divergence_alerts(
        request: Request,
        x_reishi_admin_token: str | None = Header(default=None, alias="X-Reishi-Admin-Token"),
    ) -> DivergenceAlertListResponse:
        mgr = _require_sealed_admin(request, x_reishi_admin_token)
        with mgr.sealed_session() as sess:
            rows = list(
                sess.execute(
                    sa.select(SealedDivergenceAlert).order_by(
                        SealedDivergenceAlert.created_at.desc()
                    )
                ).scalars()
            )
        return DivergenceAlertListResponse(
            items=[
                DivergenceAlertItem(
                    alert_id=a.alert_id,
                    run_id=a.run_id,
                    sealed_suite_id=a.sealed_suite_id,
                    dev_bpb=a.dev_bpb,
                    sealed_bpb=a.sealed_bpb,
                    gap_delta_bpb=a.gap_delta_bpb,
                    severity=a.severity,
                    acknowledged=a.acknowledged,
                    created_at=a.created_at.isoformat(),
                )
                for a in rows
            ]
        )

    # -----------------------------------------------------------------------
    # 11. Server-Sent Events (SSE)
    # -----------------------------------------------------------------------

    @app.get("/api/events/stream")
    async def events_stream(
        request: Request,
        once: bool = Query(default=False),
    ) -> StreamingResponse:
        async def _event_gen() -> AsyncIterator[str]:
            while True:
                snapshot = await asyncio.to_thread(
                    _build_health_snapshot,
                    cfg,
                    db,
                    reader,
                    reader_lock=reader_lock,
                    human_admin_enabled=enable_human_admin,
                )
                yield f"event: snapshot\ndata: {snapshot.model_dump_json()}\n\n"
                if once:
                    return
                await asyncio.sleep(2.0)
                if await request.is_disconnected():
                    return

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # -----------------------------------------------------------------------
    # 12. Ephemeral Worker Relay (/api/relay/*)
    # -----------------------------------------------------------------------

    @app.post("/api/relay/bootstrap-token", response_model=RelayRegisterResponse)
    def relay_bootstrap_token(
        request: Request,
        payload: RelayRegisterRequest,
        x_reishi_admin_token: str | None = Header(default=None, alias="X-Reishi-Admin-Token"),
    ) -> RelayRegisterResponse:
        _require_sealed_admin(request, x_reishi_admin_token)
        try:
            return relay_service.register_worker(
                worker_id=payload.worker_id,
                connector_kind=payload.connector_kind,
                hardware_sku=payload.hardware_sku,
                total_gpus=payload.total_gpus,
                free_gpus=payload.free_gpus,
                allowed_tiers=payload.allowed_tiers,
                requested_hours=payload.requested_hours,
                weekly_quota_hours=payload.weekly_quota_hours,
                weekly_quota_used_hours=payload.weekly_quota_used_hours,
                session_ttl_sec=payload.session_ttl_sec,
            )
        except RelayQuotaError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc
        except RelayValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @app.post("/api/relay/register", response_model=RelayRegisterResponse)
    def relay_register(payload: RelayRegisterRequest) -> RelayRegisterResponse:
        try:
            return relay_service.register_worker(
                worker_id=payload.worker_id,
                connector_kind=payload.connector_kind,
                hardware_sku=payload.hardware_sku,
                total_gpus=payload.total_gpus,
                free_gpus=payload.free_gpus,
                allowed_tiers=payload.allowed_tiers,
                requested_hours=payload.requested_hours,
                weekly_quota_hours=payload.weekly_quota_hours,
                weekly_quota_used_hours=payload.weekly_quota_used_hours,
                session_ttl_sec=payload.session_ttl_sec,
            )
        except RelayQuotaError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc
        except RelayValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @app.post("/api/relay/jobs/poll", response_model=RelayPollResponse)
    def relay_poll_job(
        payload: RelayPollRequest | None = None,
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> RelayPollResponse:
        token = _extract_bearer_token(authorization)
        try:
            return relay_service.poll_job(
                token,
                allowed_tiers=payload.allowed_tiers if payload is not None else None,
            )
        except RelayAuthError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    @app.post("/api/relay/runs/{run_id}/telemetry", response_model=RelayTelemetryResponse)
    def relay_upload_telemetry(
        run_id: str,
        payload: RelayTelemetryRequest,
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> RelayTelemetryResponse:
        token = _extract_bearer_token(authorization)
        try:
            resp = relay_service.upload_telemetry(
                token,
                run_id,
                payload.table_name,
                payload.rows,
            )
            with reader_lock:
                reader.invalidate()
            return resp
        except RelayAuthError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except RelayNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RelayValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @app.post("/api/relay/runs/{run_id}/checkpoint", response_model=RelayCheckpointResponse)
    def relay_upload_checkpoint(
        run_id: str,
        payload: RelayCheckpointRequest,
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> RelayCheckpointResponse:
        token = _extract_bearer_token(authorization)
        try:
            return relay_service.upload_checkpoint(
                token,
                run_id,
                payload.step,
                payload.payload_base64,
                retention_policy=payload.retention_policy,
            )
        except RelayAuthError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except RelayNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RelayValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @app.post("/api/relay/runs/{run_id}/handoff", response_model=RelayHandoffResponse)
    def relay_handoff(
        run_id: str,
        payload: RelayHandoffRequest,
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> RelayHandoffResponse:
        token = _extract_bearer_token(authorization)
        try:
            return relay_service.handoff_preempted(
                token,
                run_id,
                payload.resume_step,
                reason=payload.reason,
            )
        except RelayAuthError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except RelayNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RelayValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    # -----------------------------------------------------------------------
    # 13. Universal Auto-Ingestion (/api/ingest/*) & RSI Dataset Export (/api/export/*)
    # -----------------------------------------------------------------------

    def _to_ingest_response(rep: Any) -> AutoIngestResponse:
        return AutoIngestResponse(
            dry_run=rep.dry_run,
            files_processed=rep.files_processed,
            files_skipped_unchanged=rep.files_skipped_unchanged,
            experiments_created=rep.experiments_created,
            experiments_updated=rep.experiments_updated,
            runs_created=rep.runs_created,
            runs_updated=rep.runs_updated,
            step_metrics_written=rep.step_metrics_written,
            eval_results_written=rep.eval_results_written,
            resource_profiles_written=rep.resource_profiles_written,
            loss_anomalies_written=rep.loss_anomalies_written,
            error_events_logged=rep.error_events_logged,
            incidents_created_or_linked=rep.incidents_created_or_linked,
            external_models_upserted=rep.external_models_upserted,
            parquet_files_flushed=rep.parquet_files_flushed,
            affected_run_ids=list(rep.affected_run_ids),
            file_results=[
                AutoIngestFileResultItem(**item.model_dump(mode="json"))
                for item in rep.file_results
            ],
            warnings=list(rep.warnings),
        )

    @app.get("/api/ingest/status", response_model=AutoIngestStatusResponse)
    def get_auto_ingest_status() -> AutoIngestStatusResponse:
        state_path = resolve_path(cfg.auto_ingest.state_file, base_dir)
        tracked_count = 0
        if state_path.is_file():
            try:
                raw_state = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(raw_state, dict):
                    tracked_count = len(raw_state)
            except (OSError, json.JSONDecodeError):
                tracked_count = 0
        s3_uri = (
            cfg.artifact_store.remote_uri.strip()
            if cfg.profile.mode == StorageMode.REMOTE
            and cfg.artifact_store.remote_uri.strip().startswith("s3://")
            else ""
        )
        return AutoIngestStatusResponse(
            enabled=cfg.auto_ingest.enabled,
            watch_dirs=list(cfg.auto_ingest.watch_dirs),
            include_extensions=list(cfg.auto_ingest.include_extensions),
            default_eval_suite_id=cfg.auto_ingest.default_eval_suite_id,
            auto_create_incidents=cfg.auto_ingest.auto_create_incidents,
            tracked_files_count=tracked_count,
            state_file=str(state_path),
            s3_artifacts_uri=s3_uri,
        )

    @app.post("/api/ingest/upload", response_model=AutoIngestResponse)
    def ingest_uploaded_artifacts(payload: AutoIngestUploadRequest) -> AutoIngestResponse:
        axis_enum: ExperimentAxis | None = None
        if payload.axis is not None and payload.axis.strip():
            try:
                axis_enum = ExperimentAxis(payload.axis.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Invalid axis '{payload.axis}'.",
                ) from exc

        ingester = UniversalAutoIngester(cfg, base_dir=base_dir, db=db)
        report = ingester.ingest_artifacts(
            [
                IngestArtifactInput(
                    filename=f.filename,
                    content=f.content,
                    format=f.format,
                )
                for f in payload.files
            ],
            run_id=payload.run_id,
            experiment_short_code=payload.experiment_short_code,
            eval_suite_id=payload.eval_suite_id,
            axis=axis_enum,
            dry_run=payload.dry_run,
            auto_create_incidents=payload.auto_create_incidents,
        )
        if not payload.dry_run:
            with reader_lock:
                reader.invalidate()
                reader.refresh(force=True)
        return _to_ingest_response(report)

    @app.post("/api/ingest/scan-path", response_model=AutoIngestResponse)
    def ingest_scan_path(payload: AutoIngestScanPathRequest) -> AutoIngestResponse:
        axis_enum: ExperimentAxis | None = None
        if payload.axis is not None and payload.axis.strip():
            try:
                axis_enum = ExperimentAxis(payload.axis.strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Invalid axis '{payload.axis}'.",
                ) from exc

        target_path = Path(payload.path).expanduser()
        if not target_path.is_absolute() and base_dir is not None:
            target_path = (base_dir / target_path).resolve()
        else:
            target_path = target_path.resolve()

        if not target_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Path does not exist: {target_path}",
            )

        ingester = UniversalAutoIngester(cfg, base_dir=base_dir, db=db)
        report = ingester.scan_path(
            target_path,
            recursive=payload.recursive,
            dry_run=payload.dry_run,
            force=payload.force,
            eval_suite_id=payload.eval_suite_id,
            axis=axis_enum,
        )
        if not payload.dry_run and report.files_processed > 0:
            with reader_lock:
                reader.invalidate()
                reader.refresh(force=True)
        return _to_ingest_response(report)

    @app.post("/api/ingest/scan-s3", response_model=AutoIngestResponse)
    def ingest_scan_s3(payload: AutoIngestScanS3Request) -> AutoIngestResponse:
        ingester = UniversalAutoIngester(cfg, base_dir=base_dir, db=db)
        report = ingester.scan_s3_artifacts(
            prefix=payload.prefix,
            dry_run=payload.dry_run,
            force=payload.force,
            sync_error_events=payload.sync_error_events,
        )
        if not payload.dry_run and (report.files_processed > 0 or report.incidents_created_or_linked > 0):
            with reader_lock:
                reader.invalidate()
                reader.refresh(force=True)
        return _to_ingest_response(report)

    @app.get("/api/export/summary", response_model=DatasetExportSummaryResponse)
    def get_dataset_export_summary(
        include_positive: Annotated[bool, Query()] = True,
        include_negative: Annotated[bool, Query()] = True,
        include_neutral: Annotated[bool, Query()] = True,
        include_raw: Annotated[bool, Query()] = True,
        axis: Annotated[str | None, Query()] = None,
        max_raw_rows_per_table: Annotated[int, Query(ge=0, le=200_000)] = 5000,
    ) -> DatasetExportSummaryResponse:
        opts = DatasetExportOptions(
            include_positive=include_positive,
            include_negative=include_negative,
            include_neutral=include_neutral,
            include_raw=include_raw,
            axis=axis,
            max_raw_rows_per_table=max_raw_rows_per_table,
        )
        with reader_lock:
            exporter = RsiDatasetExporter(
                cfg,
                base_dir=base_dir,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
            )
            summary = exporter.get_summary(opts)
        return DatasetExportSummaryResponse(**summary.model_dump(mode="json"))

    @app.get("/api/export/dataset")
    def download_rsi_dataset(
        fmt: Annotated[ExportFormat, Query(alias="format")] = "zip",
        include_positive: Annotated[bool, Query()] = True,
        include_negative: Annotated[bool, Query()] = True,
        include_neutral: Annotated[bool, Query()] = True,
        include_raw: Annotated[bool, Query()] = True,
        axis: Annotated[str | None, Query()] = None,
        max_raw_rows_per_table: Annotated[int, Query(ge=0, le=200_000)] = 5000,
    ) -> Response:
        opts = DatasetExportOptions(
            include_positive=include_positive,
            include_negative=include_negative,
            include_neutral=include_neutral,
            include_raw=include_raw,
            axis=axis,
            max_raw_rows_per_table=max_raw_rows_per_table,
        )
        with reader_lock:
            exporter = RsiDatasetExporter(
                cfg,
                base_dir=base_dir,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
            )
            raw_bytes, media_type, filename, summary = exporter.serialize_export(
                fmt=fmt, options=opts
            )
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        return Response(
            content=raw_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Reishi-Export-Records": str(summary.total_records),
                "X-Reishi-Export-Pairs": str(summary.preference_pairs),
                "X-Reishi-Export-Sha256": sha256,
                "X-Reishi-Sealed-Audit-Excluded": "true",
            },
        )

    # -----------------------------------------------------------------------
    # 14. Google Colab CLI OAuth & Session Orchestration (/api/colab/*)
    # -----------------------------------------------------------------------

    @app.get("/api/colab/auth/status", response_model=ColabAuthStatusResponse)
    def get_colab_auth_status(
        include_usage: Annotated[bool, Query()] = True,
    ) -> ColabAuthStatusResponse:
        st = colab_mgr.get_auth_status(include_usage=include_usage)
        return ColabAuthStatusResponse(**st.model_dump())

    @app.post("/api/colab/auth/oauth/start", response_model=ColabOAuthStartResponse)
    def start_colab_oauth() -> ColabOAuthStartResponse:
        res = colab_mgr.start_oauth_login()
        return ColabOAuthStartResponse(**res.model_dump())

    @app.get("/api/colab/sessions", response_model=ColabSessionListResponse)
    def list_colab_sessions() -> ColabSessionListResponse:
        data = colab_mgr.list_sessions()
        return ColabSessionListResponse(
            cli_installed=bool(data["cli_installed"]),
            authenticated=bool(data["authenticated"]),
            usage_summary=data.get("usage_summary"),
            sessions=[ColabSessionItem(**item) for item in data.get("sessions", [])],
        )

    @app.post(
        "/api/colab/sessions",
        response_model=ColabSessionItem,
        status_code=status.HTTP_201_CREATED,
    )
    def start_colab_session(payload: ColabSessionStartRequest) -> ColabSessionItem:
        try:
            info = colab_mgr.start_session(
                payload.session_name,
                gpu=payload.gpu,
                tpu=payload.tpu,
                high_mem=payload.high_mem,
                experiment_id=payload.experiment_id,
                run_id=payload.run_id,
                configure_ssh=payload.configure_ssh,
                bootstrap_export_cell=payload.bootstrap_export_cell,
                create_notebook=payload.create_notebook,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except ColabCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return ColabSessionItem(**info.model_dump())

    @app.post("/api/colab/sessions/{session_name}/exec", response_model=ColabExecResponse)
    def exec_colab_session(
        session_name: str,
        payload: ColabExecRequest,
    ) -> ColabExecResponse:
        try:
            if payload.mode == "ssh":
                result = colab_mgr.exec_ssh(
                    session_name,
                    payload.code_or_command,
                    timeout_sec=payload.timeout_sec,
                    notebook_id=payload.notebook_id,
                    append_to_notebook=payload.append_to_notebook,
                    run_id=payload.run_id,
                    eval_suite_id=payload.eval_suite_id,
                    ingest_logs=payload.ingest_logs,
                )
            else:
                result = colab_mgr.exec_kernel(
                    session_name,
                    payload.code_or_command,
                    timeout_sec=payload.timeout_sec,
                    capture_image=payload.capture_image,
                    notebook_id=payload.notebook_id,
                    append_to_notebook=payload.append_to_notebook,
                    run_id=payload.run_id,
                    eval_suite_id=payload.eval_suite_id,
                    ingest_logs=payload.ingest_logs,
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except ColabCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        if result.ingested_steps > 0 or result.ingested_evals > 0:
            _invalidate_and_refresh_reader()

        return ColabExecResponse(**result.model_dump())

    @app.post("/api/colab/sessions/{session_name}/stop", response_model=ColabStopResponse)
    def stop_colab_session(
        session_name: str,
        payload: ColabStopRequest | None = None,
    ) -> ColabStopResponse:
        opts = payload if payload is not None else ColabStopRequest()
        try:
            if opts.restart_only:
                res = colab_mgr.restart_kernel(session_name)
                return ColabStopResponse(
                    session_name=str(res["session_name"]),
                    action="restart_kernel",
                    ok=bool(res.get("restarted", True)),
                    detail=str(res.get("detail", "Kernel restarted.")),
                )
            res = colab_mgr.stop_session(
                session_name,
                remove_ssh_config=opts.remove_ssh_config,
            )
            return ColabStopResponse(
                session_name=str(res["session_name"]),
                action="stop",
                ok=bool(res.get("stopped", True)),
                detail=str(res.get("detail", "Session stopped.")),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except ColabCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

    # -----------------------------------------------------------------------
    # 15. Tailscale SSH / Remote Accelerator Notebook Hosts (/api/remote-hosts/*)
    # -----------------------------------------------------------------------

    @app.get("/api/remote-hosts", response_model=RemoteHostListResponse)
    def list_remote_hosts() -> RemoteHostListResponse:
        data = ssh_mgr.list_sessions()
        return RemoteHostListResponse(
            configured_hosts=[
                RemoteHostConfigItem(**item) for item in data.get("configured_hosts", [])
            ],
            sessions=[RemoteSessionItem(**item) for item in data.get("sessions", [])],
        )

    @app.get("/api/remote-hosts/sessions", response_model=RemoteHostListResponse)
    def list_remote_host_sessions(
        host_id: Annotated[str | None, Query()] = None,
    ) -> RemoteHostListResponse:
        try:
            data = ssh_mgr.list_sessions(host_id=host_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        return RemoteHostListResponse(
            configured_hosts=[
                RemoteHostConfigItem(**item) for item in data.get("configured_hosts", [])
            ],
            sessions=[RemoteSessionItem(**item) for item in data.get("sessions", [])],
        )

    @app.post(
        "/api/remote-hosts/sessions",
        response_model=RemoteSessionItem,
        status_code=status.HTTP_201_CREATED,
    )
    def start_remote_host_session(payload: RemoteSessionStartRequest) -> RemoteSessionItem:
        try:
            info = ssh_mgr.start_session(
                payload.host_id,
                payload.session_name,
                runtime_mode=payload.runtime_mode,
                docker_image=payload.docker_image,
                experiment_id=payload.experiment_id,
                run_id=payload.run_id,
                bootstrap_export_cell=payload.bootstrap_export_cell,
                create_notebook=payload.create_notebook,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except RemoteSshHostError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return RemoteSessionItem(**info.model_dump())

    @app.post("/api/remote-hosts/{host_id}/probe", response_model=RemoteHostProbeResponse)
    def probe_remote_host(host_id: str) -> RemoteHostProbeResponse:
        try:
            probe = ssh_mgr.probe_host(host_id)
        except ValueError as exc:
            msg = str(exc)
            code = (
                status.HTTP_404_NOT_FOUND
                if "unknown" in msg.lower()
                else status.HTTP_422_UNPROCESSABLE_CONTENT
            )
            raise HTTPException(status_code=code, detail=msg) from exc
        except RemoteSshHostError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return RemoteHostProbeResponse(**probe.model_dump())

    @app.post(
        "/api/remote-hosts/{host_id}/sessions/{session_name}/exec",
        response_model=RemoteExecResponse,
    )
    def exec_remote_host_session(
        host_id: str,
        session_name: str,
        payload: RemoteExecRequest,
    ) -> RemoteExecResponse:
        try:
            if payload.mode == "shell":
                result = ssh_mgr.exec_shell(
                    host_id,
                    session_name,
                    payload.code_or_command,
                    in_container=payload.in_container,
                    timeout_sec=payload.timeout_sec,
                    notebook_id=payload.notebook_id,
                    append_to_notebook=payload.append_to_notebook,
                    run_id=payload.run_id,
                    eval_suite_id=payload.eval_suite_id,
                    ingest_logs=payload.ingest_logs,
                )
            else:
                result = ssh_mgr.exec_cell(
                    host_id,
                    session_name,
                    payload.code_or_command,
                    timeout_sec=payload.timeout_sec,
                    capture_image=payload.capture_image,
                    notebook_id=payload.notebook_id,
                    append_to_notebook=payload.append_to_notebook,
                    run_id=payload.run_id,
                    eval_suite_id=payload.eval_suite_id,
                    ingest_logs=payload.ingest_logs,
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except RemoteSshHostError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        if result.ingested_steps > 0 or result.ingested_evals > 0:
            _invalidate_and_refresh_reader()

        return RemoteExecResponse(**result.model_dump())

    @app.post(
        "/api/remote-hosts/{host_id}/sessions/{session_name}/stop",
        response_model=RemoteStopResponse,
    )
    def stop_remote_host_session(
        host_id: str,
        session_name: str,
        payload: RemoteStopRequest | None = None,
    ) -> RemoteStopResponse:
        opts = payload if payload is not None else RemoteStopRequest()
        try:
            if opts.restart_only:
                res = ssh_mgr.restart_kernel(host_id, session_name)
                return RemoteStopResponse(
                    host_id=str(res.get("host_id", host_id)),
                    session_name=str(res.get("session_name", session_name)),
                    action="restart_kernel",
                    ok=bool(res.get("restarted", True)),
                    detail=str(res.get("detail", "Kernel restarted.")),
                )
            res = ssh_mgr.stop_session(host_id, session_name)
            return RemoteStopResponse(
                host_id=str(res.get("host_id", host_id)),
                session_name=str(res.get("session_name", session_name)),
                action="stop",
                ok=bool(res.get("stopped", True)),
                detail=str(res.get("detail", "Session stopped.")),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except RemoteSshHostError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

    # -----------------------------------------------------------------------
    # 16. Lightning.ai CLI OAuth & Studios Orchestration (/api/lightning/*)
    # -----------------------------------------------------------------------

    @app.get("/api/lightning/auth/status", response_model=LightningAuthStatusResponse)
    def get_lightning_auth_status() -> LightningAuthStatusResponse:
        st = lightning_mgr.get_auth_status()
        return LightningAuthStatusResponse(**st.model_dump())

    @app.post("/api/lightning/auth/oauth/start", response_model=LightningOAuthStartResponse)
    def start_lightning_oauth(
        force_restart: Annotated[bool, Query()] = False,
    ) -> LightningOAuthStartResponse:
        res = lightning_mgr.start_oauth_login(force_restart=force_restart)
        return LightningOAuthStartResponse(**res.model_dump())

    @app.post("/api/lightning/auth/oauth/complete", response_model=LightningAuthStatusResponse)
    def complete_lightning_oauth(
        payload: LightningOAuthCompleteRequest,
    ) -> LightningAuthStatusResponse:
        try:
            st = lightning_mgr.complete_oauth_login(payload.code)
        except (ValueError, LightningCliError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from None
        return LightningAuthStatusResponse(**st.model_dump())

    @app.get("/api/lightning/studios", response_model=LightningStudioListResponse)
    def list_lightning_studios(
        teamspace: Annotated[str | None, Query()] = None,
    ) -> LightningStudioListResponse:
        try:
            data = lightning_mgr.list_studios(teamspace=teamspace)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        return LightningStudioListResponse(
            cli_installed=bool(data["cli_installed"]),
            authenticated=bool(data["authenticated"]),
            username=data.get("username"),
            email=data.get("email"),
            teamspace=data.get("teamspace"),
            studios=[LightningStudioItem(**item) for item in data.get("studios", [])],
        )

    @app.post(
        "/api/lightning/studios",
        response_model=LightningStudioItem,
        status_code=status.HTTP_201_CREATED,
    )
    def start_lightning_studio(payload: LightningStudioStartRequest) -> LightningStudioItem:
        try:
            info = lightning_mgr.start_studio(
                payload.studio_name,
                machine=payload.machine,
                teamspace=payload.teamspace,
                interruptible=payload.interruptible,
                experiment_id=payload.experiment_id,
                run_id=payload.run_id,
                configure_ssh=payload.configure_ssh,
                bootstrap_export_cell=payload.bootstrap_export_cell,
                create_notebook=payload.create_notebook,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except LightningCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return LightningStudioItem(**info.model_dump())

    @app.post(
        "/api/lightning/studios/{studio_name}/switch-machine",
        response_model=LightningStudioItem,
    )
    def switch_lightning_studio_machine(
        studio_name: str,
        payload: LightningSwitchMachineRequest,
    ) -> LightningStudioItem:
        try:
            info = lightning_mgr.switch_machine(
                studio_name,
                payload.machine,
                interruptible=payload.interruptible,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except LightningCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        return LightningStudioItem(**info.model_dump())

    @app.post(
        "/api/lightning/studios/{studio_name}/exec",
        response_model=LightningExecResponse,
    )
    def exec_lightning_studio(
        studio_name: str,
        payload: LightningExecRequest,
    ) -> LightningExecResponse:
        try:
            if payload.mode == "shell":
                result = lightning_mgr.exec_shell(
                    studio_name,
                    payload.code_or_command,
                    timeout_sec=payload.timeout_sec,
                    notebook_id=payload.notebook_id,
                    append_to_notebook=payload.append_to_notebook,
                    run_id=payload.run_id,
                    eval_suite_id=payload.eval_suite_id,
                    ingest_logs=payload.ingest_logs,
                )
            else:
                result = lightning_mgr.exec_kernel(
                    studio_name,
                    payload.code_or_command,
                    timeout_sec=payload.timeout_sec,
                    capture_image=payload.capture_image,
                    notebook_id=payload.notebook_id,
                    append_to_notebook=payload.append_to_notebook,
                    run_id=payload.run_id,
                    eval_suite_id=payload.eval_suite_id,
                    ingest_logs=payload.ingest_logs,
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except LightningCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        if result.ingested_steps > 0 or result.ingested_evals > 0:
            _invalidate_and_refresh_reader()

        return LightningExecResponse(**result.model_dump())

    @app.post(
        "/api/lightning/studios/{studio_name}/stop",
        response_model=LightningStopResponse,
    )
    def stop_lightning_studio(
        studio_name: str,
        payload: LightningStopRequest | None = None,
    ) -> LightningStopResponse:
        opts = payload if payload is not None else LightningStopRequest()
        try:
            if opts.restart_only:
                res = lightning_mgr.restart_kernel(studio_name)
                return LightningStopResponse(
                    studio_name=str(res.get("studio_name", studio_name)),
                    action="restart_kernel",
                    ok=bool(res.get("restarted", True)),
                    detail=str(res.get("detail", "Kernel restarted.")),
                )
            res = lightning_mgr.stop_studio(
                studio_name,
                remove_ssh_config=opts.remove_ssh_config,
            )
            return LightningStopResponse(
                studio_name=str(res.get("studio_name", studio_name)),
                action="stop",
                ok=bool(res.get("stopped", True)),
                detail=str(res.get("detail", "Studio stopped.")),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except LightningCliError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

    # -----------------------------------------------------------------------
    # 17. Deterministic Integrity Linter & Adaptive Learning Engine (/api/integrity/*)
    # -----------------------------------------------------------------------

    @app.get("/api/integrity/report", response_model=IntegrityReportResponse)
    def get_integrity_report(
        include_info: Annotated[bool, Query()] = False,
        include_dismissed: Annotated[bool, Query()] = False,
        learn: Annotated[bool, Query()] = False,
        limit: Annotated[int, Query(ge=1, le=2000)] = 300,
    ) -> IntegrityReportResponse:
        with reader_lock:
            reader.refresh()
            report = integrity_auditor.audit_archive(
                include_info=include_info,
                include_dismissed=include_dismissed,
                persist_alerts=False,
                learn=learn,
                limit_findings=limit,
            )
        return IntegrityReportResponse.model_validate(report.model_dump(mode="json"))

    @app.post("/api/integrity/scan", response_model=IntegrityReportResponse)
    def run_integrity_scan(
        payload: IntegrityScanRequest | None = None,
    ) -> IntegrityReportResponse:
        opts = payload if payload is not None else IntegrityScanRequest()
        with reader_lock:
            reader.invalidate()
            reader.refresh(force=True)
            report = integrity_auditor.audit_archive(
                include_info=opts.include_info,
                include_dismissed=opts.include_dismissed,
                persist_alerts=opts.persist_alerts,
                learn=opts.learn,
                limit_findings=opts.limit_findings,
            )
        return IntegrityReportResponse.model_validate(report.model_dump(mode="json"))

    @app.get(
        "/api/integrity/runs/{run_id}",
        response_model=EntityIntegritySummaryResponse,
    )
    def get_run_integrity(
        run_id: str,
        include_info: Annotated[bool, Query()] = True,
    ) -> EntityIntegritySummaryResponse:
        with reader_lock:
            reader.refresh()
            try:
                summary = integrity_auditor.audit_run(run_id, include_info=include_info)
            except LookupError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
        return EntityIntegritySummaryResponse.model_validate(summary.model_dump(mode="json"))

    @app.get(
        "/api/integrity/experiments/{exp_id}",
        response_model=EntityIntegritySummaryResponse,
    )
    def get_experiment_integrity(
        exp_id: str,
        include_info: Annotated[bool, Query()] = True,
    ) -> EntityIntegritySummaryResponse:
        exp = archive_repo.get_experiment(exp_id)
        if exp is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Experiment '{exp_id}' not found.",
            )
        with reader_lock:
            reader.refresh()
            try:
                summary = integrity_auditor.audit_experiment(
                    exp.experiment_id, include_info=include_info
                )
            except LookupError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
        return EntityIntegritySummaryResponse.model_validate(summary.model_dump(mode="json"))

    @app.post("/api/integrity/feedback", response_model=IntegrityFeedbackResponse)
    def post_integrity_feedback(
        payload: IntegrityFeedbackRequest,
    ) -> IntegrityFeedbackResponse:
        if (
            not payload.finding_id.strip()
            or not payload.rule_id.strip()
            or not payload.entity_id.strip()
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="finding_id, rule_id, and entity_id must not be blank.",
            )
        with reader_lock:
            model, feedback = integrity_auditor.record_feedback(
                finding_id=payload.finding_id,
                rule_id=payload.rule_id,
                entity_type=payload.entity_type,
                entity_id=payload.entity_id,
                verdict=payload.verdict,
                note=payload.note,
                recorded_by=payload.recorded_by,
            )
        return IntegrityFeedbackResponse(
            feedback=FeedbackRecordItem.model_validate(feedback.model_dump(mode="json")),
            learned_model=LearnedProjectModelResponse.model_validate(
                model.model_dump(mode="json")
            ),
        )

    @app.post(
        "/api/integrity/rules",
        response_model=CustomIntegrityRuleMutationResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_integrity_rule(
        payload: CustomIntegrityRuleCreateRequest,
    ) -> CustomIntegrityRuleMutationResponse:
        try:
            rule = CustomIntegrityRule(
                rule_id=payload.rule_id.strip(),
                title=payload.title.strip(),
                target=payload.target,
                field_name=payload.field_name.strip(),
                operator=payload.operator,
                threshold_value=payload.threshold_value,
                severity=payload.severity,
                when_axis=(
                    payload.when_axis.strip()
                    if payload.when_axis and payload.when_axis.strip()
                    else None
                ),
                when_verdict=(
                    payload.when_verdict.strip()
                    if payload.when_verdict and payload.when_verdict.strip()
                    else None
                ),
                when_tier=(
                    payload.when_tier.strip()
                    if payload.when_tier and payload.when_tier.strip()
                    else None
                ),
                rationale=payload.rationale,
                enabled=payload.enabled,
                created_by=payload.created_by.strip() or "human",
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        with reader_lock:
            model = integrity_auditor.teach_rule(rule)
        return CustomIntegrityRuleMutationResponse(
            rule=CustomIntegrityRuleItem.model_validate(rule.model_dump(mode="json")),
            learned_model=LearnedProjectModelResponse.model_validate(
                model.model_dump(mode="json")
            ),
        )

    @app.delete(
        "/api/integrity/rules/{rule_id}",
        response_model=CustomIntegrityRuleDeleteResponse,
    )
    def delete_integrity_rule(rule_id: str) -> CustomIntegrityRuleDeleteResponse:
        with reader_lock:
            model, deleted = integrity_auditor.delete_rule(rule_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Custom integrity rule '{rule_id}' not found.",
            )
        return CustomIntegrityRuleDeleteResponse(
            rule_id=rule_id,
            deleted=True,
            learned_model=LearnedProjectModelResponse.model_validate(
                model.model_dump(mode="json")
            ),
        )

    # -----------------------------------------------------------------------
    # 18. Approvals Inbox, Graduation PRs & Push Webhook Notifications
    # -----------------------------------------------------------------------

    @app.get("/api/approvals", response_model=ApprovalListResponse)
    def list_approvals(
        status_filter: Annotated[ApprovalStatus | None, Query(alias="status")] = None,
        request_kind: Annotated[ApprovalKind | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> ApprovalListResponse:
        pending_count, items = approval_service.list_approvals(
            status=status_filter,
            request_kind=request_kind,
            limit=limit,
        )
        return ApprovalListResponse(
            pending_count=pending_count,
            approvals=[
                ApprovalRequestItem.model_validate(item.model_dump(mode="json"))
                for item in items
            ],
        )

    @app.post(
        "/api/approvals/{approval_id}/decide",
        response_model=ApprovalDecisionResponse,
    )
    def decide_approval(
        approval_id: str,
        payload: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResponse:
        with reader_lock:
            reader.refresh()
            try:
                outcome = approval_service.decide_approval(
                    approval_id,
                    payload.decision,
                    decided_by=payload.decided_by,
                    note=payload.note,
                    execute_action=payload.execute_action,
                    open_graduation_pr=payload.open_graduation_pr,
                    head_branch=payload.head_branch,
                )
            except LookupError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc
        return ApprovalDecisionResponse.model_validate(outcome.model_dump(mode="json"))

    @app.get("/api/notifications/status", response_model=NotificationStatusResponse)
    def get_notification_status() -> NotificationStatusResponse:
        return NotificationStatusResponse.model_validate(notifier.status())

    @app.post("/api/notifications/test", response_model=WebhookDeliveryResponse)
    def send_test_notification(
        payload: WebhookTestRequest | None = None,
    ) -> WebhookDeliveryResponse:
        opts = payload if payload is not None else WebhookTestRequest()
        result = notifier.send_event(
            "test",
            title=opts.title,
            message=opts.message,
            severity="info",
            force=True,
        )
        return WebhookDeliveryResponse.model_validate(result.model_dump(mode="json"))

    @app.post("/api/graduation-pr", response_model=GraduationPrResponse)
    def open_graduation_pr(
        payload: GraduationPrRequest,
    ) -> GraduationPrResponse:
        with reader_lock:
            reader.refresh()
            try:
                outcome = approval_service.open_graduation_pr_for_run(
                    run_id=payload.run_id,
                    experiment_id_or_code=payload.experiment_id_or_code,
                    head_branch=payload.head_branch,
                    base_branch=payload.base_branch,
                    draft=payload.draft,
                )
            except LookupError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
        return GraduationPrResponse.model_validate(outcome.model_dump(mode="json"))

    # -----------------------------------------------------------------------
    # 19. Academic Literature (arXiv / HF Daily Papers) & Cross-Paper Synthesis
    # -----------------------------------------------------------------------

    @app.get("/api/literature/presets", response_model=LiteraturePresetsResponse)
    def list_literature_presets() -> LiteraturePresetsResponse:
        items = [
            LiteraturePresetItem(
                preset_id=pid,
                label=str(meta["label"]),
                description=str(meta["description"]),
                categories=[str(c) for c in (meta["categories"] if isinstance(meta["categories"], (list, tuple)) else [])],
            )
            for pid, meta in ARXIV_FOCUS_PRESETS.items()
        ]
        return LiteraturePresetsResponse(presets=items)

    @app.get("/api/literature/papers", response_model=PaperListResponse)
    def list_literature_papers(
        axis: Annotated[str | None, Query()] = None,
        mechanism: Annotated[str | None, Query()] = None,
        search: Annotated[str | None, Query()] = None,
        min_multiplier_score: Annotated[float, Query(ge=0.0, le=1.0)] = 0.0,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> PaperListResponse:
        papers = lit_recommender.store.list_papers(
            axis=axis,
            mechanism=mechanism,
            search=search,
            min_multiplier_score=min_multiplier_score,
            limit=limit,
        )
        return PaperListResponse(count=len(papers), papers=papers)

    @app.post("/api/literature/search", response_model=ArxivSearchResponse)
    def search_literature_papers(payload: ArxivSearchRequest) -> ArxivSearchResponse:
        try:
            res = lit_recommender.search_and_ingest_arxiv(
                query=payload.query,
                focus=payload.focus,
                categories=payload.categories,
                arxiv_ids=payload.arxiv_ids,
                include_hf_daily=payload.include_hf_daily,
                max_results=payload.max_results,
                sort_by=payload.sort_by,
                persist=payload.persist,
                min_multiplier_score=payload.min_multiplier_score,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except LiteratureFeedError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return ArxivSearchResponse.model_validate(res.model_dump(mode="json"))

    @app.post(
        "/api/literature/papers/{paper_id:path}/fetch-sections",
        response_model=AcademicPaperRecord,
    )
    def fetch_literature_paper_sections(paper_id: str) -> AcademicPaperRecord:
        try:
            rec = lit_recommender.fetch_paper_details(
                paper_id,
                fetch_sections=True,
                persist=True,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except (ValueError, LiteratureFeedError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return rec

    @app.get("/api/literature/recommendations", response_model=PaperRecommendationListResponse)
    def list_literature_recommendations(
        kind: Annotated[RecommendationKind | None, Query()] = None,
        axis: Annotated[str | None, Query()] = None,
        status_filter: Annotated[RecommendationStatus | None, Query(alias="status")] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> PaperRecommendationListResponse:
        recs = lit_recommender.store.list_recommendations(
            kind=kind,
            axis=axis,
            status=status_filter,
            limit=limit,
        )
        return PaperRecommendationListResponse(
            count=len(recs),
            recommendations=recs,
            kind_filter=kind,
            status_filter=status_filter,
        )

    @app.post("/api/literature/recommend", response_model=PaperRecommendationBatchResponse)
    def recommend_literature_papers(
        payload: PaperRecommendRequest,
    ) -> PaperRecommendationBatchResponse:
        with reader_lock:
            reader.refresh()
            try:
                batch = lit_recommender.recommend_papers(
                    goal=payload.goal,
                    focus=payload.focus,
                    target_axis=payload.target_axis,
                    include_live_search=payload.include_live_search,
                    max_live_results=payload.max_live_results,
                    top_k=payload.top_k,
                    persist=payload.persist,
                )
            except LiteratureFeedError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=str(exc),
                ) from exc
        api_cache.invalidate_all()
        return PaperRecommendationBatchResponse.model_validate(batch.model_dump(mode="json"))

    @app.post("/api/literature/synthesize", response_model=PaperRecommendationBatchResponse)
    def synthesize_literature_combo(
        payload: PaperSynthesizeRequest,
    ) -> PaperRecommendationBatchResponse:
        with reader_lock:
            reader.refresh()
            try:
                batch = lit_recommender.synthesize_cross_paper_recommendations(
                    paper_ids=payload.paper_ids,
                    goal=payload.goal,
                    target_axes=payload.target_axes,
                    combine_with_archive=payload.combine_with_archive,
                    max_combos=payload.max_combos,
                    use_llm=payload.use_llm,
                    enqueue_to_inbox=payload.enqueue_to_inbox,
                    persist=True,
                    created_by="web_synthesizer",
                )
            except LookupError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
            except LiteratureFeedError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=str(exc),
                ) from exc
        api_cache.invalidate_all()
        return PaperRecommendationBatchResponse.model_validate(batch.model_dump(mode="json"))

    @app.post(
        "/api/literature/recommendations/{recommendation_id}/queue",
        response_model=PaperRecommendationRecord,
    )
    def queue_literature_recommendation(
        recommendation_id: str,
        payload: QueueRecommendationRequest | None = None,
    ) -> PaperRecommendationRecord:
        opts = payload if payload is not None else QueueRecommendationRequest()
        try:
            rec = lit_recommender.queue_recommendation_to_inbox(
                recommendation_id,
                priority_override=opts.priority_override,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return rec

    @app.post(
        "/api/literature/recommendations/{recommendation_id}/dismiss",
        response_model=PaperRecommendationRecord,
    )
    def dismiss_literature_recommendation(
        recommendation_id: str,
    ) -> PaperRecommendationRecord:
        try:
            rec = lit_recommender.dismiss_recommendation(recommendation_id)
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return rec

    # -----------------------------------------------------------------------
    # Zone-B Recursive Self-Improving Harness, Guard, Replay & Protocols
    # -----------------------------------------------------------------------

    @app.get("/api/harness/state")
    def get_harness_state_route(
        branch_limit: Annotated[int, Query(ge=1, le=200)] = 40,
    ) -> dict[str, Any]:
        with reader_lock:
            reader.refresh()
            return harness_service.get_state(branch_limit=branch_limit)

    @app.get("/api/harness/evidence")
    def get_harness_evidence_route(
        max_branches: Annotated[int, Query(ge=1, le=50)] = 12,
        max_experiments: Annotated[int, Query(ge=1, le=100)] = 20,
        max_traces: Annotated[int, Query(ge=1, le=200)] = 40,
    ) -> dict[str, Any]:
        with reader_lock:
            reader.refresh()
            return harness_service.package_allowlisted_evidence(
                max_branches=max_branches,
                max_experiments=max_experiments,
                max_traces=max_traces,
            ).model_dump(mode="json")

    @app.post("/api/harness/propose")
    def propose_harness_edit_route(payload: HarnessProposeRequest) -> dict[str, Any]:
        comp_list = (
            list(payload.components)
            if payload.components
            else sorted(set(payload.file_updates.keys()) | set(payload.deleted_files))
        )
        manifest = ChangeManifest(
            mechanism=payload.mechanism,
            change=payload.change,
            components=comp_list or ["memory.md"],
            expected={
                gate: GateExpectation(
                    direction=spec.direction,
                    size=spec.size,
                    why=spec.why,
                )
                for gate, spec in payload.expected.items()
            },
        )
        try:
            outcome = harness_service.propose_edit(
                scope=payload.scope,
                file_updates=payload.file_updates,
                deleted_files=payload.deleted_files,
                change_manifest=manifest,
                created_by=payload.created_by,
                parent_version_id=payload.parent_version_id,
                forbidden_tokens=payload.forbidden_tokens,
                run_shuffled_audit=payload.run_shuffled_audit,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        out = outcome.model_dump(mode="json")
        if "branch" in out and isinstance(out["branch"], dict):
            out["branch"].pop("candidate_files", None)
        return out

    @app.post("/api/harness/branches/{branch_id}/replay")
    def replay_harness_branch_route(
        branch_id: str,
        payload: HarnessReplayRequest | None = None,
    ) -> dict[str, Any]:
        req = payload if payload is not None else HarnessReplayRequest()
        obs = [
            GateMetricObservation(
                gate=o.gate,
                incumbent_scores=o.incumbent_scores,
                candidate_scores=o.candidate_scores,
                higher_is_better=o.higher_is_better,
                reliable_pass_threshold=o.reliable_pass_threshold,
                shadow_twin_scores=o.shadow_twin_scores,
            )
            for o in req.observations
        ]
        try:
            verdict, branch = harness_service.replay_candidate(
                branch_id,
                observations=obs or None,
                primary_gate=req.primary_gate,
                min_se_multiple=req.min_se_multiple,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return {
            "verdict": verdict.model_dump(mode="json"),
            "branch": branch.model_dump(mode="json", exclude={"candidate_files"}),
        }

    @app.post("/api/harness/branches/{branch_id}/promote")
    def promote_harness_branch_route(
        branch_id: str,
        payload: HarnessPromoteRequest | None = None,
    ) -> dict[str, Any]:
        req = payload if payload is not None else HarnessPromoteRequest()
        try:
            version, branch = harness_service.promote_candidate(
                branch_id,
                actor=req.actor,
                force=req.force,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return {
            "version": version.model_dump(mode="json", exclude={"files"}),
            "branch": branch.model_dump(mode="json", exclude={"candidate_files"}),
        }

    @app.post("/api/harness/rollback")
    def rollback_harness_route(payload: HarnessRollbackRequest) -> dict[str, Any]:
        try:
            version, branch = harness_service.rollback(
                payload.target_version_id,
                reason=payload.reason,
                actor=payload.actor,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return {
            "version": version.model_dump(mode="json", exclude={"files"}),
            "branch": branch.model_dump(mode="json", exclude={"candidate_files"}),
        }

    @app.post("/api/harness/graft")
    def graft_harness_route(payload: HarnessGraftRequest) -> dict[str, Any]:
        res = harness_service.graft_branches(
            payload.branch_a_id,
            payload.branch_b_id,
            actor=payload.actor,
        )
        api_cache.invalidate_all()
        out = res.model_dump(mode="json")
        if out.get("branch") and isinstance(out["branch"], dict):
            out["branch"].pop("candidate_files", None)
        return out

    @app.post("/api/harness/protocols/freeze")
    def freeze_protocol_route(payload: ProtocolFreezeRequest) -> dict[str, Any]:
        try:
            rec = harness_service.freeze_protocol(
                payload.campaign_id,
                extra_files=payload.extra_files,
                notes=payload.notes,
                created_by=payload.created_by,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        api_cache.invalidate_all()
        return rec.model_dump(mode="json")

    @app.post("/api/harness/protocols/verify")
    def verify_protocol_route(payload: ProtocolVerifyRequest) -> dict[str, Any]:
        return harness_service.verify_protocol(
            payload.campaign_id,
            extra_files=payload.extra_files,
            allow_protocol_change=payload.allow_protocol_change,
        ).model_dump(mode="json")

    @app.post("/api/harness/budget/lookahead")
    def check_lookahead_budget_route(payload: LookaheadBudgetRequest) -> dict[str, Any]:
        return budget_enforcer.check_lookahead_affordability(
            candidate_gpu_hours=payload.candidate_gpu_hours,
            confirmation_runs=payload.confirmation_runs,
            eval_gpu_hours_per_run=payload.eval_gpu_hours_per_run,
            estimated_api_cost_usd=payload.estimated_api_cost_usd,
            daily_api_cost_used_usd=payload.daily_api_cost_used_usd,
            requested_arms=payload.requested_arms,
        ).model_dump(mode="json")

    # -----------------------------------------------------------------------
    # Closed-Loop Recursion & Feedback Engine (/api/recursion/*)
    # -----------------------------------------------------------------------

    @app.get("/api/recursion/status")
    def get_recursion_status_route(
        cycle_limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        with reader_lock:
            return recursion_engine.get_status(
                scheduler_status=recursion_scheduler.status(),
                cycle_limit=cycle_limit,
            ).model_dump(mode="json")

    @app.post("/api/recursion/run-cycle")
    def run_recursion_cycle_route(
        payload: RecursionRunCycleRequest | None = None,
    ) -> dict[str, Any]:
        req = payload if payload is not None else RecursionRunCycleRequest()
        opts = RecursionCycleOptions(
            trigger="manual_api",
            dry_run=req.dry_run,
            promotion_mode=req.promotion_mode,
            skip_if_unchanged=req.skip_if_unchanged,
            auto_ingest=req.auto_ingest,
            close_runs=req.close_runs,
            synthesize_ideas=req.synthesize_ideas,
            distill_memory=req.distill_memory,
            distill_guardrails=req.distill_guardrails,
            evolve_ranker=req.evolve_ranker,
            calibrate_integrity=req.calibrate_integrity,
            rerank_inbox=req.rerank_inbox,
            sync_literature=req.sync_literature,
            rollback_watchdog=req.rollback_watchdog,
            max_skeptic_backfill=req.max_skeptic_backfill,
            max_ideas_to_spawn=req.max_ideas_to_spawn,
            k_folds=req.k_folds,
            max_overfit_gap=req.max_overfit_gap,
        )
        with reader_lock:
            rec = recursion_engine.run_cycle(opts)
        if not req.dry_run and not rec.noop_skipped:
            api_cache.invalidate_all()
        return rec.model_dump(mode="json")

    @app.post("/api/recursion/verify")
    def verify_recursion_determinism_route() -> dict[str, Any]:
        with reader_lock:
            report = recursion_engine.verify_determinism()
        return report.model_dump(mode="json")

    @app.post("/api/recursion/scheduler")
    def configure_recursion_scheduler_route(
        payload: RecursionSchedulerConfigureRequest,
    ) -> dict[str, Any]:
        opts = RecursionCycleOptions(
            trigger="scheduler",
            dry_run=False,
            promotion_mode=payload.promotion_mode,
            skip_if_unchanged=payload.skip_if_unchanged,
            auto_ingest=payload.auto_ingest,
            close_runs=payload.close_runs,
            synthesize_ideas=payload.synthesize_ideas,
            distill_memory=payload.distill_memory,
            distill_guardrails=payload.distill_guardrails,
            evolve_ranker=payload.evolve_ranker,
            calibrate_integrity=payload.calibrate_integrity,
            rerank_inbox=payload.rerank_inbox,
            sync_literature=payload.sync_literature,
            rollback_watchdog=payload.rollback_watchdog,
            k_folds=payload.k_folds,
            max_overfit_gap=payload.max_overfit_gap,
        )
        st = recursion_scheduler.configure(
            enabled=payload.enabled,
            interval_sec=payload.interval_sec,
            options=opts,
        )
        api_cache.invalidate_all()
        return st.model_dump(mode="json")

    # -----------------------------------------------------------------------
    # Optional SPA Static Fallback (registered AFTER all /api/* routes)
    # -----------------------------------------------------------------------

    if static_dist_dir is not None:
        dist_root = static_dist_dir.expanduser().resolve()
        index_html = dist_root / "index.html"
        if index_html.is_file():

            @app.get("/{full_path:path}", include_in_schema=False)
            def serve_spa(full_path: str) -> FileResponse:
                if full_path == "api" or full_path.startswith("api/"):
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="API endpoint not found.",
                    )
                if full_path:
                    candidate = (dist_root / full_path).resolve()
                    if candidate.is_relative_to(dist_root) and candidate.is_file():
                        return FileResponse(candidate)
                return FileResponse(index_html)

    return app


__all__ = ["create_app"]
