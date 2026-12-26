"""Strict Pydantic v2 request/response models matching ReiShI's REST & SSE API contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.connectors.literature_feed import ArxivFocusPreset, ArxivSortBy
from reishi.storage.literature_store import (
    AcademicPaperRecord,
    PaperRecommendationRecord,
    RecommendationKind,
    RecommendationStatus,
)
from reishi.storage.run_evidence import RunEvidence

XAxisType = Literal["direct_flops", "all_in_flops", "wallclock"]
CompareXAxisType = Literal["step", "tokens", "direct_flops", "all_in_flops", "wallclock"]


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Health & SSE Snapshot
# ---------------------------------------------------------------------------


class HealthResponse(_ApiModel):
    status: Literal["ok"] = "ok"
    storage_mode: Literal["local", "remote"]
    lab_name: str
    autonomous_mode: bool
    human_admin_enabled: bool
    table_row_counts: dict[str, int]
    experiment_count: int
    run_count: int
    incident_count: int
    notebook_count: int
    pending_approvals_count: int = 0
    as_of: str


# ---------------------------------------------------------------------------
# Centerpiece View 1: BPB vs. FLOPs / Wallclock Frontier
# ---------------------------------------------------------------------------


class ActiveAnchorItem(_ApiModel):
    anchor_id: str
    version_tag: str
    promoted_from_run_id: str | None = None
    curve_fit_params: dict[str, float]
    created_at: str


class FrontierPointItem(_ApiModel):
    step: int
    x: float
    bpb: float
    direct_flops: float
    all_in_flops: float
    wallclock_gpu_hours: float
    tokens_seen: int
    ts: str
    domain: str = "overall"


class FrontierSeriesItem(_ApiModel):
    run_id: str
    eval_suite_id: str | None = None
    domain: str | None = None
    experiment_short_code: str | None = None
    experiment_title: str | None = None
    axis: str | None = None
    tier: str
    status: str
    schedule_phase: str
    hardware_sku: str
    is_pareto_frontier: bool
    training_origin: str = "from_scratch"
    is_continued_pretrain: bool = False
    upstream_flops_accounted: bool = True
    parent_checkpoint_run_id: str | None = None
    base_checkpoint_id: str | None = None
    baseline_step0_bpb: float | None = None
    m_flop: float | None = None
    m_wallclock: float | None = None
    points: list[FrontierPointItem]


class BaseCheckpointItem(_ApiModel):
    checkpoint_id: str
    raw_ref: str | None = None
    run_count: int = 0
    active_or_queued_count: int = 0
    eval_suites: list[str] = Field(default_factory=list)
    best_bpb: float | None = None


class ExternalModelItem(_ApiModel):
    model_id: str
    model_name: str
    organization: str
    flops_source_type: str
    pretrain_flops: float
    bpb: float | None = None
    log_ppl: float | None = None
    relative_flops: float | None = None


class WaterfallItem(_ApiModel):
    generation_seq: int
    label: str
    axis: str
    promoted_run_id: str
    incremental_m_flop: float
    incremental_m_wallclock: float
    cumulative_m_flop: float
    cumulative_m_wallclock: float
    created_at: str


class FrontierViewResponse(_ApiModel):
    eval_suite_id: str
    available_eval_suites: list[str] = Field(default_factory=list)
    domain: str = "overall"
    available_domains: list[str] = Field(default_factory=list)
    x_axis: XAxisType
    cpt_policy: str = "accounted_only"
    base_checkpoint: str | None = None
    available_base_checkpoints: list[BaseCheckpointItem] = Field(default_factory=list)
    cpt_run_count: int = 0
    from_scratch_run_count: int = 0
    excluded_unaccounted_cpt_runs: list[str] = Field(default_factory=list)
    bootstrap_mode: bool
    active_anchor: ActiveAnchorItem | None = None
    internal_series: list[FrontierSeriesItem]
    external_models: list[ExternalModelItem]
    waterfall: list[WaterfallItem]


# ---------------------------------------------------------------------------
# Centerpiece View 2: Monorepo Log-PPL Progression
# ---------------------------------------------------------------------------


class MonorepoPointItem(_ApiModel):
    run_id: str
    experiment_short_code: str | None = None
    ts: str
    status: str = "completed"
    is_pareto_frontier: bool
    pretrain_log_ppl: float | None = None
    eval_log_ppl: float | None = None
    eval_bpb: float | None = None
    generalization_gap_log_ppl: float | None = None


class CapabilityThresholdItem(_ApiModel):
    threshold_id: str
    label: str
    metric_name: str
    target_value: float
    suite_id: str | None = None


class MonorepoViewResponse(_ApiModel):
    points: list[MonorepoPointItem]
    capability_thresholds: list[CapabilityThresholdItem]


# ---------------------------------------------------------------------------
# Experiments & Prior-Art
# ---------------------------------------------------------------------------


class ExperimentItem(_ApiModel):
    experiment_id: str
    short_code: str
    title: str
    axis: str
    hypothesis: str
    verdict: str
    novelty_status: str
    best_m_flop: float | None = None
    best_m_wallclock: float | None = None
    diagnosis: str | None = None
    created_at: str


class ExperimentListResponse(_ApiModel):
    items: list[ExperimentItem]
    total: int


class ExperimentCreateRequest(_ApiModel):
    title: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    minimal_diff_summary: str | None = None
    base_git_sha: str = "HEAD"
    config_json: dict[str, Any] = Field(default_factory=dict)
    short_code: str | None = None
    idempotency_key: str | None = None
    thread_id: str | None = None
    parent_experiment_id: str | None = None
    baseline_anchor_id: str | None = None
    source_origin: Literal["autonomous", "human", "recipe_backfill", "hf_backfill"] = "human"
    novelty_status: str = "novel"
    closest_precedent_ids: list[str] = Field(default_factory=list)
    prior_art_delta_summary: str | None = None
    diff_categories: list[str] = Field(default_factory=list)
    quantitative_prediction: dict[str, Any] = Field(default_factory=dict)
    created_by: str = "human"


class PriorArtCheckRequest(_ApiModel):
    title: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    axis: str | None = None
    diff_categories: list[str] = Field(default_factory=list)
    config_diff: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=0)
    duplicate_cosine_threshold: float = Field(default=0.92, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Runs & Telemetry
# ---------------------------------------------------------------------------


class RunItem(_ApiModel):
    run_id: str
    experiment_id: str
    experiment_short_code: str | None = None
    tier: str
    status: str
    exit_classification: str | None = None
    schedule_phase: str
    hardware_sku: str
    runner_adapter: str
    n_active_params: int
    n_total_params: int
    target_tokens: int
    realized_tokens: int
    direct_flops: float
    all_in_flops: float
    wallclock_gpu_hours: float
    final_uncheatable_bpb: float | None = None
    final_monorepo_pretrain_log_ppl: float | None = None
    final_monorepo_eval_log_ppl: float | None = None
    m_flop: float | None = None
    m_wallclock: float | None = None
    is_pareto_frontier: bool
    checkpoint_uri: str | None = None
    checkpoint_sha256: str | None = None
    node_id: str | None = None
    created_at: str
    started_at: str | None = None
    ended_at: str | None = None


class RunListResponse(_ApiModel):
    items: list[RunItem]
    total: int


class RunTelemetryResponse(_ApiModel):
    run_id: str
    step_metrics: list[dict[str, Any]]
    resource_profiles: list[dict[str, Any]]
    optimizer_metrics: list[dict[str, Any]]
    weight_spectrum_metrics: list[dict[str, Any]]
    precision_metrics: list[dict[str, Any]]
    loss_anomalies: list[dict[str, Any]]


class AnomalyForensicsResponse(_ApiModel):
    run_id: str
    step: int
    anomalies: list[dict[str, Any]]
    step_window: list[dict[str, Any]]
    layer_metrics: list[dict[str, Any]]
    resource_profiles: list[dict[str, Any]]
    bad_batch_hash: str | None = None
    suspect_documents: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Multi-Run Comparison & Headroom Overview
# ---------------------------------------------------------------------------


class ComparePointItem(_ApiModel):
    step: int
    x: float
    train_loss: float | None = None
    train_bpb: float | None = None
    val_bpb_overall: float | None = None
    lr: float | None = None


class CompareSeriesItem(_ApiModel):
    run_id: str
    experiment_short_code: str | None = None
    hardware_sku: str
    schedule_phase: str
    points: list[ComparePointItem]


class CompareRunsResponse(_ApiModel):
    x_axis: CompareXAxisType
    series: list[CompareSeriesItem]


class MetaEfficiencyItem(_ApiModel):
    snapshot_id: str
    window_start: str
    window_end: str
    rsi_log_m_flop_per_week: float | None = None
    rsi_log_m_wallclock_per_week: float | None = None
    rsi_log_m_per_1k_usd: float | None = None
    research_overhead_ratio: float | None = None
    total_gpu_cost_usd: float | None = None
    operator_api_cost_usd: float | None = None
    generated_at: str


class TransferDriftCheckItem(_ApiModel):
    check_id: str
    frontier_run_id: str
    proxy_suite_id: str
    downstream_suite_id: str
    spearman_corr_window: float
    regression_matrix_json: dict[str, Any] = Field(default_factory=dict)
    drift_detected: bool
    checked_at: str


class HeadroomOverviewResponse(_ApiModel):
    latest_meta_efficiency: MetaEfficiencyItem | None = None
    meta_efficiency_history: list[MetaEfficiencyItem] = Field(default_factory=list)
    latest_transfer_drift: TransferDriftCheckItem | None = None
    transfer_drift_checks: list[TransferDriftCheckItem] = Field(default_factory=list)
    resource_summary: list[dict[str, Any]] = Field(default_factory=list)
    precision_health_summary: list[dict[str, Any]] = Field(default_factory=list)
    optimizer_efficiency_summary: list[dict[str, Any]] = Field(default_factory=list)
    corpus_windows: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Idea Inbox
# ---------------------------------------------------------------------------


class IdeaItem(_ApiModel):
    idea_id: str
    title: str
    description: str
    axis: str | None = None
    source: str
    priority: int
    status: str
    prior_art_report: dict[str, Any] = Field(default_factory=dict)
    spawned_experiment_id: str | None = None
    created_at: str
    processed_at: str | None = None


class IdeaListResponse(_ApiModel):
    items: list[IdeaItem]


class IdeaCreateRequest(_ApiModel):
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    axis: str | None = None
    source: Literal[
        "operator", "human", "headroom_engine", "archive_synthesis", "external_literature"
    ] = "human"
    priority: int = 50


class IdeaPatchRequest(_ApiModel):
    status: Literal["queued", "vetting", "accepted", "skipped_duplicate", "deferred"]


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------


class IncidentItem(_ApiModel):
    incident_id: str
    short_code: str
    title: str
    category: str
    severity: str
    status: str
    symptoms_summary: str
    symptom_metrics_json: dict[str, Any] = Field(default_factory=dict)
    exception_type: str | None = None
    affected_components: list[str] = Field(default_factory=list)
    hardware_skus: list[str] = Field(default_factory=list)
    root_cause: str | None = None
    resolution_summary: str | None = None
    prevention_guard: str | None = None
    fixed_in_git_sha: str | None = None
    occurrence_count: int
    first_seen_at: str
    last_seen_at: str
    resolved_at: str | None = None


class IncidentListResponse(_ApiModel):
    items: list[IncidentItem]


class IncidentCreateRequest(_ApiModel):
    title: str = Field(min_length=1)
    category: str = "other"
    symptoms_summary: str = Field(min_length=1)
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    status: Literal[
        "open", "investigating", "mitigated", "resolved", "wontfix", "regressed"
    ] = "open"
    short_code: str | None = None
    symptom_metrics_json: dict[str, Any] = Field(default_factory=dict)
    exception_type: str | None = None
    error_signature_regex: str | None = None
    hardware_skus: list[str] = Field(default_factory=list)
    framework_backends: list[str] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)
    first_seen_git_sha: str | None = None
    investigation_notes: str | None = None
    discovered_by: str = "human"


class IncidentResolveRequest(_ApiModel):
    root_cause: str = Field(min_length=1)
    resolution_summary: str = Field(min_length=1)
    fixed_in_git_sha: str | None = None
    fix_patch_uri: str | None = None
    verified_impact_json: dict[str, Any] = Field(default_factory=dict)
    prevention_guard: str | None = None
    resolved_by: str = "human"
    status: Literal[
        "open", "investigating", "mitigated", "resolved", "wontfix", "regressed"
    ] = "resolved"


class IncidentMatchItem(_ApiModel):
    incident_id: str
    short_code: str
    title: str
    category: str
    severity: str
    status: str
    match_score: float
    matched_by: list[str]
    symptoms_summary: str
    root_cause: str | None = None
    resolution_summary: str | None = None
    prevention_guard: str | None = None
    occurrence_count: int


class IncidentMatchRequest(_ApiModel):
    metrics: dict[str, float | int | bool] = Field(default_factory=dict)
    hardware_sku: str | None = None
    limit: int = Field(default=5, ge=1, le=50)


class IncidentMatchResponse(_ApiModel):
    matches: list[IncidentMatchItem]


# ---------------------------------------------------------------------------
# Connectors & Model Providers
# ---------------------------------------------------------------------------


class LocalHostStats(_ApiModel):
    cpu_count: int
    ram_gb: float
    free_disk_gb: float


class ConnectorItem(_ApiModel):
    node_id: str
    connector_kind: str
    dispatch_mode: str
    hardware_sku: str
    total_gpus: int
    free_gpus: int
    allowed_tiers: list[str]
    health_status: str
    weekly_quota_hours: float | None = None
    weekly_quota_used_hours: float
    session_expires_at: str | None = None
    last_heartbeat_at: str


class ConnectorsResponse(_ApiModel):
    connectors: list[ConnectorItem]
    local_host: LocalHostStats


class ProviderStatusItem(_ApiModel):
    provider_id: str
    provider_kind: str
    billing_mode: str
    default_model: str
    endpoint_or_command: str
    assigned_roles: list[str]
    status: str
    quota_window_reset_at: str | None = None


class ProvidersResponse(_ApiModel):
    providers: list[ProviderStatusItem]
    role_routing: dict[str, list[str]]


# ---------------------------------------------------------------------------
# Notebook Workbench
# ---------------------------------------------------------------------------


class NotebookCellInput(_ApiModel):
    cell_type: Literal["code", "markdown"] = "code"
    source: str


class NotebookCellDetail(_ApiModel):
    cell_index: int
    cell_type: Literal["code", "markdown"]
    source: str
    execution_count: int | None = None
    outputs: list[dict[str, Any]] = Field(default_factory=list)


class NotebookItem(_ApiModel):
    notebook_id: str
    title: str
    notebook_kind: str
    kernel_target: str
    notebook_uri: str
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    linked_thread_id: str | None = None
    created_by: str
    summary: str | None = None
    last_executed_at: str | None = None
    created_at: str
    updated_at: str


class NotebookListResponse(_ApiModel):
    items: list[NotebookItem]


class NotebookCreateRequest(_ApiModel):
    title: str = Field(min_length=1)
    kernel_target: str = "local_jupyter"
    experiment_id: str | None = None
    run_id: str | None = None
    thread_id: str | None = None
    notebook_kind: Literal[
        "workbench_analysis",
        "meta_model_probe",
        "colab_worker",
        "kaggle_worker",
        "human_audit",
    ] = "workbench_analysis"
    created_by: str = "human"
    summary: str | None = None
    cells: list[NotebookCellInput] | None = None


class NotebookDetail(NotebookItem):
    nbformat: int = 4
    nbformat_minor: int = 5
    cells: list[NotebookCellDetail] = Field(default_factory=list)


class NotebookExecuteRequest(_ApiModel):
    cell_index: int = Field(ge=0)
    source: str | None = None
    timeout_sec: float = Field(default=15.0, gt=0.0, le=120.0)


class NotebookExecuteResult(_ApiModel):
    notebook_id: str
    cell_index: int
    stdout: str
    stderr: str
    returncode: int
    elapsed_ms: float
    outputs: list[dict[str, Any]]


class GatewayStatusResponse(_ApiModel):
    enabled: bool
    gateway_url: str
    reachable: bool
    detail: str


# ---------------------------------------------------------------------------
# Sealed Audit (HUMAN_ADMIN ONLY)
# ---------------------------------------------------------------------------


class SealedEvalItem(_ApiModel):
    audit_id: str
    run_id: str
    step: int
    sealed_suite_id: str
    eval_harness_sha: str
    trigger_reason: str
    bpb: float
    log_ppl: float | None = None
    dev_vs_sealed_gap_bpb: float | None = None
    evaluated_at: str


class SealedEvalListResponse(_ApiModel):
    items: list[SealedEvalItem]


class DivergenceAlertItem(_ApiModel):
    alert_id: str
    run_id: str
    sealed_suite_id: str
    dev_bpb: float
    sealed_bpb: float
    gap_delta_bpb: float
    severity: str
    acknowledged: bool
    created_at: str


class DivergenceAlertListResponse(_ApiModel):
    items: list[DivergenceAlertItem]


# ---------------------------------------------------------------------------
# Ephemeral Worker Relay (/api/relay/*)
# ---------------------------------------------------------------------------


class RelayRegisterRequest(_ApiModel):
    worker_id: str = Field(min_length=1)
    connector_kind: str = Field(min_length=1)
    hardware_sku: str = "ephemeral-gpu"
    total_gpus: int = Field(default=1, ge=1)
    free_gpus: int | None = Field(default=None, ge=0)
    allowed_tiers: list[str] | None = None
    requested_hours: float | None = Field(default=None, ge=0.0)
    weekly_quota_hours: float | None = Field(default=None, ge=0.0)
    weekly_quota_used_hours: float | None = Field(default=None, ge=0.0)
    session_ttl_sec: int | None = Field(default=None, gt=0)


class RelayRegisterResponse(_ApiModel):
    worker_id: str
    connector_kind: str
    token: str
    expires_at: str
    scopes: list[str]


class RelayPollRequest(_ApiModel):
    allowed_tiers: list[str] | None = None


class RelayJobItem(_ApiModel):
    run_id: str
    experiment_id: str
    tier: str
    config_json: dict[str, Any]


class RelayPollResponse(_ApiModel):
    assigned: bool
    job: RelayJobItem | None = None


class RelayTelemetryRequest(_ApiModel):
    table_name: str = Field(min_length=1)
    rows: list[dict[str, Any]] = Field(default_factory=list)


class RelayTelemetryResponse(_ApiModel):
    accepted_rows: int
    table_name: str


class RelayCheckpointRequest(_ApiModel):
    step: int = Field(ge=0)
    payload_base64: str
    retention_policy: Literal["ephemeral", "milestone", "frontier_permanent"] = "ephemeral"


class RelayCheckpointResponse(_ApiModel):
    artifact_key: str
    sha256: str
    size_bytes: int


class RelayHandoffRequest(_ApiModel):
    resume_step: int = Field(ge=0)
    reason: str = "preempted"


class RelayHandoffResponse(_ApiModel):
    run_id: str
    status: Literal["preempted"] = "preempted"
    resume_step: int


# ---------------------------------------------------------------------------
# Auth & Credential Discovery Status (/api/auth/status — never exposes secrets)
# ---------------------------------------------------------------------------


class CredentialStatusItem(_ApiModel):
    name: str
    configured: bool
    source: str
    detail: str


class AuthStatusResponse(_ApiModel):
    credentials: list[CredentialStatusItem] = Field(default_factory=list)
    human_admin_enabled: bool = False
    tailscale_admin_enabled: bool = False
    tailscale_admin_logins: list[str] = Field(default_factory=list)
    tailscale_login: str | None = None
    tailscale_dns_name: str | None = None


# ---------------------------------------------------------------------------
# Universal Auto-Ingestion (/api/ingest/*)
# ---------------------------------------------------------------------------


class IngestFilePayload(_ApiModel):
    filename: str = Field(min_length=1)
    content: str
    format: Literal["auto", "log", "json", "jsonl", "yaml", "toml", "csv", "tsv"] = "auto"


class AutoIngestUploadRequest(_ApiModel):
    files: list[IngestFilePayload] = Field(min_length=1)
    run_id: str | None = None
    experiment_short_code: str | None = None
    eval_suite_id: str | None = None
    axis: str | None = None
    dry_run: bool = False
    auto_create_incidents: bool = True


class AutoIngestScanPathRequest(_ApiModel):
    path: str = Field(min_length=1)
    recursive: bool = True
    dry_run: bool = False
    force: bool = False
    eval_suite_id: str | None = None
    axis: str | None = None


class AutoIngestScanS3Request(_ApiModel):
    prefix: str = "runs/"
    dry_run: bool = False
    force: bool = False
    sync_error_events: bool = True


class AutoIngestFileResultItem(_ApiModel):
    filename: str
    detected_format: str
    run_id: str
    experiment_short_code: str | None = None
    skipped_unchanged: bool = False
    step_metrics_rows: int = 0
    eval_results_rows: int = 0
    resource_profile_rows: int = 0
    loss_anomalies_rows: int = 0
    incidents_created_or_linked: int = 0
    error_events_logged: int = 0
    external_models_upserted: int = 0
    warnings: list[str] = Field(default_factory=list)


class AutoIngestResponse(_ApiModel):
    dry_run: bool = False
    files_processed: int = 0
    files_skipped_unchanged: int = 0
    experiments_created: int = 0
    experiments_updated: int = 0
    runs_created: int = 0
    runs_updated: int = 0
    step_metrics_written: int = 0
    eval_results_written: int = 0
    resource_profiles_written: int = 0
    loss_anomalies_written: int = 0
    error_events_logged: int = 0
    incidents_created_or_linked: int = 0
    external_models_upserted: int = 0
    parquet_files_flushed: int = 0
    affected_run_ids: list[str] = Field(default_factory=list)
    file_results: list[AutoIngestFileResultItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AutoIngestStatusResponse(_ApiModel):
    enabled: bool = True
    watch_dirs: list[str] = Field(default_factory=list)
    include_extensions: list[str] = Field(default_factory=list)
    default_eval_suite_id: str = "uncheatable_v1"
    auto_create_incidents: bool = True
    tracked_files_count: int = 0
    state_file: str = ""
    s3_artifacts_uri: str = ""


# ---------------------------------------------------------------------------
# RSI Labelled Trainable Dataset Export (/api/export/*)
# ---------------------------------------------------------------------------


class DatasetExportSummaryResponse(_ApiModel):
    export_schema_version: str
    lab_name: str
    sealed_audit_excluded: bool = True
    total_records: int = 0
    positive_signals: int = 0
    negative_signals: int = 0
    neutral_signals: int = 0
    sft_examples: int = 0
    preference_pairs: int = 0
    experiments_count: int = 0
    runs_count: int = 0
    incidents_count: int = 0
    error_events_count: int = 0
    anomalies_count: int = 0
    journal_entries_count: int = 0
    skeptic_reviews_count: int = 0
    mcp_tool_traces_count: int = 0
    mcp_sessions_count: int = 0
    integrity_events_count: int = 0
    integrity_findings_count: int = 0
    integrity_feedback_count: int = 0
    academic_papers_count: int = 0
    paper_recommendations_count: int = 0
    harness_branches_count: int = 0
    harness_credit_outcomes_count: int = 0
    recursion_cycles_count: int = 0
    raw_telemetry_rows: int = 0
    counts_by_record_type: dict[str, int] = Field(default_factory=dict)
    counts_by_polarity: dict[str, int] = Field(default_factory=dict)
    generated_at: str


# ---------------------------------------------------------------------------
# Google Colab CLI OAuth & Session Orchestration (/api/colab/*)
# ---------------------------------------------------------------------------


class ColabAuthStatusResponse(_ApiModel):
    cli_installed: bool
    cli_path: str | None = None
    cli_version: str | None = None
    authenticated: bool = False
    auth_strategy: str = "oauth2"
    email: str | None = None
    scopes: list[str] = Field(default_factory=list)
    keychain_backed: bool = False
    usage_summary: str | None = None
    oauth_flow_state: str = "idle"
    oauth_auth_url: str | None = None
    detail: str = ""


class ColabOAuthStartResponse(_ApiModel):
    started: bool
    already_authenticated: bool = False
    auth_url: str | None = None
    email: str | None = None
    state: str
    detail: str


class ColabSessionItem(_ApiModel):
    session_name: str
    hardware: str
    gpu: str | None = None
    tpu: str | None = None
    high_mem: bool = False
    status: str
    ssh_host_alias: str | None = None
    ssh_command: str | None = None
    ssh_key_available: bool = False
    colab_url: str | None = None
    notebook_id: str | None = None
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    bootstrap_ok: bool | None = None
    raw_status: str = ""


class ColabSessionListResponse(_ApiModel):
    cli_installed: bool
    authenticated: bool = False
    usage_summary: str | None = None
    sessions: list[ColabSessionItem] = Field(default_factory=list)


class ColabSessionStartRequest(_ApiModel):
    session_name: str = Field(min_length=1)
    gpu: str | None = None
    tpu: str | None = None
    high_mem: bool = False
    experiment_id: str | None = None
    run_id: str | None = None
    configure_ssh: bool | None = None
    bootstrap_export_cell: bool = True
    create_notebook: bool = True


class ColabExecRequest(_ApiModel):
    mode: Literal["kernel", "ssh"] = "kernel"
    code_or_command: str
    notebook_id: str | None = None
    run_id: str | None = None
    eval_suite_id: str | None = None
    timeout_sec: float = Field(default=120.0, gt=0.0)
    ingest_logs: bool | None = None
    append_to_notebook: bool = True
    capture_image: bool = False


class ColabExecResponse(_ApiModel):
    session_name: str
    mode: str
    source: str
    stdout: str
    stderr: str
    returncode: int
    elapsed_ms: float
    image_png_base64: str | None = None
    ingested_steps: int = 0
    ingested_evals: int = 0
    ingested_incidents: int = 0
    notebook_id: str | None = None
    cell_index: int | None = None


class ColabStopRequest(_ApiModel):
    restart_only: bool = False
    remove_ssh_config: bool = True


class ColabStopResponse(_ApiModel):
    session_name: str
    action: str
    ok: bool
    detail: str


# ---------------------------------------------------------------------------
# Tailscale SSH / Remote Accelerator Notebook Hosts (/api/remote-hosts/*)
# ---------------------------------------------------------------------------


class TenstorrentDeviceTelemetryItem(_ApiModel):
    device_index: int = 0
    board_id: str | None = None
    aiclk_mhz: int | None = None
    tdp_watts: int | None = None
    tdc_amps: int | None = None
    asic_temp_c: float | None = None
    fan_rpm: int | None = None
    ddr_status: str | None = None
    enabled_tensix_cols: str | None = None


class RemoteHostConfigItem(_ApiModel):
    host_id: str
    label: str
    ssh_target: str
    port: int = 22
    hardware_sku: str
    accelerator_family: str
    connector_kind: str
    default_runtime_mode: str
    docker_image: str = ""
    gpu_count: int = 1
    work_dir: str = "~/reishi_work"
    allowed_tiers: list[str] = Field(default_factory=list)


class RemoteHostProbeResponse(_ApiModel):
    host_id: str
    label: str = ""
    ssh_target: str
    port: int = 22
    reachable: bool
    hostname: str | None = None
    tailscale_ip: str | None = None
    os_pretty: str | None = None
    kernel: str | None = None
    cpu_model: str | None = None
    cpu_cores: int | None = None
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    disk_total_gb: float | None = None
    disk_free_gb: float | None = None
    hardware_sku: str
    accelerator_family: str
    connector_kind: str
    default_runtime_mode: str
    docker_image: str = ""
    docker_available: bool = False
    docker_image_present: bool = False
    tenstorrent_devices: list[str] = Field(default_factory=list)
    tenstorrent_driver: str | None = None
    tenstorrent_telemetry: list[TenstorrentDeviceTelemetryItem] = Field(default_factory=list)
    nvidia_gpus: list[str] = Field(default_factory=list)
    active_sessions: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    detail: str = ""


class RemoteSessionItem(_ApiModel):
    host_id: str
    session_name: str
    ssh_target: str
    ssh_command: str
    kernel_target: str
    runtime_mode: Literal["host", "docker"]
    docker_container: str | None = None
    docker_image: str | None = None
    hardware_sku: str
    accelerator_family: str
    status: str = "running"
    work_dir: str = ""
    notebook_id: str | None = None
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    bootstrap_ok: bool | None = None
    pid: int | None = None
    created_at: str | None = None


class RemoteHostListResponse(_ApiModel):
    configured_hosts: list[RemoteHostConfigItem] = Field(default_factory=list)
    sessions: list[RemoteSessionItem] = Field(default_factory=list)


class RemoteSessionStartRequest(_ApiModel):
    host_id: str = Field(min_length=1)
    session_name: str = Field(min_length=1)
    runtime_mode: Literal["auto", "host", "docker"] = "auto"
    docker_image: str | None = None
    experiment_id: str | None = None
    run_id: str | None = None
    bootstrap_export_cell: bool = True
    create_notebook: bool = True


class RemoteExecRequest(_ApiModel):
    mode: Literal["kernel", "shell"] = "kernel"
    code_or_command: str
    in_container: bool | None = None
    notebook_id: str | None = None
    run_id: str | None = None
    eval_suite_id: str | None = None
    timeout_sec: float = Field(default=300.0, gt=0.0)
    ingest_logs: bool | None = None
    append_to_notebook: bool = True
    capture_image: bool = True


class RemoteExecResponse(_ApiModel):
    host_id: str
    session_name: str
    mode: str
    source: str
    stdout: str
    stderr: str
    returncode: int
    elapsed_ms: float
    image_png_base64: str | None = None
    ingested_steps: int = 0
    ingested_evals: int = 0
    ingested_incidents: int = 0
    notebook_id: str | None = None
    cell_index: int | None = None


class RemoteStopRequest(_ApiModel):
    restart_only: bool = False


class RemoteStopResponse(_ApiModel):
    host_id: str
    session_name: str
    action: str
    ok: bool
    detail: str


# ---------------------------------------------------------------------------
# Lightning.ai CLI OAuth & Studios Orchestration (/api/lightning/*)
# ---------------------------------------------------------------------------


class LightningAuthStatusResponse(_ApiModel):
    cli_installed: bool
    cli_path: str | None = None
    cli_version: str | None = None
    authenticated: bool = False
    auth_source: str = "none"
    username: str | None = None
    email: str | None = None
    user_id: str | None = None
    teamspace: str | None = None
    keychain_backed: bool = False
    expires_at: str | None = None
    oauth_flow_state: str = "idle"
    oauth_auth_url: str | None = None
    needs_return_code: bool = False
    detail: str = ""


class LightningOAuthStartResponse(_ApiModel):
    started: bool
    already_authenticated: bool = False
    auth_url: str | None = None
    username: str | None = None
    email: str | None = None
    state: str
    needs_return_code: bool = False
    detail: str


class LightningOAuthCompleteRequest(_ApiModel):
    code: str = Field(min_length=1, max_length=2048)


class LightningStudioItem(_ApiModel):
    studio_name: str
    studio_id: str | None = None
    teamspace: str | None = None
    machine: str = "CPU"
    interruptible: bool = False
    status: str = "running"
    public_ip: str | None = None
    ssh_host_alias: str | None = None
    ssh_command: str | None = None
    studio_url: str | None = None
    notebook_id: str | None = None
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    bootstrap_ok: bool | None = None
    raw_status: str = ""


class LightningStudioListResponse(_ApiModel):
    cli_installed: bool
    authenticated: bool = False
    username: str | None = None
    email: str | None = None
    teamspace: str | None = None
    studios: list[LightningStudioItem] = Field(default_factory=list)


class LightningStudioStartRequest(_ApiModel):
    studio_name: str = Field(min_length=1)
    machine: str | None = None
    teamspace: str | None = None
    interruptible: bool | None = None
    experiment_id: str | None = None
    run_id: str | None = None
    configure_ssh: bool | None = None
    bootstrap_export_cell: bool = True
    create_notebook: bool = True


class LightningSwitchMachineRequest(_ApiModel):
    machine: str = Field(min_length=1)
    interruptible: bool = False


class LightningExecRequest(_ApiModel):
    mode: Literal["kernel", "shell"] = "kernel"
    code_or_command: str
    notebook_id: str | None = None
    run_id: str | None = None
    eval_suite_id: str | None = None
    timeout_sec: float = Field(default=300.0, gt=0.0)
    ingest_logs: bool | None = None
    append_to_notebook: bool = True
    capture_image: bool = True


class LightningExecResponse(_ApiModel):
    studio_name: str
    mode: str
    source: str
    stdout: str
    stderr: str
    returncode: int
    elapsed_ms: float
    image_png_base64: str | None = None
    ingested_steps: int = 0
    ingested_evals: int = 0
    ingested_incidents: int = 0
    notebook_id: str | None = None
    cell_index: int | None = None


class LightningStopRequest(_ApiModel):
    restart_only: bool = False
    remove_ssh_config: bool = True


class LightningStopResponse(_ApiModel):
    studio_name: str
    action: str
    ok: bool
    detail: str


# ---------------------------------------------------------------------------
# Deterministic Integrity Linter & Adaptive Learning Engine (/api/integrity/*)
# ---------------------------------------------------------------------------

IntegritySeverityType = Literal["critical", "warning", "info"]
IntegrityLayerType = Literal["static", "dynamic", "learned"]
IntegrityCategoryType = Literal[
    "physics",
    "telemetry_consistency",
    "claim_vs_data",
    "methodology",
    "provenance",
    "cherry_picking",
    "fabrication",
    "learned_baseline",
    "custom_rule",
]
IntegrityTrustStatusType = Literal["verified", "flagged", "suspect"]
IntegrityFeedbackVerdictType = Literal["confirmed_catch", "false_positive", "acknowledged"]
CustomIntegrityRuleOperatorType = Literal[
    "lt", "lte", "gt", "gte", "eq", "ne", "contains", "not_contains"
]


class IntegrityFindingItem(_ApiModel):
    finding_id: str
    rule_id: str
    category: IntegrityCategoryType
    layer: IntegrityLayerType
    severity: IntegritySeverityType
    entity_type: Literal["run", "experiment", "archive"]
    entity_id: str
    short_code: str | None = None
    title: str
    summary: str
    claimed_value: str | None = None
    observed_value: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    remediation: str = ""
    rule_precision: float = Field(default=0.75, ge=0.0, le=1.0)
    dismissed_as: IntegrityFeedbackVerdictType | None = None


class EntityIntegritySummaryResponse(_ApiModel):
    telemetry_evidence: RunEvidence | None = None
    entity_type: Literal["run", "experiment"]
    entity_id: str
    short_code: str | None = None
    label: str = ""
    trust_status: IntegrityTrustStatusType
    trust_score: float = Field(ge=0.0, le=100.0)
    critical_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    info_count: int = Field(ge=0)
    findings: list[IntegrityFindingItem] = Field(default_factory=list)


class DistributionProfileItem(_ApiModel):
    n_samples: int = Field(ge=0)
    mean: float
    std: float = Field(ge=0.0)
    median: float
    mad: float = Field(ge=0.0)
    p05: float
    p95: float
    min_val: float
    max_val: float


class RuleCalibrationItem(_ApiModel):
    rule_id: str
    true_positives: int = Field(default=0, ge=0)
    false_positives: int = Field(default=0, ge=0)
    acknowledged: int = Field(default=0, ge=0)
    precision: float = Field(default=0.75, ge=0.0, le=1.0)
    threshold_scale: float = Field(default=1.0, ge=1.0, le=3.0)
    last_updated_at: str | None = None


class CustomIntegrityRuleItem(_ApiModel):
    rule_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    target: Literal["run", "experiment"] = "run"
    field_name: str = Field(min_length=1)
    operator: CustomIntegrityRuleOperatorType
    threshold_value: float | str | bool
    severity: IntegritySeverityType = "warning"
    when_axis: str | None = None
    when_verdict: str | None = None
    when_tier: str | None = None
    rationale: str = ""
    enabled: bool = True
    created_by: str = "human"
    created_at: str


class FeedbackRecordItem(_ApiModel):
    feedback_id: str
    finding_id: str
    rule_id: str
    entity_type: Literal["run", "experiment", "archive"]
    entity_id: str
    verdict: IntegrityFeedbackVerdictType
    note: str = ""
    recorded_by: str = "human"
    recorded_at: str


class LearnedProjectModelResponse(_ApiModel):
    schema_version: str
    updated_at: str
    total_scans_learned: int = Field(default=0, ge=0)
    verified_runs_fitted: int = Field(default=0, ge=0)
    bytes_per_token_profile: DistributionProfileItem | None = None
    flops_ratio_by_axis: dict[str, DistributionProfileItem] = Field(default_factory=dict)
    log_m_flop_by_axis: dict[str, DistributionProfileItem] = Field(default_factory=dict)
    mfu_by_sku: dict[str, DistributionProfileItem] = Field(default_factory=dict)
    gpu_hr_per_e18_flops_by_sku: dict[str, DistributionProfileItem] = Field(default_factory=dict)
    rule_calibrations: dict[str, RuleCalibrationItem] = Field(default_factory=dict)
    dismissed_finding_ids: dict[str, IntegrityFeedbackVerdictType] = Field(default_factory=dict)
    feedback_history: list[FeedbackRecordItem] = Field(default_factory=list)
    custom_rules: list[CustomIntegrityRuleItem] = Field(default_factory=list)


class OperatorReliabilityResponseItem(_ApiModel):
    actor: str
    experiments_count: int = Field(ge=0)
    runs_count: int = Field(ge=0)
    verified_entities: int = Field(ge=0)
    flagged_entities: int = Field(ge=0)
    suspect_entities: int = Field(ge=0)
    critical_findings: int = Field(ge=0)
    warning_findings: int = Field(ge=0)
    mean_trust_score: float = Field(ge=0.0, le=100.0)


class IntegrityReportResponse(_ApiModel):
    generated_at: str
    overall_trust_score: float = Field(ge=0.0, le=100.0)
    total_experiments_audited: int = Field(ge=0)
    total_runs_audited: int = Field(ge=0)
    verified_count: int = Field(ge=0)
    flagged_count: int = Field(ge=0)
    suspect_count: int = Field(ge=0)
    critical_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    info_count: int = Field(ge=0)
    dismissed_count: int = Field(default=0, ge=0)
    counts_by_rule: dict[str, int] = Field(default_factory=dict)
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    counts_by_layer: dict[str, int] = Field(default_factory=dict)
    persisted_alert_ids: list[str] = Field(default_factory=list)
    findings: list[IntegrityFindingItem] = Field(default_factory=list)
    run_summaries: dict[str, EntityIntegritySummaryResponse] = Field(default_factory=dict)
    experiment_summaries: dict[str, EntityIntegritySummaryResponse] = Field(default_factory=dict)
    operator_reliability: list[OperatorReliabilityResponseItem] = Field(default_factory=list)
    learned_model: LearnedProjectModelResponse


class IntegrityScanRequest(_ApiModel):
    include_info: bool = False
    include_dismissed: bool = False
    persist_alerts: bool = False
    learn: bool = True
    limit_findings: int = Field(default=300, ge=1, le=2000)


class IntegrityFeedbackRequest(_ApiModel):
    finding_id: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    entity_type: Literal["run", "experiment", "archive"]
    entity_id: str = Field(min_length=1)
    verdict: IntegrityFeedbackVerdictType
    note: str = ""
    recorded_by: str = "human"


class IntegrityFeedbackResponse(_ApiModel):
    feedback: FeedbackRecordItem
    learned_model: LearnedProjectModelResponse


class CustomIntegrityRuleCreateRequest(_ApiModel):
    rule_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    target: Literal["run", "experiment"] = "run"
    field_name: str = Field(min_length=1)
    operator: CustomIntegrityRuleOperatorType
    threshold_value: float | str | bool
    severity: IntegritySeverityType = "warning"
    when_axis: str | None = None
    when_verdict: str | None = None
    when_tier: str | None = None
    rationale: str = ""
    enabled: bool = True
    created_by: str = "human"


class CustomIntegrityRuleMutationResponse(_ApiModel):
    rule: CustomIntegrityRuleItem
    learned_model: LearnedProjectModelResponse


class CustomIntegrityRuleDeleteResponse(_ApiModel):
    rule_id: str
    deleted: bool
    learned_model: LearnedProjectModelResponse


# ---------------------------------------------------------------------------
# Approvals Inbox, Graduation PRs & Push Webhook Notifications
# ---------------------------------------------------------------------------


class ApprovalRequestItem(_ApiModel):
    approval_id: str
    request_kind: str
    experiment_id: str | None = None
    experiment_short_code: str | None = None
    run_id: str | None = None
    estimated_gpu_hours: float | None = None
    summary: str
    evidence_json: dict[str, Any] = Field(default_factory=dict)
    integrity_blocked: bool = False
    status: str
    decided_by: str | None = None
    decision_note: str | None = None
    created_at: str
    expires_at: str | None = None


class ApprovalListResponse(_ApiModel):
    pending_count: int
    approvals: list[ApprovalRequestItem]


class ApprovalDecisionRequest(_ApiModel):
    decision: Literal["approved", "rejected"]
    decided_by: str = "human"
    note: str = ""
    execute_action: bool = True
    open_graduation_pr: bool = False
    head_branch: str | None = None


class GraduationPrResponse(_ApiModel):
    opened: bool
    repo: str | None = None
    pr_number: int | None = None
    pr_url: str | None = None
    head_branch: str | None = None
    base_branch: str | None = None
    integrity_trust_status: str | None = None
    integrity_trust_score: float | None = None
    error: str | None = None


class ApprovalDecisionResponse(_ApiModel):
    approval: ApprovalRequestItem
    action_executed: bool = False
    promoted_anchor_id: str | None = None
    promotion_reason: str | None = None
    graduation_pr: GraduationPrResponse | None = None
    webhook_delivered: bool = False


class NotificationStatusResponse(_ApiModel):
    enabled: bool
    configured: bool
    endpoint_masked: str | None = None
    webhook_format: str
    resolved_format: str
    signing_configured: bool
    webhook_url_env: str
    events: dict[str, bool]
    github_auto_open_graduation_prs: bool
    github_target_recipe_repo: str


class WebhookTestRequest(_ApiModel):
    title: str = "ReiShI Webhook Test"
    message: str = "Test notification from ReiShI dashboard."


class WebhookDeliveryResponse(_ApiModel):
    event_kind: str
    delivered: bool
    skipped_reason: str | None = None
    status_code: int | None = None
    format_used: str = "generic"
    endpoint_masked: str | None = None
    error: str | None = None
    sent_at: str


class GraduationPrRequest(_ApiModel):
    run_id: str
    experiment_id_or_code: str | None = None
    head_branch: str | None = None
    base_branch: str | None = None
    draft: bool = True


# ---------------------------------------------------------------------------
# Academic Literature, Compute-Multiplier Search & Cross-Paper Synthesis
# ---------------------------------------------------------------------------


class LiteraturePresetItem(_ApiModel):
    preset_id: str
    label: str
    description: str
    categories: list[str] = Field(default_factory=list)


class LiteraturePresetsResponse(_ApiModel):
    presets: list[LiteraturePresetItem] = Field(default_factory=list)


class PaperListResponse(_ApiModel):
    count: int
    papers: list[AcademicPaperRecord] = Field(default_factory=list)


class ArxivSearchRequest(_ApiModel):
    query: str = ""
    focus: ArxivFocusPreset | None = "compute_multipliers"
    categories: list[str] | None = None
    arxiv_ids: list[str] | None = None
    include_hf_daily: bool = False
    max_results: int = Field(default=12, ge=1, le=50)
    sort_by: ArxivSortBy = "relevance"
    min_multiplier_score: float = Field(default=0.0, ge=0.0, le=1.0)
    persist: bool = True


class ArxivSearchResponse(_ApiModel):
    arxiv_query: str
    focus: str | None = None
    source: str = "arxiv"
    fetched_count: int = 0
    stored_new_count: int = 0
    updated_count: int = 0
    papers: list[AcademicPaperRecord] = Field(default_factory=list)


class PaperRecommendRequest(_ApiModel):
    goal: str = ""
    focus: ArxivFocusPreset | None = "compute_multipliers"
    target_axis: str | None = None
    include_live_search: bool = False
    max_live_results: int = Field(default=12, ge=1, le=50)
    top_k: int = Field(default=8, ge=1, le=25)
    persist: bool = True


class PaperSynthesizeRequest(_ApiModel):
    paper_ids: list[str] | None = None
    goal: str = ""
    target_axes: list[str] | None = None
    combine_with_archive: bool = True
    max_combos: int = Field(default=4, ge=1, le=10)
    use_llm: bool = False
    enqueue_to_inbox: bool = False


class PaperRecommendationBatchResponse(_ApiModel):
    goal: str = ""
    focus: str | None = None
    top_headroom_axes: list[str] = Field(default_factory=list)
    saturated_axes: list[str] = Field(default_factory=list)
    candidate_papers_evaluated: int = 0
    recommendations: list[PaperRecommendationRecord] = Field(default_factory=list)


class PaperRecommendationListResponse(_ApiModel):
    count: int
    recommendations: list[PaperRecommendationRecord] = Field(default_factory=list)
    kind_filter: RecommendationKind | None = None
    status_filter: RecommendationStatus | None = None


class QueueRecommendationRequest(_ApiModel):
    priority_override: int | None = Field(default=None, ge=1, le=100)


# ---------------------------------------------------------------------------
# Zone-B Recursive Self-Improving Harness, Guard, Replay & Protocols
# ---------------------------------------------------------------------------


class HarnessGateExpectationRequest(_ApiModel):
    direction: Literal["raise", "keep", "lower"]
    size: str = Field(min_length=1, max_length=120)
    why: str = Field(min_length=3, max_length=600)


class HarnessProposeRequest(_ApiModel):
    scope: Literal["planning", "integrity", "modeling", "literature", "all"] = "planning"
    file_updates: dict[str, str] = Field(default_factory=dict)
    deleted_files: list[str] = Field(default_factory=list)
    mechanism: str = Field(min_length=8, max_length=1200)
    change: str = Field(min_length=5, max_length=1200)
    components: list[str] | None = None
    expected: dict[str, HarnessGateExpectationRequest] = Field(min_length=1)
    created_by: str = "human"
    parent_version_id: str | None = None
    forbidden_tokens: list[str] = Field(default_factory=list)
    run_shuffled_audit: bool = True


class HarnessGateObservationRequest(_ApiModel):
    gate: str = Field(min_length=1)
    incumbent_scores: list[float] = Field(min_length=1)
    candidate_scores: list[float] = Field(min_length=1)
    higher_is_better: bool = True
    reliable_pass_threshold: float | None = None
    shadow_twin_scores: list[float] | None = None


class HarnessReplayRequest(_ApiModel):
    observations: list[HarnessGateObservationRequest] = Field(default_factory=list)
    primary_gate: str | None = None
    min_se_multiple: float = Field(default=1.0, gt=0.0)


class HarnessPromoteRequest(_ApiModel):
    actor: str = "human"
    force: bool = False


class HarnessRollbackRequest(_ApiModel):
    target_version_id: str = Field(min_length=1)
    reason: str = Field(min_length=3)
    actor: str = "human"


class HarnessGraftRequest(_ApiModel):
    branch_a_id: str = Field(min_length=1)
    branch_b_id: str = Field(min_length=1)
    actor: str = "composer"


class ProtocolFreezeRequest(_ApiModel):
    campaign_id: str = Field(min_length=1)
    extra_files: list[str] = Field(default_factory=list)
    notes: str = ""
    created_by: str = "human"


class ProtocolVerifyRequest(_ApiModel):
    campaign_id: str = Field(min_length=1)
    extra_files: list[str] = Field(default_factory=list)
    allow_protocol_change: bool = False


class LookaheadBudgetRequest(_ApiModel):
    candidate_gpu_hours: float = Field(ge=0.0)
    confirmation_runs: int = Field(default=1, ge=0)
    eval_gpu_hours_per_run: float = Field(default=0.0, ge=0.0)
    estimated_api_cost_usd: float = Field(default=0.0, ge=0.0)
    daily_api_cost_used_usd: float = Field(default=0.0, ge=0.0)
    requested_arms: int = Field(default=1, ge=1)


# ---------------------------------------------------------------------------
# Closed-Loop Recursion & Feedback Engine (/api/recursion/*)
# ---------------------------------------------------------------------------


class RecursionRunCycleRequest(_ApiModel):
    dry_run: bool = False
    promotion_mode: Literal["auto_quorum", "stage_only"] | None = None
    skip_if_unchanged: bool = False
    auto_ingest: bool = True
    close_runs: bool = True
    synthesize_ideas: bool = True
    distill_memory: bool = True
    distill_guardrails: bool = True
    evolve_ranker: bool = True
    calibrate_integrity: bool = True
    rerank_inbox: bool = True
    sync_literature: bool = False
    rollback_watchdog: bool = True
    max_skeptic_backfill: int | None = Field(default=None, ge=1, le=100)
    max_ideas_to_spawn: int | None = Field(default=None, ge=0, le=50)
    k_folds: int = Field(default=5, ge=2, le=10)
    max_overfit_gap: float | None = Field(default=None, ge=0.0, le=1.0)


class RecursionSchedulerConfigureRequest(_ApiModel):
    enabled: bool | None = None
    interval_sec: float | None = Field(default=None, ge=5.0, le=86400.0)
    promotion_mode: Literal["auto_quorum", "stage_only"] | None = None
    skip_if_unchanged: bool = True
    auto_ingest: bool = True
    close_runs: bool = True
    synthesize_ideas: bool = True
    distill_memory: bool = True
    distill_guardrails: bool = True
    evolve_ranker: bool = True
    calibrate_integrity: bool = True
    rerank_inbox: bool = True
    sync_literature: bool = False
    rollback_watchdog: bool = True
    k_folds: int = Field(default=5, ge=2, le=10)
    max_overfit_gap: float | None = Field(default=None, ge=0.0, le=1.0)
