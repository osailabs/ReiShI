"""Research Archive Repository: idempotent Experiment/Run CRUD, prior-art gating, and frontier promotion."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from typing import Any, Literal

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.orm import Session

from reishi.common.enums import (
    AcceleratorFamily,
    CodeZone,
    ExecutionLane,
    ExitClassification,
    ExperimentAxis,
    FrameworkBackend,
    HardwareValidityFlag,
    MultiplierTrend,
    NoveltyStatus,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.common.provenance import compute_config_hash
from reishi.storage.database import DatabaseManager
from reishi.storage.embeddings import (
    Embedder,
    LocalSemanticEmbedder,
    compute_prior_art_similarity,
    cosine_similarity,
)
from reishi.storage.models import (
    DatasetSnapshot,
    EnvFingerprint,
    EvalSuite,
    Experiment,
    ExternalReferenceModel,
    FrontierAnchor,
    HfAsset,
    IdeaInbox,
    MultiplierWaterfall,
    OperatorJournal,
    ResearchThread,
    Run,
)

SourceOrigin = Literal["autonomous", "human", "recipe_backfill", "hf_backfill"]
ThreadStatus = Literal["active", "saturated", "paused", "completed", "abandoned"]
IdeaSource = Literal[
    "operator", "human", "headroom_engine", "archive_synthesis", "external_literature"
]
IdeaStatus = Literal["queued", "vetting", "accepted", "skipped_duplicate", "deferred"]
JournalAgentRole = Literal[
    "orchestrator", "architect", "implementer", "skeptic", "corpus_scientist", "strategist"
]
JournalActionType = Literal[
    "hypothesis_created",
    "prior_art_checked",
    "run_submitted",
    "run_steered",
    "verdict_recorded",
    "skeptic_audit",
    "thread_pivoted",
    "promotion_completed",
    "probe_analyzed",
    "handoff_note",
]
FrontierAxisType = Literal["direct_flops", "all_in_flops", "wallclock", "dollar", "tokens"]
FrontierSchedulePhase = Literal["decayed", "stable_trunk", "anneal"]
RetentionPolicy = Literal["ephemeral", "milestone", "frontier_permanent"]
HfAssetKind = Literal[
    "base_model",
    "posttrained_model",
    "quality_classifier",
    "vision_jepa",
    "tokenizer",
    "pretrain_dataset",
    "primer_dataset",
    "eval_dataset",
]
HfModality = Literal["text", "code", "vision", "omni", "tabular"]
EvalSuiteKind = Literal[
    "uncheatable",
    "monorepo_pretrain",
    "monorepo_eval",
    "micro_probes",
    "continuous_downstream",
    "execution_verified",
]
VerifierType = Literal[
    "organic", "execution_verified", "formal_proof", "heuristic", "unverified", "mixed"
]
TokensProvenance = Literal["published", "estimated"]
PriorArtClassification = Literal["already_done", "closest_precedent_found", "novel"]

_TERMINAL_VERDICTS: frozenset[str] = frozenset(
    {
        Verdict.CONFIRMED.value,
        Verdict.REFUTED.value,
        Verdict.INCONCLUSIVE.value,
        Verdict.INVALID.value,
        Verdict.SUPERSEDED.value,
    }
)
_CLOSEST_PRECEDENT_THRESHOLD = 0.45
_DEFAULT_DUPLICATE_COSINE_THRESHOLD = 0.92
_SHORT_CODE_EXP_RE = re.compile(r"^EXP-(\d+)$")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def _format_count(value: int) -> str:
    abs_val = abs(value)
    if abs_val >= 1_000_000_000_000:
        scaled = value / 1_000_000_000_000
        return f"{scaled:.0f}T" if scaled.is_integer() else f"{scaled:.1f}T"
    if abs_val >= 1_000_000_000:
        scaled = value / 1_000_000_000
        return f"{scaled:.0f}B" if scaled.is_integer() else f"{scaled:.1f}B"
    if abs_val >= 1_000_000:
        scaled = value / 1_000_000
        return f"{scaled:.0f}M" if scaled.is_integer() else f"{scaled:.1f}M"
    if abs_val >= 1_000:
        scaled = value / 1_000
        return f"{scaled:.0f}K" if scaled.is_integer() else f"{scaled:.1f}K"
    return str(value)


def _format_scale_tested(n_active_params: int | None, realized_tokens: int | None) -> str | None:
    if n_active_params is None:
        return None
    params_str = _format_count(n_active_params)
    tok_val = realized_tokens if realized_tokens is not None else 0
    return f"{params_str} / {_format_count(tok_val)} tok"


def _next_experiment_short_code(session: Session) -> str:
    existing_codes = session.execute(
        sa.select(Experiment.short_code).where(Experiment.short_code.like("EXP-%"))
    ).scalars()
    max_seq = 0
    for code in existing_codes:
        match = _SHORT_CODE_EXP_RE.match(code)
        if match is not None:
            num = int(match.group(1))
            if num > max_seq:
                max_seq = num
    return f"EXP-{max_seq + 1:04d}"


def _experiment_text(
    *,
    title: str,
    hypothesis: str,
    minimal_diff_summary: str,
    axis: str,
    diff_categories: Sequence[str],
) -> str:
    parts = [title.strip(), hypothesis.strip(), minimal_diff_summary.strip(), axis.strip()]
    if diff_categories:
        parts.append(" ".join(cat.strip() for cat in diff_categories if cat.strip()))
    return "\n".join(part for part in parts if part)


def _query_text(query: PriorArtQuery) -> str:
    axis_str = query.axis.value if isinstance(query.axis, ExperimentAxis) else (query.axis or "")
    parts = [query.title.strip(), query.hypothesis.strip(), axis_str.strip()]
    if query.diff_categories:
        parts.append(" ".join(cat.strip() for cat in query.diff_categories if cat.strip()))
    return "\n".join(part for part in parts if part)


def _run_rank_key(run: Run) -> tuple[bool, float, bool, float, int, datetime]:
    return (
        run.m_flop is not None,
        run.m_flop if run.m_flop is not None else float("-inf"),
        run.m_wallclock is not None,
        run.m_wallclock if run.m_wallclock is not None else float("-inf"),
        run.realized_tokens,
        run.created_at,
    )


def _load_best_runs_by_experiment(
    session: Session, experiment_ids: Sequence[str]
) -> dict[str, Run]:
    if not experiment_ids:
        return {}
    runs = session.execute(
        sa.select(Run).where(Run.experiment_id.in_(experiment_ids))
    ).scalars()
    best: dict[str, Run] = {}
    for run in runs:
        current = best.get(run.experiment_id)
        if current is None or _run_rank_key(run) > _run_rank_key(current):
            best[run.experiment_id] = run
    return best


def _normalize_idempotency_key(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _enum_value(value: ExperimentAxis | Verdict | RunStatus | RunTier | str) -> str:
    return str(value.value) if hasattr(value, "value") else str(value)


# ---------------------------------------------------------------------------
# Strict Pydantic DTOs
# ---------------------------------------------------------------------------


class ExperimentCreate(BaseModel):
    """Input payload for creating a causal research experiment in `reishi.experiments`."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    axis: ExperimentAxis
    hypothesis: str = Field(min_length=1)
    minimal_diff_summary: str = Field(min_length=1)
    base_git_sha: str = Field(min_length=1)
    config_json: dict[str, Any]
    short_code: str | None = None
    idempotency_key: str | None = None
    thread_id: str | None = None
    parent_experiment_id: str | None = None
    baseline_anchor_id: str | None = None
    operator_version_id: str | None = None
    source_origin: SourceOrigin = "autonomous"
    recipe_path: str | None = None
    architecture_diagram_uri: str | None = None
    code_zone: CodeZone = CodeZone.ZONE_A
    quantitative_prediction: dict[str, Any] = Field(default_factory=dict)
    novelty_status: NoveltyStatus = NoveltyStatus.NOVEL
    closest_precedent_ids: list[str] = Field(default_factory=list)
    prior_art_delta_summary: str | None = None
    diff_categories: list[str] = Field(default_factory=list)
    is_confounded: bool = False
    candidate_git_sha: str | None = None
    git_patch_uri: str | None = None
    touches_protected_paths: bool = False
    created_by: str = "operator"

    @field_validator("idempotency_key", mode="after")
    @classmethod
    def _clean_idempotency_key(cls, value: str | None) -> str | None:
        return _normalize_idempotency_key(value)


class ExperimentUpdate(BaseModel):
    """Partial mutable fields on an existing `Experiment` record."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    hypothesis: str | None = None
    quantitative_prediction: dict[str, Any] | None = None
    human_notes: str | None = None
    failure_mode_tags: list[str] | None = None
    diagnosis: str | None = None
    candidate_git_sha: str | None = None
    git_patch_uri: str | None = None
    rl_trajectory_uri: str | None = None
    is_confounded: bool | None = None


class PriorArtQuery(BaseModel):
    """Query payload for `check_idea_prior_art` novelty & precedent gating."""

    model_config = ConfigDict(extra="forbid")

    title: str
    hypothesis: str
    axis: ExperimentAxis | str | None = None
    diff_categories: list[str] = Field(default_factory=list)
    config_diff: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=0)
    duplicate_cosine_threshold: float = Field(
        default=_DEFAULT_DUPLICATE_COSINE_THRESHOLD, ge=0.0, le=1.0
    )


class PriorArtPrecedent(BaseModel):
    """Scored historical experiment returned by `check_idea_prior_art`."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    short_code: str
    title: str
    axis: str
    similarity: float
    semantic_similarity: float
    tag_jaccard: float
    config_overlap: float
    verdict: str
    minimal_diff: str
    diagnosis: str | None = None
    failure_mode_tags: list[str] = Field(default_factory=list)
    best_m_flop: float | None = None
    best_m_wallclock: float | None = None
    scale_tested: str | None = None


class PriorArtReport(BaseModel):
    """Novelty & precedent classification emitted by `check_idea_prior_art`."""

    model_config = ConfigDict(extra="forbid")

    classification: PriorArtClassification
    exact_or_near_duplicate: PriorArtPrecedent | None = None
    closest_precedents: list[PriorArtPrecedent] = Field(default_factory=list)
    recommended_novelty_status: NoveltyStatus
    suggested_action: str
    duplicate_warning: bool


class ArchiveSearchResult(BaseModel):
    """Single ranked hit from `search_archive` hybrid experiment search."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    short_code: str
    title: str
    axis: str
    verdict: str
    novelty_status: str
    similarity: float
    minimal_diff: str
    diagnosis: str | None = None
    failure_mode_tags: list[str] = Field(default_factory=list)
    failed_scale_regime: str | None = None
    diff_categories: list[str] = Field(default_factory=list)
    best_m_flop: float | None = None
    best_m_wallclock: float | None = None
    scale_tested: str | None = None
    created_at: datetime
    decided_at: datetime | None = None


class RunCreate(BaseModel):
    """Input payload for registering a run in `reishi.runs`."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    experiment_id: str
    fingerprint_hash: str
    dataset_snapshot_id: str
    runner_adapter: str
    hardware_sku: str
    tier: RunTier
    n_active_params: int = Field(gt=0)
    n_total_params: int = Field(gt=0)
    target_tokens: int = Field(ge=0)
    idempotency_key: str | None = None
    compared_anchor_id: str | None = None
    execution_lane: ExecutionLane = ExecutionLane.EXPLORATORY
    schedule_phase: SchedulePhase = SchedulePhase.DECAYED
    grace_period_pct: float = Field(default=0.15, ge=0.0, le=1.0)
    is_wsd_trunk: bool = False
    parent_checkpoint_run_id: str | None = None
    fork_step: int | None = None
    node_id: str | None = None
    allocated_gpu_indices: list[int] = Field(default_factory=list)
    worker_pgid: int | None = None
    max_gpu_hours_cap: float | None = None
    status: RunStatus = RunStatus.QUEUED
    hardware_validity_flag: HardwareValidityFlag = HardwareValidityFlag.CLEAN
    preflight_report: dict[str, Any] = Field(default_factory=dict)
    numeric_precision_spec: dict[str, Any] = Field(default_factory=dict)
    optimizer_spec: dict[str, Any] = Field(default_factory=dict)
    loop_recurrence_factor: float = 1.0
    artifact_retention_policy: RetentionPolicy = "ephemeral"
    parquet_prefix_uri: str | None = None

    @field_validator("idempotency_key", mode="after")
    @classmethod
    def _clean_idempotency_key(cls, value: str | None) -> str | None:
        return _normalize_idempotency_key(value)

    @model_validator(mode="after")
    def _validate_param_counts(self) -> RunCreate:
        if self.n_total_params < self.n_active_params:
            raise ValueError(
                f"n_total_params ({self.n_total_params}) must be >= n_active_params "
                f"({self.n_active_params})."
            )
        return self


class RunSummaryUpdate(BaseModel):
    """Partial lifecycle, compute accounting, and outcome update for `reishi.runs`."""

    model_config = ConfigDict(extra="forbid")

    status: RunStatus | None = None
    exit_classification: ExitClassification | None = None
    exit_reason: str | None = None
    hardware_validity_flag: HardwareValidityFlag | None = None
    preflight_report: dict[str, Any] | None = None
    layering_dag_passed: bool | None = None
    causality_check_passed: bool | None = None
    gradcheck_passed: bool | None = None
    mup_check_passed: bool | None = None
    kernel_equiv_passed: bool | None = None
    realized_tokens: int | None = Field(default=None, ge=0)
    direct_flops: float | None = Field(default=None, ge=0.0)
    all_in_flops: float | None = Field(default=None, ge=0.0)
    run_specific_overhead_flops: float | None = Field(default=None, ge=0.0)
    wallclock_gpu_hours: float | None = Field(default=None, ge=0.0)
    estimated_cost_usd: float | None = None
    mean_mfu: float | None = None
    kv_or_state_bytes_per_token: int | None = None
    max_verified_context_len: int | None = None
    hf_published_repo_id: str | None = None
    hf_published_revision_sha: str | None = None
    final_uncheatable_bpb: float | None = None
    final_monorepo_pretrain_log_ppl: float | None = None
    final_monorepo_pretrain_bpb: float | None = None
    final_monorepo_eval_log_ppl: float | None = None
    final_monorepo_eval_bpb: float | None = None
    rlvr_verified_pass_rate: float | None = None
    m_flop: float | None = None
    m_flop_ci_low: float | None = None
    m_flop_ci_high: float | None = None
    m_wallclock: float | None = None
    m_wallclock_ci_low: float | None = None
    m_wallclock_ci_high: float | None = None
    m_dollar: float | None = None
    m_dollar_ci_low: float | None = None
    m_dollar_ci_high: float | None = None
    multiplier_trend: MultiplierTrend | None = None
    is_pareto_frontier: bool | None = None
    checkpoint_uri: str | None = None
    checkpoint_sha256: str | None = None
    artifact_retention_policy: RetentionPolicy | None = None
    profiler_trace_uri: str | None = None
    parquet_prefix_uri: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None


class IdeaCreate(BaseModel):
    """Input payload for enqueueing an idea into `reishi.idea_inbox`."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    source: IdeaSource = "operator"
    literature_source_id: str | None = None
    axis: ExperimentAxis | None = None
    priority: int = 50
    status: IdeaStatus = "queued"
    prior_art_report: dict[str, Any] = Field(default_factory=dict)


class JournalEntryCreate(BaseModel):
    """Input payload for appending a continuity entry to `reishi.operator_journal`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    action_type: JournalActionType
    summary: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    operator_version_id: str | None = None
    agent_role: JournalAgentRole = "orchestrator"
    pending_followups: list[Any] = Field(default_factory=list)
    context_snapshot_hash: str | None = None
    related_experiment_ids: list[str] = Field(default_factory=list)
    related_run_ids: list[str] = Field(default_factory=list)


class FrontierAnchorCreate(BaseModel):
    """Input payload for atomically promoting a new active `FrontierAnchor`."""

    model_config = ConfigDict(extra="forbid")

    version_tag: str = Field(min_length=1)
    fingerprint_hash: str
    hardware_sku: str
    eval_suite_id: str
    axis_type: FrontierAxisType
    promoted_from_run_id: str
    curve_fit_params: dict[str, Any]
    interpolated_surface: dict[str, Any]
    noise_model_params: dict[str, Any]
    schedule_phase: FrontierSchedulePhase = "decayed"
    contributing_run_ids: list[str] = Field(default_factory=list)
    promoted_at: datetime | None = None


class WaterfallEntryCreate(BaseModel):
    """Input payload for appending a promotion row to `reishi.multiplier_waterfall`."""

    model_config = ConfigDict(extra="forbid")

    promoted_run_id: str
    experiment_id: str
    axis: ExperimentAxis | str
    label: str = Field(min_length=1)
    incremental_m_flop: float
    incremental_m_wallclock: float
    cumulative_m_flop: float
    cumulative_m_wallclock: float
    incremental_m_dollar: float | None = None
    cumulative_m_dollar: float | None = None
    stacking_efficiency: float | None = None
    promoted_at: datetime | None = None


class HfAssetUpsert(BaseModel):
    """Idempotent upsert payload for `reishi.hf_assets`."""

    model_config = ConfigDict(extra="forbid")

    hf_repo_id: str = Field(min_length=1)
    hf_revision_sha: str = Field(min_length=1)
    asset_kind: HfAssetKind
    modality: HfModality = "text"
    tags: list[str] = Field(default_factory=list)
    linked_run_id: str | None = None
    linked_snapshot_id: str | None = None
    card_summary: str | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class EvalSuiteCreate(BaseModel):
    """Idempotent upsert payload for `reishi.eval_suites`."""

    model_config = ConfigDict(extra="forbid")

    eval_suite_id: str = Field(min_length=1)
    suite_kind: EvalSuiteKind
    manifest_sha256: str = Field(min_length=1)
    cutoff_date: date | None = None
    is_active: bool = True
    superseded_by_suite_id: str | None = None
    notes: str | None = None


class DatasetSnapshotCreate(BaseModel):
    """Idempotent upsert payload for `reishi.dataset_snapshots`."""

    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    tokenizer_id: str = Field(min_length=1)
    tokenizer_hash: str = Field(min_length=1)
    total_tokens: int = Field(gt=0)
    mixture_spec: dict[str, Any]
    hf_repo_id: str | None = None
    hf_revision_sha: str | None = None
    quality_classifier_id: str | None = None
    quality_summary: dict[str, Any] = Field(default_factory=dict)
    contamination_report: dict[str, Any] = Field(default_factory=dict)
    monorepo_pretrain_sha: str | None = None
    monorepo_eval_sha: str | None = None
    generator_model_run_id: str | None = None
    recursion_depth: int = Field(default=0, ge=0)
    verifier_type: VerifierType = "organic"
    real_token_frac: float = Field(default=1.0, ge=0.0, le=1.0)
    diversity_metrics: dict[str, Any] = Field(default_factory=dict)
    upstream_prep_flops: float = Field(default=0.0, ge=0.0)


class EnvFingerprintCreate(BaseModel):
    """Idempotent upsert payload for `reishi.env_fingerprints`."""

    model_config = ConfigDict(extra="forbid")

    fingerprint_hash: str = Field(min_length=1)
    hardware_sku: str = Field(min_length=1)
    gpu_count: int = Field(gt=0)
    interconnect: str = Field(min_length=1)
    container_digest: str = Field(min_length=1)
    framework_version: str = Field(min_length=1)
    driver_or_runtime_version: str = Field(min_length=1)
    dataset_snapshot_id: str = Field(min_length=1)
    tokenizer_hash: str = Field(min_length=1)
    eval_harness_sha: str = Field(min_length=1)
    dataloader_seed: int
    accelerator_family: AcceleratorFamily = AcceleratorFamily.NVIDIA_GPU
    framework_backend: FrameworkBackend = FrameworkBackend.JAX_GPU
    gpu_cost_per_hour_usd: float | None = None
    calibration_canary_run_id: str | None = None
    is_calibrated: bool = False
    drift_offset_bpb: float | None = None
    verified_at: datetime | None = None


class ExternalModelUpsert(BaseModel):
    """Idempotent upsert payload for `reishi.external_reference_models`."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    eval_suite_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    organization: str = Field(min_length=1)
    tokens_provenance: TokensProvenance
    estimated_pretraining_flops: float = Field(gt=0.0)
    bpb: float
    n_active_params: int | None = None
    n_total_params: int | None = None
    training_tokens: int | None = None
    monorepo_eval_log_ppl: float | None = None
    monorepo_eval_bpb: float | None = None
    notes: str | None = None


# ---------------------------------------------------------------------------
# Repository Implementation
# ---------------------------------------------------------------------------


class ArchiveRepository:
    """Repository encapsulating Research Archive CRUD, prior-art gating, and frontier promotion."""

    def __init__(self, db: DatabaseManager, embedder: Embedder | None = None) -> None:
        self._db = db
        self._embedder: Embedder = embedder if embedder is not None else LocalSemanticEmbedder(dim=1536)

    # -----------------------------------------------------------------------
    # Internal Prior-Art Evaluation
    # -----------------------------------------------------------------------

    def _compute_prior_art(
        self,
        session: Session,
        query: PriorArtQuery,
        *,
        exclude_experiment_id: str | None = None,
    ) -> PriorArtReport:
        query_emb = self._embedder.embed(_query_text(query))
        query_cfg_hash = compute_config_hash(query.config_diff) if query.config_diff else None

        stmt = sa.select(Experiment)
        if exclude_experiment_id is not None:
            stmt = stmt.where(Experiment.experiment_id != exclude_experiment_id)
        experiments = list(session.execute(stmt).scalars())

        if not experiments:
            return PriorArtReport(
                classification="novel",
                exact_or_near_duplicate=None,
                closest_precedents=[],
                recommended_novelty_status=NoveltyStatus.NOVEL,
                suggested_action="No prior experiments in archive; proceed as a novel hypothesis.",
                duplicate_warning=False,
            )

        best_runs = _load_best_runs_by_experiment(
            session, [exp.experiment_id for exp in experiments]
        )

        scored: list[tuple[bool, PriorArtPrecedent]] = []
        for exp in experiments:
            cand_emb = exp.idea_embedding
            if cand_emb is None or len(cand_emb) != len(query_emb):
                cand_emb = self._embedder.embed(
                    _experiment_text(
                        title=exp.title,
                        hypothesis=exp.hypothesis,
                        minimal_diff_summary=exp.minimal_diff_summary,
                        axis=exp.axis,
                        diff_categories=exp.diff_categories,
                    )
                )
            sim = compute_prior_art_similarity(
                query_emb,
                cand_emb,
                query_tags=query.diff_categories,
                candidate_tags=exp.diff_categories,
                query_config=query.config_diff,
                candidate_config=exp.config_json,
            )
            exact_cfg = query_cfg_hash is not None and exp.config_hash == query_cfg_hash
            best_run = best_runs.get(exp.experiment_id)
            scale_tested = (
                _format_scale_tested(best_run.n_active_params, best_run.realized_tokens)
                if best_run is not None
                else None
            )
            precedent = PriorArtPrecedent(
                experiment_id=exp.experiment_id,
                short_code=exp.short_code,
                title=exp.title,
                axis=exp.axis,
                similarity=sim.combined,
                semantic_similarity=sim.semantic,
                tag_jaccard=sim.tag_jaccard,
                config_overlap=sim.config_overlap,
                verdict=exp.verdict,
                minimal_diff=exp.minimal_diff_summary,
                diagnosis=exp.diagnosis,
                failure_mode_tags=list(exp.failure_mode_tags),
                best_m_flop=best_run.m_flop if best_run is not None else None,
                best_m_wallclock=best_run.m_wallclock if best_run is not None else None,
                scale_tested=scale_tested,
            )
            scored.append((exact_cfg, precedent))

        scored.sort(
            key=lambda item: (
                not item[0],
                -item[1].similarity,
                -item[1].semantic_similarity,
                item[1].short_code,
            )
        )
        top_exact_cfg, top = scored[0]
        closest = [item[1] for item in scored[: query.top_k]]

        if (
            top_exact_cfg
            or top.semantic_similarity >= query.duplicate_cosine_threshold
            or top.similarity >= query.duplicate_cosine_threshold
        ):
            reason = (
                "identical config_hash"
                if top_exact_cfg
                else (
                    f"semantic cosine={top.semantic_similarity:.3f}, "
                    f"hybrid={top.similarity:.3f}"
                )
            )
            if top.verdict == Verdict.REFUTED.value:
                recommended = NoveltyStatus.RETEST_ON_NEW_FRONTIER
                action = (
                    f"Duplicate warning: matches refuted experiment {top.short_code} ({reason}). "
                    "Do not re-run unless justified by a new frontier anchor or explicit diff."
                )
            else:
                recommended = NoveltyStatus.REFINES_PRECEDENT
                action = (
                    f"Duplicate warning: matches {top.verdict} experiment {top.short_code} "
                    f"({reason}). Review existing results before launching."
                )
            return PriorArtReport(
                classification="already_done",
                exact_or_near_duplicate=top,
                closest_precedents=closest,
                recommended_novelty_status=recommended,
                suggested_action=action,
                duplicate_warning=True,
            )

        if top.similarity >= _CLOSEST_PRECEDENT_THRESHOLD:
            if top.verdict == Verdict.REFUTED.value and top.semantic_similarity >= 0.80:
                recommended = NoveltyStatus.RETEST_ON_NEW_FRONTIER
                action = (
                    f"Closely resembles refuted precedent {top.short_code} "
                    f"(hybrid={top.similarity:.3f}). Specify how this fixes its failure mode "
                    "or why it warrants retesting on the new frontier."
                )
            else:
                recommended = NoveltyStatus.REFINES_PRECEDENT
                action = (
                    f"Related precedent {top.short_code} ({top.verdict}, "
                    f"hybrid={top.similarity:.3f}). Proceed with explicit delta summary."
                )
            return PriorArtReport(
                classification="closest_precedent_found",
                exact_or_near_duplicate=None,
                closest_precedents=closest,
                recommended_novelty_status=recommended,
                suggested_action=action,
                duplicate_warning=False,
            )

        return PriorArtReport(
            classification="novel",
            exact_or_near_duplicate=None,
            closest_precedents=closest,
            recommended_novelty_status=NoveltyStatus.NOVEL,
            suggested_action=(
                f"Novel idea (top hybrid similarity={top.similarity:.3f}). Safe to proceed."
            ),
            duplicate_warning=False,
        )

    def _lookup_experiment(self, session: Session, experiment_id_or_short_code: str) -> Experiment | None:
        if _is_valid_uuid(experiment_id_or_short_code):
            canonical = str(uuid.UUID(experiment_id_or_short_code))
            found = session.get(Experiment, canonical)
            if found is not None:
                return found
        return session.execute(
            sa.select(Experiment).where(Experiment.short_code == experiment_id_or_short_code)
        ).scalar_one_or_none()

    # -----------------------------------------------------------------------
    # Experiment CRUD & Prior-Art Search
    # -----------------------------------------------------------------------

    def check_idea_prior_art(self, query: PriorArtQuery) -> PriorArtReport:
        """Compare a candidate idea against all archived experiments using hybrid similarity."""
        with self._db.session() as session:
            return self._compute_prior_art(session, query)

    def create_experiment(
        self,
        data: ExperimentCreate,
        *,
        duplicate_cosine_threshold: float = _DEFAULT_DUPLICATE_COSINE_THRESHOLD,
    ) -> tuple[Experiment, PriorArtReport]:
        """Idempotently create an `Experiment`, compute its embedding, and return prior-art check."""
        with self._db.session() as session:
            if data.idempotency_key is not None:
                existing = session.execute(
                    sa.select(Experiment).where(Experiment.idempotency_key == data.idempotency_key)
                ).scalar_one_or_none()
                if existing is not None:
                    report = self._compute_prior_art(
                        session,
                        PriorArtQuery(
                            title=existing.title,
                            hypothesis=existing.hypothesis,
                            axis=existing.axis,
                            diff_categories=list(existing.diff_categories),
                            config_diff=dict(existing.config_json),
                            duplicate_cosine_threshold=duplicate_cosine_threshold,
                        ),
                        exclude_experiment_id=existing.experiment_id,
                    )
                    return existing, report

            report = self._compute_prior_art(
                session,
                PriorArtQuery(
                    title=data.title,
                    hypothesis=data.hypothesis,
                    axis=data.axis,
                    diff_categories=data.diff_categories,
                    config_diff=data.config_json,
                    duplicate_cosine_threshold=duplicate_cosine_threshold,
                ),
            )

            short_code = (
                data.short_code.strip()
                if data.short_code is not None and data.short_code.strip()
                else _next_experiment_short_code(session)
            )
            config_hash = compute_config_hash(data.config_json)
            idea_embedding = self._embedder.embed(
                _experiment_text(
                    title=data.title,
                    hypothesis=data.hypothesis,
                    minimal_diff_summary=data.minimal_diff_summary,
                    axis=data.axis.value,
                    diff_categories=data.diff_categories,
                )
            )

            experiment = Experiment(
                short_code=short_code,
                idempotency_key=data.idempotency_key,
                thread_id=data.thread_id,
                parent_experiment_id=data.parent_experiment_id,
                baseline_anchor_id=data.baseline_anchor_id,
                operator_version_id=data.operator_version_id,
                title=data.title,
                source_origin=data.source_origin,
                recipe_path=data.recipe_path,
                architecture_diagram_uri=data.architecture_diagram_uri,
                axis=data.axis.value,
                code_zone=data.code_zone.value,
                hypothesis=data.hypothesis,
                quantitative_prediction=dict(data.quantitative_prediction),
                novelty_status=data.novelty_status.value,
                closest_precedent_ids=list(data.closest_precedent_ids),
                prior_art_delta_summary=data.prior_art_delta_summary,
                minimal_diff_summary=data.minimal_diff_summary,
                diff_categories=list(data.diff_categories),
                is_confounded=data.is_confounded,
                base_git_sha=data.base_git_sha,
                candidate_git_sha=data.candidate_git_sha,
                git_patch_uri=data.git_patch_uri,
                touches_protected_paths=data.touches_protected_paths,
                config_hash=config_hash,
                config_json=dict(data.config_json),
                idea_embedding=idea_embedding,
                created_by=data.created_by,
            )
            session.add(experiment)
            session.flush()
            session.refresh(experiment)
            return experiment, report

    def get_experiment(self, experiment_id_or_short_code: str) -> Experiment | None:
        """Fetch an experiment by canonical UUID `experiment_id` or `short_code`."""
        with self._db.session() as session:
            return self._lookup_experiment(session, experiment_id_or_short_code)

    def update_experiment(self, experiment_id: str, patch: ExperimentUpdate) -> Experiment:
        """Apply partial mutable updates to an existing experiment and refresh its embedding if needed."""
        with self._db.session() as session:
            experiment = self._lookup_experiment(session, experiment_id)
            if experiment is None:
                raise LookupError(f"Experiment '{experiment_id}' not found.")

            updates = patch.model_dump(exclude_unset=True)
            reembed = "title" in updates or "hypothesis" in updates
            for field_name, value in updates.items():
                setattr(experiment, field_name, value)

            if reembed:
                experiment.idea_embedding = self._embedder.embed(
                    _experiment_text(
                        title=experiment.title,
                        hypothesis=experiment.hypothesis,
                        minimal_diff_summary=experiment.minimal_diff_summary,
                        axis=experiment.axis,
                        diff_categories=experiment.diff_categories,
                    )
                )

            session.flush()
            session.refresh(experiment)
            return experiment

    def record_verdict(
        self,
        experiment_id: str,
        verdict: Verdict,
        *,
        diagnosis: str | None = None,
        failure_mode_tags: list[str] | None = None,
        failed_scale_regime: str | None = None,
        human_notes: str | None = None,
    ) -> Experiment:
        """Record an experiment verdict, setting `decided_at` on terminal verdicts."""
        with self._db.session() as session:
            experiment = self._lookup_experiment(session, experiment_id)
            if experiment is None:
                raise LookupError(f"Experiment '{experiment_id}' not found.")

            verdict_val = _enum_value(verdict)
            experiment.verdict = verdict_val
            if diagnosis is not None:
                experiment.diagnosis = diagnosis
            if failure_mode_tags is not None:
                experiment.failure_mode_tags = list(failure_mode_tags)
            if failed_scale_regime is not None:
                experiment.failed_scale_regime = failed_scale_regime
            if human_notes is not None:
                experiment.human_notes = human_notes
            if verdict_val in _TERMINAL_VERDICTS:
                experiment.decided_at = _utc_now()

            session.flush()
            session.refresh(experiment)
            return experiment

    def list_experiments(
        self,
        *,
        axis: ExperimentAxis | str | None = None,
        verdicts: Iterable[Verdict | str] | None = None,
        thread_id: str | None = None,
        source_origin: SourceOrigin | str | None = None,
        limit: int = 50,
    ) -> list[Experiment]:
        """List experiments matching optional structured filters, newest first."""
        stmt = sa.select(Experiment)
        if axis is not None:
            stmt = stmt.where(Experiment.axis == _enum_value(axis))
        if verdicts is not None:
            verdict_vals = [_enum_value(v) for v in verdicts]
            if not verdict_vals:
                return []
            stmt = stmt.where(Experiment.verdict.in_(verdict_vals))
        if thread_id is not None:
            stmt = stmt.where(Experiment.thread_id == thread_id)
        if source_origin is not None:
            stmt = stmt.where(Experiment.source_origin == str(source_origin))
        stmt = stmt.order_by(Experiment.created_at.desc(), Experiment.short_code.desc()).limit(limit)
        with self._db.session() as session:
            return list(session.execute(stmt).scalars())

    def search_archive(
        self,
        query: str,
        *,
        axis: ExperimentAxis | str | None = None,
        verdicts: Iterable[Verdict | str] | None = None,
        failure_mode_tags: Iterable[str] | None = None,
        include_negative_results: bool = True,
        limit: int = 15,
    ) -> list[ArchiveSearchResult]:
        """Hybrid semantic + structured search across the Research Archive."""
        if limit <= 0:
            return []

        stmt = sa.select(Experiment)
        if axis is not None:
            stmt = stmt.where(Experiment.axis == _enum_value(axis))
        if verdicts is not None:
            verdict_vals = [_enum_value(v) for v in verdicts]
            if not verdict_vals:
                return []
            stmt = stmt.where(Experiment.verdict.in_(verdict_vals))
        if not include_negative_results:
            stmt = stmt.where(Experiment.verdict != Verdict.REFUTED.value)

        wanted_tags = {
            tag.strip().lower() for tag in (failure_mode_tags or ()) if tag.strip()
        }
        cleaned_query = query.strip()
        query_emb = self._embedder.embed(cleaned_query) if cleaned_query else None

        with self._db.session() as session:
            experiments = list(session.execute(stmt).scalars())
            if wanted_tags:
                experiments = [
                    exp
                    for exp in experiments
                    if wanted_tags & {t.strip().lower() for t in exp.failure_mode_tags}
                ]
            if not experiments:
                return []

            best_runs = _load_best_runs_by_experiment(
                session, [exp.experiment_id for exp in experiments]
            )

            results: list[ArchiveSearchResult] = []
            for exp in experiments:
                sim = 0.0
                if query_emb is not None:
                    cand_emb = exp.idea_embedding
                    if cand_emb is None or len(cand_emb) != len(query_emb):
                        cand_emb = self._embedder.embed(
                            _experiment_text(
                                title=exp.title,
                                hypothesis=exp.hypothesis,
                                minimal_diff_summary=exp.minimal_diff_summary,
                                axis=exp.axis,
                                diff_categories=exp.diff_categories,
                            )
                        )
                    sim = cosine_similarity(query_emb, cand_emb)

                best_run = best_runs.get(exp.experiment_id)
                results.append(
                    ArchiveSearchResult(
                        experiment_id=exp.experiment_id,
                        short_code=exp.short_code,
                        title=exp.title,
                        axis=exp.axis,
                        verdict=exp.verdict,
                        novelty_status=exp.novelty_status,
                        similarity=sim,
                        minimal_diff=exp.minimal_diff_summary,
                        diagnosis=exp.diagnosis,
                        failure_mode_tags=list(exp.failure_mode_tags),
                        failed_scale_regime=exp.failed_scale_regime,
                        diff_categories=list(exp.diff_categories),
                        best_m_flop=best_run.m_flop if best_run is not None else None,
                        best_m_wallclock=best_run.m_wallclock if best_run is not None else None,
                        scale_tested=(
                            _format_scale_tested(best_run.n_active_params, best_run.realized_tokens)
                            if best_run is not None
                            else None
                        ),
                        created_at=exp.created_at,
                        decided_at=exp.decided_at,
                    )
                )

            results.sort(
                key=lambda item: (
                    -item.similarity,
                    -item.created_at.timestamp(),
                    item.short_code,
                )
            )
            return results[:limit]

    # -----------------------------------------------------------------------
    # Runs
    # -----------------------------------------------------------------------

    def create_run(self, data: RunCreate) -> Run:
        """Idempotently register a run in `reishi.runs`."""
        with self._db.session() as session:
            if data.idempotency_key is not None:
                existing = session.execute(
                    sa.select(Run).where(Run.idempotency_key == data.idempotency_key)
                ).scalar_one_or_none()
                if existing is not None:
                    return existing

            run = Run(
                run_id=data.run_id,
                idempotency_key=data.idempotency_key,
                experiment_id=data.experiment_id,
                fingerprint_hash=data.fingerprint_hash,
                dataset_snapshot_id=data.dataset_snapshot_id,
                compared_anchor_id=data.compared_anchor_id,
                runner_adapter=data.runner_adapter,
                hardware_sku=data.hardware_sku,
                tier=data.tier.value,
                execution_lane=data.execution_lane.value,
                schedule_phase=data.schedule_phase.value,
                grace_period_pct=data.grace_period_pct,
                is_wsd_trunk=data.is_wsd_trunk,
                parent_checkpoint_run_id=data.parent_checkpoint_run_id,
                fork_step=data.fork_step,
                node_id=data.node_id,
                allocated_gpu_indices=list(data.allocated_gpu_indices),
                worker_pgid=data.worker_pgid,
                max_gpu_hours_cap=data.max_gpu_hours_cap,
                status=data.status.value,
                hardware_validity_flag=data.hardware_validity_flag.value,
                preflight_report=dict(data.preflight_report),
                numeric_precision_spec=dict(data.numeric_precision_spec),
                optimizer_spec=dict(data.optimizer_spec),
                loop_recurrence_factor=data.loop_recurrence_factor,
                n_active_params=data.n_active_params,
                n_total_params=data.n_total_params,
                target_tokens=data.target_tokens,
                artifact_retention_policy=data.artifact_retention_policy,
                parquet_prefix_uri=data.parquet_prefix_uri,
            )
            session.add(run)
            session.flush()
            session.refresh(run)
            return run

    def update_run(self, run_id: str, patch: RunSummaryUpdate) -> Run:
        """Apply partial summary/metric/status updates to an existing `Run`."""
        with self._db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")

            updates = patch.model_dump(exclude_unset=True)
            for field_name, value in updates.items():
                if hasattr(value, "value"):
                    value = value.value
                setattr(run, field_name, value)

            session.flush()
            session.refresh(run)
            return run

    def get_run(self, run_id: str) -> Run | None:
        """Fetch a run by `run_id`."""
        with self._db.session() as session:
            return session.get(Run, run_id)

    def list_runs(
        self,
        *,
        experiment_id: str | None = None,
        status: RunStatus | str | None = None,
        tier: RunTier | str | None = None,
        limit: int = 50,
    ) -> list[Run]:
        """List runs matching optional filters, newest first."""
        stmt = sa.select(Run)
        if experiment_id is not None:
            stmt = stmt.where(Run.experiment_id == experiment_id)
        if status is not None:
            stmt = stmt.where(Run.status == _enum_value(status))
        if tier is not None:
            stmt = stmt.where(Run.tier == _enum_value(tier))
        stmt = stmt.order_by(Run.created_at.desc(), Run.run_id.asc()).limit(limit)
        with self._db.session() as session:
            return list(session.execute(stmt).scalars())

    # -----------------------------------------------------------------------
    # Research Threads, Idea Inbox & Operator Journal
    # -----------------------------------------------------------------------

    def create_thread(
        self,
        *,
        title: str,
        axis: ExperimentAxis,
        conjecture: str,
        source_origin: SourceOrigin = "autonomous",
        recipe_path: str | None = None,
        architecture_diagram_uri: str | None = None,
        status: ThreadStatus = "active",
        open_questions: Sequence[Any] = (),
        ranked_backlog: Sequence[Any] = (),
        max_gpu_hours_before_review: float | None = None,
        priority_rank: int = 100,
    ) -> ResearchThread:
        """Create a persistent research thread in `reishi.research_threads`."""
        with self._db.session() as session:
            thread = ResearchThread(
                title=title,
                axis=axis.value,
                conjecture=conjecture,
                source_origin=source_origin,
                recipe_path=recipe_path,
                architecture_diagram_uri=architecture_diagram_uri,
                status=status,
                open_questions=list(open_questions),
                ranked_backlog=list(ranked_backlog),
                max_gpu_hours_before_review=max_gpu_hours_before_review,
                priority_rank=priority_rank,
            )
            session.add(thread)
            session.flush()
            session.refresh(thread)
            return thread

    def list_threads(self, *, status: ThreadStatus | str | None = None) -> list[ResearchThread]:
        """List research threads ordered by priority rank and recency."""
        stmt = sa.select(ResearchThread)
        if status is not None:
            stmt = stmt.where(ResearchThread.status == str(status))
        stmt = stmt.order_by(ResearchThread.priority_rank.asc(), ResearchThread.updated_at.desc())
        with self._db.session() as session:
            return list(session.execute(stmt).scalars())

    def enqueue_idea(self, data: IdeaCreate) -> IdeaInbox:
        """Insert a candidate idea into `reishi.idea_inbox`."""
        with self._db.session() as session:
            idea = IdeaInbox(
                source=data.source,
                literature_source_id=data.literature_source_id,
                axis=data.axis.value if data.axis is not None else None,
                title=data.title,
                description=data.description,
                priority=data.priority,
                status=data.status,
                prior_art_report=dict(data.prior_art_report),
            )
            session.add(idea)
            session.flush()
            session.refresh(idea)
            return idea

    def list_idea_inbox(
        self, *, status: IdeaStatus | str | None = "queued", limit: int = 20
    ) -> list[IdeaInbox]:
        """List inbox ideas ordered by highest priority then oldest first."""
        stmt = sa.select(IdeaInbox)
        if status is not None:
            stmt = stmt.where(IdeaInbox.status == str(status))
        stmt = stmt.order_by(IdeaInbox.priority.desc(), IdeaInbox.created_at.asc()).limit(limit)
        with self._db.session() as session:
            return list(session.execute(stmt).scalars())

    def update_idea_status(
        self,
        idea_id: str,
        status: IdeaStatus,
        *,
        prior_art_report: dict[str, Any] | None = None,
        spawned_experiment_id: str | None = None,
    ) -> IdeaInbox:
        """Update an inbox idea's lifecycle status, prior-art report, or spawned experiment."""
        with self._db.session() as session:
            idea = session.get(IdeaInbox, str(uuid.UUID(idea_id)) if _is_valid_uuid(idea_id) else idea_id)
            if idea is None:
                raise LookupError(f"Idea '{idea_id}' not found.")
            idea.status = status
            if prior_art_report is not None:
                idea.prior_art_report = dict(prior_art_report)
            if spawned_experiment_id is not None:
                idea.spawned_experiment_id = spawned_experiment_id
            if status in {"accepted", "skipped_duplicate", "deferred"}:
                idea.processed_at = _utc_now()
            session.flush()
            session.refresh(idea)
            return idea

    def record_journal_entry(self, data: JournalEntryCreate) -> OperatorJournal:
        """Append a structured continuity entry to `reishi.operator_journal`."""
        with self._db.session() as session:
            entry = OperatorJournal(
                session_id=data.session_id,
                operator_version_id=data.operator_version_id,
                agent_role=data.agent_role,
                action_type=data.action_type,
                summary=data.summary,
                rationale=data.rationale,
                pending_followups=list(data.pending_followups),
                context_snapshot_hash=data.context_snapshot_hash,
                related_experiment_ids=list(data.related_experiment_ids),
                related_run_ids=list(data.related_run_ids),
            )
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def recent_journal_entries(self, limit: int = 10) -> list[OperatorJournal]:
        """Return the most recent operator journal entries for session continuity."""
        stmt = (
            sa.select(OperatorJournal)
            .order_by(OperatorJournal.created_at.desc(), OperatorJournal.decision_id.desc())
            .limit(limit)
        )
        with self._db.session() as session:
            return list(session.execute(stmt).scalars())

    # -----------------------------------------------------------------------
    # Frontier Anchors & Multiplier Waterfall (ORCHESTRATOR / HUMAN_ADMIN)
    # -----------------------------------------------------------------------

    def promote_frontier_anchor(self, data: FrontierAnchorCreate) -> FrontierAnchor:
        """Atomically deactivate the previous active anchor and promote the new one.

        Enforced by `DatabaseRole`: raises `RolePermissionError` under `MCP_OPERATOR`
        and `MCP_READONLY`.
        """
        with self._db.session() as session:
            previous_active = list(
                session.execute(
                    sa.select(FrontierAnchor).where(
                        FrontierAnchor.eval_suite_id == data.eval_suite_id,
                        FrontierAnchor.axis_type == data.axis_type,
                        FrontierAnchor.schedule_phase == data.schedule_phase,
                        FrontierAnchor.hardware_sku == data.hardware_sku,
                        FrontierAnchor.is_active.is_(True),
                    )
                ).scalars()
            )
            for old in previous_active:
                old.is_active = False
            if previous_active:
                # Flush deactivation before insert so partial unique index `idx_frontier_one_active`
                # is never momentarily violated on SQLite or PostgreSQL.
                session.flush()

            anchor = FrontierAnchor(
                version_tag=data.version_tag,
                fingerprint_hash=data.fingerprint_hash,
                hardware_sku=data.hardware_sku,
                eval_suite_id=data.eval_suite_id,
                axis_type=data.axis_type,
                schedule_phase=data.schedule_phase,
                promoted_from_run_id=data.promoted_from_run_id,
                contributing_run_ids=list(data.contributing_run_ids),
                curve_fit_params=dict(data.curve_fit_params),
                interpolated_surface=dict(data.interpolated_surface),
                noise_model_params=dict(data.noise_model_params),
                is_active=True,
                promoted_at=data.promoted_at if data.promoted_at is not None else _utc_now(),
            )
            session.add(anchor)
            session.flush()
            session.refresh(anchor)
            return anchor

    def get_active_frontier_anchor(
        self,
        eval_suite_id: str,
        axis_type: str = "direct_flops",
        schedule_phase: str = "decayed",
        hardware_sku: str = "any",
    ) -> FrontierAnchor | None:
        """Return the currently active `FrontierAnchor` for the specified slice."""
        stmt = sa.select(FrontierAnchor).where(
            FrontierAnchor.eval_suite_id == eval_suite_id,
            FrontierAnchor.axis_type == axis_type,
            FrontierAnchor.schedule_phase == schedule_phase,
            FrontierAnchor.hardware_sku == hardware_sku,
            FrontierAnchor.is_active.is_(True),
        )
        with self._db.session() as session:
            return session.execute(stmt).scalar_one_or_none()

    def append_waterfall_entry(self, data: WaterfallEntryCreate) -> MultiplierWaterfall:
        """Append a verified promotion row to `reishi.multiplier_waterfall`."""
        with self._db.session() as session:
            entry = MultiplierWaterfall(
                promoted_run_id=data.promoted_run_id,
                experiment_id=data.experiment_id,
                axis=_enum_value(data.axis),
                label=data.label,
                incremental_m_flop=data.incremental_m_flop,
                incremental_m_wallclock=data.incremental_m_wallclock,
                incremental_m_dollar=data.incremental_m_dollar,
                cumulative_m_flop=data.cumulative_m_flop,
                cumulative_m_wallclock=data.cumulative_m_wallclock,
                cumulative_m_dollar=data.cumulative_m_dollar,
                stacking_efficiency=data.stacking_efficiency,
                promoted_at=data.promoted_at if data.promoted_at is not None else _utc_now(),
            )
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def get_multiplier_waterfall(self) -> list[MultiplierWaterfall]:
        """Return the compounded multiplier waterfall ordered by `generation_seq` ascending."""
        stmt = sa.select(MultiplierWaterfall).order_by(MultiplierWaterfall.generation_seq.asc())
        with self._db.session() as session:
            return list(session.execute(stmt).scalars())

    # -----------------------------------------------------------------------
    # Idempotent Registry & Backfill Upserts
    # -----------------------------------------------------------------------

    def upsert_eval_suite(self, data: EvalSuiteCreate, *, update_existing: bool = True) -> EvalSuite:
        """Idempotently create or update an `EvalSuite` record."""
        with self._db.session() as session:
            suite = session.get(EvalSuite, data.eval_suite_id)
            if suite is None:
                suite = EvalSuite(
                    eval_suite_id=data.eval_suite_id,
                    suite_kind=data.suite_kind,
                    manifest_sha256=data.manifest_sha256,
                    cutoff_date=data.cutoff_date,
                    is_active=data.is_active,
                    superseded_by_suite_id=data.superseded_by_suite_id,
                    notes=data.notes,
                )
                session.add(suite)
            elif update_existing:
                suite.suite_kind = data.suite_kind
                suite.manifest_sha256 = data.manifest_sha256
                suite.cutoff_date = data.cutoff_date
                suite.is_active = data.is_active
                suite.superseded_by_suite_id = data.superseded_by_suite_id
                suite.notes = data.notes
            session.flush()
            session.refresh(suite)
            return suite

    def upsert_dataset_snapshot(self, data: DatasetSnapshotCreate, *, update_existing: bool = True) -> DatasetSnapshot:
        """Idempotently create or update a `DatasetSnapshot` record."""
        with self._db.session() as session:
            snap = session.get(DatasetSnapshot, data.snapshot_id)
            if snap is None:
                snap = DatasetSnapshot(
                    snapshot_id=data.snapshot_id,
                    name=data.name,
                    hf_repo_id=data.hf_repo_id,
                    hf_revision_sha=data.hf_revision_sha,
                    quality_classifier_id=data.quality_classifier_id,
                    tokenizer_id=data.tokenizer_id,
                    tokenizer_hash=data.tokenizer_hash,
                    total_tokens=data.total_tokens,
                    mixture_spec=dict(data.mixture_spec),
                    quality_summary=dict(data.quality_summary),
                    contamination_report=dict(data.contamination_report),
                    monorepo_pretrain_sha=data.monorepo_pretrain_sha,
                    monorepo_eval_sha=data.monorepo_eval_sha,
                    generator_model_run_id=data.generator_model_run_id,
                    recursion_depth=data.recursion_depth,
                    verifier_type=data.verifier_type,
                    real_token_frac=data.real_token_frac,
                    diversity_metrics=dict(data.diversity_metrics),
                    upstream_prep_flops=data.upstream_prep_flops,
                )
                session.add(snap)
            elif update_existing:
                snap.name = data.name
                snap.hf_repo_id = data.hf_repo_id
                snap.hf_revision_sha = data.hf_revision_sha
                snap.quality_classifier_id = data.quality_classifier_id
                snap.tokenizer_id = data.tokenizer_id
                snap.tokenizer_hash = data.tokenizer_hash
                snap.total_tokens = data.total_tokens
                snap.mixture_spec = dict(data.mixture_spec)
                snap.quality_summary = dict(data.quality_summary)
                snap.contamination_report = dict(data.contamination_report)
                snap.monorepo_pretrain_sha = data.monorepo_pretrain_sha
                snap.monorepo_eval_sha = data.monorepo_eval_sha
                snap.generator_model_run_id = data.generator_model_run_id
                snap.recursion_depth = data.recursion_depth
                snap.verifier_type = data.verifier_type
                snap.real_token_frac = data.real_token_frac
                snap.diversity_metrics = dict(data.diversity_metrics)
                snap.upstream_prep_flops = data.upstream_prep_flops
            session.flush()
            session.refresh(snap)
            return snap

    def upsert_env_fingerprint(self, data: EnvFingerprintCreate, *, update_existing: bool = True) -> EnvFingerprint:
        """Idempotently create or update an `EnvFingerprint` record."""
        with self._db.session() as session:
            env = session.get(EnvFingerprint, data.fingerprint_hash)
            if env is None:
                env = EnvFingerprint(
                    fingerprint_hash=data.fingerprint_hash,
                    hardware_sku=data.hardware_sku,
                    accelerator_family=data.accelerator_family.value,
                    framework_backend=data.framework_backend.value,
                    gpu_count=data.gpu_count,
                    gpu_cost_per_hour_usd=data.gpu_cost_per_hour_usd,
                    interconnect=data.interconnect,
                    container_digest=data.container_digest,
                    framework_version=data.framework_version,
                    driver_or_runtime_version=data.driver_or_runtime_version,
                    dataset_snapshot_id=data.dataset_snapshot_id,
                    tokenizer_hash=data.tokenizer_hash,
                    eval_harness_sha=data.eval_harness_sha,
                    dataloader_seed=data.dataloader_seed,
                    calibration_canary_run_id=data.calibration_canary_run_id,
                    is_calibrated=data.is_calibrated,
                    drift_offset_bpb=data.drift_offset_bpb,
                    verified_at=data.verified_at,
                )
                session.add(env)
            elif update_existing:
                env.hardware_sku = data.hardware_sku
                env.accelerator_family = data.accelerator_family.value
                env.framework_backend = data.framework_backend.value
                env.gpu_count = data.gpu_count
                env.gpu_cost_per_hour_usd = data.gpu_cost_per_hour_usd
                env.interconnect = data.interconnect
                env.container_digest = data.container_digest
                env.framework_version = data.framework_version
                env.driver_or_runtime_version = data.driver_or_runtime_version
                env.dataset_snapshot_id = data.dataset_snapshot_id
                env.tokenizer_hash = data.tokenizer_hash
                env.eval_harness_sha = data.eval_harness_sha
                env.dataloader_seed = data.dataloader_seed
                env.calibration_canary_run_id = data.calibration_canary_run_id
                env.is_calibrated = data.is_calibrated
                env.drift_offset_bpb = data.drift_offset_bpb
                env.verified_at = data.verified_at
            session.flush()
            session.refresh(env)
            return env

    def upsert_hf_asset(self, data: HfAssetUpsert) -> HfAsset:
        """Idempotently create or update an `HfAsset` keyed by `(hf_repo_id, hf_revision_sha)`."""
        with self._db.session() as session:
            now = _utc_now()
            asset = session.get(HfAsset, (data.hf_repo_id, data.hf_revision_sha))
            if asset is None:
                asset = HfAsset(
                    hf_repo_id=data.hf_repo_id,
                    hf_revision_sha=data.hf_revision_sha,
                    asset_kind=data.asset_kind,
                    modality=data.modality,
                    tags=list(data.tags),
                    linked_run_id=data.linked_run_id,
                    linked_snapshot_id=data.linked_snapshot_id,
                    card_summary=data.card_summary,
                    metadata_json=dict(data.metadata_json),
                    synced_at=now,
                )
                session.add(asset)
            else:
                asset.asset_kind = data.asset_kind
                asset.modality = data.modality
                asset.tags = list(data.tags)
                asset.linked_run_id = data.linked_run_id
                asset.linked_snapshot_id = data.linked_snapshot_id
                asset.card_summary = data.card_summary
                asset.metadata_json = dict(data.metadata_json)
                asset.synced_at = now
            session.flush()
            session.refresh(asset)
            return asset

    def upsert_external_model(self, data: ExternalModelUpsert) -> ExternalReferenceModel:
        """Idempotently create or update an `ExternalReferenceModel`."""
        with self._db.session() as session:
            now = _utc_now()
            model = session.get(ExternalReferenceModel, (data.model_id, data.eval_suite_id))
            if model is None:
                model = ExternalReferenceModel(
                    model_id=data.model_id,
                    eval_suite_id=data.eval_suite_id,
                    display_name=data.display_name,
                    organization=data.organization,
                    n_active_params=data.n_active_params,
                    n_total_params=data.n_total_params,
                    training_tokens=data.training_tokens,
                    tokens_provenance=data.tokens_provenance,
                    estimated_pretraining_flops=data.estimated_pretraining_flops,
                    bpb=data.bpb,
                    monorepo_eval_log_ppl=data.monorepo_eval_log_ppl,
                    monorepo_eval_bpb=data.monorepo_eval_bpb,
                    evaluated_at=now,
                    notes=data.notes,
                )
                session.add(model)
            else:
                model.display_name = data.display_name
                model.organization = data.organization
                model.n_active_params = data.n_active_params
                model.n_total_params = data.n_total_params
                model.training_tokens = data.training_tokens
                model.tokens_provenance = data.tokens_provenance
                model.estimated_pretraining_flops = data.estimated_pretraining_flops
                model.bpb = data.bpb
                model.monorepo_eval_log_ppl = data.monorepo_eval_log_ppl
                model.monorepo_eval_bpb = data.monorepo_eval_bpb
                model.evaluated_at = now
                model.notes = data.notes
            session.flush()
            session.refresh(model)
            return model


__all__ = [
    "ArchiveRepository",
    "ArchiveSearchResult",
    "DatasetSnapshotCreate",
    "EnvFingerprintCreate",
    "EvalSuiteCreate",
    "ExperimentCreate",
    "ExperimentUpdate",
    "ExternalModelUpsert",
    "FrontierAnchorCreate",
    "HfAssetUpsert",
    "IdeaCreate",
    "JournalEntryCreate",
    "PriorArtPrecedent",
    "PriorArtQuery",
    "PriorArtReport",
    "RunCreate",
    "RunSummaryUpdate",
    "WaterfallEntryCreate",
]
