"""SQLAlchemy 2.0 declarative models mirroring `schemas/postgres/001_research_archive.sql`.

Two strictly isolated declarative bases are exported:
- `ReishiBase`: all 29 tables in the `reishi` schema.
- `SealedAuditBase`: both holdout audit tables in the `sealed_audit` schema.

Custom `TypeDecorator` types provide transparent dual PostgreSQL + SQLite portability
without requiring `pgvector` or any GPU/accelerator package at import time.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql.expression import ClauseElement
from sqlalchemy.types import TypeDecorator, TypeEngine


class _DialectLiteral(ClauseElement):
    """Emit dialect-appropriate SQL literals for array `server_default` clauses."""

    inherit_cache = True

    def __init__(self, sqlite_sql: str, postgres_sql: str) -> None:
        self.sqlite_sql = sqlite_sql
        self.postgres_sql = postgres_sql


@compiles(_DialectLiteral)
def _compile_dialect_literal_default(
    element: _DialectLiteral, _compiler: Any, **_kw: Any
) -> str:
    return element.sqlite_sql


@compiles(_DialectLiteral, "postgresql")
def _compile_dialect_literal_postgres(
    element: _DialectLiteral, _compiler: Any, **_kw: Any
) -> str:
    return element.postgres_sql


def _empty_array_default() -> sa.DefaultClause:
    return sa.DefaultClause(_DialectLiteral("'[]'", "'{}'"))


def _new_uuid() -> str:
    """Return a canonical lowercase UUIDv4 string."""
    return str(uuid.uuid4())


def _utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Cross-dialect TypeDecorators (PostgreSQL native + SQLite portable)
# ---------------------------------------------------------------------------


class UUIDString(TypeDecorator[str]):
    """Canonical lowercase UUID string backed by `UUID` on Postgres and `VARCHAR(36)` on SQLite."""

    impl = sa.String(36)
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.UUID(as_uuid=False))
        return dialect.type_descriptor(sa.String(36))

    def process_bind_param(self, value: str | uuid.UUID | None, dialect: Dialect) -> str | None:
        if value is None:
            return None
        return str(uuid.UUID(str(value)))

    def process_result_value(self, value: Any, dialect: Dialect) -> str | None:
        if value is None:
            return None
        return str(value)


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC `datetime` across PostgreSQL (`TIMESTAMPTZ`) and SQLite."""

    impl = sa.DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class JSONBCompat(TypeDecorator[Any]):
    """`JSONB` on PostgreSQL and standard `JSON` on SQLite."""

    impl = sa.JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.JSONB())
        return dialect.type_descriptor(sa.JSON())


class StringArray(TypeDecorator[list[str]]):
    """`TEXT[]` on PostgreSQL and JSON array of strings on SQLite."""

    impl = sa.JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.ARRAY(sa.Text()))
        return dialect.type_descriptor(sa.JSON())

    def process_bind_param(self, value: list[str] | tuple[str, ...] | None, dialect: Dialect) -> list[str] | None:
        if value is None:
            return None
        return [str(v) for v in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[str]:
        if value is None:
            return []
        return [str(v) for v in value]


class UUIDArray(TypeDecorator[list[str]]):
    """`UUID[]` on PostgreSQL and JSON array of canonical UUID strings on SQLite."""

    impl = sa.JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.ARRAY(postgresql.UUID(as_uuid=False)))
        return dialect.type_descriptor(sa.JSON())

    def process_bind_param(self, value: Any, dialect: Dialect) -> list[str] | None:
        if value is None:
            return None
        return [str(uuid.UUID(str(v))) for v in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[str]:
        if value is None:
            return []
        return [str(v) for v in value]


class IntArray(TypeDecorator[list[int]]):
    """`INTEGER[]` on PostgreSQL and JSON array of ints on SQLite."""

    impl = sa.JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.ARRAY(sa.Integer()))
        return dialect.type_descriptor(sa.JSON())

    def process_bind_param(self, value: list[int] | tuple[int, ...] | None, dialect: Dialect) -> list[int] | None:
        if value is None:
            return None
        return [int(v) for v in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[int]:
        if value is None:
            return []
        return [int(v) for v in value]


class EmbeddingVector(TypeDecorator[list[float]]):
    """`vector(dim)` via lazy `pgvector` on Postgres (falling back to `JSONB`), JSON list on SQLite."""

    impl = sa.JSON
    cache_ok = True

    def __init__(self, dim: int = 1536) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            try:
                from pgvector.sqlalchemy import Vector
            except ImportError:
                return dialect.type_descriptor(postgresql.JSONB())
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(sa.JSON())

    def process_bind_param(self, value: list[float] | tuple[float, ...] | None, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        return [float(v) for v in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        return [float(v) for v in value]


# ---------------------------------------------------------------------------
# Separate Declarative Bases for hard schema isolation
# ---------------------------------------------------------------------------


class ReishiBase(DeclarativeBase):
    """Declarative base for all 29 tables in the `reishi` schema."""

    metadata = sa.MetaData(schema="reishi")


class SealedAuditBase(DeclarativeBase):
    """Declarative base for human-only holdout tables in the `sealed_audit` schema."""

    metadata = sa.MetaData(schema="sealed_audit")


# ---------------------------------------------------------------------------
# 1. Eval Suite Registry, Dataset Snapshots & Env Fingerprints
# ---------------------------------------------------------------------------


class EvalSuite(ReishiBase):
    __tablename__ = "eval_suites"
    __table_args__ = (
        sa.CheckConstraint(
            "suite_kind IN ('uncheatable', 'monorepo_pretrain', 'monorepo_eval', "
            "'micro_probes', 'continuous_downstream', 'execution_verified')",
            name="ck_eval_suites_suite_kind",
        ),
    )

    eval_suite_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    suite_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    manifest_sha256: Mapped[str] = mapped_column(sa.Text, nullable=False)
    cutoff_date: Mapped[date | None] = mapped_column(sa.Date, nullable=True)
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=True, server_default=sa.true()
    )
    superseded_by_suite_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.eval_suites.eval_suite_id"), nullable=True
    )
    notes: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class DatasetSnapshot(ReishiBase):
    __tablename__ = "dataset_snapshots"
    __table_args__ = (
        sa.CheckConstraint("total_tokens > 0", name="ck_dataset_snapshots_total_tokens"),
        sa.CheckConstraint("recursion_depth >= 0", name="ck_dataset_snapshots_recursion_depth"),
        sa.CheckConstraint(
            "verifier_type IN ('organic', 'execution_verified', 'formal_proof', "
            "'heuristic', 'unverified', 'mixed')",
            name="ck_dataset_snapshots_verifier_type",
        ),
        sa.CheckConstraint(
            "real_token_frac BETWEEN 0.0 AND 1.0", name="ck_dataset_snapshots_real_token_frac"
        ),
        sa.CheckConstraint(
            "upstream_prep_flops >= 0.0", name="ck_dataset_snapshots_upstream_prep_flops"
        ),
    )

    snapshot_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    hf_repo_id: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    hf_revision_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    quality_classifier_id: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    tokenizer_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    tokenizer_hash: Mapped[str] = mapped_column(sa.Text, nullable=False)
    total_tokens: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    mixture_spec: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    quality_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    contamination_report: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    monorepo_pretrain_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    monorepo_eval_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    generator_model_run_id: Mapped[str | None] = mapped_column(
        sa.Text,
        sa.ForeignKey(
            "reishi.runs.run_id",
            name="fk_dataset_generator_run",
            use_alter=True,
        ),
        nullable=True,
    )
    recursion_depth: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default=sa.text("0")
    )
    verifier_type: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="organic", server_default=sa.text("'organic'")
    )
    real_token_frac: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=1.0, server_default=sa.text("1.0")
    )
    diversity_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    upstream_prep_flops: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class HfAsset(ReishiBase):
    __tablename__ = "hf_assets"
    __table_args__ = (
        sa.CheckConstraint(
            "asset_kind IN ('base_model', 'posttrained_model', 'quality_classifier', "
            "'vision_jepa', 'tokenizer', 'pretrain_dataset', 'primer_dataset', 'eval_dataset')",
            name="ck_hf_assets_asset_kind",
        ),
        sa.CheckConstraint(
            "modality IN ('text', 'code', 'vision', 'omni', 'tabular')",
            name="ck_hf_assets_modality",
        ),
    )

    hf_repo_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    hf_revision_sha: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    asset_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    modality: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="text", server_default=sa.text("'text'")
    )
    tags: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    linked_run_id: Mapped[str | None] = mapped_column(
        sa.Text,
        sa.ForeignKey(
            "reishi.runs.run_id",
            name="fk_hf_asset_run",
            use_alter=True,
        ),
        nullable=True,
    )
    linked_snapshot_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.dataset_snapshots.snapshot_id"), nullable=True
    )
    card_summary: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    synced_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class EnvFingerprint(ReishiBase):
    __tablename__ = "env_fingerprints"
    __table_args__ = (
        sa.CheckConstraint(
            "accelerator_family IN ('nvidia_gpu', 'google_tpu', 'tenstorrent', 'cpu')",
            name="ck_env_fingerprints_accelerator_family",
        ),
        sa.CheckConstraint(
            "framework_backend IN ('jax_gpu', 'jax_tpu', 'jax_tt', 'pytorch_cuda', 'pytorch_cpu')",
            name="ck_env_fingerprints_framework_backend",
        ),
        sa.CheckConstraint("gpu_count > 0", name="ck_env_fingerprints_gpu_count"),
    )

    fingerprint_hash: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    hardware_sku: Mapped[str] = mapped_column(sa.Text, nullable=False)
    accelerator_family: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="nvidia_gpu", server_default=sa.text("'nvidia_gpu'")
    )
    framework_backend: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="jax_gpu", server_default=sa.text("'jax_gpu'")
    )
    gpu_count: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    gpu_cost_per_hour_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    interconnect: Mapped[str] = mapped_column(sa.Text, nullable=False)
    container_digest: Mapped[str] = mapped_column(sa.Text, nullable=False)
    framework_version: Mapped[str] = mapped_column(sa.Text, nullable=False)
    driver_or_runtime_version: Mapped[str] = mapped_column(sa.Text, nullable=False)
    dataset_snapshot_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.dataset_snapshots.snapshot_id"), nullable=False
    )
    tokenizer_hash: Mapped[str] = mapped_column(sa.Text, nullable=False)
    eval_harness_sha: Mapped[str] = mapped_column(sa.Text, nullable=False)
    dataloader_seed: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    calibration_canary_run_id: Mapped[str | None] = mapped_column(
        sa.Text,
        sa.ForeignKey(
            "reishi.runs.run_id",
            name="fk_env_canary_run",
            use_alter=True,
        ),
        nullable=True,
    )
    is_calibrated: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    drift_offset_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    verified_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


# ---------------------------------------------------------------------------
# 2. Second-Order RSI: Operator Versioning, Replay Evals & Literature Feed
# ---------------------------------------------------------------------------


class OperatorVersion(ReishiBase):
    __tablename__ = "operator_versions"
    __table_args__ = (
        sa.CheckConstraint(
            "status IN ('shadow', 'active', 'retired')",
            name="ck_operator_versions_status",
        ),
    )

    operator_version_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    base_model_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    internal_model_run_id: Mapped[str | None] = mapped_column(
        sa.Text,
        sa.ForeignKey(
            "reishi.runs.run_id",
            name="fk_operator_internal_run",
            use_alter=True,
        ),
        nullable=True,
    )
    role_config_json: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="shadow", server_default=sa.text("'shadow'")
    )
    shadow_replay_score: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    promoted_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class OperatorEval(ReishiBase):
    __tablename__ = "operator_evals"

    eval_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    operator_version_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.operator_versions.operator_version_id"), nullable=False
    )
    window_start: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    experiments_proposed: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default=sa.text("0")
    )
    frontier_hit_rate: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    prediction_mae_m_flop: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    diagnosis_fix_rate: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    idea_diversity_entropy: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    research_roi_log_m_per_gpu_hr: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    api_cost_usd: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    evaluated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class ExternalLiteratureFeed(ReishiBase):
    __tablename__ = "external_literature_feed"
    __table_args__ = (
        sa.CheckConstraint(
            "source_kind IN ('arxiv', 'blog', 'repo_kernel', 'open_weights')",
            name="ck_external_literature_feed_source_kind",
        ),
    )

    source_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    source_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    external_url: Mapped[str] = mapped_column(sa.Text, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    published_at: Mapped[date | None] = mapped_column(sa.Date, nullable=True)
    distilled_hypotheses: Mapped[list[Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=list, server_default=sa.text("'[]'")
    )
    axis_tags: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    processed: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    ingested_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


# ---------------------------------------------------------------------------
# 3. Persistent Research Momentum (Threads, Operator Journal & Idea Inbox)
# ---------------------------------------------------------------------------


_AXIS_VALUES = (
    "'corpus', 'kernels', 'precision_stability', 'architecture', "
    "'attention', 'optimizer_schedule', 'weight_space', 'objective_midtrain', "
    "'posttrain_rlvr', 'systems_distributed', 'harness_rsi', 'composite'"
)


class ResearchThread(ReishiBase):
    __tablename__ = "research_threads"
    __table_args__ = (
        sa.CheckConstraint(
            "source_origin IN ('autonomous', 'human', 'recipe_backfill', 'hf_backfill')",
            name="ck_research_threads_source_origin",
        ),
        sa.CheckConstraint(f"axis IN ({_AXIS_VALUES})", name="ck_research_threads_axis"),
        sa.CheckConstraint(
            "status IN ('active', 'saturated', 'paused', 'completed', 'abandoned')",
            name="ck_research_threads_status",
        ),
        sa.CheckConstraint(
            "saturation_score BETWEEN 0.0 AND 1.0",
            name="ck_research_threads_saturation_score",
        ),
    )

    thread_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    source_origin: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="autonomous", server_default=sa.text("'autonomous'")
    )
    recipe_path: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    architecture_diagram_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    axis: Mapped[str] = mapped_column(sa.Text, nullable=False)
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="active", server_default=sa.text("'active'")
    )
    conjecture: Mapped[str] = mapped_column(sa.Text, nullable=False)
    open_questions: Mapped[list[Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=list, server_default=sa.text("'[]'")
    )
    ranked_backlog: Mapped[list[Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=list, server_default=sa.text("'[]'")
    )
    gpu_hours_spent: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    max_gpu_hours_before_review: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    marginal_gain_per_gpu_hr: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    saturation_score: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    priority_rank: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=100, server_default=sa.text("100")
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class OperatorJournal(ReishiBase):
    __tablename__ = "operator_journal"
    __table_args__ = (
        sa.CheckConstraint(
            "agent_role IN ('orchestrator', 'architect', 'implementer', 'skeptic', "
            "'corpus_scientist', 'strategist')",
            name="ck_operator_journal_agent_role",
        ),
        sa.CheckConstraint(
            "action_type IN ('hypothesis_created', 'prior_art_checked', 'run_submitted', "
            "'run_steered', 'verdict_recorded', 'skeptic_audit', 'thread_pivoted', "
            "'promotion_completed', 'probe_analyzed', 'handoff_note')",
            name="ck_operator_journal_action_type",
        ),
        sa.Index("idx_operator_journal_recent", sa.text("created_at DESC")),
    )

    decision_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    session_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    operator_version_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.operator_versions.operator_version_id"), nullable=True
    )
    agent_role: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="orchestrator", server_default=sa.text("'orchestrator'")
    )
    action_type: Mapped[str] = mapped_column(sa.Text, nullable=False)
    summary: Mapped[str] = mapped_column(sa.Text, nullable=False)
    rationale: Mapped[str] = mapped_column(sa.Text, nullable=False)
    pending_followups: Mapped[list[Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=list, server_default=sa.text("'[]'")
    )
    context_snapshot_hash: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    related_experiment_ids: Mapped[list[str]] = mapped_column(
        UUIDArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    related_run_ids: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class IdeaInbox(ReishiBase):
    __tablename__ = "idea_inbox"
    __table_args__ = (
        sa.CheckConstraint(
            "source IN ('operator', 'human', 'headroom_engine', 'archive_synthesis', "
            "'external_literature')",
            name="ck_idea_inbox_source",
        ),
        sa.CheckConstraint(f"axis IN ({_AXIS_VALUES})", name="ck_idea_inbox_axis"),
        sa.CheckConstraint(
            "status IN ('queued', 'vetting', 'accepted', 'skipped_duplicate', 'deferred')",
            name="ck_idea_inbox_status",
        ),
        sa.Index(
            "idx_idea_inbox_queue",
            "status",
            sa.text("priority DESC"),
            sa.text("created_at ASC"),
        ),
    )

    idea_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    source: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="operator", server_default=sa.text("'operator'")
    )
    literature_source_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.external_literature_feed.source_id"), nullable=True
    )
    axis: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    description: Mapped[str] = mapped_column(sa.Text, nullable=False)
    priority: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=50, server_default=sa.text("50")
    )
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="queued", server_default=sa.text("'queued'")
    )
    prior_art_report: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    spawned_experiment_id: Mapped[str | None] = mapped_column(
        UUIDString(),
        sa.ForeignKey(
            "reishi.experiments.experiment_id",
            name="fk_idea_spawned_experiment",
            use_alter=True,
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    processed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


# ---------------------------------------------------------------------------
# 4. Causal Experiment DAG & Scientific Memory
# ---------------------------------------------------------------------------


class Experiment(ReishiBase):
    __tablename__ = "experiments"
    __table_args__ = (
        sa.CheckConstraint(
            "source_origin IN ('autonomous', 'human', 'recipe_backfill', 'hf_backfill')",
            name="ck_experiments_source_origin",
        ),
        sa.CheckConstraint(f"axis IN ({_AXIS_VALUES})", name="ck_experiments_axis"),
        sa.CheckConstraint(
            "code_zone IN ('zone_a', 'zone_b', 'zone_c_blocked')",
            name="ck_experiments_code_zone",
        ),
        sa.CheckConstraint(
            "novelty_status IN ('novel', 'refines_precedent', 'retest_on_new_frontier', "
            "'composition')",
            name="ck_experiments_novelty_status",
        ),
        sa.CheckConstraint(
            "verdict IN ('pending', 'running', 'confirmed', 'refuted', 'inconclusive', "
            "'invalid', 'superseded')",
            name="ck_experiments_verdict",
        ),
        sa.Index("idx_experiments_axis_verdict", "axis", "verdict"),
        sa.Index("idx_experiments_parent", "parent_experiment_id"),
        sa.Index("idx_experiments_thread", "thread_id"),
        sa.Index("idx_experiments_failure_tags", "failure_mode_tags", postgresql_using="gin"),
        sa.Index("idx_experiments_diff_cats", "diff_categories", postgresql_using="gin"),
    )

    experiment_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    short_code: Mapped[str] = mapped_column(sa.Text, nullable=False, unique=True)
    idempotency_key: Mapped[str | None] = mapped_column(sa.Text, nullable=True, unique=True)
    thread_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.research_threads.thread_id"), nullable=True
    )
    parent_experiment_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=True
    )
    baseline_anchor_id: Mapped[str | None] = mapped_column(
        UUIDString(),
        sa.ForeignKey(
            "reishi.frontier_anchors.anchor_id",
            name="fk_experiments_baseline_anchor",
            use_alter=True,
        ),
        nullable=True,
    )
    operator_version_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.operator_versions.operator_version_id"), nullable=True
    )
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    source_origin: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="autonomous", server_default=sa.text("'autonomous'")
    )
    recipe_path: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    architecture_diagram_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    axis: Mapped[str] = mapped_column(sa.Text, nullable=False)
    code_zone: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="zone_a", server_default=sa.text("'zone_a'")
    )
    hypothesis: Mapped[str] = mapped_column(sa.Text, nullable=False)
    quantitative_prediction: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    novelty_status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="novel", server_default=sa.text("'novel'")
    )
    closest_precedent_ids: Mapped[list[str]] = mapped_column(
        UUIDArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    prior_art_delta_summary: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    minimal_diff_summary: Mapped[str] = mapped_column(sa.Text, nullable=False)
    diff_categories: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    is_confounded: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    base_git_sha: Mapped[str] = mapped_column(sa.Text, nullable=False)
    candidate_git_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    git_patch_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    touches_protected_paths: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    config_hash: Mapped[str] = mapped_column(sa.Text, nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    verdict: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="pending", server_default=sa.text("'pending'")
    )
    diagnosis: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    failure_mode_tags: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    failed_scale_regime: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    human_notes: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    idea_embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(1536), nullable=True)
    rl_trajectory_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    created_by: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="operator", server_default=sa.text("'operator'")
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    decided_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


# ---------------------------------------------------------------------------
# 5. Runs
# ---------------------------------------------------------------------------


class Run(ReishiBase):
    __tablename__ = "runs"
    __table_args__ = (
        sa.CheckConstraint(
            "tier IN ('T0_kernel_bench', 'T0_probe', 'opt_lr_sweep', 'T1_proxy', 'T2_sweep', "
            "'T3_validation', 'canary', 'wsd_cooldown', 'composition', 'midtrain_anneal', "
            "'posttrain_rlvr', 'weight_meta_train', 'zone_b_replay')",
            name="ck_runs_tier",
        ),
        sa.CheckConstraint(
            "execution_lane IN ('exploratory', 'promotion')",
            name="ck_runs_execution_lane",
        ),
        sa.CheckConstraint(
            "schedule_phase IN ('stable_trunk', 'decayed', 'cosine_mid', 'anneal', "
            "'rlvr', 'microbench')",
            name="ck_runs_schedule_phase",
        ),
        sa.CheckConstraint(
            "grace_period_pct BETWEEN 0.0 AND 1.0", name="ck_runs_grace_period_pct"
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'awaiting_approval', 'preflight', 'running', 'pruned', "
            "'completed', 'failed', 'preempted', 'cancelled')",
            name="ck_runs_status",
        ),
        sa.CheckConstraint(
            "exit_classification IN ('clean', 'pruned_below_frontier', 'oom', "
            "'nan_divergence', 'precision_collapse', 'kernel_numerical_mismatch', "
            "'nccl_deadlock', 'hardware_fault', 'code_error', 'preflight_rejected', "
            "'protected_path_blocked', 'budget_exceeded', 'preempted', 'user_cancelled')",
            name="ck_runs_exit_classification",
        ),
        sa.CheckConstraint(
            "hardware_validity_flag IN ('clean', 'degraded_throttled', 'degraded_straggler', "
            "'degraded_io_contention')",
            name="ck_runs_hardware_validity_flag",
        ),
        sa.CheckConstraint("n_active_params > 0", name="ck_runs_n_active_params"),
        sa.CheckConstraint(
            "n_total_params >= n_active_params", name="ck_runs_n_total_params"
        ),
        sa.CheckConstraint("target_tokens >= 0", name="ck_runs_target_tokens"),
        sa.CheckConstraint(
            "multiplier_trend IN ('expanding', 'constant', 'decaying', 'single_point')",
            name="ck_runs_multiplier_trend",
        ),
        sa.CheckConstraint(
            "artifact_retention_policy IN ('ephemeral', 'milestone', 'frontier_permanent')",
            name="ck_runs_artifact_retention_policy",
        ),
        sa.Index("idx_runs_experiment", "experiment_id"),
        sa.Index("idx_runs_status_tier", "status", "tier"),
        sa.Index("idx_runs_fingerprint", "fingerprint_hash"),
        sa.Index("idx_runs_sku", "hardware_sku"),
        sa.Index(
            "idx_runs_active_lease",
            "lease_expires_at",
            postgresql_where=sa.text("status = 'running'"),
            sqlite_where=sa.text("status = 'running'"),
        ),
        sa.Index(
            "idx_runs_pareto",
            "is_pareto_frontier",
            postgresql_where=sa.text("is_pareto_frontier = TRUE"),
            sqlite_where=sa.text("is_pareto_frontier = 1"),
        ),
    )

    run_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    idempotency_key: Mapped[str | None] = mapped_column(sa.Text, nullable=True, unique=True)
    experiment_id: Mapped[str] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=False
    )
    fingerprint_hash: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.env_fingerprints.fingerprint_hash"), nullable=False
    )
    dataset_snapshot_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.dataset_snapshots.snapshot_id"), nullable=False
    )
    compared_anchor_id: Mapped[str | None] = mapped_column(
        UUIDString(),
        sa.ForeignKey(
            "reishi.frontier_anchors.anchor_id",
            name="fk_runs_compared_anchor",
            use_alter=True,
        ),
        nullable=True,
    )
    runner_adapter: Mapped[str] = mapped_column(sa.Text, nullable=False)
    hardware_sku: Mapped[str] = mapped_column(sa.Text, nullable=False)
    tier: Mapped[str] = mapped_column(sa.Text, nullable=False)
    execution_lane: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="exploratory", server_default=sa.text("'exploratory'")
    )
    schedule_phase: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="decayed", server_default=sa.text("'decayed'")
    )
    grace_period_pct: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.15, server_default=sa.text("0.15")
    )

    # WSD & mid-run checkpoint forking lineage
    is_wsd_trunk: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    parent_checkpoint_run_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=True
    )
    fork_step: Mapped[int | None] = mapped_column(sa.BigInteger, nullable=True)

    # Live process lease & deadlock detection
    node_id: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    allocated_gpu_indices: Mapped[list[int]] = mapped_column(
        IntArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    worker_pgid: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    max_gpu_hours_cap: Mapped[float | None] = mapped_column(sa.Double, nullable=True)

    # Lifecycle & failure taxonomy
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="queued", server_default=sa.text("'queued'")
    )
    exit_classification: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    exit_reason: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    hardware_validity_flag: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="clean", server_default=sa.text("'clean'")
    )

    # Pre-flight, kernel & precision verification flags
    preflight_report: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    layering_dag_passed: Mapped[bool | None] = mapped_column(sa.Boolean, nullable=True)
    causality_check_passed: Mapped[bool | None] = mapped_column(sa.Boolean, nullable=True)
    gradcheck_passed: Mapped[bool | None] = mapped_column(sa.Boolean, nullable=True)
    mup_check_passed: Mapped[bool | None] = mapped_column(sa.Boolean, nullable=True)
    kernel_equiv_passed: Mapped[bool | None] = mapped_column(sa.Boolean, nullable=True)
    numeric_precision_spec: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    optimizer_spec: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    optimizer_state_bytes_per_param: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    lr_basin_width_log10: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    loop_recurrence_factor: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=1.0, server_default=sa.text("1.0")
    )

    # Model, state & canonical compute accounting
    n_active_params: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    n_total_params: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    target_tokens: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    realized_tokens: Mapped[int] = mapped_column(
        sa.BigInteger, nullable=False, default=0, server_default=sa.text("0")
    )
    direct_flops: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    all_in_flops: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    run_specific_overhead_flops: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    wallclock_gpu_hours: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    estimated_cost_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    mean_mfu: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    kv_or_state_bytes_per_token: Mapped[int | None] = mapped_column(sa.BigInteger, nullable=True)
    max_verified_context_len: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    hf_published_repo_id: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    hf_published_revision_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)

    # Key summary outcomes
    final_uncheatable_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    final_monorepo_pretrain_log_ppl: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    final_monorepo_pretrain_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    final_monorepo_eval_log_ppl: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    final_monorepo_eval_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    rlvr_verified_pass_rate: Mapped[float | None] = mapped_column(sa.Double, nullable=True)

    # North Star compute multipliers
    m_flop: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_flop_ci_low: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_flop_ci_high: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_wallclock: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_wallclock_ci_low: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_wallclock_ci_high: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_dollar: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_dollar_ci_low: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    m_dollar_ci_high: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    multiplier_trend: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    is_pareto_frontier: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )

    # Artifact URIs & lifecycle retention
    checkpoint_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    checkpoint_sha256: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    artifact_retention_policy: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="ephemeral", server_default=sa.text("'ephemeral'")
    )
    profiler_trace_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    parquet_prefix_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


# ---------------------------------------------------------------------------
# 6. Weight-Space Interventions, Skeptic Audits & Frontier Anchors
# ---------------------------------------------------------------------------


class WeightIntervention(ReishiBase):
    __tablename__ = "weight_interventions"
    __table_args__ = (
        sa.CheckConstraint(
            "intervention_kind IN ('surgical_cpt_steering', 'learned_weight_nudge', "
            "'spectral_clamp_edit', 'memorization_subspace_prune', 'grokking_kick', "
            "'swa_ema_merge', 'model_soup_ties_dare', 'weight_extrapolation', "
            "'progressive_growth')",
            name="ck_weight_interventions_intervention_kind",
        ),
        sa.CheckConstraint(
            "opt_state_policy IN ('preserve', 'damp_momentum', 'reset_target_layers', "
            "'project_orthogonal', 'offline_between_runs')",
            name="ck_weight_interventions_opt_state_policy",
        ),
        sa.Index("idx_weight_interventions_run", "run_id", "step"),
    )

    intervention_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    run_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=False
    )
    step: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    intervention_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    meta_model_run_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=True
    )
    target_layers: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    opt_state_policy: Mapped[str] = mapped_column(sa.Text, nullable=False)
    nudge_rel_norm: Mapped[float] = mapped_column(sa.Double, nullable=False)
    pre_train_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    pre_val_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    post_0step_val_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    post_kstep_val_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    eval_horizon_k_steps: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    survived_opt_washout: Mapped[bool | None] = mapped_column(sa.Boolean, nullable=True)
    rolled_back: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    rollback_checkpoint_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    applied_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class AgentReview(ReishiBase):
    __tablename__ = "agent_reviews"
    __table_args__ = (
        sa.CheckConstraint(
            "verdict IN ('approve_promotion', 'request_follow_up', 'reject_confounded')",
            name="ck_agent_reviews_verdict",
        ),
    )

    review_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    run_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=False
    )
    experiment_id: Mapped[str] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=False
    )
    reviewer_role: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="skeptic", server_default=sa.text("'skeptic'")
    )
    operator_version_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.operator_versions.operator_version_id"), nullable=True
    )
    verdict: Mapped[str] = mapped_column(sa.Text, nullable=False)
    checks_json: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    objections: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    summary: Mapped[str] = mapped_column(sa.Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class FrontierAnchor(ReishiBase):
    __tablename__ = "frontier_anchors"
    __table_args__ = (
        sa.CheckConstraint(
            "axis_type IN ('direct_flops', 'all_in_flops', 'wallclock', 'dollar', 'tokens')",
            name="ck_frontier_anchors_axis_type",
        ),
        sa.CheckConstraint(
            "schedule_phase IN ('decayed', 'stable_trunk', 'anneal')",
            name="ck_frontier_anchors_schedule_phase",
        ),
        sa.UniqueConstraint(
            "version_tag",
            "eval_suite_id",
            "axis_type",
            "schedule_phase",
            "hardware_sku",
            name="uq_frontier_anchors_version_key",
        ),
        sa.Index(
            "idx_frontier_one_active",
            "eval_suite_id",
            "axis_type",
            "schedule_phase",
            "hardware_sku",
            unique=True,
            postgresql_where=sa.text("is_active = TRUE"),
            sqlite_where=sa.text("is_active = 1"),
        ),
    )

    anchor_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    version_tag: Mapped[str] = mapped_column(sa.Text, nullable=False)
    fingerprint_hash: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.env_fingerprints.fingerprint_hash"), nullable=False
    )
    hardware_sku: Mapped[str] = mapped_column(sa.Text, nullable=False)
    eval_suite_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.eval_suites.eval_suite_id"), nullable=False
    )
    axis_type: Mapped[str] = mapped_column(sa.Text, nullable=False)
    schedule_phase: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="decayed", server_default=sa.text("'decayed'")
    )
    promoted_from_run_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=False
    )
    contributing_run_ids: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    curve_fit_params: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    interpolated_surface: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    noise_model_params: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=True, server_default=sa.true()
    )
    promoted_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class MultiplierWaterfall(ReishiBase):
    __tablename__ = "multiplier_waterfall"

    waterfall_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    generation_seq: Mapped[int] = mapped_column(
        sa.Integer,
        sa.Identity(always=False),
        nullable=False,
        unique=True,
    )
    promoted_run_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=False
    )
    experiment_id: Mapped[str] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=False
    )
    axis: Mapped[str] = mapped_column(sa.Text, nullable=False)
    label: Mapped[str] = mapped_column(sa.Text, nullable=False)
    incremental_m_flop: Mapped[float] = mapped_column(sa.Double, nullable=False)
    incremental_m_wallclock: Mapped[float] = mapped_column(sa.Double, nullable=False)
    incremental_m_dollar: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    cumulative_m_flop: Mapped[float] = mapped_column(sa.Double, nullable=False)
    cumulative_m_wallclock: Mapped[float] = mapped_column(sa.Double, nullable=False)
    cumulative_m_dollar: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    stacking_efficiency: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    promoted_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


@sa.event.listens_for(MultiplierWaterfall, "before_insert")
def _assign_sqlite_generation_seq(
    mapper: Any, connection: sa.engine.Connection, target: MultiplierWaterfall
) -> None:
    """Emulate Postgres `SERIAL UNIQUE` on SQLite for non-PK `generation_seq`."""
    if target.generation_seq is not None or connection.dialect.name != "sqlite":
        return
    tbl = MultiplierWaterfall.__table__
    db_max = int(
        connection.execute(
            sa.select(sa.func.coalesce(sa.func.max(tbl.c.generation_seq), 0))
        ).scalar_one()
    )
    tx = connection.get_transaction()
    state = connection.info.get("_reishi_wf_seq_state")
    pending_max = int(state[1]) if state is not None and state[0] is tx else 0
    next_val = max(db_max, pending_max) + 1
    connection.info["_reishi_wf_seq_state"] = (tx, next_val)
    target.generation_seq = next_val


# ---------------------------------------------------------------------------
# 7. External Reference Models, Capability Thresholds & Transfer Drift
# ---------------------------------------------------------------------------


class ExternalReferenceModel(ReishiBase):
    __tablename__ = "external_reference_models"
    __table_args__ = (
        sa.CheckConstraint(
            "tokens_provenance IN ('published', 'estimated')",
            name="ck_external_reference_models_tokens_provenance",
        ),
        sa.CheckConstraint(
            "estimated_pretraining_flops > 0",
            name="ck_external_reference_models_estimated_pretraining_flops",
        ),
    )

    model_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    eval_suite_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.eval_suites.eval_suite_id"), primary_key=True
    )
    display_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    organization: Mapped[str] = mapped_column(sa.Text, nullable=False)
    n_active_params: Mapped[int | None] = mapped_column(sa.BigInteger, nullable=True)
    n_total_params: Mapped[int | None] = mapped_column(sa.BigInteger, nullable=True)
    training_tokens: Mapped[int | None] = mapped_column(sa.BigInteger, nullable=True)
    tokens_provenance: Mapped[str] = mapped_column(sa.Text, nullable=False)
    estimated_pretraining_flops: Mapped[float] = mapped_column(sa.Double, nullable=False)
    bpb: Mapped[float] = mapped_column(sa.Double, nullable=False)
    monorepo_eval_log_ppl: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    monorepo_eval_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    notes: Mapped[str | None] = mapped_column(sa.Text, nullable=True)


class CapabilityThreshold(ReishiBase):
    __tablename__ = "capability_thresholds"
    __table_args__ = (
        sa.CheckConstraint(
            "metric_name IN ('log_ppl', 'bpb')",
            name="ck_capability_thresholds_metric_name",
        ),
    )

    threshold_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    eval_suite_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.eval_suites.eval_suite_id"), nullable=False
    )
    label: Mapped[str] = mapped_column(sa.Text, nullable=False)
    metric_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    threshold_value: Mapped[float] = mapped_column(sa.Double, nullable=False)
    calibrated_from_evals: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    display_order: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default=sa.text("0")
    )


class TransferDriftCheck(ReishiBase):
    __tablename__ = "transfer_drift_checks"

    check_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    frontier_run_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=False
    )
    proxy_suite_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.eval_suites.eval_suite_id"), nullable=False
    )
    downstream_suite_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.eval_suites.eval_suite_id"), nullable=False
    )
    spearman_corr_window: Mapped[float] = mapped_column(sa.Double, nullable=False)
    regression_matrix_json: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    drift_detected: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    checked_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


# ---------------------------------------------------------------------------
# 8. Headroom, Meta-Efficiency, Cluster, Providers, Notebooks, Budgets & Alerts
# ---------------------------------------------------------------------------


class HeadroomSnapshot(ReishiBase):
    __tablename__ = "headroom_snapshots"

    snapshot_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    frontier_run_id: Mapped[str] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=False
    )
    systems_kernel_headroom: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    precision_stability_headroom: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False
    )
    optimization_headroom: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    data_headroom: Mapped[dict[str, Any]] = mapped_column(JSONBCompat(), nullable=False)
    architecture_attn_headroom: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False
    )
    top_opportunities: Mapped[list[Any] | dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False
    )
    generated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class MetaEfficiencySnapshot(ReishiBase):
    __tablename__ = "meta_efficiency_snapshots"

    snapshot_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    window_start: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    rsi_log_m_flop_per_week: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    rsi_log_m_wallclock_per_week: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    rsi_log_m_per_1k_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    research_overhead_ratio: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    total_gpu_cost_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    operator_api_cost_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    generated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


def _default_allowed_tiers() -> list[str]:
    return [
        "T0_kernel_bench",
        "T0_probe",
        "opt_lr_sweep",
        "T1_proxy",
        "T2_sweep",
        "T3_validation",
    ]


class ClusterNode(ReishiBase):
    __tablename__ = "cluster_nodes"
    __table_args__ = (
        sa.CheckConstraint(
            "connector_kind IN ('bare_metal', 'colab_pull', 'kaggle_pull', 'tpu_vm', "
            "'tenstorrent', 'slurm', 'ray', 'k8s', 'skypilot')",
            name="ck_cluster_nodes_connector_kind",
        ),
        sa.CheckConstraint(
            "dispatch_mode IN ('push', 'pull_ephemeral')",
            name="ck_cluster_nodes_dispatch_mode",
        ),
        sa.CheckConstraint("total_gpus > 0", name="ck_cluster_nodes_total_gpus"),
        sa.CheckConstraint("free_gpus >= 0", name="ck_cluster_nodes_free_gpus"),
        sa.CheckConstraint(
            "health_status IN ('healthy', 'degraded', 'draining', 'offline')",
            name="ck_cluster_nodes_health_status",
        ),
    )

    node_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    connector_kind: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="bare_metal", server_default=sa.text("'bare_metal'")
    )
    dispatch_mode: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="push", server_default=sa.text("'push'")
    )
    hardware_sku: Mapped[str] = mapped_column(sa.Text, nullable=False)
    gpu_cost_per_hour_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    allowed_tiers: Mapped[list[str]] = mapped_column(
        StringArray(),
        nullable=False,
        default=_default_allowed_tiers,
        server_default=sa.DefaultClause(
            _DialectLiteral(
                '\'["T0_kernel_bench","T0_probe","opt_lr_sweep","T1_proxy","T2_sweep","T3_validation"]\'',
                '\'{"T0_kernel_bench","T0_probe","opt_lr_sweep","T1_proxy","T2_sweep","T3_validation"}\'',
            )
        ),
    )
    total_gpus: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    free_gpus: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    session_started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    session_expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    weekly_quota_hours: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    weekly_quota_used_hours: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.0, server_default=sa.text("0.0")
    )
    free_disk_gb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    spool_disk_gb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    active_run_ids: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    health_status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="healthy", server_default=sa.text("'healthy'")
    )
    last_heartbeat_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    live_telemetry: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )


class ModelProvider(ReishiBase):
    __tablename__ = "model_providers"
    __table_args__ = (
        sa.CheckConstraint(
            "provider_kind IN ('acp_agy', 'local_openai_compat', 'direct_api')",
            name="ck_model_providers_provider_kind",
        ),
        sa.CheckConstraint(
            "billing_mode IN ('subscription', 'local_free', 'per_token_api')",
            name="ck_model_providers_billing_mode",
        ),
        sa.CheckConstraint(
            "status IN ('healthy', 'rate_limited', 'offline')",
            name="ck_model_providers_status",
        ),
    )

    provider_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    provider_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    endpoint_or_command: Mapped[str] = mapped_column(sa.Text, nullable=False)
    default_model: Mapped[str] = mapped_column(sa.Text, nullable=False)
    assigned_roles: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    billing_mode: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="subscription", server_default=sa.text("'subscription'")
    )
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="healthy", server_default=sa.text("'healthy'")
    )
    quota_window_reset_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    priority: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=100, server_default=sa.text("100")
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class Notebook(ReishiBase):
    __tablename__ = "notebooks"
    __table_args__ = (
        sa.CheckConstraint(
            "notebook_kind IN ('workbench_analysis', 'meta_model_probe', "
            "'colab_worker', 'kaggle_worker', 'human_audit')",
            name="ck_notebooks_notebook_kind",
        ),
    )

    notebook_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    notebook_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    kernel_target: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="local_jupyter", server_default=sa.text("'local_jupyter'")
    )
    notebook_uri: Mapped[str] = mapped_column(sa.Text, nullable=False)
    linked_experiment_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=True
    )
    linked_run_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=True
    )
    linked_thread_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.research_threads.thread_id"), nullable=True
    )
    created_by: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="human", server_default=sa.text("'human'")
    )
    summary: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    last_executed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class BudgetPolicy(ReishiBase):
    __tablename__ = "budget_policies"
    __table_args__ = (
        sa.CheckConstraint("max_daily_gpu_hours > 0", name="ck_budget_policies_daily"),
        sa.CheckConstraint("max_weekly_gpu_hours > 0", name="ck_budget_policies_weekly"),
        sa.CheckConstraint("max_single_run_gpu_hrs > 0", name="ck_budget_policies_single"),
        sa.CheckConstraint("max_sweep_gpu_hours > 0", name="ck_budget_policies_sweep"),
        sa.CheckConstraint("max_parallel_arms > 0", name="ck_budget_policies_parallel"),
    )

    policy_id: Mapped[str] = mapped_column(sa.Text, primary_key=True)
    max_daily_gpu_hours: Mapped[float] = mapped_column(sa.Double, nullable=False)
    max_weekly_gpu_hours: Mapped[float] = mapped_column(sa.Double, nullable=False)
    max_single_run_gpu_hrs: Mapped[float] = mapped_column(sa.Double, nullable=False)
    max_sweep_gpu_hours: Mapped[float] = mapped_column(sa.Double, nullable=False)
    max_parallel_arms: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    max_daily_api_cost_usd: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    warn_threshold_frac: Mapped[float] = mapped_column(
        sa.Double, nullable=False, default=0.80, server_default=sa.text("0.80")
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=True, server_default=sa.true()
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class ApprovalRequest(ReishiBase):
    __tablename__ = "approval_requests"
    __table_args__ = (
        sa.CheckConstraint(
            "request_kind IN ('tier3_run', 'frontier_promotion', 'zone_c_override', "
            "'budget_increase')",
            name="ck_approval_requests_request_kind",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'expired')",
            name="ck_approval_requests_status",
        ),
    )

    approval_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    request_kind: Mapped[str] = mapped_column(sa.Text, nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=True
    )
    run_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=True
    )
    estimated_gpu_hours: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    summary: Mapped[str] = mapped_column(sa.Text, nullable=False)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="pending", server_default=sa.text("'pending'")
    )
    decided_by: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    decision_note: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class WatchdogAlert(ReishiBase):
    __tablename__ = "watchdog_alerts"
    __table_args__ = (
        sa.CheckConstraint(
            "severity IN ('info', 'warning', 'critical')",
            name="ck_watchdog_alerts_severity",
        ),
        sa.CheckConstraint(
            "category IN ('budget', 'api_spend', 'straggler', 'deadlock_killed', "
            "'disk_pressure', 'stagnation', 'idea_looping', 'env_drift', 'hardware_fault', "
            "'protected_path_attempt', 'transfer_drift', 'model_collapse_risk')",
            name="ck_watchdog_alerts_category",
        ),
    )

    alert_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    severity: Mapped[str] = mapped_column(sa.Text, nullable=False)
    category: Mapped[str] = mapped_column(sa.Text, nullable=False)
    run_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=True
    )
    summary: Mapped[str] = mapped_column(sa.Text, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    acknowledged: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


# ---------------------------------------------------------------------------
# 9. Engineering Incidents & Error Events
# ---------------------------------------------------------------------------


class Incident(ReishiBase):
    __tablename__ = "incidents"
    __table_args__ = (
        sa.CheckConstraint(
            "category IN ('runtime_crash', 'perf_degradation', 'numerical_instability', "
            "'kernel_bug', 'data_pipeline', 'distributed_nccl', 'oom_memory', "
            "'hardware_driver', 'eval_harness', 'tooling_infra', 'other')",
            name="ck_incidents_category",
        ),
        sa.CheckConstraint(
            "severity IN ('low', 'medium', 'high', 'critical')",
            name="ck_incidents_severity",
        ),
        sa.CheckConstraint(
            "status IN ('open', 'investigating', 'mitigated', 'resolved', 'wontfix', 'regressed')",
            name="ck_incidents_status",
        ),
        sa.Index("idx_incidents_status_cat", "status", "category"),
        sa.Index("idx_incidents_components", "affected_components", postgresql_using="gin"),
    )

    incident_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    short_code: Mapped[str] = mapped_column(sa.Text, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    category: Mapped[str] = mapped_column(sa.Text, nullable=False)
    severity: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="medium", server_default=sa.text("'medium'")
    )
    status: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="open", server_default=sa.text("'open'")
    )
    symptoms_summary: Mapped[str] = mapped_column(sa.Text, nullable=False)
    symptom_metrics_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    exception_type: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    error_signature_regex: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    hardware_skus: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    framework_backends: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    affected_components: Mapped[list[str]] = mapped_column(
        StringArray(), nullable=False, default=list, server_default=_empty_array_default()
    )
    first_seen_git_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    fixed_in_git_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    fix_patch_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    investigation_notes: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    root_cause: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    resolution_summary: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    verified_impact_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    prevention_guard: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    symptom_embedding: Mapped[list[float] | None] = mapped_column(
        EmbeddingVector(1536), nullable=True
    )
    occurrence_count: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=1, server_default=sa.text("1")
    )
    discovered_by: Mapped[str] = mapped_column(
        sa.Text, nullable=False, default="operator", server_default=sa.text("'operator'")
    )
    resolved_by: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class ErrorEvent(ReishiBase):
    __tablename__ = "error_events"
    __table_args__ = (
        sa.CheckConstraint(
            "phase IN ('dev_local', 'preflight', 'kernel_bench', 'training', "
            "'eval', 'data_pipeline', 'sync_infra', 'notebook')",
            name="ck_error_events_phase",
        ),
        sa.Index("idx_error_events_fingerprint", "error_fingerprint", sa.text("occurred_at DESC")),
        sa.Index("idx_error_events_incident", "incident_id"),
        sa.Index("idx_error_events_run", "run_id"),
    )

    event_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    incident_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.incidents.incident_id"), nullable=True
    )
    run_id: Mapped[str | None] = mapped_column(
        sa.Text, sa.ForeignKey("reishi.runs.run_id"), nullable=True
    )
    experiment_id: Mapped[str | None] = mapped_column(
        UUIDString(), sa.ForeignKey("reishi.experiments.experiment_id"), nullable=True
    )
    phase: Mapped[str] = mapped_column(sa.Text, nullable=False)
    error_type: Mapped[str] = mapped_column(sa.Text, nullable=False)
    error_fingerprint: Mapped[str] = mapped_column(sa.Text, nullable=False)
    error_message: Mapped[str] = mapped_column(sa.Text, nullable=False)
    stack_trace: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    hardware_sku: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    git_sha: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    context_metrics_json: Mapped[dict[str, Any]] = mapped_column(
        JSONBCompat(), nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    raw_log_uri: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


# ---------------------------------------------------------------------------
# 10. Sealed Holdout Audit Schema (HUMAN_ADMIN ONLY)
# ---------------------------------------------------------------------------


class SealedEvalResult(SealedAuditBase):
    """Holdout evaluation results — physically isolated in SQLite, role-revoked in Postgres."""

    __tablename__ = "eval_results"
    __table_args__ = (
        sa.CheckConstraint(
            "trigger_reason IN ('scheduled_periodic', 'promotion_candidate', "
            "'tier3_milestone', 'manual')",
            name="ck_sealed_eval_results_trigger_reason",
        ),
    )

    audit_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    # Cross-schema logical FK to reishi.runs(run_id) — omitted as a SQLAlchemy ForeignKey
    # so SealedAuditBase stays in a completely separate MetaData / isolated SQLite DB file.
    run_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    step: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    sealed_suite_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    eval_harness_sha: Mapped[str] = mapped_column(sa.Text, nullable=False)
    trigger_reason: Mapped[str] = mapped_column(sa.Text, nullable=False)
    bpb: Mapped[float] = mapped_column(sa.Double, nullable=False)
    log_ppl: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    dev_vs_sealed_gap_bpb: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


class SealedDivergenceAlert(SealedAuditBase):
    """Divergence alerts between dev and sealed holdout suites (HUMAN_ADMIN ONLY)."""

    __tablename__ = "divergence_alerts"
    __table_args__ = (
        sa.CheckConstraint(
            "severity IN ('warning', 'critical')",
            name="ck_sealed_divergence_alerts_severity",
        ),
    )

    alert_id: Mapped[str] = mapped_column(UUIDString(), primary_key=True, default=_new_uuid)
    # Cross-schema logical FK to reishi.runs(run_id); see SealedEvalResult.run_id note.
    run_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    sealed_suite_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    dev_bpb: Mapped[float] = mapped_column(sa.Double, nullable=False)
    sealed_bpb: Mapped[float] = mapped_column(sa.Double, nullable=False)
    gap_delta_bpb: Mapped[float] = mapped_column(sa.Double, nullable=False)
    severity: Mapped[str] = mapped_column(sa.Text, nullable=False)
    acknowledged: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=_utc_now, server_default=sa.func.now()
    )


__all__ = [
    "AgentReview",
    "ApprovalRequest",
    "BudgetPolicy",
    "CapabilityThreshold",
    "ClusterNode",
    "DatasetSnapshot",
    "EmbeddingVector",
    "EnvFingerprint",
    "ErrorEvent",
    "EvalSuite",
    "Experiment",
    "ExternalLiteratureFeed",
    "ExternalReferenceModel",
    "FrontierAnchor",
    "HeadroomSnapshot",
    "HfAsset",
    "IdeaInbox",
    "Incident",
    "IntArray",
    "JSONBCompat",
    "MetaEfficiencySnapshot",
    "ModelProvider",
    "MultiplierWaterfall",
    "Notebook",
    "OperatorEval",
    "OperatorJournal",
    "OperatorVersion",
    "ReishiBase",
    "ResearchThread",
    "Run",
    "SealedAuditBase",
    "SealedDivergenceAlert",
    "SealedEvalResult",
    "StringArray",
    "TransferDriftCheck",
    "UTCDateTime",
    "UUIDArray",
    "UUIDString",
    "WatchdogAlert",
    "WeightIntervention",
]
