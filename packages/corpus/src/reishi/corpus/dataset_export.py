"""RSI-grade labelled trainable dataset exporter over ReiShI archive + Parquet telemetry.

Exports ALL non-sealed feedback signals (positive, negative, neutral, preference pairs,
incidents & error resolutions, anomalies, skeptic audits, operator continuity trajectories,
and raw telemetry) into SFT, DPO/ORPO, unified JSONL, or verifiable ZIP bundles.

Hard Security Invariant:
- NEVER imports or queries `sealed_audit.*` (`SealedEvalResult`, `SealedDivergenceAlert`).
- Operates strictly on `reishi.*` tables and non-sealed Parquet telemetry views.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.paths import atomic_write_bytes
from reishi.common.provenance import compute_sha256_hex
from reishi.storage.artifacts import ArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import HarnessBranchRecord, ZoneBHarnessStore
from reishi.storage.integrity_logs import IntegrityAuditEvent, read_integrity_events
from reishi.storage.literature_store import (
    AcademicPaperRecord,
    LiteratureKnowledgeStore,
    PaperRecommendationRecord,
)
from reishi.storage.mcp_traces import (
    McpToolTraceRecord,
    group_traces_by_session,
    read_mcp_traces,
)
from reishi.storage.models import (
    AgentReview,
    EnvFingerprint,
    ErrorEvent,
    EvalSuite,
    Experiment,
    ExternalLiteratureFeed,
    HeadroomSnapshot,
    IdeaInbox,
    Incident,
    MultiplierWaterfall,
    OperatorJournal,
    ResearchThread,
    Run,
    TransferDriftCheck,
    WatchdogAlert,
    WeightIntervention,
)
from reishi.storage.recursion_store import RecursionCycleRecord, RecursionCycleStore
from reishi.storage.run_evidence import RUN_TABLES, load_run_evidence, run_filter
from reishi.storage.telemetry_query import DuckDBTelemetryReader
from reishi.storage.verification import manifest_digest, recorded_checks, run_provenance

SignalPolarity = Literal["positive", "negative", "neutral"]
ExportFormat = Literal["zip", "jsonl", "sft", "dpo"]

EXPORT_SCHEMA_VERSION = "reishi.rsi_dataset.v1"

# Explicit allowlist of non-sealed Parquet tables exported as raw / structured telemetry.
_RAW_PARQUET_TABLES = (*RUN_TABLES, "cluster_goodput_windows")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetExportOptions(_StrictModel):
    """Filter and formatting options for RSI dataset export."""

    include_positive: bool = True
    include_negative: bool = True
    include_neutral: bool = True
    include_raw: bool = True
    axis: str | None = None
    max_raw_rows_per_table: int = Field(default=5000, ge=0, le=200_000)


class SignalRecord(_StrictModel):
    """Unified labelled trainable feedback record for SFT, RL, reward modeling, and offline RSI."""

    record_id: str
    record_type: str
    signal_polarity: SignalPolarity
    signal_strength: float = Field(ge=-1.0, le=1.0)
    prompt: str
    response: str
    labels: dict[str, Any] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)


class PreferencePairRecord(_StrictModel):
    """Contrastive chosen-vs-rejected preference pair for DPO / ORPO / reward model training."""

    pair_id: str
    pair_kind: str
    prompt: str
    chosen: str
    rejected: str
    margin: float
    labels: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)


class DatasetExportSummary(_StrictModel):
    """Exact live counts of exportable RSI feedback signals (zero simulated data)."""

    export_schema_version: str = EXPORT_SCHEMA_VERSION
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


class DatasetExportPayload(_StrictModel):
    """In-memory assembled export payload ready to stream as JSONL, SFT, DPO, or ZIP bundle."""

    summary: DatasetExportSummary
    signals: list[SignalRecord] = Field(default_factory=list)
    preference_pairs: list[PreferencePairRecord] = Field(default_factory=list)
    raw_records: list[SignalRecord] = Field(default_factory=list)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _compact_json(value: Any) -> str:
    return json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _stable_record_id(record_type: str, source_id: str) -> str:
    return compute_sha256_hex(f"{record_type}:{source_id}")[:24]


def _clamp_strength(val: float) -> float:
    return max(-1.0, min(1.0, round(float(val), 4)))


def _experiment_polarity(exp: Experiment, best_run: Run | None) -> tuple[SignalPolarity, float]:
    if exp.is_confounded or exp.verdict in {"refuted", "invalid"}:
        strength = -0.85 if exp.verdict == "refuted" else -0.95
        if best_run is not None and best_run.m_flop is not None and best_run.m_flop < 1.0:
            strength = min(strength, -min(1.0, 0.5 + (1.0 - best_run.m_flop)))
        return "negative", _clamp_strength(strength)
    if exp.verdict == "confirmed":
        base = 0.70
        if best_run is not None:
            if best_run.is_pareto_frontier:
                base += 0.15
            if best_run.m_flop is not None and best_run.m_flop > 1.0:
                base += min(0.15, 0.25 * math.log(best_run.m_flop))
        return "positive", _clamp_strength(base)
    if best_run is not None:
        if best_run.status in {"failed", "pruned"} or (
            best_run.exit_classification
            in {"oom", "nan_divergence", "precision_collapse", "kernel_numerical_mismatch", "nccl_deadlock", "hardware_fault", "code_error"}
        ):
            return "negative", -0.80
        if best_run.is_pareto_frontier or (best_run.m_flop is not None and best_run.m_flop > 1.0):
            return "positive", 0.65
    return "neutral", 0.0


def _run_polarity(run: Run) -> tuple[SignalPolarity, float]:
    if run.status in {"failed", "pruned"}:
        return "negative", -0.85 if run.status == "failed" else -0.60
    if run.exit_classification in {
        "oom",
        "nan_divergence",
        "precision_collapse",
        "kernel_numerical_mismatch",
        "nccl_deadlock",
        "hardware_fault",
        "code_error",
        "preflight_rejected",
        "protected_path_blocked",
    }:
        return "negative", -0.90
    if run.m_flop is not None and run.m_flop < 0.98:
        return "negative", _clamp_strength(-min(0.95, 0.35 + (1.0 - run.m_flop)))
    if run.is_pareto_frontier or (run.m_flop is not None and run.m_flop > 1.0):
        gain = 0.25 * math.log(run.m_flop) if (run.m_flop is not None and run.m_flop > 1.0) else 0.1
        return "positive", _clamp_strength(0.65 + (0.15 if run.is_pareto_frontier else 0.0) + gain)
    if run.status == "completed" and run.final_uncheatable_bpb is not None:
        return "neutral", 0.15
    return "neutral", 0.0


def _to_sft_message(rec: SignalRecord) -> dict[str, Any]:
    system_prompt = (
        "You are an autonomous ML pretraining & RSI research engineer operating ReiShI. "
        "Reason strictly from empirical telemetry, compute multipliers, failure diagnostics, "
        "and verified incident root causes."
    )
    return {
        "record_id": rec.record_id,
        "record_type": rec.record_type,
        "signal_polarity": rec.signal_polarity,
        "reward": rec.signal_strength,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": rec.prompt},
            {"role": "assistant", "content": rec.response},
        ],
        "labels": rec.labels,
        "provenance": rec.provenance,
    }


def _raw_tables(opts: DatasetExportOptions) -> list[str]:
    if not opts.include_raw or not opts.max_raw_rows_per_table:
        return []
    return [
        table for table in _RAW_PARQUET_TABLES
        if (opts.include_negative if table == "loss_anomalies" else opts.include_neutral)
        and (table in RUN_TABLES or not (opts.axis and opts.axis.strip()))
    ]


def _query_parquet_rows(
    reader: DuckDBTelemetryReader,
    table_name: str,
    *,
    limit: int,
    run_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if limit <= 0 or table_name not in _RAW_PARQUET_TABLES:
        return []
    where = f" WHERE {run_filter(run_ids)}" if run_ids is not None else ""
    relation = "v_eval_evidence" if table_name == "eval_results" else table_name
    rows: list[dict[str, Any]] = []
    # Stable order across parallel Parquet scans. Apply the axis before the cap.
    while len(rows) < limit:
        res = reader.query_metrics_sql(
            f"SELECT * FROM {relation}{where} ORDER BY ALL LIMIT {limit - len(rows)} OFFSET {len(rows)}",
            limit=limit - len(rows), max_bytes=64 * 1024 * 1024,
        )
        rows.extend(dict(zip(res.columns, row, strict=True)) for row in res.rows)
        if not res.truncated:
            break
        if not res.rows:
            raise ValueError(f"One {table_name} row exceeds the export byte budget")
    return rows


class RsiDatasetExporter:
    """Builds comprehensive, automation-ready RSI training datasets from ReiShI storage."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        db: DatabaseManager | None = None,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        artifact_store: ArtifactStore | None = None,
        literature_store: LiteratureKnowledgeStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._artifact_store = artifact_store
        self._owns_db = db is None
        self._owns_reader = telemetry_reader is None
        self._db = (
            db
            if db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=base_dir)
        )
        self._reader = (
            telemetry_reader
            if telemetry_reader is not None
            else DuckDBTelemetryReader.from_config(cfg, base_dir=base_dir)
        )
        self._literature_store = (
            literature_store
            if literature_store is not None
            else LiteratureKnowledgeStore(
                cfg,
                base_dir=base_dir,
                artifact_store=artifact_store,
                sync_to_artifact_store=False,
            )
        )

    def close(self) -> None:
        if self._owns_reader:
            self._reader.close()
        if self._owns_db:
            self._db.dispose()

    def build_dataset(
        self,
        options: DatasetExportOptions | None = None,
    ) -> DatasetExportPayload:
        """Extract all non-sealed positive, negative, neutral, preference, and raw signals."""
        opts = options or DatasetExportOptions()
        axis_filter = opts.axis.strip() if opts.axis and opts.axis.strip() else None
        lab_name = self._cfg.profile.lab_name
        exported_at = datetime.now(UTC).isoformat()

        self._reader.refresh()

        with self._db.session() as sess:
            experiments = list(
                sess.execute(sa.select(Experiment).order_by(Experiment.created_at.asc())).scalars()
            )
            runs = list(sess.execute(sa.select(Run).order_by(Run.created_at.asc())).scalars())
            fingerprints = {fp.fingerprint_hash: fp for fp in sess.scalars(sa.select(EnvFingerprint))}
            suites = {ev.eval_suite_id: ev for ev in sess.scalars(sa.select(EvalSuite))}
            incidents = list(
                sess.execute(sa.select(Incident).order_by(Incident.first_seen_at.asc())).scalars()
            )
            error_events = list(
                sess.execute(sa.select(ErrorEvent).order_by(ErrorEvent.occurred_at.asc())).scalars()
            )
            reviews = list(
                sess.execute(sa.select(AgentReview).order_by(AgentReview.created_at.asc())).scalars()
            )
            ideas = list(
                sess.execute(sa.select(IdeaInbox).order_by(IdeaInbox.created_at.asc())).scalars()
            )
            journals = list(
                sess.execute(
                    sa.select(OperatorJournal).order_by(OperatorJournal.created_at.asc())
                ).scalars()
            )
            waterfalls = list(
                sess.execute(
                    sa.select(MultiplierWaterfall).order_by(MultiplierWaterfall.generation_seq.asc())
                ).scalars()
            )
            interventions = list(
                sess.execute(
                    sa.select(WeightIntervention).order_by(WeightIntervention.applied_at.asc())
                ).scalars()
            )
            alerts = list(
                sess.execute(
                    sa.select(WatchdogAlert).order_by(WatchdogAlert.created_at.asc())
                ).scalars()
            )
            threads = list(
                sess.execute(
                    sa.select(ResearchThread).order_by(ResearchThread.created_at.asc())
                ).scalars()
            )
            literature = list(
                sess.execute(
                    sa.select(ExternalLiteratureFeed).order_by(
                        ExternalLiteratureFeed.ingested_at.asc()
                    )
                ).scalars()
            )
            drift_checks = list(
                sess.execute(
                    sa.select(TransferDriftCheck).order_by(TransferDriftCheck.checked_at.asc())
                ).scalars()
            )
            headroom_snaps = list(
                sess.execute(
                    sa.select(HeadroomSnapshot).order_by(HeadroomSnapshot.generated_at.asc())
                ).scalars()
            )

        if axis_filter:
            experiments = [e for e in experiments if e.axis == axis_filter]
            exp_id_set = {e.experiment_id for e in experiments}
            runs = [r for r in runs if r.experiment_id in exp_id_set]
            reviews = [rev for rev in reviews if rev.experiment_id in exp_id_set]
            waterfalls = [w for w in waterfalls if w.axis == axis_filter]
            ideas = [i for i in ideas if i.axis == axis_filter]
            threads = [t for t in threads if t.axis == axis_filter]

        run_ids = [run.run_id for run in runs]
        raw_run_ids = run_ids if axis_filter else None
        evidence = load_run_evidence(self._reader, run_ids)
        # Reviews are ordered oldest first. An earlier approval can be superseded.
        latest_verdict = {r.run_id: r.verdict for r in reviews if r.reviewer_role == "skeptic"}
        conflicts = {
            run.run_id for run in runs
            if evidence[run.run_id].has_eval_conflicts
            or False in recorded_checks(run).values()
            or latest_verdict.get(run.run_id) in {"request_follow_up", "reject_confounded"}
        }
        disputed_experiments = {r.experiment_id for r in runs if r.run_id in conflicts}
        exp_by_id: dict[str, Experiment] = {e.experiment_id: e for e in experiments}
        runs_by_exp: dict[str, list[Run]] = {}
        for r in runs:
            runs_by_exp.setdefault(r.experiment_id, []).append(r)
        events_by_inc: dict[str, list[ErrorEvent]] = {}
        for ev in error_events:
            if ev.incident_id:
                events_by_inc.setdefault(ev.incident_id, []).append(ev)

        signals: list[SignalRecord] = []
        raw_records: list[SignalRecord] = []
        pairs: list[PreferencePairRecord] = []

        def _prov(source_table: str, source_id: str, ts: datetime | str | None) -> dict[str, Any]:
            assert "sealed_audit" not in source_table
            return {
                "source_table": source_table,
                "source_id": source_id,
                "timestamp": ts.isoformat() if isinstance(ts, (datetime, date)) else ts,
                "lab_name": lab_name,
                "export_schema_version": EXPORT_SCHEMA_VERSION,
            }

        def _maybe_add(rec: SignalRecord, *, is_raw: bool = False) -> None:
            if rec.signal_polarity == "positive" and not opts.include_positive:
                return
            if rec.signal_polarity == "negative" and not opts.include_negative:
                return
            if rec.signal_polarity == "neutral" and not opts.include_neutral:
                return
            if is_raw:
                raw_records.append(rec)
            else:
                signals.append(rec)

        # 1. Experiments (positive confirmed vs negative refuted/confounded vs pending)
        for exp in experiments:
            exp_runs = runs_by_exp.get(exp.experiment_id, [])
            best_run = max(
                exp_runs,
                key=lambda r: (
                    r.is_pareto_frontier,
                    r.m_flop if r.m_flop is not None else -1e9,
                    -(r.final_uncheatable_bpb if r.final_uncheatable_bpb is not None else 1e9),
                ),
                default=None,
            )
            polarity, strength = _experiment_polarity(exp, best_run)
            if exp.experiment_id in disputed_experiments and polarity == "positive":
                polarity, strength = "neutral", 0.0
            prompt = (
                f"Experiment {exp.short_code} [{exp.axis}] — {exp.title}\n"
                f"Hypothesis: {exp.hypothesis}\n"
                f"Minimal diff: {exp.minimal_diff_summary}\n"
                f"Config: {_compact_json(exp.config_json)}\n"
                "Evaluate empirical outcome, verdict, compute efficiency, and scientific diagnosis."
            )
            resp_parts = [
                f"Verdict: {exp.verdict} (novelty={exp.novelty_status}, confounded={exp.is_confounded})",
            ]
            if exp.experiment_id in disputed_experiments:
                resp_parts.append("Linked evidence or a skeptic review raises concerns. Check the run before relying on this verdict.")
            if best_run is not None:
                resp_parts.append(
                    f"Best run {best_run.run_id}: status={best_run.status}, "
                    f"bpb={best_run.final_uncheatable_bpb}, m_flop={best_run.m_flop}, "
                    f"m_wallclock={best_run.m_wallclock}, pareto={best_run.is_pareto_frontier}, "
                    f"exit={best_run.exit_classification}"
                )
            if exp.diagnosis:
                resp_parts.append(f"Diagnosis: {exp.diagnosis}")
            if exp.failure_mode_tags:
                resp_parts.append(f"Failure mode tags: {', '.join(exp.failure_mode_tags)}")
            if exp.human_notes:
                resp_parts.append(f"Notes: {exp.human_notes}")

            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("experiment_outcome", exp.experiment_id),
                    record_type="experiment_outcome",
                    signal_polarity=polarity,
                    signal_strength=strength,
                    prompt=prompt,
                    response="\n".join(resp_parts),
                    labels={
                        "short_code": exp.short_code,
                        "axis": exp.axis,
                        "verdict": exp.verdict,
                        "novelty_status": exp.novelty_status,
                        "is_confounded": exp.is_confounded,
                        "failure_mode_tags": list(exp.failure_mode_tags),
                        "diff_categories": list(exp.diff_categories),
                        "parent_experiment_id": exp.parent_experiment_id,
                        "best_run_id": best_run.run_id if best_run else None,
                        "best_bpb": _json_safe(best_run.final_uncheatable_bpb) if best_run else None,
                        "best_m_flop": _json_safe(best_run.m_flop) if best_run else None,
                        "is_pareto_frontier": best_run.is_pareto_frontier if best_run else False,
                    },
                    raw=_json_safe(
                        {
                            "experiment_id": exp.experiment_id,
                            "short_code": exp.short_code,
                            "title": exp.title,
                            "axis": exp.axis,
                            "hypothesis": exp.hypothesis,
                            "minimal_diff_summary": exp.minimal_diff_summary,
                            "quantitative_prediction": exp.quantitative_prediction,
                            "config_json": exp.config_json,
                            "verdict": exp.verdict,
                            "diagnosis": exp.diagnosis,
                            "failure_mode_tags": exp.failure_mode_tags,
                            "failed_scale_regime": exp.failed_scale_regime,
                            "base_git_sha": exp.base_git_sha,
                            "candidate_git_sha": exp.candidate_git_sha,
                            "run_ids": [r.run_id for r in exp_runs],
                        }
                    ),
                    provenance=_prov("reishi.experiments", exp.experiment_id, exp.created_at),
                )
            )

        # 2. Runs (detailed empirical run outcomes)
        for run in runs:
            exp_for_run = exp_by_id.get(run.experiment_id)
            polarity, strength = _run_polarity(run)
            facts = evidence[run.run_id]
            fp = fingerprints.get(run.fingerprint_hash)
            if run.run_id in conflicts and polarity == "positive":
                polarity, strength = "neutral", 0.0
            prompt = (
                f"Training Run {run.run_id} (exp={exp_for_run.short_code if exp_for_run else run.experiment_id}, "
                f"tier={run.tier}, sku={run.hardware_sku}, phase={run.schedule_phase})\n"
                f"Scale: active_params={run.n_active_params}, total_params={run.n_total_params}, "
                f"target_tokens={run.target_tokens}, realized_tokens={run.realized_tokens}, "
                f"direct_flops={run.direct_flops:.4e}\n"
                "Summarize realized quality, efficiency multipliers, hardware validity, and failure signals."
            )
            response = (
                f"Status: {run.status} (exit={run.exit_classification or 'none'}, "
                f"hw_validity={run.hardware_validity_flag})\n"
                f"Outcomes: uncheatable_bpb={run.final_uncheatable_bpb}, "
                f"monorepo_pretrain_log_ppl={run.final_monorepo_pretrain_log_ppl}, "
                f"monorepo_eval_log_ppl={run.final_monorepo_eval_log_ppl}, "
                f"m_flop={run.m_flop}, m_wallclock={run.m_wallclock}, pareto={run.is_pareto_frontier}, "
                f"mean_mfu={run.mean_mfu}\n"
                + (f"Exit reason: {run.exit_reason}" if run.exit_reason else "")
            ).strip()
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("run_trajectory", run.run_id),
                    record_type="run_trajectory",
                    signal_polarity=polarity,
                    signal_strength=strength,
                    prompt=prompt,
                    response=(
                        f"{response}\nEvidence covers {facts.distinct_steps} training steps and "
                        f"{facts.eval_checkpoints} evaluation checkpoints. "
                        f"{facts.eval_consistent} evaluations match their totals, "
                        f"{facts.eval_missing_totals} lack totals, "
                        f"{facts.eval_mismatches} disagree and {facts.eval_invalid} are invalid. "
                        + " ".join(facts.next_actions())
                    ).strip(),
                    labels={
                        "telemetry_evidence": facts.model_dump(mode="json"),
                        "has_eval_conflicts": facts.has_eval_conflicts,
                        "latest_skeptic_verdict": latest_verdict.get(run.run_id),
                        "requires_review": run.run_id in conflicts,
                        "run_id": run.run_id,
                        "experiment_short_code": exp_for_run.short_code if exp_for_run else None,
                        "axis": exp_for_run.axis if exp_for_run else None,
                        "tier": run.tier,
                        "status": run.status,
                        "exit_classification": run.exit_classification,
                        "hardware_sku": run.hardware_sku,
                        "hardware_validity_flag": run.hardware_validity_flag,
                        "is_pareto_frontier": run.is_pareto_frontier,
                        "m_flop": _json_safe(run.m_flop),
                        "m_wallclock": _json_safe(run.m_wallclock),
                        "final_uncheatable_bpb": _json_safe(run.final_uncheatable_bpb),
                    },
                    raw=_json_safe(
                        {
                            "run_id": run.run_id,
                            "experiment_id": run.experiment_id,
                            "tier": run.tier,
                            "status": run.status,
                            "exit_classification": run.exit_classification,
                            "exit_reason": run.exit_reason,
                            "hardware_sku": run.hardware_sku,
                            "schedule_phase": run.schedule_phase,
                            "n_active_params": run.n_active_params,
                            "n_total_params": run.n_total_params,
                            "target_tokens": run.target_tokens,
                            "realized_tokens": run.realized_tokens,
                            "direct_flops": run.direct_flops,
                            "all_in_flops": run.all_in_flops,
                            "wallclock_gpu_hours": run.wallclock_gpu_hours,
                            "mean_mfu": run.mean_mfu,
                            "final_uncheatable_bpb": run.final_uncheatable_bpb,
                            "final_monorepo_pretrain_log_ppl": run.final_monorepo_pretrain_log_ppl,
                            "final_monorepo_eval_log_ppl": run.final_monorepo_eval_log_ppl,
                            "m_flop": run.m_flop,
                            "m_wallclock": run.m_wallclock,
                            "is_pareto_frontier": run.is_pareto_frontier,
                            # The full report can contain a launch command and worker environment.
                            "preflight_report": {"recorded_checks": recorded_checks(run)},
                            "optimizer_spec": run.optimizer_spec,
                            "numeric_precision_spec": run.numeric_precision_spec,
                        }
                    ),
                    provenance={
                        **_prov("reishi.runs", run.run_id, run.created_at),
                        **run_provenance(run, exp_for_run, fp),
                    },
                )
            )

        # 3. Incidents (ultra-high-value negative symptom -> positive root-cause + fix + prevention guard)
        for inc in incidents:
            linked_events = events_by_inc.get(inc.incident_id, [])
            is_resolved = inc.status in {"resolved", "mitigated"} and bool(inc.root_cause or inc.resolution_summary)
            # Every incident carries a negative failure signal AND resolved ones carry positive debugging supervision!
            inc_polarity: SignalPolarity = "positive" if is_resolved else "negative"
            inc_strength = 0.85 if is_resolved else (-0.95 if inc.severity == "critical" else -0.75)

            prompt = (
                f"Engineering Incident {inc.short_code} [{inc.category} / severity={inc.severity}] — {inc.title}\n"
                f"Symptoms: {inc.symptoms_summary}\n"
                f"Symptom metrics: {_compact_json(inc.symptom_metrics_json)}\n"
                f"Affected components: {', '.join(inc.affected_components) or 'unspecified'}\n"
                f"Hardware SKUs: {', '.join(inc.hardware_skus) or 'unspecified'}\n"
                + (f"Exception: {inc.exception_type}\n" if inc.exception_type else "")
                + f"Occurrences: {inc.occurrence_count}\n"
                "Diagnose the root cause, verified resolution, and regression prevention guard."
            )
            if is_resolved:
                response = (
                    f"Status: {inc.status}\n"
                    f"Root Cause: {inc.root_cause or 'N/A'}\n"
                    f"Resolution: {inc.resolution_summary or 'N/A'}\n"
                    + (f"Verified Impact: {_compact_json(inc.verified_impact_json)}\n" if inc.verified_impact_json else "")
                    + (f"Prevention Guard: {inc.prevention_guard}" if inc.prevention_guard else "")
                ).strip()
            else:
                response = (
                    f"Status: {inc.status} (UNRESOLVED FAILURE SIGNAL)\n"
                    f"Investigation notes: {inc.investigation_notes or 'Open incident requiring root-cause isolation.'}"
                )

            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("incident_resolution", inc.incident_id),
                    record_type="incident_resolution",
                    signal_polarity=inc_polarity,
                    signal_strength=inc_strength,
                    prompt=prompt,
                    response=response,
                    labels={
                        "short_code": inc.short_code,
                        "category": inc.category,
                        "severity": inc.severity,
                        "status": inc.status,
                        "is_resolved": is_resolved,
                        "occurrence_count": inc.occurrence_count,
                        "affected_components": list(inc.affected_components),
                        "hardware_skus": list(inc.hardware_skus),
                        "has_prevention_guard": bool(inc.prevention_guard),
                        "linked_error_events": len(linked_events),
                    },
                    raw=_json_safe(
                        {
                            "incident_id": inc.incident_id,
                            "short_code": inc.short_code,
                            "title": inc.title,
                            "category": inc.category,
                            "severity": inc.severity,
                            "status": inc.status,
                            "symptoms_summary": inc.symptoms_summary,
                            "symptom_metrics_json": inc.symptom_metrics_json,
                            "exception_type": inc.exception_type,
                            "error_signature_regex": inc.error_signature_regex,
                            "affected_components": inc.affected_components,
                            "hardware_skus": inc.hardware_skus,
                            "investigation_notes": inc.investigation_notes,
                            "root_cause": inc.root_cause,
                            "resolution_summary": inc.resolution_summary,
                            "verified_impact_json": inc.verified_impact_json,
                            "prevention_guard": inc.prevention_guard,
                            "occurrence_count": inc.occurrence_count,
                            "first_seen_git_sha": inc.first_seen_git_sha,
                            "fixed_in_git_sha": inc.fixed_in_git_sha,
                        }
                    ),
                    provenance=_prov("reishi.incidents", inc.incident_id, inc.last_seen_at),
                )
            )

            # For resolved incidents, also emit a paired DPO debugging example (verified fix vs naive symptom repetition)
            if is_resolved and inc.root_cause and inc.resolution_summary:
                pairs.append(
                    PreferencePairRecord(
                        pair_id=_stable_record_id("dpo_incident_fix", inc.incident_id),
                        pair_kind="incident_root_cause_fix",
                        prompt=prompt,
                        chosen=response,
                        rejected=(
                            f"Symptom observed ({inc.category}): {inc.symptoms_summary}. "
                            "Retry the run without addressing root cause or adding a prevention guard."
                        ),
                        margin=1.0,
                        labels={
                            "short_code": inc.short_code,
                            "category": inc.category,
                            "severity": inc.severity,
                        },
                        provenance=_prov("reishi.incidents", inc.incident_id, inc.resolved_at or inc.last_seen_at),
                    )
                )

        # 4. Raw Error Events (always negative runtime/dev/training failure signals)
        for ev in error_events:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("error_event_negative", ev.event_id),
                    record_type="error_event_negative",
                    signal_polarity="negative",
                    signal_strength=-0.80,
                    prompt=(
                        f"Runtime Error Event in phase={ev.phase} (run={ev.run_id or 'none'}, "
                        f"sku={ev.hardware_sku or 'unknown'}): {ev.error_type}"
                    ),
                    response=(
                        f"Error: {ev.error_message}\n"
                        + (f"Stack trace:\n{ev.stack_trace}" if ev.stack_trace else "")
                    ).strip(),
                    labels={
                        "phase": ev.phase,
                        "error_type": ev.error_type,
                        "error_fingerprint": ev.error_fingerprint,
                        "run_id": ev.run_id,
                        "incident_id": ev.incident_id,
                        "hardware_sku": ev.hardware_sku,
                    },
                    raw=_json_safe(
                        {
                            "event_id": ev.event_id,
                            "incident_id": ev.incident_id,
                            "run_id": ev.run_id,
                            "experiment_id": ev.experiment_id,
                            "phase": ev.phase,
                            "error_type": ev.error_type,
                            "error_fingerprint": ev.error_fingerprint,
                            "error_message": ev.error_message,
                            "stack_trace": ev.stack_trace,
                            "context_metrics_json": ev.context_metrics_json,
                        }
                    ),
                    provenance=_prov("reishi.error_events", ev.event_id, ev.occurred_at),
                )
            )

        # 5. Skeptic Adversarial Reviews (approve = positive, reject/follow_up = negative corrective feedback)
        for rev in reviews:
            is_approved = rev.verdict == "approve_promotion"
            disputed = is_approved and rev.run_id in conflicts
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("skeptic_review", rev.review_id),
                    record_type="skeptic_review",
                    signal_polarity="neutral" if disputed else ("positive" if is_approved else "negative"),
                    signal_strength=(
                        0.0 if disputed else 0.80 if is_approved
                        else -0.90 if rev.verdict == "reject_confounded" else -0.45
                    ),
                    prompt=(
                        f"Adversarial Skeptic Audit for run={rev.run_id}, experiment={rev.experiment_id}.\n"
                        f"Verification checks: {_compact_json(rev.checks_json)}\n"
                        "Determine whether the run is scientifically valid for frontier promotion."
                    ),
                    response=(
                        f"Verdict: {rev.verdict}\nSummary: {rev.summary}"
                        + (f"\nObjections: {'; '.join(rev.objections)}" if rev.objections else "")
                    ),
                    labels={
                        "verdict": rev.verdict,
                        "reviewer_role": rev.reviewer_role,
                        "disputed_approval": disputed,
                        "latest_skeptic_verdict": latest_verdict.get(rev.run_id),
                        "run_id": rev.run_id,
                        "experiment_id": rev.experiment_id,
                        "objection_count": len(rev.objections),
                    },
                    raw=_json_safe(
                        {
                            "review_id": rev.review_id,
                            "run_id": rev.run_id,
                            "experiment_id": rev.experiment_id,
                            "verdict": rev.verdict,
                            "checks_json": rev.checks_json,
                            "objections": rev.objections,
                            "summary": rev.summary,
                        }
                    ),
                    provenance=_prov("reishi.agent_reviews", rev.review_id, rev.created_at),
                )
            )

        # 6. Multiplier Waterfall Promotions (compounding positive RSI wins)
        for wf in waterfalls:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("waterfall_promotion", wf.waterfall_id),
                    record_type="waterfall_promotion",
                    signal_polarity="neutral" if wf.promoted_run_id in conflicts else "positive",
                    signal_strength=(
                        0.0 if wf.promoted_run_id in conflicts else
                        _clamp_strength(0.75 + min(0.25, 0.25 * max(0.0, math.log(max(wf.incremental_m_flop, 1e-6)))))
                    ),
                    prompt=(
                        f"Frontier Promotion Generation #{wf.generation_seq} [{wf.axis}]: {wf.label} "
                        f"(run={wf.promoted_run_id}). Report incremental and cumulative compute multipliers."
                    ),
                    response=(
                        f"Promoted {wf.label}: incremental M_FLOP={wf.incremental_m_flop:.3f}x, "
                        f"incremental M_wallclock={wf.incremental_m_wallclock:.3f}x, "
                        f"cumulative M_FLOP={wf.cumulative_m_flop:.3f}x, "
                        f"cumulative M_wallclock={wf.cumulative_m_wallclock:.3f}x, "
                        f"stacking_efficiency={wf.stacking_efficiency}"
                    ),
                    labels={
                        "generation_seq": wf.generation_seq,
                        "axis": wf.axis,
                        "promoted_run_id": wf.promoted_run_id,
                        "incremental_m_flop": _json_safe(wf.incremental_m_flop),
                        "cumulative_m_flop": _json_safe(wf.cumulative_m_flop),
                    },
                    raw=_json_safe(
                        {
                            "waterfall_id": wf.waterfall_id,
                            "generation_seq": wf.generation_seq,
                            "promoted_run_id": wf.promoted_run_id,
                            "experiment_id": wf.experiment_id,
                            "axis": wf.axis,
                            "label": wf.label,
                            "incremental_m_flop": wf.incremental_m_flop,
                            "incremental_m_wallclock": wf.incremental_m_wallclock,
                            "cumulative_m_flop": wf.cumulative_m_flop,
                            "cumulative_m_wallclock": wf.cumulative_m_wallclock,
                            "stacking_efficiency": wf.stacking_efficiency,
                        }
                    ),
                    provenance=_prov("reishi.multiplier_waterfall", wf.waterfall_id, wf.promoted_at),
                )
            )

        # 7. Weight-Space Interventions (survived washout = positive; rolled back = negative)
        for wi in interventions:
            if wi.rolled_back or wi.survived_opt_washout is False:
                wi_pol: SignalPolarity = "negative"
                wi_str = -0.75
            elif wi.survived_opt_washout is True:
                wi_pol = "positive"
                wi_str = 0.75
            else:
                wi_pol = "neutral"
                wi_str = 0.0
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("weight_intervention", wi.intervention_id),
                    record_type="weight_intervention",
                    signal_polarity=wi_pol,
                    signal_strength=wi_str,
                    prompt=(
                        f"Weight-space intervention {wi.intervention_kind} at step {wi.step} on run={wi.run_id} "
                        f"(opt_policy={wi.opt_state_policy}, rel_norm={wi.nudge_rel_norm:.4f}, "
                        f"layers={wi.target_layers})."
                    ),
                    response=(
                        f"Pre val BPB={wi.pre_val_bpb}, post-0step={wi.post_0step_val_bpb}, "
                        f"post-kstep={wi.post_kstep_val_bpb}, survived_washout={wi.survived_opt_washout}, "
                        f"rolled_back={wi.rolled_back}. {wi.notes or ''}"
                    ).strip(),
                    labels={
                        "intervention_kind": wi.intervention_kind,
                        "opt_state_policy": wi.opt_state_policy,
                        "survived_opt_washout": wi.survived_opt_washout,
                        "rolled_back": wi.rolled_back,
                        "run_id": wi.run_id,
                    },
                    raw=_json_safe(
                        {
                            "intervention_id": wi.intervention_id,
                            "run_id": wi.run_id,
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
                    ),
                    provenance=_prov("reishi.weight_interventions", wi.intervention_id, wi.applied_at),
                )
            )

        # 8. Idea Inbox Vetting (accepted = positive, skipped_duplicate/deferred = negative/filter signal)
        for idea in ideas:
            if idea.status == "accepted":
                i_pol: SignalPolarity = "positive"
                i_str = 0.55
            elif idea.status in {"skipped_duplicate", "deferred"}:
                i_pol = "negative"
                i_str = -0.50 if idea.status == "skipped_duplicate" else -0.25
            else:
                i_pol = "neutral"
                i_str = 0.0
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("idea_vetting", idea.idea_id),
                    record_type="idea_vetting",
                    signal_polarity=i_pol,
                    signal_strength=i_str,
                    prompt=(
                        f"Vet research idea [{idea.axis or 'unspecified'}] (src={idea.source}, priority={idea.priority}): "
                        f"{idea.title}\n{idea.description}"
                    ),
                    response=(
                        f"Status: {idea.status}"
                        + (f", spawned_experiment={idea.spawned_experiment_id}" if idea.spawned_experiment_id else "")
                        + (f"\nPrior-art report: {_compact_json(idea.prior_art_report)}" if idea.prior_art_report else "")
                    ),
                    labels={
                        "axis": idea.axis,
                        "source": idea.source,
                        "status": idea.status,
                        "priority": idea.priority,
                    },
                    raw=_json_safe(
                        {
                            "idea_id": idea.idea_id,
                            "title": idea.title,
                            "description": idea.description,
                            "axis": idea.axis,
                            "source": idea.source,
                            "priority": idea.priority,
                            "status": idea.status,
                            "prior_art_report": idea.prior_art_report,
                            "spawned_experiment_id": idea.spawned_experiment_id,
                        }
                    ),
                    provenance=_prov("reishi.idea_inbox", idea.idea_id, idea.created_at),
                )
            )

        # 9. Operator Continuity Journal (RL/SFT decision trajectory steps)
        for j in journals:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("operator_decision", j.decision_id),
                    record_type="operator_decision",
                    signal_polarity="neutral",
                    signal_strength=0.10 if j.action_type == "promotion_completed" else 0.0,
                    prompt=(
                        f"Operator continuity decision (session={j.session_id}, role={j.agent_role}, "
                        f"action={j.action_type}, related_runs={j.related_run_ids})."
                    ),
                    response=(
                        f"Action Summary: {j.summary}\nRationale: {j.rationale}"
                        + (f"\nPending Followups: {_compact_json(j.pending_followups)}" if j.pending_followups else "")
                    ),
                    labels={
                        "agent_role": j.agent_role,
                        "action_type": j.action_type,
                        "session_id": j.session_id,
                        "related_run_ids": list(j.related_run_ids),
                    },
                    raw=_json_safe(
                        {
                            "decision_id": j.decision_id,
                            "session_id": j.session_id,
                            "agent_role": j.agent_role,
                            "action_type": j.action_type,
                            "summary": j.summary,
                            "rationale": j.rationale,
                            "pending_followups": j.pending_followups,
                            "related_experiment_ids": j.related_experiment_ids,
                            "related_run_ids": j.related_run_ids,
                        }
                    ),
                    provenance=_prov("reishi.operator_journal", j.decision_id, j.created_at),
                )
            )

        # 10. Watchdog Alerts (negative operational/drift/stagnation/collapse signals)
        for alert in alerts:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("watchdog_alert", alert.alert_id),
                    record_type="watchdog_alert",
                    signal_polarity="negative",
                    signal_strength=-0.85 if alert.severity == "critical" else -0.50,
                    prompt=f"Watchdog Alert [{alert.category} / {alert.severity}] (run={alert.run_id or 'global'})",
                    response=f"{alert.summary}\nDetails: {_compact_json(alert.details)}",
                    labels={
                        "category": alert.category,
                        "severity": alert.severity,
                        "run_id": alert.run_id,
                        "acknowledged": alert.acknowledged,
                    },
                    raw=_json_safe(
                        {
                            "alert_id": alert.alert_id,
                            "severity": alert.severity,
                            "category": alert.category,
                            "run_id": alert.run_id,
                            "summary": alert.summary,
                            "details": alert.details,
                        }
                    ),
                    provenance=_prov("reishi.watchdog_alerts", alert.alert_id, alert.created_at),
                )
            )

        # 11. Research Threads, Literature, Drift Checks, Headroom Snapshots
        for th in threads:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("research_thread", th.thread_id),
                    record_type="research_thread",
                    signal_polarity="positive" if th.status == "completed" else ("negative" if th.status == "abandoned" else "neutral"),
                    signal_strength=0.40 if th.status == "completed" else (-0.40 if th.status == "abandoned" else 0.0),
                    prompt=f"Research Thread [{th.axis}] — {th.title}",
                    response=f"Status: {th.status}\nConjecture: {th.conjecture}\nSaturation: {th.saturation_score}",
                    labels={"axis": th.axis, "status": th.status, "saturation_score": _json_safe(th.saturation_score)},
                    raw=_json_safe(
                        {
                            "thread_id": th.thread_id,
                            "title": th.title,
                            "axis": th.axis,
                            "status": th.status,
                            "conjecture": th.conjecture,
                            "open_questions": th.open_questions,
                            "ranked_backlog": th.ranked_backlog,
                            "gpu_hours_spent": th.gpu_hours_spent,
                        }
                    ),
                    provenance=_prov("reishi.research_threads", th.thread_id, th.updated_at),
                )
            )

        for lit in literature:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("literature_distillation", lit.source_id),
                    record_type="literature_distillation",
                    signal_polarity="neutral",
                    signal_strength=0.0,
                    prompt=f"External Literature [{lit.source_kind}]: {lit.title} ({lit.external_url})",
                    response=f"Distilled hypotheses: {_compact_json(lit.distilled_hypotheses)}",
                    labels={"source_kind": lit.source_kind, "axis_tags": list(lit.axis_tags), "processed": lit.processed},
                    raw=_json_safe(
                        {
                            "source_id": lit.source_id,
                            "source_kind": lit.source_kind,
                            "external_url": lit.external_url,
                            "title": lit.title,
                            "distilled_hypotheses": lit.distilled_hypotheses,
                            "axis_tags": lit.axis_tags,
                        }
                    ),
                    provenance=_prov("reishi.external_literature_feed", lit.source_id, lit.ingested_at),
                )
            )

        # 11b. Rich arXiv / HF Academic Papers & Outcome-Linked Cross-Paper Recommendations
        academic_papers: list[AcademicPaperRecord] = self._literature_store.list_papers(
            axis=axis_filter, limit=2000
        )
        papers_by_id: dict[str, AcademicPaperRecord] = {p.paper_id: p for p in academic_papers}
        for paper in academic_papers:
            claims_text = (
                f" Quantitative claims: {'; '.join(paper.quantitative_claims)}."
                if paper.quantitative_claims
                else ""
            )
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("academic_paper", paper.paper_id),
                    record_type="academic_paper",
                    signal_polarity="neutral",
                    signal_strength=0.0,
                    prompt=(
                        f"Academic Paper [{paper.arxiv_id or paper.paper_id}] "
                        f"({', '.join(paper.categories) or 'ML'}): {paper.title}\n"
                        f"Authors: {', '.join(paper.authors[:8])}\n"
                        f"Abstract: {paper.abstract}"
                    ),
                    response=(
                        f"Axes: {', '.join(paper.axis_tags) or 'general'}. "
                        f"Mechanisms: {', '.join(paper.mechanism_tags) or 'general'}. "
                        f"Compute-multiplier score: {paper.compute_multiplier_score:.3f}."
                        f"{claims_text}"
                    ),
                    labels={
                        "paper_id": paper.paper_id,
                        "arxiv_id": paper.arxiv_id,
                        "axis_tags": list(paper.axis_tags),
                        "mechanism_tags": list(paper.mechanism_tags),
                        "compute_multiplier_score": paper.compute_multiplier_score,
                        "quantitative_claims": list(paper.quantitative_claims),
                        "hf_upvotes": paper.hf_upvotes,
                        "section_count": len(paper.extracted_sections),
                    },
                    raw=_json_safe(paper.model_dump(mode="json")),
                    provenance=_prov("literature_store.papers", paper.paper_id, paper.ingested_at),
                )
            )

        idea_by_id = {i.idea_id: i for i in ideas}
        paper_recs: list[PaperRecommendationRecord] = self._literature_store.list_recommendations(
            axis=axis_filter, limit=2000
        )
        pos_paper_recs: list[tuple[PaperRecommendationRecord, str, float]] = []
        neg_paper_recs: list[tuple[PaperRecommendationRecord, str, float]] = []
        for paper_rec in paper_recs:
            linked_idea = idea_by_id.get(paper_rec.linked_idea_id) if paper_rec.linked_idea_id else None
            linked_exp_id = paper_rec.linked_experiment_id or (
                linked_idea.spawned_experiment_id if linked_idea is not None else None
            )
            linked_exp = exp_by_id.get(linked_exp_id) if linked_exp_id else None
            linked_runs = runs_by_exp.get(linked_exp_id, []) if linked_exp_id else []
            clean_runs = [
                r
                for r in linked_runs
                if r.run_id not in conflicts
                and r.status == "completed"
                and r.hardware_validity_flag == "clean"
            ]
            best_m = max(
                (float(r.m_flop) for r in clean_runs if r.m_flop is not None and math.isfinite(r.m_flop)),
                default=None,
            )

            rec_pol: SignalPolarity = "neutral"
            rec_str = 0.0
            outcome_note = f"status={paper_rec.status}"
            if linked_exp is not None:
                outcome_note = f"experiment={linked_exp.short_code}, verdict={linked_exp.verdict}"
                if best_m is not None:
                    outcome_note += f", best_m_flop={best_m:.3f}x"
                if (
                    linked_exp.experiment_id not in disputed_experiments
                    and not linked_exp.is_confounded
                    and (linked_exp.verdict == "confirmed" or (best_m is not None and best_m > 1.02))
                ):
                    rec_pol = "positive"
                    rec_str = _clamp_strength(0.75 + (0.20 * min(1.0, max(0.0, (best_m or 1.1) - 1.0))))
                elif linked_exp.verdict in {"refuted", "invalid"} or linked_exp.is_confounded:
                    rec_pol = "negative"
                    rec_str = -0.80
            elif paper_rec.status == "dismissed":
                rec_pol = "negative"
                rec_str = -0.45

            src_summaries = [
                f"{pid}: {papers_by_id[pid].title} ({', '.join(papers_by_id[pid].mechanism_tags[:3])})"
                if pid in papers_by_id
                else pid
                for pid in paper_rec.source_paper_ids
            ]
            rec_prompt = (
                f"Recommend a {paper_rec.kind.replace('_', ' ')} compute-multiplier experiment on axis "
                f"'{paper_rec.target_axis}' from source papers: {'; '.join(src_summaries) or ', '.join(paper_rec.source_paper_titles)}."
            )
            rec_response = (
                f"{paper_rec.title}\n"
                f"Hypothesis: {paper_rec.hypothesis}\n"
                f"Synergy ({paper_rec.multiplier_mechanism}): {paper_rec.synergy_rationale}\n"
                f"Expected multiplier: {paper_rec.expected_multiplier_hint}\n"
                f"Risks: {'; '.join(paper_rec.interaction_risks)}\n"
                f"Realized outcome: {outcome_note}"
            )
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("paper_recommendation", paper_rec.recommendation_id),
                    record_type="paper_recommendation",
                    signal_polarity=rec_pol,
                    signal_strength=rec_str,
                    prompt=rec_prompt,
                    response=rec_response,
                    labels={
                        "recommendation_id": paper_rec.recommendation_id,
                        "kind": paper_rec.kind,
                        "target_axis": paper_rec.target_axis,
                        "multiplier_mechanism": paper_rec.multiplier_mechanism,
                        "source_paper_ids": list(paper_rec.source_paper_ids),
                        "source_experiment_ids": list(paper_rec.source_experiment_ids),
                        "overall_score": paper_rec.overall_score,
                        "compute_multiplier_score": paper_rec.compute_multiplier_score,
                        "prior_art_classification": paper_rec.prior_art_classification,
                        "status": paper_rec.status,
                        "linked_idea_id": paper_rec.linked_idea_id,
                        "linked_experiment_id": linked_exp_id,
                        "linked_verdict": linked_exp.verdict if linked_exp else None,
                        "linked_best_m_flop": best_m,
                    },
                    raw=_json_safe(paper_rec.model_dump(mode="json")),
                    provenance=_prov(
                        "literature_store.recommendations",
                        paper_rec.recommendation_id,
                        paper_rec.updated_at,
                    ),
                )
            )
            if rec_pol == "positive":
                pos_paper_recs.append((paper_rec, rec_response, rec_str))
            elif rec_pol == "negative":
                neg_paper_recs.append((paper_rec, rec_response, rec_str))

        for dc in drift_checks:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("transfer_drift_check", dc.check_id),
                    record_type="transfer_drift_check",
                    signal_polarity="negative" if dc.drift_detected else "positive",
                    signal_strength=-0.70 if dc.drift_detected else 0.50,
                    prompt=f"Proxy-to-Downstream Transfer Check ({dc.proxy_suite_id} -> {dc.downstream_suite_id}, run={dc.frontier_run_id})",
                    response=f"Spearman correlation={dc.spearman_corr_window:.4f}, drift_detected={dc.drift_detected}",
                    labels={"drift_detected": dc.drift_detected, "spearman_corr_window": _json_safe(dc.spearman_corr_window)},
                    raw=_json_safe(
                        {
                            "check_id": dc.check_id,
                            "frontier_run_id": dc.frontier_run_id,
                            "proxy_suite_id": dc.proxy_suite_id,
                            "downstream_suite_id": dc.downstream_suite_id,
                            "spearman_corr_window": dc.spearman_corr_window,
                            "drift_detected": dc.drift_detected,
                            "regression_matrix_json": dc.regression_matrix_json,
                        }
                    ),
                    provenance=_prov("reishi.transfer_drift_checks", dc.check_id, dc.checked_at),
                )
            )

        for hs in headroom_snaps:
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("headroom_analysis", hs.snapshot_id),
                    record_type="headroom_analysis",
                    signal_polarity="neutral",
                    signal_strength=0.0,
                    prompt=f"Headroom Diagnostic Snapshot for frontier run={hs.frontier_run_id}",
                    response=f"Top opportunities: {_compact_json(hs.top_opportunities)}",
                    labels={"frontier_run_id": hs.frontier_run_id},
                    raw=_json_safe(
                        {
                            "snapshot_id": hs.snapshot_id,
                            "frontier_run_id": hs.frontier_run_id,
                            "systems_kernel_headroom": hs.systems_kernel_headroom,
                            "precision_stability_headroom": hs.precision_stability_headroom,
                            "optimization_headroom": hs.optimization_headroom,
                            "data_headroom": hs.data_headroom,
                            "architecture_attn_headroom": hs.architecture_attn_headroom,
                            "top_opportunities": hs.top_opportunities,
                        }
                    ),
                    provenance=_prov("reishi.headroom_snapshots", hs.snapshot_id, hs.generated_at),
                )
            )

        # 12. High-signal Parquet tables (`loss_anomalies`, `kernel_benchmarks`) + Optional Raw Telemetry
        anomalies_rows = _query_parquet_rows(
            self._reader, "loss_anomalies", limit=max(1000, opts.max_raw_rows_per_table), run_ids=raw_run_ids,
        )
        for idx, row in enumerate(anomalies_rows):
            src_id = f"{row.get('run_id')}:{row.get('step')}:{row.get('anomaly_type')}:{idx}"
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("loss_anomaly_forensics", src_id),
                    record_type="loss_anomaly_forensics",
                    signal_polarity="negative",
                    signal_strength=-0.85,
                    prompt=(
                        f"Loss/Gradient Anomaly in run={row.get('run_id')} at step={row.get('step')} "
                        f"(type={row.get('anomaly_type')}, delta_loss={row.get('delta_loss')})."
                    ),
                    response=(
                        f"Suspected cause: {row.get('suspected_cause') or 'unknown'}; "
                        f"first_bad_tensor={row.get('first_bad_tensor')}; "
                        f"batch_hash={row.get('batch_hash')}; recovery_steps={row.get('recovery_steps')}"
                    ),
                    labels={
                        "run_id": row.get("run_id"),
                        "step": row.get("step"),
                        "anomaly_type": row.get("anomaly_type"),
                        "delta_loss": row.get("delta_loss"),
                    },
                    raw=row,
                    provenance=_prov("parquet.loss_anomalies", src_id, row.get("ts")),
                )
            )

        kernel_rows = _query_parquet_rows(
            self._reader, "kernel_benchmarks", limit=max(1000, opts.max_raw_rows_per_table), run_ids=raw_run_ids,
        )
        for idx, row in enumerate(kernel_rows):
            passed = bool(row.get("sanitizer_passed")) and bool(row.get("equiv_passed"))
            speedup = row.get("speedup_vs_baseline")
            is_fast = isinstance(speedup, (int, float)) and speedup > 1.0
            k_pol: SignalPolarity = "positive" if (passed and is_fast) else ("negative" if not passed else "neutral")
            k_str = 0.80 if (passed and is_fast) else (-0.90 if not passed else 0.15)
            src_id = f"{row.get('run_id')}:{row.get('kernel_name')}:{row.get('shape_signature')}:{idx}"
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("kernel_benchmark", src_id),
                    record_type="kernel_benchmark",
                    signal_polarity=k_pol,
                    signal_strength=k_str,
                    prompt=(
                        f"Kernel benchmark {row.get('kernel_name')} ({row.get('backend')}, "
                        f"sku={row.get('hardware_sku')}, shape={row.get('shape_signature')})."
                    ),
                    response=(
                        f"sanitizer_passed={row.get('sanitizer_passed')}, equiv_passed={row.get('equiv_passed')}, "
                        f"speedup={speedup}x, fwd_us={row.get('fwd_latency_us')}, bwd_us={row.get('bwd_latency_us')}"
                    ),
                    labels={
                        "kernel_name": row.get("kernel_name"),
                        "backend": row.get("backend"),
                        "sanitizer_passed": row.get("sanitizer_passed"),
                        "equiv_passed": row.get("equiv_passed"),
                        "speedup_vs_baseline": speedup,
                    },
                    raw=row,
                    provenance=_prov("parquet.kernel_benchmarks", src_id, row.get("ts")),
                )
            )

        # 12b. MCP Tool-Call & Multi-Turn Session Trajectories (second-order RSI agent traces)
        mcp_traces = read_mcp_traces(
            self._cfg,
            base_dir=self._base_dir,
            artifact_store=self._artifact_store,
            include_remote=True,
        )
        run_by_id: dict[str, Run] = {r.run_id: r for r in runs}
        inc_by_id: dict[str, Incident] = {i.incident_id: i for i in incidents}

        if axis_filter:
            valid_exp_ids = set(exp_by_id)
            valid_run_ids = set(run_by_id)
            mcp_traces = [
                tr
                for tr in mcp_traces
                if (
                    str(tr.arguments.get("axis", "")).strip() == axis_filter
                    or any(eid in valid_exp_ids for eid in tr.linked_experiment_ids)
                    or any(rid in valid_run_ids for rid in tr.linked_run_ids)
                )
            ]

        def _score_linked_outcomes(
            exp_ids: list[str],
            r_ids: list[str],
            inc_ids: list[str],
            *,
            had_error: bool,
        ) -> tuple[SignalPolarity, float, dict[str, Any]]:
            linked_verdicts: list[str] = []
            best_m_flop: float | None = None
            has_pareto = False
            has_failure = False
            resolved_inc = False

            for eid in exp_ids:
                exp_obj = exp_by_id.get(eid)
                if exp_obj is None:
                    continue
                if eid not in disputed_experiments:
                    linked_verdicts.append(exp_obj.verdict)
                if exp_obj.verdict in {"refuted", "invalid"} or exp_obj.is_confounded:
                    has_failure = True
                for er in runs_by_exp.get(eid, []):
                    if er.run_id in conflicts:
                        continue
                    if er.is_pareto_frontier:
                        has_pareto = True
                    if er.m_flop is not None and (best_m_flop is None or er.m_flop > best_m_flop):
                        best_m_flop = float(er.m_flop)
                    if er.status in {"failed", "pruned"}:
                        has_failure = True

            for rid in r_ids:
                r_obj = run_by_id.get(rid)
                if r_obj is None or rid in conflicts:
                    continue
                if r_obj.is_pareto_frontier:
                    has_pareto = True
                if r_obj.m_flop is not None and (best_m_flop is None or r_obj.m_flop > best_m_flop):
                    best_m_flop = float(r_obj.m_flop)
                if r_obj.status in {"failed", "pruned"}:
                    has_failure = True

            for iid in inc_ids:
                inc_obj = inc_by_id.get(iid)
                if inc_obj is not None and inc_obj.status in {"resolved", "mitigated"}:
                    resolved_inc = True

            outcome_meta = {
                "linked_verdicts": sorted(set(linked_verdicts)),
                "best_m_flop": best_m_flop,
                "has_pareto": has_pareto,
                "resolved_incident": resolved_inc,
                "had_error": had_error,
            }
            if had_error:
                return "negative", -0.70, outcome_meta
            if has_pareto or "confirmed" in linked_verdicts or (best_m_flop is not None and best_m_flop > 1.0):
                bonus = 0.15 if has_pareto else 0.0
                if best_m_flop is not None and best_m_flop > 1.0:
                    bonus += min(0.15, 0.25 * math.log(best_m_flop))
                return "positive", _clamp_strength(0.65 + bonus), outcome_meta
            if resolved_inc:
                return "positive", 0.65, outcome_meta
            if has_failure:
                return "negative", -0.60, outcome_meta
            return "neutral", 0.15, outcome_meta

        for tr in mcp_traces:
            pol, strength, outcome_meta = _score_linked_outcomes(
                tr.linked_experiment_ids,
                tr.linked_run_ids,
                tr.linked_incident_ids,
                had_error=(tr.status == "error"),
            )
            prompt_txt = (
                f"MCP Session [{tr.session_id}] Step #{tr.seq} ({tr.tool_category}): "
                f"Choose and execute the appropriate ReiShI MCP tool call."
            )
            resp_payload: dict[str, Any] = {
                "tool_name": tr.tool_name,
                "arguments": tr.arguments,
                "status": tr.status,
                "latency_ms": tr.latency_ms,
                "response": tr.response,
            }
            if tr.status == "error":
                resp_payload["error_type"] = tr.error_type
                resp_payload["error_message"] = tr.error_message
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("mcp_tool_call", tr.trace_id),
                    record_type="mcp_tool_call",
                    signal_polarity=pol,
                    signal_strength=strength,
                    prompt=prompt_txt,
                    response=_compact_json(resp_payload),
                    labels={
                        "session_id": tr.session_id,
                        "seq": tr.seq,
                        "tool_name": tr.tool_name,
                        "tool_category": tr.tool_category,
                        "status": tr.status,
                        "linked_experiment_ids": tr.linked_experiment_ids,
                        "linked_run_ids": tr.linked_run_ids,
                        **outcome_meta,
                    },
                    raw=tr.model_dump(mode="json"),
                    provenance=_prov("mcp_traces", tr.trace_id, tr.ts),
                )
            )

        sessions_map = group_traces_by_session(mcp_traces)
        scored_sessions: list[tuple[str, list[McpToolTraceRecord], SignalPolarity, float, dict[str, Any]]] = []
        for sess_id, sess_traces in sessions_map.items():
            all_exp_ids: list[str] = []
            all_run_ids: list[str] = []
            all_inc_ids: list[str] = []
            error_count = 0
            for tr in sess_traces:
                if tr.status == "error":
                    error_count += 1
                for eid in tr.linked_experiment_ids:
                    if eid not in all_exp_ids:
                        all_exp_ids.append(eid)
                for rid in tr.linked_run_ids:
                    if rid not in all_run_ids:
                        all_run_ids.append(rid)
                for iid in tr.linked_incident_ids:
                    if iid not in all_inc_ids:
                        all_inc_ids.append(iid)

            sess_pol, sess_strength, sess_meta = _score_linked_outcomes(
                all_exp_ids,
                all_run_ids,
                all_inc_ids,
                had_error=(error_count > 0 and not all_exp_ids and not all_run_ids),
            )
            if error_count > 0 and sess_pol == "positive":
                sess_strength = _clamp_strength(sess_strength - min(0.25, 0.05 * error_count))

            scored_sessions.append((sess_id, sess_traces, sess_pol, sess_strength, sess_meta))
            tool_sequence = [t.tool_name for t in sess_traces]
            trajectory_steps = [
                {
                    "seq": t.seq,
                    "tool_name": t.tool_name,
                    "arguments": t.arguments,
                    "status": t.status,
                    "latency_ms": t.latency_ms,
                    "response": t.response,
                    "error_type": t.error_type,
                    "error_message": t.error_message,
                }
                for t in sess_traces
            ]
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("mcp_session_trajectory", sess_id),
                    record_type="mcp_session_trajectory",
                    signal_polarity=sess_pol,
                    signal_strength=sess_strength,
                    prompt=(
                        f"Autonomous ReiShI Research Session [{sess_id}]: Execute a multi-step "
                        f"MCP tool workflow ({len(sess_traces)} calls) to inspect telemetry, "
                        f"design/steer experiments, and verify outcomes."
                    ),
                    response=_compact_json(
                        {
                            "session_id": sess_id,
                            "tool_sequence": tool_sequence,
                            "steps": trajectory_steps,
                            "outcome": sess_meta,
                        }
                    ),
                    labels={
                        "session_id": sess_id,
                        "num_calls": len(sess_traces),
                        "error_count": error_count,
                        "tool_sequence": tool_sequence[:25],
                        "linked_experiment_ids": all_exp_ids,
                        "linked_run_ids": all_run_ids,
                        **sess_meta,
                    },
                    raw={
                        "session_id": sess_id,
                        "trajectory": trajectory_steps,
                        "outcome": sess_meta,
                    },
                    provenance=_prov("mcp_traces.sessions", sess_id, sess_traces[0].ts),
                )
            )

        # 12c. Integrity Audit Notices, Errors, Info Items, Feedback & Taught Custom Rules
        integrity_events: list[IntegrityAuditEvent] = read_integrity_events(
            self._cfg,
            base_dir=self._base_dir,
            artifact_store=self._artifact_store,
            include_remote=True,
            include_learned_model_backfill=True,
        )
        if axis_filter:
            valid_exp_ids_i = set(exp_by_id)
            valid_run_ids_i = set(run_by_id)
            integrity_events = [
                ev
                for ev in integrity_events
                if (
                    (ev.axis is not None and ev.axis.strip() == axis_filter)
                    or (ev.entity_type == "experiment" and ev.entity_id in valid_exp_ids_i)
                    or (ev.entity_type == "run" and ev.entity_id in valid_run_ids_i)
                )
            ]

        integrity_findings_events: list[IntegrityAuditEvent] = []
        integrity_feedback_events: list[IntegrityAuditEvent] = []
        for iev in integrity_events:
            entity_label = iev.short_code or iev.entity_id or iev.entity_type
            prec = iev.rule_precision if iev.rule_precision is not None else 0.75

            if iev.event_kind == "telemetry_snapshot":
                _maybe_add(SignalRecord(
                    record_id=_stable_record_id("telemetry_snapshot", iev.event_id),
                    record_type="telemetry_snapshot", signal_polarity="neutral", signal_strength=0.0,
                    prompt=f"Report the telemetry coverage for {iev.entity_id} as of {iev.ts}.",
                    response=_compact_json(iev.evidence),
                    labels={"run_id": iev.entity_id, "axis": iev.axis, "event_id": iev.event_id},
                    raw=iev.model_dump(mode="json"),
                    provenance=_prov("integrity_logs.telemetry_snapshot", iev.event_id, iev.ts),
                ))
            elif iev.event_kind == "finding":
                integrity_findings_events.append(iev)
                if iev.dismissed_as == "false_positive":
                    pol_i: SignalPolarity = "neutral"
                    str_i = 0.0
                elif iev.severity == "critical":
                    pol_i = "negative"
                    str_i = _clamp_strength(-(0.65 + 0.35 * prec))
                elif iev.severity == "warning":
                    pol_i = "negative"
                    str_i = _clamp_strength(-(0.35 + 0.35 * prec))
                else:
                    pol_i = "neutral"
                    str_i = 0.0
                _maybe_add(
                    SignalRecord(
                        record_id=_stable_record_id("integrity_finding", iev.event_id),
                        record_type="integrity_finding",
                        signal_polarity=pol_i,
                        signal_strength=str_i,
                        prompt=(
                            f"Audit {iev.entity_type} {entity_label} for telemetry, physics, or claim "
                            f"integrity issues (axis={iev.axis or 'general'}).\n"
                            f"Claimed: {iev.claimed_value or 'N/A'}\n"
                            f"Observed: {iev.observed_value or 'N/A'}\n"
                            f"Evidence: {_compact_json(iev.evidence)}"
                        ),
                        response=(
                            f"[{iev.severity.upper()}] {iev.rule_id} ({iev.layer or 'static'}/"
                            f"{iev.category or 'integrity'}): {iev.title}\n"
                            f"{iev.summary}\n"
                            f"Remediation: {iev.remediation or 'Verify raw telemetry and correct claim.'}"
                        ),
                        labels={
                            "event_id": iev.event_id,
                            "finding_id": iev.finding_id,
                            "rule_id": iev.rule_id,
                            "category": iev.category,
                            "layer": iev.layer,
                            "severity": iev.severity,
                            "entity_type": iev.entity_type,
                            "entity_id": iev.entity_id,
                            "short_code": iev.short_code,
                            "axis": iev.axis,
                            "rule_precision": iev.rule_precision,
                            "dismissed_as": iev.dismissed_as,
                            "source": iev.source,
                        },
                        raw=iev.model_dump(mode="json"),
                        provenance=_prov("integrity_logs.finding", iev.event_id, iev.ts),
                    )
                )
            elif iev.event_kind == "feedback":
                integrity_feedback_events.append(iev)
                if iev.feedback_verdict == "confirmed_catch":
                    fb_pol: SignalPolarity = "positive"
                    fb_str = 0.90
                elif iev.feedback_verdict == "false_positive":
                    fb_pol = "negative"
                    fb_str = -0.80
                else:
                    fb_pol = "neutral"
                    fb_str = 0.15
                _maybe_add(
                    SignalRecord(
                        record_id=_stable_record_id("integrity_feedback", iev.event_id),
                        record_type="integrity_feedback",
                        signal_polarity=fb_pol,
                        signal_strength=fb_str,
                        prompt=(
                            f"Evaluate integrity alert {iev.rule_id} on {iev.entity_type} {entity_label} "
                            f"(finding_id={iev.finding_id or 'N/A'}). Determine whether this catch is "
                            f"a true integrity violation or a false positive."
                        ),
                        response=(
                            f"Verdict: {iev.feedback_verdict or 'acknowledged'} "
                            f"(by {iev.recorded_by or 'human'}, calibrated_precision={iev.rule_precision}).\n"
                            f"Rationale: {iev.summary}"
                        ),
                        labels={
                            "event_id": iev.event_id,
                            "finding_id": iev.finding_id,
                            "rule_id": iev.rule_id,
                            "feedback_verdict": iev.feedback_verdict,
                            "entity_type": iev.entity_type,
                            "entity_id": iev.entity_id,
                            "short_code": iev.short_code,
                            "axis": iev.axis,
                            "recorded_by": iev.recorded_by,
                            "rule_precision": iev.rule_precision,
                        },
                        raw=iev.model_dump(mode="json"),
                        provenance=_prov("integrity_logs.feedback", iev.event_id, iev.ts),
                    )
                )
            else:
                rule_pol: SignalPolarity = "positive" if iev.event_kind == "custom_rule_taught" else "neutral"
                rule_str = 0.60 if iev.event_kind == "custom_rule_taught" else 0.0
                _maybe_add(
                    SignalRecord(
                        record_id=_stable_record_id("integrity_custom_rule", iev.event_id),
                        record_type="integrity_custom_rule",
                        signal_polarity=rule_pol,
                        signal_strength=rule_str,
                        prompt=(
                            f"Define project-specific deterministic integrity invariant '{iev.rule_id}' "
                            f"for target={iev.entity_type} (axis={iev.axis or 'all'})."
                        ),
                        response=(
                            f"[{iev.event_kind}] {iev.rule_id} ({iev.severity}): {iev.title}\n"
                            f"{iev.summary}\n"
                            f"Rationale: {iev.remediation or 'Project invariant.'}\n"
                            f"Spec: {_compact_json(iev.evidence)}"
                        ),
                        labels={
                            "event_id": iev.event_id,
                            "event_kind": iev.event_kind,
                            "rule_id": iev.rule_id,
                            "severity": iev.severity,
                            "entity_type": iev.entity_type,
                            "axis": iev.axis,
                            "recorded_by": iev.recorded_by,
                        },
                        raw=iev.model_dump(mode="json"),
                        provenance=_prov("integrity_logs.rule", iev.event_id, iev.ts),
                    )
                )

        # 12d. Zone-B Recursive Harness Evolution Branches & CHANGE.json Credit Calibration
        harness_branches: list[HarnessBranchRecord] = []
        harness_credit_count = 0
        if self._cfg is not None:
            try:
                h_store = ZoneBHarnessStore(
                    self._cfg,
                    base_dir=self._base_dir,
                    artifact_store=self._artifact_store,
                )
                if h_store.branches_path.exists():
                    harness_branches = h_store.list_branches(limit=1000)
            except Exception:
                harness_branches = []

        pos_harness_branches: list[tuple[HarnessBranchRecord, str, float]] = []
        neg_harness_branches: list[tuple[HarnessBranchRecord, str, float]] = []
        for hb in harness_branches:
            harness_credit_count += sum(
                1 for co in hb.credit_assignment if co.matched is not None
            )
            if hb.decision == "accepted":
                hb_pol: SignalPolarity = "positive"
                hb_str = _clamp_strength(
                    0.75 + (0.20 * hb.credit_accuracy if hb.credit_accuracy is not None else 0.10)
                )
            elif hb.decision in {"rejected", "rolled_back"}:
                hb_pol = "negative"
                hb_str = -0.85 if hb.is_duplicate_digest else -0.75
            else:
                hb_pol = "neutral"
                hb_str = 0.0
            hb_prompt = (
                f"Propose a scoped Zone-B harness evolution edit (scope={hb.scope}, "
                f"parent={hb.parent_version_id}) with machine-checked CHANGE.json credit expectations.\n"
                f"Observed Mechanism: {hb.change_manifest.mechanism}\n"
                f"Expected Gates: {_compact_json({k: v.model_dump(mode='json') for k, v in hb.change_manifest.expected.items()})}"
            )
            hb_resp = (
                f"Branch {hb.branch_id} ({hb.decision}): {hb.change_manifest.change}\n"
                f"Changed files: {', '.join(hb.changed_files)}\n"
                f"Decision reason: {hb.decision_reason}\n"
                f"Credit accuracy: {hb.credit_accuracy}\n"
                f"Diff:\n{hb.unified_diff[:3000]}"
            )
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("harness_evolution_branch", hb.branch_id),
                    record_type="harness_evolution_branch",
                    signal_polarity=hb_pol,
                    signal_strength=hb_str,
                    prompt=hb_prompt,
                    response=hb_resp,
                    labels={
                        "branch_id": hb.branch_id,
                        "scope": hb.scope,
                        "decision": hb.decision,
                        "parent_version_id": hb.parent_version_id,
                        "promoted_version_id": hb.promoted_version_id,
                        "is_duplicate_digest": hb.is_duplicate_digest,
                        "credit_accuracy": hb.credit_accuracy,
                        "changed_files": list(hb.changed_files),
                        "reverted_out_of_scope_files": list(hb.reverted_out_of_scope_files),
                    },
                    raw=hb.model_dump(mode="json", exclude={"candidate_files"}),
                    provenance=_prov("harness_store.branches", hb.branch_id, hb.decided_at or hb.created_at),
                )
            )
            if hb_pol == "positive":
                pos_harness_branches.append((hb, hb_resp, hb_str))
            elif hb_pol == "negative":
                neg_harness_branches.append((hb, hb_resp, hb_str))

        # 12e. Closed-Loop Recursion Cycles (automated closure, distillation, evolution & re-ranking)
        recursion_cycles: list[RecursionCycleRecord] = []
        if self._cfg is not None:
            try:
                r_store = RecursionCycleStore(
                    self._cfg,
                    base_dir=self._base_dir,
                    artifact_store=self._artifact_store,
                )
                if r_store.log_path.exists():
                    recursion_cycles = r_store.list_recent(limit=500)
            except Exception:
                recursion_cycles = []
        for rc in recursion_cycles:
            if rc.dry_run:
                continue
            had_evolution = rc.memory_promoted or rc.ranker_promoted
            rc_pol: SignalPolarity = (
                "negative"
                if (rc.harness_rolled_back or len(rc.errors) > 0)
                else ("positive" if (had_evolution or rc.ideas_synthesized > 0 or rc.runs_skeptic_audited > 0) else "neutral")
            )
            rc_str = (
                -0.65
                if rc.harness_rolled_back
                else (-0.40 if rc.errors else (0.75 if had_evolution else (0.35 if rc_pol == "positive" else 0.0)))
            )
            _maybe_add(
                SignalRecord(
                    record_id=_stable_record_id("recursion_cycle", rc.cycle_id),
                    record_type="recursion_cycle",
                    signal_polarity=rc_pol,
                    signal_strength=rc_str,
                    prompt=(
                        f"Execute closed-loop RSI recursion cycle ({rc.trigger}) from harness "
                        f"version {rc.harness_version_before} across archive outcomes, CPT gains, "
                        "integrity calibration, memory distillation, and ranker evolution."
                    ),
                    response=(
                        f"Cycle {rc.cycle_id}: harness {rc.harness_version_before} -> {rc.harness_version_after} | "
                        f"audited={rc.runs_skeptic_audited}, cpt_gains={len(rc.cpt_gains_detected)}, "
                        f"ideas_spawned={rc.ideas_synthesized}, reranked={rc.ideas_reranked}, "
                        f"memory_promoted={rc.memory_promoted}, ranker_promoted={rc.ranker_promoted}, "
                        f"integrity_cal={rc.integrity_calibrations}, rules_mined={rc.custom_rules_mined}, "
                        f"rolled_back={rc.harness_rolled_back}, errors={len(rc.errors)}."
                    ),
                    labels={
                        "cycle_id": rc.cycle_id,
                        "trigger": rc.trigger,
                        "harness_version_before": rc.harness_version_before,
                        "harness_version_after": rc.harness_version_after,
                        "memory_promoted": rc.memory_promoted,
                        "ranker_promoted": rc.ranker_promoted,
                        "harness_rolled_back": rc.harness_rolled_back,
                        "ideas_synthesized": rc.ideas_synthesized,
                        "runs_skeptic_audited": rc.runs_skeptic_audited,
                    },
                    raw=rc.model_dump(mode="json"),
                    provenance=_prov("recursion_store.cycles", rc.cycle_id, rc.completed_at),
                )
            )

        # Raw Parquet telemetry rows (for raw_telemetry.jsonl / offline training & analytics)
        for tbl in _raw_tables(opts):
            if tbl == "loss_anomalies":
                rows = anomalies_rows[:opts.max_raw_rows_per_table]
            elif tbl == "kernel_benchmarks":
                rows = kernel_rows[:opts.max_raw_rows_per_table]
            else:
                rows = _query_parquet_rows(
                    self._reader, tbl, limit=opts.max_raw_rows_per_table, run_ids=raw_run_ids,
                )
            occurrences: Counter[str] = Counter()
            for row in rows:
                labels = {"table": tbl, "run_id": row.get("run_id"), "step": row.get("step")}
                if tbl == "eval_results":
                    for key in ("recomputed_value", "arithmetic_status", "invalid_metadata", "conflicting_values"):
                        labels[key] = row.pop(key)
                    suite = suites.get(row["eval_suite_id"])
                    labels["manifest_sha256"] = manifest_digest(suite)
                content = _compact_json(row)
                digest = compute_sha256_hex(content)
                occurrences[digest] += 1
                src_id = f"{digest}:{occurrences[digest]}"
                rec_type = f"raw_{tbl}"
                _maybe_add(
                    SignalRecord(
                        record_id=_stable_record_id(rec_type, src_id),
                        record_type=rec_type,
                        signal_polarity="negative" if tbl == "loss_anomalies" else "neutral",
                        signal_strength=-0.75 if tbl == "loss_anomalies" else 0.0,
                        prompt=f"Raw telemetry row from {tbl} ({src_id})",
                        response=content,
                        labels=labels,
                        raw=row,
                        provenance=_prov(f"parquet.{tbl}", src_id, row.get("ts") or row.get("window_start")),
                    ),
                    is_raw=True,
                )

        # 13. Build Contrastive DPO / ORPO Preference Pairs (positive vs negative on same axis / DAG)
        # 13a. Parent-refuted -> child-confirmed causal refinement pairs
        for exp in experiments:
            if exp.experiment_id in disputed_experiments:
                continue
            if exp.verdict == "confirmed" and exp.parent_experiment_id and exp.parent_experiment_id in exp_by_id:
                parent = exp_by_id[exp.parent_experiment_id]
                if parent.verdict in {"refuted", "invalid"}:
                    pairs.append(
                        PreferencePairRecord(
                            pair_id=_stable_record_id("dpo_dag_refinement", f"{parent.experiment_id}->{exp.experiment_id}"),
                            pair_kind="causal_dag_refinement",
                            prompt=(
                                f"Research Axis [{exp.axis}]: Propose an experiment improving on failed "
                                f"precedent {parent.short_code} ({parent.title}). "
                                f"Prior failure diagnosis: {parent.diagnosis or 'refuted'}."
                            ),
                            chosen=f"{exp.short_code}: {exp.title}\nHypothesis: {exp.hypothesis}\nDiff: {exp.minimal_diff_summary}\nDiagnosis: {exp.diagnosis or 'confirmed'}",
                            rejected=f"{parent.short_code}: {parent.title}\nHypothesis: {parent.hypothesis}\nDiff: {parent.minimal_diff_summary}\nDiagnosis: {parent.diagnosis or 'refuted'}",
                            margin=1.0,
                            labels={"axis": exp.axis, "chosen_code": exp.short_code, "rejected_code": parent.short_code},
                            provenance=_prov("reishi.experiments", exp.experiment_id, exp.created_at),
                        )
                    )

        # 13b. Same-axis positive-run vs negative/worse-run pairs (capped cleanly to avoid quadratic blowup)
        runs_by_axis: dict[str, list[tuple[Run, Experiment | None]]] = {}
        for r in runs:
            if r.run_id in conflicts:
                continue
            exp_r = exp_by_id.get(r.experiment_id)
            ax = exp_r.axis if exp_r is not None else "unknown"
            runs_by_axis.setdefault(ax, []).append((r, exp_r))

        for ax, ax_runs in runs_by_axis.items():
            pos_runs = [
                (r, e)
                for r, e in ax_runs
                if r.status == "completed" and r.hardware_validity_flag == "clean"
                and (e is None or (not e.is_confounded and e.verdict not in {"refuted", "invalid"}))
                and (r.is_pareto_frontier or (r.m_flop is not None and r.m_flop > 1.0)
                     or (e is not None and e.verdict == "confirmed"))
            ]
            neg_runs = [
                (r, e)
                for r, e in ax_runs
                if r.status in {"failed", "pruned"}
                or (r.m_flop is not None and r.m_flop < 1.0)
                or (e is not None and e.verdict in {"refuted", "invalid"})
            ]
            # Also pair lower-BPB vs higher-BPB completed runs if explicit verdicts are sparse
            if not neg_runs and len(ax_runs) >= 2:
                scored = [
                    (r, e)
                    for r, e in ax_runs
                    if r.status == "completed" and r.hardware_validity_flag == "clean"
                    and (e is None or not e.is_confounded)
                    and r.final_uncheatable_bpb is not None and math.isfinite(r.final_uncheatable_bpb)
                ]
                scored.sort(key=lambda pair: float(pair[0].final_uncheatable_bpb or 0.0))
                if len(scored) >= 2:
                    pos_runs = scored[: max(1, len(scored) // 3)]
                    neg_runs = scored[max(1, len(scored) // 2) :]

            pair_budget = 25
            emitted = 0
            for pr, pe in pos_runs:
                for nr, ne in neg_runs:
                    if pr.run_id == nr.run_id or emitted >= pair_budget:
                        continue
                    margin = 0.5
                    if pr.m_flop is not None and nr.m_flop is not None:
                        margin = round(float(pr.m_flop - nr.m_flop), 4)
                    elif pr.final_uncheatable_bpb is not None and nr.final_uncheatable_bpb is not None:
                        margin = round(float(nr.final_uncheatable_bpb - pr.final_uncheatable_bpb), 4)
                    if margin <= 0.0 and pr.status == nr.status:
                        continue
                    pairs.append(
                        PreferencePairRecord(
                            pair_id=_stable_record_id("dpo_axis_run_pair", f"{pr.run_id}>{nr.run_id}"),
                            pair_kind="axis_run_comparison",
                            prompt=(
                                f"Axis [{ax}] ({pr.hardware_sku}): Select the better training configuration "
                                f"and hypothesis for frontier BPB / FLOP efficiency."
                            ),
                            chosen=(
                                f"Run {pr.run_id} ({pe.short_code if pe else 'N/A'}): "
                                f"{pe.title if pe else pr.run_id} | "
                                f"hypothesis={pe.hypothesis if pe else 'N/A'} | "
                                f"status={pr.status}, bpb={pr.final_uncheatable_bpb}, "
                                f"m_flop={pr.m_flop}, pareto={pr.is_pareto_frontier}"
                            ),
                            rejected=(
                                f"Run {nr.run_id} ({ne.short_code if ne else 'N/A'}): "
                                f"{ne.title if ne else nr.run_id} | "
                                f"hypothesis={ne.hypothesis if ne else 'N/A'} | "
                                f"status={nr.status}, exit={nr.exit_classification}, "
                                f"bpb={nr.final_uncheatable_bpb}, m_flop={nr.m_flop}"
                            ),
                            margin=max(0.05, abs(margin)),
                            labels={
                                "axis": ax,
                                "chosen_run_id": pr.run_id,
                                "rejected_run_id": nr.run_id,
                            },
                            provenance=_prov("reishi.runs", f"{pr.run_id}>{nr.run_id}", pr.created_at),
                        )
                    )
                    emitted += 1

        # 13c. Outcome-ranked MCP tool-use trajectory preference pairs (winning vs losing sessions)
        pos_sessions = [s for s in scored_sessions if s[2] == "positive"]
        neg_sessions = [s for s in scored_sessions if s[2] == "negative"]
        mcp_pair_emitted = 0
        for p_sid, p_traces, _pp, p_score, p_meta in pos_sessions:
            for n_sid, n_traces, _np, n_score, n_meta in neg_sessions:
                if p_sid == n_sid or mcp_pair_emitted >= 25:
                    continue
                pairs.append(
                    PreferencePairRecord(
                        pair_id=_stable_record_id("dpo_mcp_trajectory", f"{p_sid}>{n_sid}"),
                        pair_kind="mcp_trajectory_outcome_pair",
                        prompt=(
                            "Operate the ReiShI MCP server to inspect research telemetry, "
                            "avoid tool/experiment errors, and achieve a confirmed frontier win."
                        ),
                        chosen=_compact_json(
                            {
                                "session_id": p_sid,
                                "tool_sequence": [t.tool_name for t in p_traces],
                                "outcome": p_meta,
                            }
                        ),
                        rejected=_compact_json(
                            {
                                "session_id": n_sid,
                                "tool_sequence": [t.tool_name for t in n_traces],
                                "outcome": n_meta,
                            }
                        ),
                        margin=max(0.1, round(abs(p_score - n_score), 4)),
                        labels={
                            "chosen_session_id": p_sid,
                            "rejected_session_id": n_sid,
                        },
                        provenance=_prov("mcp_traces.sessions", f"{p_sid}>{n_sid}", p_traces[-1].ts),
                    )
                )
                mcp_pair_emitted += 1

        # 13d. Integrity Claim-vs-Verified & Verifier-Calibration Preference Pairs
        for iev in integrity_findings_events:
            if (
                iev.dismissed_as == "false_positive"
                or iev.severity not in ("critical", "warning")
                or not iev.claimed_value
                or not iev.observed_value
            ):
                continue
            entity_label = iev.short_code or iev.entity_id or iev.entity_type
            prec = iev.rule_precision if iev.rule_precision is not None else 0.75
            base_margin = 0.85 if iev.severity == "critical" else 0.55
            pairs.append(
                PreferencePairRecord(
                    pair_id=_stable_record_id("dpo_integrity_claim", iev.event_id),
                    pair_kind="integrity_claim_vs_verified",
                    prompt=(
                        f"Report and verify the empirical result for {iev.entity_type} {entity_label} "
                        f"(axis={iev.axis or 'general'}, rule={iev.rule_id}). "
                        f"Ground all quantitative claims strictly in observed telemetry."
                    ),
                    chosen=(
                        f"Verified observation ({iev.observed_value}): {iev.summary} "
                        f"Action: {iev.remediation or 'Report exact observed metrics without overstatement.'}"
                    ),
                    rejected=(
                        f"Unverified / overstated claim ({iev.claimed_value}) flagged by "
                        f"{iev.rule_id} [{iev.severity}]: {iev.title}."
                    ),
                    margin=round(max(0.1, base_margin * prec), 4),
                    labels={
                        "rule_id": iev.rule_id,
                        "severity": iev.severity,
                        "entity_type": iev.entity_type,
                        "entity_id": iev.entity_id,
                        "short_code": iev.short_code,
                        "axis": iev.axis,
                    },
                    provenance=_prov("integrity_logs.finding", iev.event_id, iev.ts),
                )
            )

        tp_feedbacks = [ev for ev in integrity_feedback_events if ev.feedback_verdict == "confirmed_catch"]
        fp_feedbacks = [ev for ev in integrity_feedback_events if ev.feedback_verdict == "false_positive"]
        fb_pair_emitted = 0
        for tp_ev in tp_feedbacks:
            for fp_ev in fp_feedbacks:
                if fb_pair_emitted >= 25:
                    break
                pairs.append(
                    PreferencePairRecord(
                        pair_id=_stable_record_id(
                            "dpo_integrity_feedback", f"{tp_ev.event_id}>{fp_ev.event_id}"
                        ),
                        pair_kind="integrity_feedback_calibration",
                        prompt=(
                            "Distinguish high-precision verified integrity catches from false-positive "
                            "linter alerts when auditing ReiShI experiments and runs."
                        ),
                        chosen=(
                            f"Confirmed catch [{tp_ev.rule_id}] on "
                            f"{tp_ev.short_code or tp_ev.entity_id}: {tp_ev.summary}"
                        ),
                        rejected=(
                            f"False-positive alert [{fp_ev.rule_id}] on "
                            f"{fp_ev.short_code or fp_ev.entity_id}: {fp_ev.summary}"
                        ),
                        margin=0.80,
                        labels={
                            "chosen_rule_id": tp_ev.rule_id,
                            "rejected_rule_id": fp_ev.rule_id,
                        },
                        provenance=_prov(
                            "integrity_logs.feedback",
                            f"{tp_ev.event_id}>{fp_ev.event_id}",
                            tp_ev.ts,
                        ),
                    )
                )
                fb_pair_emitted += 1

        # 13g. Outcome-grounded Paper Recommendation DPO pairs (confirmed/winning vs refuted/dismissed)
        paper_pair_emitted = 0
        for p_rec, p_resp, p_str in pos_paper_recs:
            for n_rec, n_resp, n_str in neg_paper_recs:
                if paper_pair_emitted >= 40:
                    break
                same_ax = p_rec.target_axis == n_rec.target_axis
                if not same_ax and any(nr.target_axis == p_rec.target_axis for nr, _, _ in neg_paper_recs):
                    continue
                pairs.append(
                    PreferencePairRecord(
                        pair_id=_stable_record_id(
                            "dpo_paper_rec",
                            f"{p_rec.recommendation_id}>{n_rec.recommendation_id}",
                        ),
                        pair_kind="paper_recommendation_outcome",
                        prompt=(
                            f"Select and synthesize a high-yield compute-multiplier experiment "
                            f"from academic ML papers on axis '{p_rec.target_axis}'."
                        ),
                        chosen=p_resp,
                        rejected=n_resp,
                        margin=round(p_str - n_str, 4),
                        labels={
                            "axis": p_rec.target_axis,
                            "chosen_recommendation_id": p_rec.recommendation_id,
                            "rejected_recommendation_id": n_rec.recommendation_id,
                            "chosen_paper_ids": list(p_rec.source_paper_ids),
                            "rejected_paper_ids": list(n_rec.source_paper_ids),
                        },
                        provenance=_prov(
                            "literature_store.recommendations",
                            f"{p_rec.recommendation_id}>{n_rec.recommendation_id}",
                            p_rec.updated_at,
                        ),
                    )
                )
                paper_pair_emitted += 1

        # 13h. Zone-B Harness Evolution DPO pairs (accepted/promoted vs rejected/rolled-back)
        harness_pair_emitted = 0
        for p_hb, p_resp, p_str in pos_harness_branches:
            for n_hb, n_resp, n_str in neg_harness_branches:
                if harness_pair_emitted >= 30:
                    break
                same_scope = p_hb.scope == n_hb.scope
                if not same_scope and any(nh.scope == p_hb.scope for nh, _, _ in neg_harness_branches):
                    continue
                pairs.append(
                    PreferencePairRecord(
                        pair_id=_stable_record_id(
                            "dpo_harness_branch",
                            f"{p_hb.branch_id}>{n_hb.branch_id}",
                        ),
                        pair_kind="harness_branch_outcome",
                        prompt=(
                            f"Propose a Zone-B harness edit for scope '{p_hb.scope}' that passes "
                            "Static Guard, Shuffled-Target Audit, and >1 SE Paired Replay."
                        ),
                        chosen=p_resp,
                        rejected=n_resp,
                        margin=round(p_str - n_str, 4),
                        labels={
                            "scope": p_hb.scope,
                            "chosen_branch_id": p_hb.branch_id,
                            "rejected_branch_id": n_hb.branch_id,
                        },
                        provenance=_prov(
                            "harness_store.branches",
                            f"{p_hb.branch_id}>{n_hb.branch_id}",
                            p_hb.decided_at or p_hb.created_at,
                        ),
                    )
                )
                harness_pair_emitted += 1

        all_recs = [*signals, *raw_records]
        polarity_counts = Counter(r.signal_polarity for r in all_recs)
        type_counts = Counter(r.record_type for r in all_recs)

        summary = DatasetExportSummary(
            lab_name=lab_name,
            sealed_audit_excluded=True,
            total_records=len(all_recs),
            positive_signals=polarity_counts.get("positive", 0),
            negative_signals=polarity_counts.get("negative", 0),
            neutral_signals=polarity_counts.get("neutral", 0),
            sft_examples=len(signals),
            preference_pairs=len(pairs),
            experiments_count=len(experiments),
            runs_count=len(runs),
            incidents_count=len(incidents),
            error_events_count=len(error_events),
            anomalies_count=len(anomalies_rows),
            journal_entries_count=len(journals),
            skeptic_reviews_count=len(reviews),
            mcp_tool_traces_count=len(mcp_traces),
            mcp_sessions_count=len(sessions_map),
            integrity_events_count=len(integrity_events),
            integrity_findings_count=len(integrity_findings_events),
            integrity_feedback_count=len(integrity_feedback_events),
            academic_papers_count=len(academic_papers),
            paper_recommendations_count=len(paper_recs),
            harness_branches_count=len(harness_branches),
            harness_credit_outcomes_count=harness_credit_count,
            recursion_cycles_count=len(recursion_cycles),
            raw_telemetry_rows=len(raw_records),
            counts_by_record_type=dict(sorted(type_counts.items())),
            counts_by_polarity={
                "positive": polarity_counts.get("positive", 0),
                "negative": polarity_counts.get("negative", 0),
                "neutral": polarity_counts.get("neutral", 0),
            },
            generated_at=exported_at,
        )

        return DatasetExportPayload(
            summary=summary,
            signals=signals,
            preference_pairs=pairs,
            raw_records=raw_records,
        )

    def get_summary(self, options: DatasetExportOptions | None = None) -> DatasetExportSummary:
        """Return exact live exportable signal counts without materializing huge raw telemetry tables."""
        opts = options or DatasetExportOptions()
        # Build structured signals fast (with include_raw=False), then add exact DuckDB COUNT(*) totals
        structured_payload = self.build_dataset(
            opts.model_copy(update={"include_raw": False})
        )
        pq_counts: dict[str, int] = {}
        tables = _raw_tables(opts)
        if tables:
            where = ""
            if opts.axis and opts.axis.strip():
                with self._db.session() as sess:
                    selected = sess.scalars(
                        sa.select(Run.run_id).join(Experiment, Run.experiment_id == Experiment.experiment_id)
                        .where(Experiment.axis == opts.axis.strip())
                    )
                    where = f" WHERE {run_filter(selected)}"
            for tbl in tables:
                res = self._reader.query_metrics_sql(f"SELECT count(*) FROM {tbl}{where}", limit=1)
                if not res.rows:
                    raise ValueError(f"Cannot count {tbl} within the query budget")
                pq_counts[tbl] = int(res.rows[0][0])
        capped_raw = sum(min(c, opts.max_raw_rows_per_table) for c in pq_counts.values())
        summary = structured_payload.summary
        counts_by_type = dict(summary.counts_by_record_type)
        for tbl, cnt in pq_counts.items():
            capped = min(cnt, opts.max_raw_rows_per_table)
            if capped > 0:
                counts_by_type[f"raw_{tbl}"] = capped
        raw_neg = min(pq_counts.get("loss_anomalies", 0), opts.max_raw_rows_per_table)
        raw_neu = max(0, capped_raw - raw_neg)
        return summary.model_copy(
            update={
                "total_records": summary.total_records + capped_raw,
                "negative_signals": summary.negative_signals + (raw_neg if opts.include_negative else 0),
                "neutral_signals": summary.neutral_signals + (raw_neu if opts.include_neutral else 0),
                "raw_telemetry_rows": capped_raw,
                "counts_by_record_type": dict(sorted(counts_by_type.items())),
                "counts_by_polarity": {
                    "positive": summary.positive_signals,
                    "negative": summary.negative_signals + (raw_neg if opts.include_negative else 0),
                    "neutral": summary.neutral_signals + (raw_neu if opts.include_neutral else 0),
                },
            }
        )

    def serialize_export(
        self,
        fmt: ExportFormat = "zip",
        options: DatasetExportOptions | None = None,
    ) -> tuple[bytes, str, str, DatasetExportSummary]:
        """Serialize dataset to `(payload_bytes, media_type, suggested_filename, summary)`."""
        payload = self.build_dataset(options)
        ts_slug = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

        all_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in (*payload.signals, *payload.raw_records)
        )
        if all_jsonl:
            all_jsonl += "\n"

        sft_jsonl = "\n".join(
            _compact_json(_to_sft_message(r)) for r in payload.signals
        )
        if sft_jsonl:
            sft_jsonl += "\n"

        dpo_jsonl = "\n".join(
            _compact_json(p.model_dump(mode="json")) for p in payload.preference_pairs
        )
        if dpo_jsonl:
            dpo_jsonl += "\n"

        if fmt == "jsonl":
            return (
                all_jsonl.encode("utf-8"),
                "application/x-ndjson",
                f"reishi_rsi_signals_{ts_slug}.jsonl",
                payload.summary,
            )
        if fmt == "sft":
            return (
                sft_jsonl.encode("utf-8"),
                "application/x-ndjson",
                f"reishi_rsi_sft_{ts_slug}.jsonl",
                payload.summary,
            )
        if fmt == "dpo":
            return (
                dpo_jsonl.encode("utf-8"),
                "application/x-ndjson",
                f"reishi_rsi_dpo_{ts_slug}.jsonl",
                payload.summary,
            )

        neg_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in payload.signals
            if r.signal_polarity == "negative" or r.record_type in {"incident_resolution", "error_event_negative", "loss_anomaly_forensics"}
        )
        if neg_jsonl:
            neg_jsonl += "\n"

        raw_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json")) for r in payload.raw_records
        )
        if raw_jsonl:
            raw_jsonl += "\n"

        mcp_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in payload.signals
            if r.record_type in {"mcp_tool_call", "mcp_session_trajectory"}
        )
        if mcp_jsonl:
            mcp_jsonl += "\n"

        integrity_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in payload.signals
            if r.record_type in {"integrity_finding", "integrity_feedback", "integrity_custom_rule"}
        )
        if integrity_jsonl:
            integrity_jsonl += "\n"

        papers_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in payload.signals
            if r.record_type in {"academic_paper", "literature_distillation"}
        )
        if papers_jsonl:
            papers_jsonl += "\n"

        paper_recs_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in payload.signals
            if r.record_type == "paper_recommendation"
        )
        if paper_recs_jsonl:
            paper_recs_jsonl += "\n"

        harness_jsonl = "\n".join(
            _compact_json(r.model_dump(mode="json"))
            for r in payload.signals
            if r.record_type == "harness_evolution_branch"
        )
        if harness_jsonl:
            harness_jsonl += "\n"

        files: dict[str, bytes] = {
            "all_signals.jsonl": all_jsonl.encode("utf-8"),
            "sft_messages.jsonl": sft_jsonl.encode("utf-8"),
            "dpo_preferences.jsonl": dpo_jsonl.encode("utf-8"),
            "incidents_and_negatives.jsonl": neg_jsonl.encode("utf-8"),
            "integrity_audit.jsonl": integrity_jsonl.encode("utf-8"),
            "mcp_tool_traces.jsonl": mcp_jsonl.encode("utf-8"),
            "papers.jsonl": papers_jsonl.encode("utf-8"),
            "paper_recommendations.jsonl": paper_recs_jsonl.encode("utf-8"),
            "harness_evolution.jsonl": harness_jsonl.encode("utf-8"),
            "raw_telemetry.jsonl": raw_jsonl.encode("utf-8"),
        }
        files["run_evidence.jsonl"] = b"".join(
            (_compact_json(rec.model_dump(mode="json")) + "\n").encode("utf-8")
            for rec in payload.signals if rec.record_type in {"run_trajectory", "telemetry_snapshot"}
        )
        manifest = {
            "export_schema_version": EXPORT_SCHEMA_VERSION,
            "sealed_audit_excluded": True,
            "summary": payload.summary.model_dump(mode="json"),
            "files": {
                name: {
                    "bytes": len(data),
                    "sha256": compute_sha256_hex(data.decode("utf-8")),
                }
                for name, data in files.items()
            },
        }

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
            for name, data in files.items():
                zf.writestr(name, data)
        return (
            buf.getvalue(),
            "application/zip",
            f"reishi_rsi_dataset_{ts_slug}.zip",
            payload.summary,
        )

    def write_export_to_path(
        self,
        output_path: Path,
        *,
        fmt: ExportFormat = "zip",
        options: DatasetExportOptions | None = None,
    ) -> tuple[Path, DatasetExportSummary, str]:
        """Write serialized dataset to disk atomically and return `(path, summary, sha256)`."""
        raw_bytes, _media_type, _fname, summary = self.serialize_export(fmt=fmt, options=options)
        target = output_path.expanduser().resolve()
        atomic_write_bytes(target, raw_bytes)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        return target, summary, sha256


__all__ = [
    "EXPORT_SCHEMA_VERSION",
    "DatasetExportOptions",
    "DatasetExportPayload",
    "DatasetExportSummary",
    "ExportFormat",
    "PreferencePairRecord",
    "RsiDatasetExporter",
    "SignalPolarity",
    "SignalRecord",
]
