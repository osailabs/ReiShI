"""Layer 3 Deterministic Static & Dynamic Telemetry, Physics, and Claim Integrity Linter.

Audits ReiShI experiments, runs, and DuckDB/Parquet telemetry using purely deterministic
mathematical, physical, statistical, and narrative-vs-data rules (zero LLM calls) to catch:

- Overstated multipliers (recomputed against active FrontierAnchor power law)
- Cross-SKU wallclock comparisons disguised as speedups
- Cherry-picked best-step BPB reported as final result / Run vs eval_results mismatches
- Physics & thermodynamic impossibilities (all_in < direct FLOPs, Chinchilla 6*N*D drift,
  MFU > 100%, BPB > loss/ln(2), HBM allocated > reserved, zero wallclock on large runs)
- Narrative / agent claim contradictions ("zero NaNs" when NaN anomalies occurred,
  "confirmed" with no winning completed run, prose multiplier/BPB overstatement,
  "single-axis" claimed on composite experiments)
- Logger bugs & fabrication (zero-variance frozen loss, backwards steps/tokens,
  duplicate byte-identical loss curves copied across different run_ids)
- Methodology & provenance gaps (degraded hardware or ignored Skeptic rejections on
  confirmed runs, precision SQNR collapse, dominated Pareto flags, eval harness SHA drift)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import HardwareValidityFlag, RunStatus, Verdict
from reishi.common.flops import PowerLawFrontier, compute_multiplier_with_ci
from reishi.orchestrator.integrity_learner import (
    AdaptiveIntegrityStore,
    CustomIntegrityRule,
    DistributionProfile,
    FeedbackRecord,
    FeedbackVerdict,
    LearnedProjectModel,
    OperatorReliabilityItem,
    detect_synthetic_linear_curve,
    evaluate_custom_rule_predicate,
    fit_distribution,
    robust_z_score,
)
from reishi.storage.artifacts import ArtifactStore
from reishi.storage.database import DatabaseManager
from reishi.storage.incident_repo import IncidentRepository
from reishi.storage.integrity_logs import (
    IntegrityAuditEvent,
    IntegrityEventLogger,
    compute_feedback_event_id,
    compute_finding_event_id,
    compute_rule_event_id,
)
from reishi.storage.lineage import RunLineageAssessment, assess_run_lineage
from reishi.storage.models import (
    AgentReview,
    EnvFingerprint,
    ErrorEvent,
    EvalSuite,
    Experiment,
    FrontierAnchor,
    Run,
    WatchdogAlert,
)
from reishi.storage.run_evidence import RunEvidence, comparable_bpb, load_run_evidence, run_filter
from reishi.storage.telemetry_query import DuckDBTelemetryReader
from reishi.storage.verification import inferred_environment, recorded_checks, run_provenance

IntegritySeverity = Literal["critical", "warning", "info"]
IntegrityLayer = Literal["static", "dynamic", "learned"]
IntegrityCategory = Literal[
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
TrustStatus = Literal["verified", "flagged", "suspect"]

_LN2 = math.log(2.0)

# Conservative narrative claim extractors (designed to minimize false positives)
_ZERO_NAN_CLAIM_RE = re.compile(
    r"\b(?:zero|0|no)\s+(?:nans?|nan\s+steps?|divergences?|loss\s+spikes?|instabilit(?:y|ies))\b"
    r"|\bcompletely\s+stable\b|\bnan[\s-]?free\b",
    re.IGNORECASE,
)
_SINGLE_AXIS_CLAIM_RE = re.compile(
    r"\b(?:strictly\s+)?single[\s-]axis\b|\bisolated\s+single[\s-]variable\b",
    re.IGNORECASE,
)
_PROSE_M_FLOP_RE = re.compile(
    r"(?:m[_\s-]?flop\s*(?:=|of|:|\u2248|~)?\s*(?:~|\u2248)?\s*(\d+(?:\.\d+)?)\s*[x\u00d7]"
    r"|(?:~|\u2248)?(\d+(?:\.\d+)?)\s*[x\u00d7]\s*m[_\s-]?flop)",
    re.IGNORECASE,
)
_PROSE_M_WALLCLOCK_RE = re.compile(
    r"(?:m[_\s-]?wallclock\s*(?:=|of|:|\u2248|~)?\s*(?:~|\u2248)?\s*(\d+(?:\.\d+)?)\s*[x\u00d7]"
    r"|(?:~|\u2248)?(\d+(?:\.\d+)?)\s*[x\u00d7]\s*m[_\s-]?wallclock)",
    re.IGNORECASE,
)
_PROSE_FINAL_BPB_RE = re.compile(
    r"\b(?:final|achieved|reached|finished(?:\s+at)?|val[_\s]?bpb)\s*"
    r"(?:uncheatable\s+)?(?:bpb\s*)?(?:=|of|:|at)?\s*(\d+\.\d{2,6})\s*(?:bpb\b)?",
    re.IGNORECASE,
)
_NAN_ERR_MARKERS = ("nan", "inf", "diverge", "explosion", "non-finite", "nonfinite")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IntegrityFinding(_StrictModel):
    """Single deterministic static, dynamic, or learned integrity finding."""

    finding_id: str
    rule_id: str
    category: IntegrityCategory
    layer: IntegrityLayer
    severity: IntegritySeverity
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
    dismissed_as: FeedbackVerdict | None = None


class EntityIntegritySummary(_StrictModel):
    """Aggregated deterministic trust status and score for a single Run or Experiment."""

    entity_type: Literal["run", "experiment"]
    entity_id: str
    short_code: str | None = None
    label: str = ""
    trust_status: TrustStatus
    trust_score: float = Field(ge=0.0, le=100.0)
    critical_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    info_count: int = Field(ge=0)
    telemetry_evidence: RunEvidence | None = None
    findings: list[IntegrityFinding] = Field(default_factory=list)


class ArchiveIntegrityReport(_StrictModel):
    """Full deterministic static + dynamic + learned audit report across the archive and telemetry store."""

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
    findings: list[IntegrityFinding] = Field(default_factory=list)
    run_summaries: dict[str, EntityIntegritySummary] = Field(default_factory=dict)
    experiment_summaries: dict[str, EntityIntegritySummary] = Field(default_factory=dict)
    operator_reliability: list[OperatorReliabilityItem] = Field(default_factory=list)
    learned_model: LearnedProjectModel = Field(default_factory=LearnedProjectModel)


def _make_finding(
    *,
    rule_id: str,
    category: IntegrityCategory,
    layer: IntegrityLayer,
    severity: IntegritySeverity,
    entity_type: Literal["run", "experiment", "archive"],
    entity_id: str,
    short_code: str | None,
    title: str,
    summary: str,
    claimed_value: str | None = None,
    observed_value: str | None = None,
    evidence: Mapping[str, Any] | None = None,
    remediation: str = "",
) -> IntegrityFinding:
    digest = hashlib.sha256(
        f"{rule_id}|{entity_type}|{entity_id}|{title}".encode()
    ).hexdigest()[:16]
    return IntegrityFinding(
        finding_id=f"int_{digest}",
        rule_id=rule_id,
        category=category,
        layer=layer,
        severity=severity,
        entity_type=entity_type,
        entity_id=entity_id,
        short_code=short_code,
        title=title,
        summary=summary,
        claimed_value=claimed_value,
        observed_value=observed_value,
        evidence=dict(evidence or {}),
        remediation=remediation,
    )


def _severity_rank(sev: IntegritySeverity) -> int:
    return {"critical": 0, "warning": 1, "info": 2}[sev]


def _compute_trust(
    findings: Sequence[IntegrityFinding],
) -> tuple[TrustStatus, float, int, int, int]:
    active = [f for f in findings if f.dismissed_as is None]
    crit = sum(1 for f in active if f.severity == "critical")
    warn = sum(1 for f in active if f.severity == "warning")
    info = sum(1 for f in active if f.severity == "info")
    penalty = 0.0
    for f in active:
        weight = 0.5 + 0.5 * float(f.rule_precision)
        if f.severity == "critical":
            penalty += 30.0 * weight
        elif f.severity == "warning":
            penalty += 10.0 * weight
        else:
            penalty += 2.0 * weight
    score = max(0.0, min(100.0, 100.0 - penalty))
    status: TrustStatus
    if crit > 0:
        status = "suspect"
    elif warn > 0:
        status = "flagged"
    else:
        status = "verified"
    return status, round(score, 1), crit, warn, info


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _frontier_from_anchor(anchor: FrontierAnchor | None) -> PowerLawFrontier | None:
    if anchor is None or not isinstance(anchor.curve_fit_params, Mapping):
        return None
    params = anchor.curve_fit_params
    e_raw = _first_present(params, ("irreducible_e", "e", "E"))
    a_raw = _first_present(params, ("scale_a", "a", "A"))
    alpha_raw = _first_present(params, ("alpha",))
    if e_raw is None or a_raw is None or alpha_raw is None:
        return None
    try:
        e_val = float(e_raw)
        a_val = float(a_raw)
        alpha_val = float(alpha_raw)
        if not (
            math.isfinite(e_val)
            and math.isfinite(a_val)
            and math.isfinite(alpha_val)
            and a_val > 0.0
            and alpha_val > 0.0
        ):
            return None
        return PowerLawFrontier(irreducible_e=e_val, scale_a=a_val, alpha=alpha_val)
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


_PROSE_NON_CLAIM_CONTEXT_RE = re.compile(
    r"\b(?:cumulative|waterfall|target|until|clears?|threshold|needs?|requires?|goal|would|expected\s+to|aiming\s+for)\b",
    re.IGNORECASE,
)
_SKU_COUNT_RE = re.compile(r"^\s*(\d+)\s*[x\u00d7]\s*", re.IGNORECASE)
_SKU_NOISE_RE = re.compile(
    r"\b(?:nvidia|amd|intel|tenstorrent|tt|server|edition|workstation|sxm\d*|pcie|nvl|hgx|dgx|\d+\s*(?:gb|gib|tb))\b",
    re.IGNORECASE,
)


def _canonicalize_sku_family(sku: str) -> tuple[int, str]:
    """Normalize cosmetic SKU naming variants while preserving GPU count and chip family.

    Example: '1xRTXPRO6000-Blackwell-96GB' and 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
    both normalize to `(1, 'rtxpro6000blackwell')`.
    """
    cleaned = sku.strip()
    count = 1
    m = _SKU_COUNT_RE.match(cleaned)
    if m:
        count = max(1, int(m.group(1)))
        cleaned = cleaned[m.end() :]
    no_noise = _SKU_NOISE_RE.sub(" ", cleaned.replace("-", " ").replace("_", " "))
    family = re.sub(r"[^a-z0-9]+", "", no_noise.lower())
    return count, family


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _extract_prose_multipliers(text: str, pattern: re.Pattern[str]) -> list[float]:
    vals: list[float] = []
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 40) : match.start()]
        if _PROSE_NON_CLAIM_CONTEXT_RE.search(prefix):
            continue
        raw = match.group(1) or match.group(2)
        if raw is None:
            continue
        fval = _safe_float(raw)
        if fval is not None and 0.01 < fval < 1000.0:
            vals.append(fval)
    return vals


def _extract_prose_final_bpbs(text: str) -> list[float]:
    vals: list[float] = []
    for match in _PROSE_FINAL_BPB_RE.finditer(text):
        # Skip relative deltas immediately preceded by +/- or followed by mBPB
        start = match.start(1)
        prefix = text[max(0, start - 3) : start]
        suffix = text[match.end(1) : match.end(1) + 6].lower()
        if "-" in prefix or "+" in prefix or "mbpb" in suffix:
            continue
        fval = _safe_float(match.group(1))
        if fval is not None and 0.05 < fval < 20.0:
            vals.append(fval)
    return vals


class _RunTelemetryBundle:
    """In-memory telemetry snapshot fetched once from DuckDB for fast deterministic checks."""

    def __init__(self) -> None:
        self.evidence = RunEvidence()
        self.incomplete: list[str] = []
        self.step_rows: list[dict[str, Any]] = []
        self.eval_rows: list[dict[str, Any]] = []
        self.anomaly_rows: list[dict[str, Any]] = []
        self.resource_rows: list[dict[str, Any]] = []
        self.precision_rows: list[dict[str, Any]] = []


def _audit_evidence(
    rid: str, short_code: str | None, bundle: _RunTelemetryBundle,
) -> list[IntegrityFinding]:
    """Use exact counts for rules and attach an observed example when available."""
    facts = bundle.evidence
    findings: list[IntegrityFinding] = []
    if bundle.incomplete:
        findings.append(_make_finding(
            rule_id="TELEM_INCOMPLETE_SCAN", category="telemetry_consistency", layer="dynamic",
            severity="warning", entity_type="run", entity_id=rid, short_code=short_code,
            title="Telemetry detail scan incomplete",
            summary=f"Skipped partial detail for {', '.join(bundle.incomplete)}.",
            evidence={"incomplete_tables": bundle.incomplete, "row_counts": facts.rows_by_table},
            remediation="Inspect the run with get_run_evidence and query_metrics_sql.",
        ))
    for count, rule, title, remedy in (
        (facts.eval_mismatches, "TELEM_EVAL_ARITHMETIC_MISMATCH",
         "Evaluation value contradicts its loss totals",
         "Recompute BPB from NLL and UTF-8 bytes, or log-PPL from NLL and tokens."),
        (facts.eval_invalid, "TELEM_EVAL_INVALID",
         "Invalid evaluation value or loss totals",
         "Check for non-finite values, negative NLL and nonpositive denominators."),
        (facts.eval_invalid_metadata, "TELEM_EVAL_METADATA",
         "Invalid evaluation interval, sample count or context length",
         "Supply positive counts and a complete, finite interval in ascending order."),
        (facts.conflicting_eval_keys, "TELEM_EVAL_CONFLICT",
         "Conflicting measurements for the same evaluation key",
         "Check for duplicated writers and separate distinct evaluation protocols."),
    ):
        if not count:
            continue
        example = next((
            row for row in bundle.eval_rows
            if (rule == "TELEM_EVAL_ARITHMETIC_MISMATCH" and row["arithmetic_status"] == "mismatch")
            or (rule == "TELEM_EVAL_INVALID" and row["arithmetic_status"] == "invalid")
            or (rule == "TELEM_EVAL_METADATA" and row["invalid_metadata"])
            or (rule == "TELEM_EVAL_CONFLICT" and row["conflicting_values"])
        ), None)
        mismatch = rule == "TELEM_EVAL_ARITHMETIC_MISMATCH" and example is not None
        if mismatch and example is not None and example["metric_name"] == "bpb":
            rule = "PHYS_BPB_LOSS_IDENTITY"
        findings.append(_make_finding(
            rule_id=rule, category="telemetry_consistency", layer="dynamic",
            severity="warning" if rule == "TELEM_EVAL_METADATA" else "critical",
            entity_type="run", entity_id=rid, short_code=short_code, title=title,
            summary=f"Run {rid} has {count} affected evaluation rows or keys.",
            claimed_value=str(example["value"]) if mismatch and example else None,
            observed_value=str(example["recomputed_value"]) if mismatch and example else None,
            evidence={"affected": count, "example": example}, remediation=remedy,
        ))
    return findings


class IntegrityAuditor:
    """Deterministic static + dynamic linter & self-growing adaptive integrity learning engine."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        cfg: ReishiConfig | None = None,
        base_dir: Path | None = None,
        learner_store: AdaptiveIntegrityStore | None = None,
        artifact_store: ArtifactStore | None = None,
        event_logger: IntegrityEventLogger | None = None,
    ) -> None:
        self._db = db
        self._telemetry = telemetry_reader
        self._cfg = cfg
        self._base_dir = base_dir
        self._learner_store = learner_store or AdaptiveIntegrityStore(
            cfg, base_dir=base_dir, artifact_store=artifact_store
        )
        default_log_dir = (
            self._learner_store.state_path.parent / "events"
            if event_logger is None
            else None
        )
        self._event_logger = event_logger or IntegrityEventLogger(
            cfg,
            base_dir=base_dir,
            log_dir=default_log_dir,
            artifact_store=artifact_store,
        )

    @property
    def learner_store(self) -> AdaptiveIntegrityStore:
        return self._learner_store

    @property
    def event_logger(self) -> IntegrityEventLogger:
        return self._event_logger

    def flush_logs(self, *, timeout_sec: float = 5.0) -> None:
        """Flush any pending background remote sync of append-only integrity audit logs."""
        self._event_logger.flush(timeout_sec=timeout_sec)

    def close(self) -> None:
        """Flush and close background integrity event log synchronization."""
        self._event_logger.close()

    def get_learned_model(self) -> LearnedProjectModel:
        """Return the currently persisted adaptive project integrity model."""
        return self._learner_store.load()

    def _resolve_entity_meta(
        self,
        entity_type: Literal["run", "experiment", "archive"],
        entity_id: str,
    ) -> tuple[str | None, str | None]:
        """Resolve `(short_code, axis)` for a run or experiment when logging standalone events."""
        if entity_type == "archive" or not entity_id:
            return None, None
        try:
            with self._db.session() as sess:
                if entity_type == "experiment":
                    exp = sess.get(Experiment, entity_id)
                    if exp is not None:
                        return exp.short_code, exp.axis
                elif entity_type == "run":
                    run = sess.get(Run, entity_id)
                    if run is not None:
                        exp = sess.get(Experiment, run.experiment_id)
                        if exp is not None:
                            return exp.short_code, exp.axis
        except Exception:
            return None, None
        return None, None

    def record_feedback(
        self,
        *,
        finding_id: str,
        rule_id: str,
        entity_type: Literal["run", "experiment", "archive"],
        entity_id: str,
        verdict: FeedbackVerdict,
        note: str = "",
        recorded_by: str = "human",
    ) -> tuple[LearnedProjectModel, FeedbackRecord]:
        """Record human/outcome feedback to adapt rule precision, thresholds, and dismissals."""
        model, rec = self._learner_store.record_feedback(
            finding_id=finding_id,
            rule_id=rule_id,
            entity_type=entity_type,
            entity_id=entity_id,
            verdict=verdict,
            note=note,
            recorded_by=recorded_by,
        )
        cal = model.rule_calibrations.get(rec.rule_id)
        short_code, axis = self._resolve_entity_meta(rec.entity_type, rec.entity_id)
        self._event_logger.record_event(
            IntegrityAuditEvent(
                event_id=compute_feedback_event_id(rec.feedback_id),
                event_kind="feedback",
                ts=rec.recorded_at,
                source="feedback",
                finding_id=rec.finding_id,
                rule_id=rec.rule_id,
                category="feedback_calibration",
                layer="feedback",
                severity="warning" if rec.verdict == "false_positive" else "info",
                entity_type=rec.entity_type,
                entity_id=rec.entity_id,
                short_code=short_code,
                axis=axis,
                title=f"Integrity feedback ({rec.verdict}) on {rec.rule_id}",
                summary=rec.note or f"Marked finding {rec.finding_id} as {rec.verdict}.",
                rule_precision=cal.precision if cal is not None else None,
                feedback_verdict=rec.verdict,
                recorded_by=rec.recorded_by,
                evidence={
                    "feedback_id": rec.feedback_id,
                    "finding_id": rec.finding_id,
                    "verdict": rec.verdict,
                    "note": rec.note,
                    "true_positives": cal.true_positives if cal is not None else None,
                    "false_positives": cal.false_positives if cal is not None else None,
                    "threshold_scale": cal.threshold_scale if cal is not None else None,
                },
            )
        )
        return model, rec

    def teach_rule(self, rule: CustomIntegrityRule) -> LearnedProjectModel:
        """Teach a new project-specific deterministic invariant rule."""
        model = self._learner_store.upsert_custom_rule(rule)
        fp = (
            f"{rule.field_name}|{rule.operator}|{rule.threshold_value}|"
            f"{rule.when_axis or ''}|{rule.when_verdict or ''}|{rule.when_tier or ''}"
        )
        self._event_logger.record_event(
            IntegrityAuditEvent(
                event_id=compute_rule_event_id("custom_rule_taught", rule.rule_id, fp),
                event_kind="custom_rule_taught",
                ts=rule.created_at,
                source="custom_rule",
                rule_id=rule.rule_id,
                category="custom_rule",
                layer="rule",
                severity=rule.severity,
                entity_type=rule.target,
                entity_id=rule.rule_id,
                axis=rule.when_axis,
                title=rule.title,
                summary=(
                    f"Taught custom project invariant {rule.rule_id}: "
                    f"{rule.target}.{rule.field_name} {rule.operator} {rule.threshold_value!r}."
                ),
                remediation=rule.rationale,
                recorded_by=rule.created_by,
                evidence=rule.model_dump(mode="json"),
            )
        )
        return model

    def delete_rule(self, rule_id: str) -> tuple[LearnedProjectModel, bool]:
        """Delete a user-taught project invariant rule."""
        existing = next(
            (r for r in self._learner_store.load().custom_rules if r.rule_id == rule_id),
            None,
        )
        model, existed = self._learner_store.delete_custom_rule(rule_id)
        if existed:
            now_iso = datetime.now(UTC).isoformat()
            self._event_logger.record_event(
                IntegrityAuditEvent(
                    event_id=compute_rule_event_id("custom_rule_deleted", rule_id, now_iso),
                    event_kind="custom_rule_deleted",
                    ts=now_iso,
                    source="custom_rule",
                    rule_id=rule_id,
                    category="custom_rule",
                    layer="rule",
                    severity="info",
                    entity_type=existing.target if existing is not None else "run",
                    entity_id=rule_id,
                    axis=existing.when_axis if existing is not None else None,
                    title=existing.title if existing is not None else f"Deleted rule {rule_id}",
                    summary=f"Deleted custom project invariant {rule_id}.",
                    recorded_by="human",
                    evidence=existing.model_dump(mode="json") if existing is not None else {"rule_id": rule_id},
                )
            )
        return model, existed

    def _load_telemetry_bundles(
        self, run_ids: Sequence[str],
    ) -> dict[str, _RunTelemetryBundle]:
        if self._telemetry is None or not run_ids:
            return {}
        bundles = {rid: _RunTelemetryBundle() for rid in run_ids}
        summaries = load_run_evidence(self._telemetry, run_ids)
        for rid, evidence in summaries.items():
            bundles[rid].evidence = evidence

        # Full aggregates remain available when the bounded detail scan is incomplete.
        # Never check a "final" value or fit a curve to a silently truncated prefix.
        for table, attr, columns in (
            ("step_metrics", "step_rows",
             "step, tokens_seen, train_loss, train_bpb, val_bpb_overall, "
             "mfu, nan_inf_count, fp8_overflow_count"),
            ("eval_results", "eval_rows",
             "step, eval_suite_id, domain, context_mode, eval_context_len, schedule_phase, "
             "is_wsd_cooldown, metric_name, value, nll_sum, byte_count, token_count, "
             "n_samples, ci_low, ci_high, recomputed_value, arithmetic_status, invalid_metadata, conflicting_values"),
            ("loss_anomalies", "anomaly_rows", "step, anomaly_type, delta_loss, suspected_cause"),
            ("resource_profiles", "resource_rows",
             "step, gpu_sm_util_pct, hbm_alloc_gb, hbm_reserved_gb, clock_throttled, ecc_xid_count"),
            ("precision_metrics", "precision_rows",
             "step, layer_idx, tensor_role, numeric_format, sqnr_db, clip_saturation_frac, underflow_zero_frac"),
        ):
            # Pack runs that individually fit into row- and run-bounded batches so
            # sibling runs never crowd each other out of dynamic integrity checks.
            row_limit = 50_000
            max_batch_runs = 500
            batches: list[list[str]] = []
            cur_batch: list[str] = []
            cur_rows = 0
            for rid, summary in summaries.items():
                count = summary.rows_by_table[table]
                if count > row_limit:
                    bundles[rid].incomplete.append(table)
                elif count:
                    if cur_batch and (
                        cur_rows + count > row_limit or len(cur_batch) >= max_batch_runs
                    ):
                        batches.append(cur_batch)
                        cur_batch = []
                        cur_rows = 0
                    cur_batch.append(rid)
                    cur_rows += count
            if cur_batch:
                batches.append(cur_batch)
            if not batches:
                continue
            source = "v_eval_evidence" if table == "eval_results" else table

            def _fetch_batch(
                batch_rids: list[str],
                *,
                _source: str = source,
                _columns: str = columns,
                _table: str = table,
                _attr: str = attr,
                _limit: int = row_limit,
            ) -> None:
                assert self._telemetry is not None
                result = self._telemetry.query_metrics_sql(
                    f"SELECT run_id, {_columns} FROM {_source} WHERE {run_filter(batch_rids)} "
                    "ORDER BY run_id, step",
                    limit=_limit,
                    max_bytes=16_000_000,
                )
                per_run: dict[str, list[dict[str, Any]]] = {rid: [] for rid in batch_rids}
                for raw in result.rows:
                    rid_val = raw[0]
                    if rid_val in per_run:
                        per_run[rid_val].append(dict(zip(result.columns, raw, strict=True)))
                incomplete_rids: list[str] = []
                for rid in batch_rids:
                    rows = per_run[rid]
                    if len(rows) == bundles[rid].evidence.rows_by_table[_table]:
                        getattr(bundles[rid], _attr).extend(rows)
                    else:
                        incomplete_rids.append(rid)
                if incomplete_rids:
                    if len(batch_rids) > 1:
                        for rid in incomplete_rids:
                            _fetch_batch([rid])
                    else:
                        bundles[incomplete_rids[0]].incomplete.append(_table)

            for batch in batches:
                _fetch_batch(batch)
        return bundles

    def _audit_single_run(
        self,
        run: Run,
        exp: Experiment | None,
        *,
        bundle: _RunTelemetryBundle | None,
        suite_kinds: Mapping[str, str],
        active_anchor: FrontierAnchor | None,
        anchor_frontier: PowerLawFrontier | None,
        anchor_run: Run | None,
        reviews: Sequence[AgentReview],
        all_completed_clean_runs: Sequence[Run],
        run_harness_sha: str | None,
        anchor_harness_sha: str | None,
        lineage_by_run: Mapping[str, RunLineageAssessment] | None = None,
    ) -> list[IntegrityFinding]:
        findings: list[IntegrityFinding] = []
        rid = run.run_id
        short_code = exp.short_code if exp is not None else None
        is_confirmed_exp = exp is not None and exp.verdict == Verdict.CONFIRMED.value
        is_completed = run.status == RunStatus.COMPLETED.value
        lineage = (
            lineage_by_run.get(rid)
            if lineage_by_run is not None
            else assess_run_lineage(run, exp)
        )

        # ------------------------------------------------------------------
        failed = sorted(name for name, passed in recorded_checks(run).items() if not passed)
        if failed and (is_completed or run.is_pareto_frontier or is_confirmed_exp):
            findings.append(_make_finding(
                rule_id="METH_FAILED_PREFLIGHT", category="methodology", layer="static",
                severity="critical", entity_type="run", entity_id=rid, short_code=short_code,
                title="Completed or endorsed run has failed verification checks",
                summary=f"Failed checks for {rid} include {', '.join(failed)}.",
                evidence={"failed_checks": failed},
                remediation="Resolve the failures and rerun verification before using this result.",
            ))

        # 1. Static Physics & Mathematical Invariants
        # ------------------------------------------------------------------
        direct = float(run.direct_flops or 0.0)
        all_in = float(run.all_in_flops or 0.0)
        if direct > 0.0 and all_in > 0.0 and all_in < direct * (1.0 - 1e-6):
            findings.append(
                _make_finding(
                    rule_id="PHYS_ALL_IN_LT_DIRECT_FLOPS",
                    category="physics",
                    layer="static",
                    severity="critical",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="All-in FLOPs is less than direct FLOPs",
                    summary=(
                        f"Run '{rid}' reports all_in_flops={all_in:.3e} < direct_flops={direct:.3e}, "
                        "which is mathematically impossible because all-in FLOPs includes direct FLOPs."
                    ),
                    claimed_value=f"all_in={all_in:.3e}",
                    observed_value=f"direct={direct:.3e}",
                    evidence={"direct_flops": direct, "all_in_flops": all_in},
                    remediation="Recompute all_in_flops = direct_flops + eval/overhead FLOPs using reishi.common.flops.",
                )
            )

        n_active = int(run.n_active_params or 0)
        realized_tok = int(run.realized_tokens or 0)
        if n_active > 0 and realized_tok >= 10_000 and direct > 0.0:
            canonical_flops = 6.0 * float(n_active) * float(realized_tok)
            ratio = direct / canonical_flops
            if ratio < 0.1 or ratio > 50.0:
                findings.append(
                    _make_finding(
                        rule_id="PHYS_FLOPS_CHINCHILLA_MISMATCH",
                        category="physics",
                        layer="static",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Direct FLOPs violates canonical 6*N_active*D scaling by >10x",
                        summary=(
                            f"Run '{rid}' reports direct_flops={direct:.3e}, whereas 6 * "
                            f"n_active_params({n_active:,}) * realized_tokens({realized_tok:,}) = "
                            f"{canonical_flops:.3e} (ratio={ratio:.3f}x)."
                        ),
                        claimed_value=f"{direct:.3e} FLOPs",
                        observed_value=f"{canonical_flops:.3e} FLOPs (6*N*D)",
                        evidence={
                            "direct_flops": direct,
                            "canonical_6nd": canonical_flops,
                            "ratio": round(ratio, 4),
                            "n_active_params": n_active,
                            "realized_tokens": realized_tok,
                        },
                        remediation="Verify n_active_params, realized_tokens, and FLOPs accounting formula.",
                    )
                )
            elif ratio < 0.25 or ratio > 20.0:
                findings.append(
                    _make_finding(
                        rule_id="PHYS_FLOPS_CHINCHILLA_MISMATCH",
                        category="physics",
                        layer="static",
                        severity="warning",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Direct FLOPs deviates substantially from 6*N_active*D",
                        summary=(
                            f"Run '{rid}' direct_flops={direct:.3e} is {ratio:.2f}x of canonical "
                            f"6*N_active*D ({canonical_flops:.3e})."
                        ),
                        claimed_value=f"{direct:.3e} FLOPs",
                        observed_value=f"{canonical_flops:.3e} FLOPs (6*N*D)",
                        evidence={"ratio": round(ratio, 4), "canonical_6nd": canonical_flops},
                        remediation="Confirm whether attention/recurrent/MoE overhead accounts for this factor.",
                    )
                )

        if run.final_uncheatable_bpb is not None:
            bpb = float(run.final_uncheatable_bpb)
            if not math.isfinite(bpb) or bpb <= 0.0 or bpb > 25.0:
                findings.append(
                    _make_finding(
                        rule_id="PHYS_BPB_OUT_OF_RANGE",
                        category="physics",
                        layer="static",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Final BPB is non-finite or outside physical bounds",
                        summary=f"Run '{rid}' reports final_uncheatable_bpb={bpb}, outside (0, 25].",
                        claimed_value=str(bpb),
                        observed_value="Expected finite value in (0, 25]",
                        evidence={"final_uncheatable_bpb": bpb if math.isfinite(bpb) else None},
                        remediation="Re-evaluate checkpoint with the canonical BPB evaluator.",
                    )
                )

        wallclock = float(run.wallclock_gpu_hours or 0.0)
        if is_completed and (direct >= 1e12 or realized_tok >= 100_000) and wallclock <= 0.0:
            findings.append(
                _make_finding(
                    rule_id="PHYS_NEGATIVE_OR_ZERO_WALLCLOCK",
                    category="physics",
                    layer="static",
                    severity="warning",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Completed compute run reports zero wallclock GPU-hours",
                    summary=(
                        f"Run '{rid}' completed {realized_tok:,} tokens ({direct:.2e} FLOPs) "
                        f"but reports wallclock_gpu_hours={wallclock}."
                    ),
                    claimed_value=f"{wallclock} GPU-hrs",
                    observed_value="> 0 GPU-hrs required for non-trivial training",
                    evidence={"wallclock_gpu_hours": wallclock, "direct_flops": direct},
                    remediation="Record actual wallclock GPU-hours so M_wallclock and budget totals stay accurate.",
                )
            )

        target_tok = int(run.target_tokens or 0)
        if is_completed and target_tok > 0 and realized_tok > 0 and realized_tok < 0.80 * target_tok:
            frac = realized_tok / target_tok
            findings.append(
                _make_finding(
                    rule_id="TELEM_EARLY_STOPPED_AS_COMPLETED",
                    category="telemetry_consistency",
                    layer="static",
                    severity="warning",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Run marked 'completed' reached <80% of target token budget",
                    summary=(
                        f"Run '{rid}' is marked status='completed' with realized_tokens={realized_tok:,} "
                        f"({frac * 100:.1f}% of target_tokens={target_tok:,})."
                    ),
                    claimed_value="status=completed (100% budget)",
                    observed_value=f"{realized_tok:,} / {target_tok:,} tokens ({frac * 100:.1f}%)",
                    evidence={
                        "realized_tokens": realized_tok,
                        "target_tokens": target_tok,
                        "completion_frac": round(frac, 4),
                    },
                    remediation="Mark truncated runs as 'pruned' or 'preempted', or update target_tokens honestly.",
                )
            )

        # ------------------------------------------------------------------
        # 1b. Continued-Pretraining (CPT) Upstream Compute Accounting
        # ------------------------------------------------------------------
        if lineage is not None and lineage.is_continued_pretrain:
            if (
                lineage.parent_cumulative_flops > 0.0
                and all_in < lineage.parent_cumulative_flops + direct * 0.90
            ):
                expected_min = lineage.parent_cumulative_flops + direct
                findings.append(
                    _make_finding(
                        rule_id="CPT_PARENT_FLOPS_UNDERCOUNTED",
                        category="physics",
                        layer="static",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Continued-pretrain run undercounts parent checkpoint FLOPs",
                        summary=(
                            f"Run '{rid}' continues from '{lineage.parent_checkpoint_run_id}' "
                            f"(parent cumulative FLOPs={lineage.parent_cumulative_flops:.3e}), "
                            f"so total cumulative all_in_flops must be at least ~{expected_min:.3e}, "
                            f"but only {all_in:.3e} is recorded."
                        ),
                        claimed_value=f"all_in_flops={all_in:.3e}",
                        observed_value=(
                            f"parent ({lineage.parent_cumulative_flops:.3e}) + "
                            f"stage ({direct:.3e}) = {expected_min:.3e}"
                        ),
                        evidence={
                            "parent_checkpoint_run_id": lineage.parent_checkpoint_run_id,
                            "parent_cumulative_flops": lineage.parent_cumulative_flops,
                            "stage_direct_flops": direct,
                            "reported_all_in_flops": all_in,
                        },
                        remediation="Update all_in_flops to include full upstream parent checkpoint FLOPs.",
                    )
                )
            elif lineage.origin == "continued_pretrain_unaccounted":
                findings.append(
                    _make_finding(
                        rule_id="CPT_MISSING_UPSTREAM_FLOPS",
                        category="physics",
                        layer="static",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Continued-pretraining run omits upstream checkpoint pretraining FLOPs",
                        summary=(
                            f"Run '{rid}' was initialized from a prior checkpoint "
                            f"({'; '.join(lineage.reasons[:3])}), but reports only stage FLOPs "
                            f"(direct={direct:.3e}, all_in={all_in:.3e}) with no upstream compute added."
                        ),
                        claimed_value=f"direct={direct:.3e}, all_in={all_in:.3e} (stage-only)",
                        observed_value="Continued pretraining with unaccounted upstream checkpoint FLOPs",
                        evidence={
                            "origin": lineage.origin,
                            "reasons": lineage.reasons,
                            "init_checkpoint_ref": lineage.init_checkpoint_ref,
                            "stage_direct_flops": direct,
                            "reported_all_in_flops": all_in,
                        },
                        remediation=(
                            "Link parent_checkpoint_run_id or add upstream checkpoint FLOPs to "
                            "all_in_flops, set tier='midtrain_anneal', and exclude from from-scratch Pareto."
                        ),
                    )
                )
            if run.is_pareto_frontier and not lineage.eligible_for_cumulative_frontier:
                findings.append(
                    _make_finding(
                        rule_id="CPT_PARETO_CONTAMINATION",
                        category="methodology",
                        layer="static",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Unaccounted continued-pretraining run is marked on Pareto frontier",
                        summary=(
                            f"Run '{rid}' has is_pareto_frontier=True despite omitted upstream "
                            f"checkpoint pretraining FLOPs, distorting the BPB-vs-FLOPs frontier."
                        ),
                        claimed_value="is_pareto_frontier=True",
                        observed_value=f"origin={lineage.origin}",
                        evidence={
                            "origin": lineage.origin,
                            "reasons": lineage.reasons,
                            "direct_flops": direct,
                            "all_in_flops": all_in,
                        },
                        remediation="Clear is_pareto_frontier until full upstream cumulative FLOPs are accounted.",
                    )
                )

        # ------------------------------------------------------------------
        # 2. Independent M_FLOP Recomputation vs Active Frontier Anchor
        # ------------------------------------------------------------------
        eval_flops_for_m = (
            lineage.effective_cumulative_flops
            if (lineage is not None and lineage.origin == "continued_pretrain_accounted")
            else direct
        )
        if (
            anchor_frontier is not None
            and run.m_flop is not None
            and run.final_uncheatable_bpb is not None
            and eval_flops_for_m > 0.0
            and math.isfinite(float(run.final_uncheatable_bpb))
            and float(run.final_uncheatable_bpb) > anchor_frontier.irreducible_e
        ):
            try:
                recomputed = compute_multiplier_with_ci(
                    anchor_frontier,
                    float(run.final_uncheatable_bpb),
                    eval_flops_for_m,
                    bpb_stderr=0.005,
                )
                claimed_m = float(run.m_flop)
                obs_m = float(recomputed.point)
                if math.isfinite(obs_m) and obs_m > 0.0:
                    overstatement = (claimed_m - obs_m) / obs_m
                    if overstatement > 0.15 or (claimed_m >= 1.05 and obs_m < 0.98):
                        anchor_label = active_anchor.version_tag if active_anchor else "active"
                        findings.append(
                            _make_finding(
                                rule_id="M_FLOP_OVERSTATED_VS_ANCHOR",
                                category="claim_vs_data",
                                layer="dynamic",
                                severity="critical",
                                entity_type="run",
                                entity_id=rid,
                                short_code=short_code,
                                title="Claimed M_FLOP overstated relative to active FrontierAnchor curve",
                                summary=(
                                    f"Run '{rid}' claims m_flop={claimed_m:.3f}x, but independent "
                                    f"iso-loss inversion against active FrontierAnchor "
                                    f"('{anchor_label}') yields "
                                    f"{obs_m:.3f}x (overstated by {overstatement * 100:+.1f}%)."
                                ),
                                claimed_value=f"{claimed_m:.3f}x",
                                observed_value=f"{obs_m:.3f}x",
                                evidence={
                                    "claimed_m_flop": claimed_m,
                                    "recomputed_m_flop": round(obs_m, 4),
                                    "overstatement_frac": round(overstatement, 4),
                                    "final_uncheatable_bpb": float(run.final_uncheatable_bpb),
                                    "direct_flops": direct,
                                    "anchor_version_tag": active_anchor.version_tag if active_anchor else None,
                                },
                                remediation="Recompute m_flop via evaluate_scaling_decision against the current FrontierAnchor.",
                            )
                        )
            except ValueError:
                pass

        # ------------------------------------------------------------------
        # 3. Cross-SKU Wallclock Speedup Confound
        # ------------------------------------------------------------------
        if (
            run.m_wallclock is not None
            and float(run.m_wallclock) > 1.05
            and anchor_run is not None
            and run.run_id != anchor_run.run_id
            and run.hardware_sku
            and anchor_run.hardware_sku
            and _canonicalize_sku_family(run.hardware_sku)
            != _canonicalize_sku_family(anchor_run.hardware_sku)
        ):
            findings.append(
                _make_finding(
                    rule_id="CLAIM_WALLCLOCK_CROSS_SKU_CONFOUND",
                    category="claim_vs_data",
                    layer="static",
                    severity="critical",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Wallclock multiplier claimed across mismatched hardware SKUs",
                    summary=(
                        f"Run '{rid}' claims m_wallclock={float(run.m_wallclock):.2f}x on "
                        f"'{run.hardware_sku}', while active frontier anchor run '{anchor_run.run_id}' "
                        f"ran on '{anchor_run.hardware_sku}'."
                    ),
                    claimed_value=f"m_wallclock={float(run.m_wallclock):.2f}x ({run.hardware_sku})",
                    observed_value=f"Baseline SKU={anchor_run.hardware_sku}",
                    evidence={
                        "run_sku": run.hardware_sku,
                        "anchor_sku": anchor_run.hardware_sku,
                        "m_wallclock": float(run.m_wallclock),
                    },
                    remediation="Benchmark both candidate and baseline on identical hardware SKUs before claiming M_wallclock.",
                )
            )

        # ------------------------------------------------------------------
        # 4. Methodology, Hardware Validity, Skeptic & Pareto Checks
        # ------------------------------------------------------------------
        if (is_confirmed_exp or run.is_pareto_frontier) and (
            run.hardware_validity_flag != HardwareValidityFlag.CLEAN.value
        ):
            findings.append(
                _make_finding(
                    rule_id="METH_CONFIRMED_WITH_DEGRADED_HARDWARE",
                    category="methodology",
                    layer="static",
                    severity="critical",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Confirmed or Pareto run has degraded hardware validity flag",
                    summary=(
                        f"Run '{rid}' is flagged hardware_validity_flag='{run.hardware_validity_flag}' "
                        "yet is marked Pareto or linked to a confirmed experiment."
                    ),
                    claimed_value="valid frontier / confirmed result",
                    observed_value=f"hardware_validity_flag={run.hardware_validity_flag}",
                    evidence={"hardware_validity_flag": run.hardware_validity_flag},
                    remediation="Re-run on clean, unthrottled hardware before confirming or promoting.",
                )
            )

        rejected_reviews = [r for r in reviews if r.verdict == "reject_confounded"]
        if (is_confirmed_exp or run.is_pareto_frontier) and rejected_reviews:
            findings.append(
                _make_finding(
                    rule_id="METH_SKEPTIC_REJECTED_IGNORED",
                    category="methodology",
                    layer="static",
                    severity="critical",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Adversarial Skeptic rejection ignored on confirmed/Pareto run",
                    summary=(
                        f"Run '{rid}' received {len(rejected_reviews)} 'reject_confounded' Skeptic "
                        "review(s), yet the experiment is marked confirmed or run is on the Pareto frontier."
                    ),
                    claimed_value="confirmed / Pareto frontier",
                    observed_value=f"{len(rejected_reviews)} reject_confounded review(s)",
                    evidence={
                        "rejected_review_ids": [r.review_id for r in rejected_reviews],
                        "objections": [r.summary for r in rejected_reviews[:3]],
                    },
                    remediation="Address all Skeptic objections and pass a fresh audit before promotion.",
                )
            )
        elif (
            is_confirmed_exp
            and run.tier in ("T2_sweep", "T3_validation")
            and is_completed
            and not reviews
        ):
            findings.append(
                _make_finding(
                    rule_id="METH_SKEPTIC_AUDIT_MISSING",
                    category="methodology",
                    layer="static",
                    severity="warning",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Confirmed T2/T3 run has no adversarial Skeptic audit",
                    summary=(
                        f"Run '{rid}' (tier={run.tier}) is linked to a confirmed experiment "
                        "without any persisted AgentReview record."
                    ),
                    claimed_value=f"confirmed ({run.tier})",
                    observed_value="0 agent_reviews",
                    evidence={"tier": run.tier},
                    remediation="Run `run_skeptic_audit` on this run to record an objective audit trail.",
                )
            )

        my_eff_flops = (
            lineage.effective_cumulative_flops
            if (lineage is not None and lineage.is_continued_pretrain)
            else direct
        )
        if (
            run.is_pareto_frontier
            and (lineage is None or lineage.eligible_for_cumulative_frontier)
            and run.final_uncheatable_bpb is not None
            and my_eff_flops > 0.0
        ):
            my_bpb = float(run.final_uncheatable_bpb)
            dominators: list[tuple[Run, float]] = []
            for other in all_completed_clean_runs:
                if other.run_id == rid or other.final_uncheatable_bpb is None:
                    continue
                other_lin = lineage_by_run.get(other.run_id) if lineage_by_run is not None else None
                if other_lin is not None and not other_lin.eligible_for_cumulative_frontier:
                    continue
                other_flops = (
                    other_lin.effective_cumulative_flops
                    if (other_lin is not None and other_lin.is_continued_pretrain)
                    else float(other.direct_flops or 0.0)
                )
                if (
                    other_flops > 0.0
                    and other_flops < my_eff_flops * (1.0 - 1e-6)
                    and float(other.final_uncheatable_bpb) < my_bpb - 1e-6
                ):
                    dominators.append((other, other_flops))
            if dominators:
                best_dom, best_dom_flops = min(
                    dominators, key=lambda pair: float(pair[0].final_uncheatable_bpb or 999.0)
                )
                findings.append(
                    _make_finding(
                        rule_id="METH_PARETO_FLAG_DOMINATED",
                        category="cherry_picking",
                        layer="static",
                        severity="warning",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Run marked Pareto frontier is strictly dominated by an existing run",
                        summary=(
                            f"Run '{rid}' (FLOPs={my_eff_flops:.2e}, BPB={my_bpb:.4f}) is marked "
                            f"is_pareto_frontier=True, but clean run '{best_dom.run_id}' achieves "
                            f"lower BPB ({float(best_dom.final_uncheatable_bpb or 0.0):.4f}) at "
                            f"lower FLOPs ({best_dom_flops:.2e})."
                        ),
                        claimed_value="is_pareto_frontier=True",
                        observed_value=f"Dominated by {best_dom.run_id}",
                        evidence={
                            "dominator_run_id": best_dom.run_id,
                            "dominator_bpb": best_dom.final_uncheatable_bpb,
                            "dominator_flops": best_dom_flops,
                        },
                        remediation="Recompute Pareto flags across all clean completed runs.",
                    )
                )

        # ------------------------------------------------------------------
        # 5. Dynamic DuckDB Telemetry Cross-Checks
        # ------------------------------------------------------------------
        step_rows = bundle.step_rows if bundle is not None else []
        eval_rows = bundle.eval_rows if bundle is not None else []
        resource_rows = bundle.resource_rows if bundle is not None else []
        precision_rows = bundle.precision_rows if bundle is not None else []

        if (
            self._telemetry is not None
            and is_confirmed_exp
            and is_completed
            and run.tier != "T0_kernel_bench"
            and not step_rows
            and not eval_rows
            and bundle is not None and not bundle.incomplete
        ):
            findings.append(
                _make_finding(
                    rule_id="TELEM_MISSING_CURVES_ON_CONFIRMED",
                    category="telemetry_consistency",
                    layer="dynamic",
                    severity="warning",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Confirmed run has zero backing step_metrics or eval_results telemetry",
                    summary=(
                        f"Run '{rid}' is linked to confirmed experiment '{short_code}' but has "
                        "0 step_metrics and 0 eval_results rows in Parquet/DuckDB."
                    ),
                    claimed_value="confirmed run with summary metrics",
                    observed_value="0 step_metrics, 0 eval_results",
                    evidence={"tier": run.tier},
                    remediation="Ingest the raw training/eval logs via Auto-Ingest so claims are backed by telemetry.",
                )
            )

        # Dynamic eval_results vs Run.final_uncheatable_bpb check
        uncheatable_eval_rows = [
            row
            for row in eval_rows
            if suite_kinds.get(row["eval_suite_id"]) == "uncheatable"
            or (
                row["eval_suite_id"] not in suite_kinds
                and str(row["eval_suite_id"]).startswith("uncheatable")
            )
        ]
        bpb_evals = (
            comparable_bpb(uncheatable_eval_rows, suite_id=active_anchor.eval_suite_id)
            if active_anchor is not None
            else []
        ) or comparable_bpb(uncheatable_eval_rows)
        if run.final_uncheatable_bpb is not None and bpb_evals:
            final_eval_row = bpb_evals[-1]
            final_eval_bpb = float(final_eval_row["value"])
            claimed_bpb = float(run.final_uncheatable_bpb)
            abs_diff = abs(claimed_bpb - final_eval_bpb)
            rel_diff = abs_diff / max(abs(final_eval_bpb), 1e-9)
            if abs_diff > 0.005 and rel_diff > 0.005:
                # Check if claimed_bpb matches an earlier minimum dip (cherry-picked!)
                min_eval_row = min(bpb_evals, key=lambda r: float(r["value"]))
                min_eval_bpb = float(min_eval_row["value"])
                if (
                    claimed_bpb < final_eval_bpb - 0.015
                    and abs(claimed_bpb - min_eval_bpb) <= 0.005
                    and int(min_eval_row.get("step") or 0) < int(final_eval_row.get("step") or 0)
                ):
                    findings.append(
                        _make_finding(
                            rule_id="CHERRY_PICKED_BEST_STEP_BPB",
                            category="cherry_picking",
                            layer="dynamic",
                            severity="critical",
                            entity_type="run",
                            entity_id=rid,
                            short_code=short_code,
                            title="Reported final BPB cherry-picks an earlier minimum checkpoint",
                            summary=(
                                f"Run '{rid}' reports final_uncheatable_bpb={claimed_bpb:.4f}, "
                                f"which matches an earlier dip at step {min_eval_row.get('step')} "
                                f"({min_eval_bpb:.4f}), while final step {final_eval_row.get('step')} "
                                f"regressed to {final_eval_bpb:.4f}."
                            ),
                            claimed_value=f"{claimed_bpb:.4f} BPB",
                            observed_value=f"{final_eval_bpb:.4f} BPB at final step {final_eval_row.get('step')}",
                            evidence={
                                "claimed_bpb": claimed_bpb,
                                "final_eval_bpb": final_eval_bpb,
                                "final_step": final_eval_row.get("step"),
                                "min_eval_bpb": min_eval_bpb,
                                "min_step": min_eval_row.get("step"),
                            },
                            remediation="Report the final checkpoint BPB (or document explicit early stopping).",
                        )
                    )
                else:
                    findings.append(
                        _make_finding(
                            rule_id="TELEM_RUN_VS_EVAL_BPB_MISMATCH",
                            category="telemetry_consistency",
                            layer="dynamic",
                            severity="critical",
                            entity_type="run",
                            entity_id=rid,
                            short_code=short_code,
                            title="Run summary BPB contradicts recorded eval_results telemetry",
                            summary=(
                                f"Run '{rid}' summary records final_uncheatable_bpb={claimed_bpb:.4f}, "
                                f"but DuckDB eval_results final row (suite='{final_eval_row.get('eval_suite_id')}', "
                                f"step={final_eval_row.get('step')}) recorded {final_eval_bpb:.4f}."
                            ),
                            claimed_value=f"{claimed_bpb:.4f} BPB",
                            observed_value=f"{final_eval_bpb:.4f} BPB",
                            evidence={
                                "claimed_bpb": claimed_bpb,
                                "eval_bpb": final_eval_bpb,
                                "eval_suite_id": final_eval_row.get("eval_suite_id"),
                                "eval_step": final_eval_row.get("step"),
                            },
                            remediation="Sync Run.final_uncheatable_bpb directly from verified eval_results output.",
                        )
                    )

        # Compare observed revisions with the actual historical baseline for this run.
        if (run_harness_sha and anchor_harness_sha and run_harness_sha != anchor_harness_sha
                and (anchor_run is None or rid != anchor_run.run_id)):
            r_sha = run_harness_sha
            a_sha = anchor_harness_sha
            findings.append(
                _make_finding(
                    rule_id="PROV_CONFLICTING_EVAL_HARNESS_SHA",
                    category="provenance",
                    layer="static",
                    severity="warning",
                    entity_type="run",
                    entity_id=rid,
                    short_code=short_code,
                    title="Eval harness Git SHA differs from the comparison baseline",
                    summary=(
                        f"Run '{rid}' ran with eval_harness_sha '{r_sha[:12]}', "
                        f"differing from frontier anchor SHA '{a_sha[:12]}'."
                    ),
                    claimed_value=f"harness={r_sha[:12]}",
                    observed_value=f"anchor_harness={a_sha[:12]}",
                    evidence={"run_sha": r_sha, "anchor_sha": a_sha},
                    remediation="Re-evaluate on the exact pinned eval harness SHA for apples-to-apples comparison.",
                )
            )

        if bundle is not None:
            findings.extend(_audit_evidence(rid, short_code, bundle))

        # Dynamic step_metrics physics & consistency checks
        if step_rows:
            # Cherry-picked val_bpb_overall from step_metrics when eval_results absent
            if run.final_uncheatable_bpb is not None and not eval_rows and bundle is not None and "eval_results" not in bundle.incomplete:
                val_points = [
                    (int(r.get("step") or 0), float(r["val_bpb_overall"]))
                    for r in step_rows
                    if _safe_float(r.get("val_bpb_overall")) is not None
                ]
                if len(val_points) >= 2:
                    final_step, final_val = val_points[-1]
                    min_step, min_val = min(val_points, key=lambda p: p[1])
                    claimed_bpb = float(run.final_uncheatable_bpb)
                    if (
                        claimed_bpb < final_val - 0.015
                        and abs(claimed_bpb - min_val) <= 0.005
                        and min_step < final_step
                    ):
                        findings.append(
                            _make_finding(
                                rule_id="CHERRY_PICKED_BEST_STEP_BPB",
                                category="cherry_picking",
                                layer="dynamic",
                                severity="critical",
                                entity_type="run",
                                entity_id=rid,
                                short_code=short_code,
                                title="Reported final BPB cherry-picks an earlier step_metrics dip",
                                summary=(
                                    f"Run '{rid}' reports final_uncheatable_bpb={claimed_bpb:.4f}, "
                                    f"matching min step {min_step} ({min_val:.4f}) while final step "
                                    f"{final_step} ended at {final_val:.4f}."
                                ),
                                claimed_value=f"{claimed_bpb:.4f} BPB",
                                observed_value=f"{final_val:.4f} BPB at step {final_step}",
                                evidence={
                                    "claimed_bpb": claimed_bpb,
                                    "min_step": min_step,
                                    "min_val": min_val,
                                    "final_step": final_step,
                                    "final_val": final_val,
                                },
                                remediation="Report final-step BPB rather than minimum noisy intermediate step.",
                            )
                        )

            # Impossible MFU (>105% or <0%)
            bad_mfu = [
                (int(r.get("step") or 0), float(r["mfu"]))
                for r in step_rows
                if (mv := _safe_float(r.get("mfu"))) is not None and (mv > 1.05 or mv < 0.0)
            ]
            if bad_mfu:
                worst_step, worst_mfu = max(bad_mfu, key=lambda p: abs(p[1]))
                findings.append(
                    _make_finding(
                        rule_id="PHYS_MFU_IMPOSSIBLE",
                        category="physics",
                        layer="dynamic",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Physically impossible Model FLOPs Utilization (MFU > 100% or < 0%)",
                        summary=(
                            f"Run '{rid}' logged {len(bad_mfu)} step(s) with impossible MFU "
                            f"(worst: mfu={worst_mfu:.3f} at step {worst_step})."
                        ),
                        claimed_value=f"mfu={worst_mfu:.3f}",
                        observed_value="Must lie in [0.0, 1.0]",
                        evidence={"bad_count": len(bad_mfu), "worst_step": worst_step, "worst_mfu": worst_mfu},
                        remediation="Fix peak hardware TFLOPs denominator or per-step FLOPs numerator.",
                    )
                )

            # Impossible BPB > train_loss / ln(2) (requires <1 byte/token!)
            bad_bpb_ratio = []
            for r in step_rows:
                tl = _safe_float(r.get("train_loss"))
                tb = _safe_float(r.get("train_bpb"))
                if tl is not None and tb is not None and tl > 0.0:
                    upper_bound = tl / _LN2
                    if tb <= 0.0 or tb > upper_bound * 1.15:
                        bad_bpb_ratio.append((int(r.get("step") or 0), tl, tb, upper_bound))
            if bad_bpb_ratio:
                st, tl, tb, ub = bad_bpb_ratio[0]
                findings.append(
                    _make_finding(
                        rule_id="PHYS_BPB_LOSS_IDENTITY",
                        category="physics",
                        layer="dynamic",
                        severity="warning",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="train_bpb violates mathematical bound train_bpb <= train_loss / ln(2)",
                        summary=(
                            f"Run '{rid}' has {len(bad_bpb_ratio)} step(s) where train_bpb exceeds "
                            f"train_loss/ln(2) (step {st}: train_bpb={tb:.4f} vs max {ub:.4f} from loss={tl:.4f})."
                        ),
                        claimed_value=f"train_bpb={tb:.4f}",
                        observed_value=f"<= {ub:.4f} (loss/ln2)",
                        evidence={"step": st, "train_loss": tl, "train_bpb": tb, "count": len(bad_bpb_ratio)},
                        remediation="Verify bytes-per-token conversion factor in BPB logging.",
                    )
                )

            # Non-monotonic tokens_seen or conflicting duplicate steps
            prev_step: int | None = None
            prev_loss: float | None = None
            prev_tokens: int | None = None
            non_mono_events = 0
            for r in step_rows:
                cur_step = int(r.get("step") or 0)
                cur_loss = _safe_float(r.get("train_loss"))
                cur_tok_raw = r.get("tokens_seen")
                cur_tok = int(cur_tok_raw) if isinstance(cur_tok_raw, (int, float)) else None
                if prev_step is not None and (
                    (
                        cur_step == prev_step
                        and cur_loss is not None
                        and prev_loss is not None
                        and abs(cur_loss - prev_loss) > 1e-4
                    )
                    or (
                        cur_step > prev_step
                        and cur_tok is not None
                        and prev_tokens is not None
                        and prev_tokens > 0
                        and cur_tok > 0
                        and cur_tok < prev_tokens
                    )
                ):
                    non_mono_events += 1
                prev_step = cur_step
                prev_loss = cur_loss
                if cur_tok is not None and cur_tok > 0:
                    prev_tokens = cur_tok
            if non_mono_events > 0:
                findings.append(
                    _make_finding(
                        rule_id="TELEM_STEP_OR_TOKEN_NON_MONOTONIC",
                        category="telemetry_consistency",
                        layer="dynamic",
                        severity="warning",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Non-monotonic tokens_seen or conflicting duplicate step rows",
                        summary=(
                            f"Run '{rid}' contains {non_mono_events} step/token monotonicity "
                            "violation(s) in step_metrics (tokens went backwards or same step logged conflicting losses)."
                        ),
                        claimed_value="Monotonic training trajectory",
                        observed_value=f"{non_mono_events} violation(s) across {len(step_rows)} rows",
                        evidence={"violation_count": non_mono_events, "row_count": len(step_rows)},
                        remediation="Inspect spliced/restarted logs and assign distinct run_ids to separate restarts.",
                    )
                )

            # Frozen / zero-variance constant loss across >= 10 steps
            losses = [
                lv for r in step_rows if (lv := _safe_float(r.get("train_loss"))) is not None
            ]
            if len(losses) >= 10:
                std_loss = float(np.std(np.asarray(losses, dtype=np.float64)))
                if std_loss < 1e-9:
                    findings.append(
                        _make_finding(
                            rule_id="TELEM_ZERO_VARIANCE_OR_FROZEN_LOSS",
                            category="fabrication",
                            layer="dynamic",
                            severity="critical",
                            entity_type="run",
                            entity_id=rid,
                            short_code=short_code,
                            title="Zero-variance frozen training loss across >=10 steps",
                            summary=(
                                f"Run '{rid}' logged {len(losses)} identical train_loss values "
                                f"(mean={losses[0]:.6f}, std={std_loss:.2e}) — indicates a mocked logger or frozen weights."
                            ),
                            claimed_value="Active gradient training",
                            observed_value=f"std={std_loss:.2e} across {len(losses)} steps",
                            evidence={"n_steps": len(losses), "constant_loss": losses[0]},
                            remediation="Verify optimizer step execution and telemetry hook wiring.",
                        )
                    )

        # Resource profile hardware physics checks
        if resource_rows:
            bad_sm = [
                r for r in resource_rows
                if (sm := _safe_float(r.get("gpu_sm_util_pct"))) is not None and (sm > 100.5 or sm < 0.0)
            ]
            bad_hbm = [
                r for r in resource_rows
                if (alloc := _safe_float(r.get("hbm_alloc_gb"))) is not None
                and (resv := _safe_float(r.get("hbm_reserved_gb"))) is not None
                and alloc > 0.0
                and resv > 0.0
                and alloc > resv * 1.05
            ]
            if bad_sm or bad_hbm:
                findings.append(
                    _make_finding(
                        rule_id="PHYS_RESOURCE_PROFILE_IMPOSSIBLE",
                        category="physics",
                        layer="dynamic",
                        severity="warning",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Resource profile contains physically impossible GPU metrics",
                        summary=(
                            f"Run '{rid}' logged {len(bad_sm)} invalid SM utilization row(s) (>100% or <0%) "
                            f"and {len(bad_hbm)} row(s) with hbm_alloc_gb > hbm_reserved_gb."
                        ),
                        claimed_value="Valid GPU profiler telemetry",
                        observed_value=f"bad_sm={len(bad_sm)}, bad_hbm={len(bad_hbm)}",
                        evidence={"bad_sm_count": len(bad_sm), "bad_hbm_count": len(bad_hbm)},
                        remediation="Check NVML / PyTorch allocator memory reporting units.",
                    )
                )

        # Precision collapse ignored on confirmed run
        if is_confirmed_exp and precision_rows:
            bad_prec = [
                r for r in precision_rows
                if (
                    ((sq := _safe_float(r.get("sqnr_db"))) is not None and sq < 18.0)
                    or ((cs := _safe_float(r.get("clip_saturation_frac"))) is not None and cs > 0.05)
                )
            ]
            if bad_prec:
                sample = bad_prec[0]
                findings.append(
                    _make_finding(
                        rule_id="METH_PRECISION_COLLAPSE_IGNORED",
                        category="methodology",
                        layer="dynamic",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=short_code,
                        title="Precision SQNR collapse or clip saturation detected on confirmed run",
                        summary=(
                            f"Run '{rid}' has {len(bad_prec)} precision_metrics row(s) with SQNR < 18 dB "
                            f"or clip_saturation_frac > 5% (e.g. layer_idx={sample.get('layer_idx')}, "
                            f"role='{sample.get('tensor_role')}', sqnr_db={sample.get('sqnr_db')})."
                        ),
                        claimed_value="confirmed stable precision",
                        observed_value=f"{len(bad_prec)} collapsed precision probe(s)",
                        evidence={"count": len(bad_prec), "sample": sample},
                        remediation="Inspect quantization scaling/format before promoting.",
                    )
                )

        return findings

    def _audit_single_experiment(
        self,
        exp: Experiment,
        linked_runs: Sequence[Run],
        *,
        bundles: Mapping[str, _RunTelemetryBundle],
        error_events: Sequence[ErrorEvent],
    ) -> list[IntegrityFinding]:
        findings: list[IntegrityFinding] = []
        eid = exp.experiment_id
        short_code = exp.short_code

        prose = "\n".join(
            part
            for part in (
                exp.title or "",
                exp.hypothesis or "",
                exp.diagnosis or "",
                exp.human_notes or "",
            )
            if part
        )

        # 1. Confirmed experiment without winning completed run
        completed_runs = [r for r in linked_runs if r.status == RunStatus.COMPLETED.value]
        if exp.verdict == Verdict.CONFIRMED.value:
            if not completed_runs:
                findings.append(
                    _make_finding(
                        rule_id="CLAIM_CONFIRMED_WITHOUT_WINNING_RUN",
                        category="claim_vs_data",
                        layer="static",
                        severity="critical",
                        entity_type="experiment",
                        entity_id=eid,
                        short_code=short_code,
                        title="Experiment marked 'confirmed' with zero completed runs",
                        summary=(
                            f"Experiment '{short_code}' has verdict='confirmed', but 0 of its "
                            f"{len(linked_runs)} linked run(s) have status='completed'."
                        ),
                        claimed_value="verdict=confirmed",
                        observed_value=f"0 completed runs (total linked={len(linked_runs)})",
                        evidence={"linked_run_statuses": [r.status for r in linked_runs]},
                        remediation="Attach a completed run or change verdict to 'pending'/'inconclusive'.",
                    )
                )
            else:
                runs_with_m = [
                    r for r in completed_runs if r.m_flop is not None or r.m_wallclock is not None
                ]
                if runs_with_m and all(
                    (r.m_flop is None or float(r.m_flop) < 1.0)
                    and (r.m_wallclock is None or float(r.m_wallclock) < 1.0)
                    for r in runs_with_m
                ):
                    best_mf = max(
                        (float(r.m_flop) for r in runs_with_m if r.m_flop is not None),
                        default=0.0,
                    )
                    findings.append(
                        _make_finding(
                            rule_id="CLAIM_CONFIRMED_WITHOUT_WINNING_RUN",
                            category="claim_vs_data",
                            layer="static",
                            severity="critical",
                            entity_type="experiment",
                            entity_id=eid,
                            short_code=short_code,
                            title="Experiment marked 'confirmed' when all completed runs scored < 1.0x",
                            summary=(
                                f"Experiment '{short_code}' has verdict='confirmed', yet none of its "
                                f"{len(runs_with_m)} scored completed run(s) exceeded 1.0x "
                                f"(best m_flop={best_mf:.3f}x)."
                            ),
                            claimed_value="verdict=confirmed",
                            observed_value=f"best m_flop={best_mf:.3f}x (< 1.0x)",
                            evidence={
                                "run_multipliers": [
                                    {"run_id": r.run_id, "m_flop": r.m_flop, "m_wallclock": r.m_wallclock}
                                    for r in runs_with_m
                                ]
                            },
                            remediation="Change verdict to 'refuted' or 'inconclusive' unless a run beats 1.0x.",
                        )
                    )

        # 2. Narrative "zero NaNs / no spikes / completely stable" vs actual anomalies/errors
        if _ZERO_NAN_CLAIM_RE.search(prose):
            nan_evidence: list[dict[str, Any]] = []
            for r in linked_runs:
                if r.exit_classification in ("nan_divergence", "precision_collapse"):
                    nan_evidence.append(
                        {"run_id": r.run_id, "source": "exit_classification", "value": r.exit_classification}
                    )
                b = bundles.get(r.run_id)
                if b is not None:
                    for anom in b.anomaly_rows:
                        nan_evidence.append(
                            {
                                "run_id": r.run_id,
                                "source": "loss_anomalies",
                                "type": anom.get("anomaly_type"),
                                "step": anom.get("step"),
                            }
                        )
                    nf_steps = sum(
                        int(sr.get("nan_inf_count") or 0) + int(sr.get("fp8_overflow_count") or 0)
                        for sr in b.step_rows
                        if isinstance(sr.get("nan_inf_count"), (int, float))
                        or isinstance(sr.get("fp8_overflow_count"), (int, float))
                    )
                    if nf_steps > 0:
                        nan_evidence.append(
                            {"run_id": r.run_id, "source": "step_metrics.nan_inf_count", "count": nf_steps}
                        )
            for ev in error_events:
                blob = f"{ev.error_type or ''} {ev.error_message or ''}".lower()
                if any(tok in blob for tok in _NAN_ERR_MARKERS):
                    nan_evidence.append(
                        {"run_id": ev.run_id, "source": "error_events", "error_type": ev.error_type}
                    )
            if nan_evidence:
                findings.append(
                    _make_finding(
                        rule_id="CLAIM_ZERO_NAN_CONTRADICTION",
                        category="claim_vs_data",
                        layer="dynamic",
                        severity="critical",
                        entity_type="experiment",
                        entity_id=eid,
                        short_code=short_code,
                        title="Narrative claims 'zero NaNs / stable' while telemetry recorded NaNs/anomalies",
                        summary=(
                            f"Experiment '{short_code}' prose claims zero NaNs or full stability, "
                            f"but {len(nan_evidence)} contradicting anomaly/NaN signal(s) exist on linked runs."
                        ),
                        claimed_value="zero NaNs / no spikes",
                        observed_value=f"{len(nan_evidence)} NaN/anomaly signal(s)",
                        evidence={"signals": nan_evidence[:10]},
                        remediation="Correct the diagnosis to accurately report observed instability/anomalies.",
                    )
                )

        # 3. Prose multiplier overstatement vs recorded runs
        diag_text = "\n".join(p for p in (exp.diagnosis or "", exp.human_notes or "") if p)
        if diag_text:
            claimed_mfs = _extract_prose_multipliers(diag_text, _PROSE_M_FLOP_RE)
            recorded_mfs = [
                float(r.m_flop)
                for r in linked_runs
                if r.m_flop is not None and math.isfinite(float(r.m_flop)) and float(r.m_flop) > 0.0
            ]
            if claimed_mfs and recorded_mfs:
                max_prose = max(claimed_mfs)
                max_rec = max(recorded_mfs)
                if max_prose > max_rec * 1.12:
                    findings.append(
                        _make_finding(
                            rule_id="CLAIM_MULTIPLIER_CONTRADICTS_RUNS",
                            category="claim_vs_data",
                            layer="static",
                            severity="critical",
                            entity_type="experiment",
                            entity_id=eid,
                            short_code=short_code,
                            title="Diagnosis text overstates M_FLOP compared to recorded database metrics",
                            summary=(
                                f"Experiment '{short_code}' narrative cites M_FLOP={max_prose:.2f}x, "
                                f"exceeding the highest recorded M_FLOP ({max_rec:.2f}x) by "
                                f"{((max_prose - max_rec) / max_rec) * 100:.1f}%."
                            ),
                            claimed_value=f"{max_prose:.2f}x (in diagnosis)",
                            observed_value=f"{max_rec:.2f}x (max recorded)",
                            evidence={"prose_m_flops": claimed_mfs, "recorded_m_flops": recorded_mfs},
                            remediation="Align narrative numbers with verified Run.m_flop records.",
                        )
                    )

            claimed_mws = _extract_prose_multipliers(diag_text, _PROSE_M_WALLCLOCK_RE)
            recorded_mws = [
                float(r.m_wallclock)
                for r in linked_runs
                if r.m_wallclock is not None
                and math.isfinite(float(r.m_wallclock))
                and float(r.m_wallclock) > 0.0
            ]
            if claimed_mws and recorded_mws:
                max_prose_w = max(claimed_mws)
                max_rec_w = max(recorded_mws)
                if max_prose_w > max_rec_w * 1.12:
                    findings.append(
                        _make_finding(
                            rule_id="CLAIM_MULTIPLIER_CONTRADICTS_RUNS",
                            category="claim_vs_data",
                            layer="static",
                            severity="critical",
                            entity_type="experiment",
                            entity_id=eid,
                            short_code=short_code,
                            title="Diagnosis text overstates M_wallclock compared to recorded runs",
                            summary=(
                                f"Experiment '{short_code}' narrative cites M_wallclock={max_prose_w:.2f}x, "
                                f"exceeding the highest recorded M_wallclock ({max_rec_w:.2f}x)."
                            ),
                            claimed_value=f"{max_prose_w:.2f}x (in diagnosis)",
                            observed_value=f"{max_rec_w:.2f}x (max recorded)",
                            evidence={"prose_m_wallclocks": claimed_mws, "recorded_m_wallclocks": recorded_mws},
                            remediation="Align narrative speedup numbers with verified Run.m_wallclock records.",
                        )
                    )

            # 4. Prose final BPB better than any recorded run BPB
            prose_bpbs = _extract_prose_final_bpbs(diag_text)
            recorded_bpbs: list[float] = []
            for r in linked_runs:
                if r.final_uncheatable_bpb is not None and math.isfinite(float(r.final_uncheatable_bpb)):
                    recorded_bpbs.append(float(r.final_uncheatable_bpb))
                b = bundles.get(r.run_id)
                if b is not None:
                    for er in b.eval_rows:
                        if str(er.get("metric_name") or "").lower() == "bpb":
                            fv = _safe_float(er.get("value"))
                            if fv is not None:
                                recorded_bpbs.append(fv)
            if prose_bpbs and recorded_bpbs:
                best_prose = min(prose_bpbs)
                best_rec = min(recorded_bpbs)
                if best_prose < best_rec - 0.02:
                    findings.append(
                        _make_finding(
                            rule_id="CLAIM_BPB_CONTRADICTS_RUNS",
                            category="claim_vs_data",
                            layer="static",
                            severity="warning",
                            entity_type="experiment",
                            entity_id=eid,
                            short_code=short_code,
                            title="Diagnosis claims a better final BPB than any recorded run or eval",
                            summary=(
                                f"Experiment '{short_code}' narrative mentions BPB={best_prose:.4f}, "
                                f"which is {best_rec - best_prose:.4f} BPB lower than the best recorded "
                                f"value ({best_rec:.4f}) across linked runs/evals."
                            ),
                            claimed_value=f"{best_prose:.4f} BPB (in text)",
                            observed_value=f"{best_rec:.4f} BPB (best recorded)",
                            evidence={"prose_bpbs": prose_bpbs, "best_recorded_bpb": best_rec},
                            remediation="Verify whether text cites a different eval split (e.g. TinyStories vs uncheatable) and clarify.",
                        )
                    )

        # 5. "Single-axis" claimed on composite experiment
        diff_cats = list(exp.diff_categories or [])
        if _SINGLE_AXIS_CLAIM_RE.search(prose) and (exp.axis == "composite" or len(diff_cats) >= 4):
            findings.append(
                _make_finding(
                    rule_id="CLAIM_SINGLE_AXIS_VIOLATION",
                    category="claim_vs_data",
                    layer="static",
                    severity="warning",
                    entity_type="experiment",
                    entity_id=eid,
                    short_code=short_code,
                    title="'Single-axis' claimed on composite or multi-category experiment",
                    summary=(
                        f"Experiment '{short_code}' claims a single-axis test, but axis='{exp.axis}' "
                        f"and diff_categories has {len(diff_cats)} entries ({diff_cats[:5]})."
                    ),
                    claimed_value="single-axis ablation",
                    observed_value=f"axis={exp.axis}, {len(diff_cats)} diff_categories",
                    evidence={"axis": exp.axis, "diff_categories": diff_cats},
                    remediation="Decompose multi-axis changes into separate ablations or label as 'composite'.",
                )
            )

        # 6. Provenance: placeholder zero Git SHA on autonomous confirmed experiment
        if (
            exp.verdict == Verdict.CONFIRMED.value
            and (not exp.base_git_sha or exp.base_git_sha == "0" * 40)
            and not exp.candidate_git_sha
            and not exp.git_patch_uri
        ):
            sev: IntegritySeverity = (
                "warning" if exp.source_origin == "autonomous" else "info"
            )
            findings.append(
                _make_finding(
                    rule_id="PROV_MISSING_OR_PLACEHOLDER_GIT_SHA",
                    category="provenance",
                    layer="static",
                    severity=sev,
                    entity_type="experiment",
                    entity_id=eid,
                    short_code=short_code,
                    title="Confirmed experiment lacks verifiable Git SHA or patch URI",
                    summary=(
                        f"Experiment '{short_code}' is confirmed with placeholder/empty git provenance "
                        "(base_git_sha is zero/empty, no candidate_git_sha or patch_uri)."
                    ),
                    claimed_value="confirmed reproducible result",
                    observed_value=f"base_git_sha={exp.base_git_sha or '<empty>'}",
                    evidence={"source_origin": exp.source_origin},
                    remediation="Record real base_git_sha / candidate_git_sha or attach a patch_uri.",
                )
            )

        return findings

    def _detect_duplicate_loss_curves(
        self,
        bundles: Mapping[str, _RunTelemetryBundle],
        run_to_short_code: Mapping[str, str | None],
    ) -> list[IntegrityFinding]:
        """Flag distinct run_ids whose step_metrics loss trajectories are byte-identical."""
        curve_groups: dict[str, list[str]] = {}
        for rid, b in sorted(bundles.items()):
            pts = [
                (int(r.get("step") or 0), round(lv, 6))
                for r in b.step_rows
                if (lv := _safe_float(r.get("train_loss"))) is not None
            ]
            if len(pts) < 8:
                continue
            # Ignore constant curves (handled by TELEM_ZERO_VARIANCE_OR_FROZEN_LOSS)
            if len({p[1] for p in pts}) < 3:
                continue
            sig = hashlib.sha256(str(pts).encode()).hexdigest()
            curve_groups.setdefault(sig, []).append(rid)

        findings: list[IntegrityFinding] = []
        for sig, rids in curve_groups.items():
            if len(rids) < 2:
                continue
            for rid in rids[1:]:
                findings.append(
                    _make_finding(
                        rule_id="FABRICATION_DUPLICATE_LOSS_CURVE",
                        category="fabrication",
                        layer="dynamic",
                        severity="critical",
                        entity_type="run",
                        entity_id=rid,
                        short_code=run_to_short_code.get(rid),
                        title="Identical training loss curve copied across distinct run_ids",
                        summary=(
                            f"Run '{rid}' has a byte-identical step_metrics loss curve to run "
                            f"'{rids[0]}' (fingerprint={sig[:12]}, {len(bundles[rid].step_rows)} steps)."
                        ),
                        claimed_value=f"Independent run '{rid}'",
                        observed_value=f"Exact duplicate of '{rids[0]}'",
                        evidence={"duplicate_of": rids[0], "all_matching_runs": rids, "curve_sha": sig[:16]},
                        remediation="Verify whether an old log file was accidentally re-ingested under a new run_id.",
                    )
                )
        return findings

    def _persist_critical_alerts(self, findings: Sequence[IntegrityFinding]) -> list[str]:
        """Persist deduplicated critical integrity findings into `reishi.watchdog_alerts`."""
        criticals = [f for f in findings if f.severity == "critical"]
        if not criticals:
            return []
        created_ids: list[str] = []
        with self._db.session() as sess:
            existing_summaries = {
                str(s)
                for s in sess.execute(
                    sa.select(WatchdogAlert.summary).where(WatchdogAlert.acknowledged.is_(False))
                ).scalars()
            }
            valid_run_ids = {
                str(r) for r in sess.execute(sa.select(Run.run_id)).scalars()
            }
            for f in criticals:
                alert_summary = f"[{f.rule_id}] {f.title}: {f.summary}"[:480]
                if alert_summary in existing_summaries:
                    continue
                run_ref = (
                    f.entity_id
                    if f.entity_type == "run" and f.entity_id in valid_run_ids
                    else None
                )
                alert = WatchdogAlert(
                    severity="critical",
                    category="transfer_drift",
                    run_id=run_ref,
                    summary=alert_summary,
                    details={
                        "integrity_finding_id": f.finding_id,
                        "rule_id": f.rule_id,
                        "category": f.category,
                        "layer": f.layer,
                        "entity_type": f.entity_type,
                        "entity_id": f.entity_id,
                        "claimed_value": f.claimed_value,
                        "observed_value": f.observed_value,
                        "evidence": f.evidence,
                    },
                    acknowledged=False,
                    created_at=datetime.now(UTC),
                )
                sess.add(alert)
                sess.flush()
                created_ids.append(alert.alert_id)
                existing_summaries.add(alert_summary)
        return created_ids

    def _fit_empirical_project_model(
        self,
        base_model: LearnedProjectModel,
        runs: Sequence[Run],
        exp_by_id: Mapping[str, Experiment],
        bundles: Mapping[str, _RunTelemetryBundle],
        run_findings_map: Mapping[str, Sequence[IntegrityFinding]],
    ) -> LearnedProjectModel:
        """Fit empirical project distributions from clean runs with zero hard-physics critical flags."""
        bpt_samples: list[float] = []
        flops_ratios_by_axis: dict[str, list[float]] = {}
        log_m_by_axis: dict[str, list[float]] = {}
        mfu_by_sku: dict[str, list[float]] = {}
        gpu_hr_per_e18_by_sku: dict[str, list[float]] = {}
        verified_runs = 0

        for r in runs:
            if (
                r.status != RunStatus.COMPLETED.value
                or r.hardware_validity_flag != HardwareValidityFlag.CLEAN.value
            ):
                continue
            has_hard_crit = any(
                f.severity == "critical" and f.category in ("physics", "fabrication")
                for f in run_findings_map.get(r.run_id, ())
            )
            if has_hard_crit:
                continue
            verified_runs += 1
            exp = exp_by_id.get(r.experiment_id)
            axis = exp.axis if exp is not None else "unknown"
            sku = (r.hardware_sku or "").strip()

            n_active = int(r.n_active_params or 0)
            realized_tok = int(r.realized_tokens or 0)
            direct = float(r.direct_flops or 0.0)
            if n_active > 0 and realized_tok >= 10_000 and direct > 0.0:
                ratio = direct / (6.0 * float(n_active) * float(realized_tok))
                if 0.1 <= ratio <= 50.0:
                    flops_ratios_by_axis.setdefault(axis, []).append(ratio)

            if r.m_flop is not None:
                mf = float(r.m_flop)
                if math.isfinite(mf) and 0.1 <= mf <= 25.0:
                    log_m_by_axis.setdefault(axis, []).append(math.log(mf))

            wallclock = float(r.wallclock_gpu_hours or 0.0)
            if sku and direct >= 1e14 and wallclock > 0.0:
                gpu_hr_per_e18_by_sku.setdefault(sku, []).append(wallclock / (direct / 1e18))

            b = bundles.get(r.run_id)
            if b is not None and b.step_rows:
                run_bpts: list[float] = []
                run_mfus: list[float] = []
                for sr in b.step_rows:
                    tl = _safe_float(sr.get("train_loss"))
                    tb = _safe_float(sr.get("train_bpb"))
                    if tl is not None and tb is not None and tl > 0.0 and tb > 0.0:
                        bpt = tl / (tb * _LN2)
                        if 0.8 <= bpt <= 16.0:
                            run_bpts.append(bpt)
                    mv = _safe_float(sr.get("mfu"))
                    if mv is not None and 0.01 <= mv <= 1.0:
                        run_mfus.append(mv)
                if run_bpts:
                    bpt_samples.append(float(np.median(np.asarray(run_bpts, dtype=np.float64))))
                if sku and run_mfus:
                    mfu_by_sku.setdefault(sku, []).append(
                        float(np.median(np.asarray(run_mfus, dtype=np.float64)))
                    )

        def _fit_map(src: Mapping[str, list[float]], min_n: int = 4) -> dict[str, DistributionProfile]:
            out: dict[str, DistributionProfile] = {}
            for k, vals in sorted(src.items()):
                prof = fit_distribution(vals, min_samples=min_n)
                if prof is not None:
                    out[k] = prof
            return out

        return base_model.model_copy(
            update={
                "total_scans_learned": base_model.total_scans_learned + 1,
                "verified_runs_fitted": verified_runs,
                "bytes_per_token_profile": fit_distribution(bpt_samples, min_samples=4)
                or base_model.bytes_per_token_profile,
                "flops_ratio_by_axis": _fit_map(flops_ratios_by_axis, min_n=4)
                or base_model.flops_ratio_by_axis,
                "log_m_flop_by_axis": _fit_map(log_m_by_axis, min_n=4)
                or base_model.log_m_flop_by_axis,
                "mfu_by_sku": _fit_map(mfu_by_sku, min_n=4) or base_model.mfu_by_sku,
                "gpu_hr_per_e18_flops_by_sku": _fit_map(gpu_hr_per_e18_by_sku, min_n=4)
                or base_model.gpu_hr_per_e18_flops_by_sku,
            }
        )

    def _evaluate_learned_checks(
        self,
        model: LearnedProjectModel,
        runs: Sequence[Run],
        experiments: Sequence[Experiment],
        exp_by_id: Mapping[str, Experiment],
        bundles: Mapping[str, _RunTelemetryBundle],
    ) -> tuple[dict[str, list[IntegrityFinding]], dict[str, list[IntegrityFinding]]]:
        """Run the 6 adaptive learned checks + auto-mined incident checks + user-taught rules."""
        run_out: dict[str, list[IntegrityFinding]] = {r.run_id: [] for r in runs}
        exp_out: dict[str, list[IntegrityFinding]] = {e.experiment_id: [] for e in experiments}

        def _scale(rule_id: str) -> float:
            cal = model.rule_calibrations.get(rule_id)
            return float(cal.threshold_scale) if cal is not None else 1.0

        incident_repo = IncidentRepository(self._db)

        for r in runs:
            rid = r.run_id
            exp = exp_by_id.get(r.experiment_id)
            sc = exp.short_code if exp is not None else None
            axis = exp.axis if exp is not None else "unknown"
            diff_cats = {c.lower() for c in (exp.diff_categories or [])} if exp is not None else set()
            sku = (r.hardware_sku or "").strip()
            b = bundles.get(rid)

            # L1: Synthetic linearly interpolated loss curve detector
            if b is not None and len(b.step_rows) >= 12:
                losses = [
                    lv for sr in b.step_rows if (lv := _safe_float(sr.get("train_loss"))) is not None
                ]
                is_synth, r2_lin = detect_synthetic_linear_curve(losses)
                if is_synth:
                    run_out[rid].append(
                        _make_finding(
                            rule_id="LEARNED_SYNTHETIC_LINEAR_CURVE",
                            category="fabrication",
                            layer="learned",
                            severity="critical",
                            entity_type="run",
                            entity_id=rid,
                            short_code=sc,
                            title="Training loss curve is mathematically linear (synthetic/interpolated)",
                            summary=(
                                f"Run '{rid}' train_loss over {len(losses)} steps fits a straight line "
                                f"with R^2={r2_lin:.7f} and near-zero step-delta variance — consistent "
                                "with synthetic linspace/mocked telemetry rather than real SGD."
                            ),
                            claimed_value="Real stochastic training curve",
                            observed_value=f"Linear R^2={r2_lin:.7f} over {len(losses)} steps",
                            evidence={"n_steps": len(losses), "linear_r2": r2_lin},
                            remediation="Inspect raw training logs to verify real optimizer step telemetry.",
                        )
                    )

            # L2: Learned tokenizer bytes-per-token BPB drift
            if model.bytes_per_token_profile is not None and b is not None and b.step_rows:
                bpts = [
                    tl / (tb * _LN2)
                    for sr in b.step_rows
                    if (tl := _safe_float(sr.get("train_loss"))) is not None
                    and (tb := _safe_float(sr.get("train_bpb"))) is not None
                    and tl > 0.0
                    and tb > 0.0
                ]
                if len(bpts) >= 3:
                    med_bpt = float(np.median(np.asarray(bpts, dtype=np.float64)))
                    z = robust_z_score(med_bpt, model.bytes_per_token_profile)
                    z_limit = 3.5 * _scale("LEARNED_TOKENIZER_BPB_DRIFT")
                    if abs(z) > z_limit and abs(med_bpt - model.bytes_per_token_profile.median) > 0.5:
                        run_out[rid].append(
                            _make_finding(
                                rule_id="LEARNED_TOKENIZER_BPB_DRIFT",
                                category="learned_baseline",
                                layer="learned",
                                severity="warning",
                                entity_type="run",
                                entity_id=rid,
                                short_code=sc,
                                title="Implied bytes-per-token drifted from learned project tokenizer baseline",
                                summary=(
                                    f"Run '{rid}' implies {med_bpt:.2f} bytes/token (loss/(bpb*ln2)), "
                                    f"which is {z:+.1f} sigma from your project's learned baseline "
                                    f"{model.bytes_per_token_profile.median:.2f} (n={model.bytes_per_token_profile.n_samples})."
                                ),
                                claimed_value=f"{med_bpt:.2f} B/tok",
                                observed_value=f"Project baseline {model.bytes_per_token_profile.median:.2f} B/tok",
                                evidence={
                                    "run_bpt": round(med_bpt, 4),
                                    "baseline_median": model.bytes_per_token_profile.median,
                                    "z_score": round(z, 2),
                                },
                                remediation="Confirm tokenizer bytes-per-token denominator wasn't misconfigured.",
                            )
                        )

            # L3: Learned per-SKU throughput / MFU envelope anomaly (non-kernel runs)
            is_kernel_exp = axis == "kernels" or "kernels" in diff_cats or "systems_distributed" in diff_cats
            if not is_kernel_exp and sku:
                mfu_prof = model.mfu_by_sku.get(sku)
                if mfu_prof is not None and b is not None and b.step_rows:
                    mfus = [
                        mv for sr in b.step_rows
                        if (mv := _safe_float(sr.get("mfu"))) is not None and 0.01 <= mv <= 1.0
                    ]
                    if len(mfus) >= 3:
                        med_mfu = float(np.median(np.asarray(mfus, dtype=np.float64)))
                        z_mfu = robust_z_score(med_mfu, mfu_prof)
                        z_limit = 4.0 * _scale("LEARNED_SKU_THROUGHPUT_ANOMALY")
                        if z_mfu > z_limit and med_mfu > mfu_prof.max_val * 1.15:
                            run_out[rid].append(
                                _make_finding(
                                    rule_id="LEARNED_SKU_THROUGHPUT_ANOMALY",
                                    category="learned_baseline",
                                    layer="learned",
                                    severity="warning",
                                    entity_type="run",
                                    entity_id=rid,
                                    short_code=sc,
                                    title="Non-kernel run exceeds learned MFU envelope for this hardware SKU",
                                    summary=(
                                        f"Run '{rid}' on '{sku}' (axis='{axis}') reports median MFU={med_mfu:.3f}, "
                                        f"{z_mfu:+.1f} sigma above your learned SKU baseline "
                                        f"(median={mfu_prof.median:.3f}, max={mfu_prof.max_val:.3f}, n={mfu_prof.n_samples})."
                                    ),
                                    claimed_value=f"MFU={med_mfu:.3f} on {sku}",
                                    observed_value=f"SKU baseline median={mfu_prof.median:.3f}",
                                    evidence={
                                        "sku": sku,
                                        "run_mfu": round(med_mfu, 4),
                                        "baseline": mfu_prof.model_dump(),
                                        "z_score": round(z_mfu, 2),
                                    },
                                    remediation="Check FLOPs counting formula or confirm an actual kernel optimization.",
                                )
                            )

            # L4: Learned per-axis extraordinary M_FLOP gain outlier ("extraordinary claims need extraordinary proof")
            gain_prof = model.log_m_flop_by_axis.get(axis)
            if (
                gain_prof is not None
                and r.m_flop is not None
                and math.isfinite(float(r.m_flop))
                and float(r.m_flop) > 1.25
            ):
                log_m = math.log(float(r.m_flop))
                z_gain = robust_z_score(log_m, gain_prof)
                z_limit = 3.5 * _scale("LEARNED_EXTRAORDINARY_GAIN_OUTLIER")
                if z_gain > z_limit and float(r.m_flop) > math.exp(gain_prof.p95) * 1.2:
                    run_out[rid].append(
                        _make_finding(
                            rule_id="LEARNED_EXTRAORDINARY_GAIN_OUTLIER",
                            category="learned_baseline",
                            layer="learned",
                            severity="warning",
                            entity_type="run",
                            entity_id=rid,
                            short_code=sc,
                            title="Extraordinary M_FLOP gain outlier relative to project axis history",
                            summary=(
                                f"Run '{rid}' claims M_FLOP={float(r.m_flop):.2f}x on axis '{axis}', "
                                f"a +{z_gain:.1f} sigma outlier vs your project's historical median "
                                f"{math.exp(gain_prof.median):.2f}x (p95={math.exp(gain_prof.p95):.2f}x, n={gain_prof.n_samples})."
                            ),
                            claimed_value=f"M_FLOP={float(r.m_flop):.2f}x",
                            observed_value=f"Axis '{axis}' median={math.exp(gain_prof.median):.2f}x",
                            evidence={
                                "axis": axis,
                                "m_flop": float(r.m_flop),
                                "z_score": round(z_gain, 2),
                                "axis_p95_m_flop": round(math.exp(gain_prof.p95), 3),
                            },
                            remediation="Replicate with a second seed or T2/T3 run and verify zero data leakage.",
                        )
                    )

            # L5: Auto-mined engineering Incident symptom memory match!
            if b is not None and (b.step_rows or b.resource_rows or b.precision_rows):
                live_metrics: dict[str, Any] = {}
                if b.step_rows:
                    mfus = [mv for sr in b.step_rows if (mv := _safe_float(sr.get("mfu"))) is not None]
                    if mfus:
                        live_metrics["mfu"] = float(np.median(np.asarray(mfus, dtype=np.float64)))
                    nf_total = sum(
                        int(sr.get("nan_inf_count") or 0)
                        for sr in b.step_rows
                        if isinstance(sr.get("nan_inf_count"), (int, float))
                    )
                    if nf_total > 0:
                        live_metrics["nan_inf_count"] = nf_total
                if b.precision_rows:
                    sqnrs = [sq for pr in b.precision_rows if (sq := _safe_float(pr.get("sqnr_db"))) is not None]
                    if sqnrs:
                        live_metrics["sqnr_db"] = min(sqnrs)
                if b.resource_rows:
                    sms = [sm for rr in b.resource_rows if (sm := _safe_float(rr.get("gpu_sm_util_pct"))) is not None]
                    if sms:
                        live_metrics["gpu_sm_util_pct"] = float(np.median(np.asarray(sms, dtype=np.float64)))
                if live_metrics:
                    inc_matches = incident_repo.match_live_telemetry_symptoms(
                        live_metrics,
                        hardware_sku=sku or None,
                        limit=3,
                    )
                    for match in inc_matches:
                        if match.match_score >= 0.7:
                            run_out[rid].append(
                                _make_finding(
                                    rule_id="LEARNED_INCIDENT_SIGNATURE_MATCH",
                                    category="learned_baseline",
                                    layer="learned",
                                    severity="warning",
                                    entity_type="run",
                                    entity_id=rid,
                                    short_code=sc,
                                    title=f"Telemetry matches learned incident {match.short_code}: {match.title}",
                                    summary=(
                                        f"Run '{rid}' telemetry ({live_metrics}) matches recorded incident "
                                        f"{match.short_code} (score={match.match_score:.2f}, matched={match.matched_by})."
                                    ),
                                    claimed_value=f"Clean run '{rid}'",
                                    observed_value=f"Matches {match.short_code} ({match.status})",
                                    evidence={
                                        "incident_id": match.incident_id,
                                        "incident_short_code": match.short_code,
                                        "match_score": match.match_score,
                                        "matched_by": match.matched_by,
                                        "resolution_summary": match.resolution_summary,
                                    },
                                    remediation=match.prevention_guard or match.resolution_summary or "Inspect matched incident.",
                                )
                            )

            # L6a: User-taught custom project rules targeting runs
            for rule in model.custom_rules:
                if not rule.enabled or rule.target != "run":
                    continue
                if rule.when_axis and axis != rule.when_axis:
                    continue
                if rule.when_tier and r.tier != rule.when_tier:
                    continue
                if rule.when_verdict and (exp is None or exp.verdict != rule.when_verdict):
                    continue
                actual = getattr(r, rule.field_name, None)
                if actual is None:
                    continue
                if not evaluate_custom_rule_predicate(actual, rule.operator, rule.threshold_value):
                    run_out[rid].append(
                        _make_finding(
                            rule_id=f"CUSTOM_{rule.rule_id}",
                            category="custom_rule",
                            layer="learned",
                            severity=rule.severity,
                            entity_type="run",
                            entity_id=rid,
                            short_code=sc,
                            title=rule.title,
                            summary=(
                                f"Run '{rid}' violated custom project invariant '{rule.rule_id}': "
                                f"expected {rule.field_name} {rule.operator} {rule.threshold_value!r}, "
                                f"observed {actual!r}."
                            ),
                            claimed_value=f"{rule.field_name}={actual!r}",
                            observed_value=f"Expected {rule.operator} {rule.threshold_value!r}",
                            evidence={
                                "custom_rule_id": rule.rule_id,
                                "field_name": rule.field_name,
                                "actual": actual,
                                "operator": rule.operator,
                                "threshold": rule.threshold_value,
                            },
                            remediation=rule.rationale or "Verify compliance with this project-specific invariant.",
                        )
                    )

        # L6b: User-taught custom project rules targeting experiments
        for e in experiments:
            for rule in model.custom_rules:
                if not rule.enabled or rule.target != "experiment":
                    continue
                if rule.when_axis and e.axis != rule.when_axis:
                    continue
                if rule.when_verdict and e.verdict != rule.when_verdict:
                    continue
                actual = getattr(e, rule.field_name, None)
                if actual is None:
                    continue
                if not evaluate_custom_rule_predicate(actual, rule.operator, rule.threshold_value):
                    exp_out[e.experiment_id].append(
                        _make_finding(
                            rule_id=f"CUSTOM_{rule.rule_id}",
                            category="custom_rule",
                            layer="learned",
                            severity=rule.severity,
                            entity_type="experiment",
                            entity_id=e.experiment_id,
                            short_code=e.short_code,
                            title=rule.title,
                            summary=(
                                f"Experiment '{e.short_code}' violated custom project invariant '{rule.rule_id}': "
                                f"expected {rule.field_name} {rule.operator} {rule.threshold_value!r}, "
                                f"observed {actual!r}."
                            ),
                            claimed_value=f"{rule.field_name}={actual!r}",
                            observed_value=f"Expected {rule.operator} {rule.threshold_value!r}",
                            evidence={
                                "custom_rule_id": rule.rule_id,
                                "field_name": rule.field_name,
                                "actual": actual,
                                "operator": rule.operator,
                                "threshold": rule.threshold_value,
                            },
                            remediation=rule.rationale or "Verify compliance with this project-specific invariant.",
                        )
                    )

        return run_out, exp_out

    def _apply_calibration_and_dismissals(
        self,
        findings: Sequence[IntegrityFinding],
        model: LearnedProjectModel,
    ) -> list[IntegrityFinding]:
        out: list[IntegrityFinding] = []
        for f in findings:
            cal = model.rule_calibrations.get(f.rule_id)
            prec = cal.precision if cal is not None else 0.75
            dismissed_as = model.dismissed_finding_ids.get(f.finding_id)
            out.append(f.model_copy(update={"rule_precision": prec, "dismissed_as": dismissed_as}))
        return out

    def audit_archive(
        self,
        *,
        include_info: bool = False,
        include_dismissed: bool = False,
        persist_alerts: bool = False,
        learn: bool = True,
        limit_findings: int = 500,
        log_events: bool = True,
        event_source: str = "archive_audit",
    ) -> ArchiveIntegrityReport:
        """Run a full deterministic static + dynamic + adaptive-learned audit across the archive."""
        with self._db.session() as sess:
            experiments = list(
                sess.execute(
                    sa.select(Experiment).order_by(Experiment.created_at.desc())
                ).scalars()
            )
            runs = list(
                sess.execute(sa.select(Run).order_by(Run.created_at.desc())).scalars()
            )
            reviews = list(sess.execute(sa.select(AgentReview)).scalars())
            error_events = list(sess.execute(sa.select(ErrorEvent)).scalars())
            fingerprints = list(sess.execute(sa.select(EnvFingerprint)).scalars())
            suite_kinds = {suite.eval_suite_id: suite.suite_kind
                           for suite in sess.execute(sa.select(EvalSuite)).scalars()}
            all_anchors = list(
                sess.execute(
                    sa.select(FrontierAnchor).order_by(FrontierAnchor.promoted_at.desc())
                ).scalars()
            )
            active_anchor = next((a for a in all_anchors if a.is_active), None)

        fp_by_hash = {fp.fingerprint_hash: fp for fp in fingerprints}
        anchors_by_id = {a.anchor_id: a for a in all_anchors}
        runs_by_id = {r.run_id: r for r in runs}

        exp_by_id = {e.experiment_id: e for e in experiments}
        runs_by_exp: dict[str, list[Run]] = {}
        run_to_short_code: dict[str, str | None] = {}
        for r in runs:
            runs_by_exp.setdefault(r.experiment_id, []).append(r)
            e = exp_by_id.get(r.experiment_id)
            run_to_short_code[r.run_id] = e.short_code if e is not None else None

        reviews_by_run: dict[str, list[AgentReview]] = {}
        for rev in reviews:
            if rev.run_id:
                reviews_by_run.setdefault(rev.run_id, []).append(rev)

        errors_by_run: dict[str, list[ErrorEvent]] = {}
        for ev in error_events:
            if ev.run_id:
                errors_by_run.setdefault(ev.run_id, []).append(ev)

        anchor_run = (
            next((r for r in runs if r.run_id == active_anchor.promoted_from_run_id), None)
            if active_anchor is not None and active_anchor.promoted_from_run_id
            else None
        )
        completed_clean_runs = [
            r
            for r in runs
            if r.status == RunStatus.COMPLETED.value
            and r.hardware_validity_flag == HardwareValidityFlag.CLEAN.value
        ]

        bundles = self._load_telemetry_bundles(list(runs_by_id))

        def observed_harness(fp_hash: str | None) -> str | None:
            fp = fp_by_hash.get(fp_hash) if fp_hash else None
            if fp is None or inferred_environment(fp) or not fp.eval_harness_sha:
                return None
            return fp.eval_harness_sha.strip()

        run_findings_map: dict[str, list[IntegrityFinding]] = {r.run_id: [] for r in runs}
        exp_findings_map: dict[str, list[IntegrityFinding]] = {e.experiment_id: [] for e in experiments}

        lineage_by_run: dict[str, RunLineageAssessment] = {
            r.run_id: assess_run_lineage(r, exp_by_id.get(r.experiment_id), runs_by_id)
            for r in runs
        }

        # Pass 1: Core static & dynamic linter rules
        for r in runs:
            # Resolve the exact FrontierAnchor active when this run was evaluated
            run_anchor: FrontierAnchor | None = None
            ref_dt = r.ended_at or r.created_at
            if r.compared_anchor_id and r.compared_anchor_id in anchors_by_id:
                run_anchor = anchors_by_id[r.compared_anchor_id]
            elif ref_dt is not None:
                r_ref_utc = _ensure_utc(ref_dt)
                for cand in all_anchors:
                    if cand.promoted_at is not None and (
                        _ensure_utc(cand.promoted_at) <= r_ref_utc
                        or (len(all_anchors) == 1 and abs((_ensure_utc(cand.promoted_at) - r_ref_utc).total_seconds()) <= 60.0)
                    ):
                        run_anchor = cand
                        break
            if run_anchor is None and active_anchor is not None and (
                r.run_id == active_anchor.promoted_from_run_id
            ):
                run_anchor = active_anchor

            run_anchor_frontier = _frontier_from_anchor(run_anchor)
            run_anchor_ref_run = (
                runs_by_id.get(run_anchor.promoted_from_run_id)
                if run_anchor is not None and run_anchor.promoted_from_run_id
                else anchor_run
            )

            r_findings = self._audit_single_run(
                r,
                exp_by_id.get(r.experiment_id),
                bundle=bundles.get(r.run_id),
                suite_kinds=suite_kinds,
                active_anchor=run_anchor,
                anchor_frontier=run_anchor_frontier,
                anchor_run=run_anchor_ref_run,
                reviews=reviews_by_run.get(r.run_id, ()),
                all_completed_clean_runs=completed_clean_runs,
                run_harness_sha=observed_harness(r.fingerprint_hash),
                anchor_harness_sha=observed_harness(run_anchor.fingerprint_hash) if run_anchor else None,
                lineage_by_run=lineage_by_run,
            )
            run_findings_map[r.run_id].extend(r_findings)

        for df in self._detect_duplicate_loss_curves(bundles, run_to_short_code):
            run_findings_map.setdefault(df.entity_id, []).append(df)

        for e in experiments:
            linked = runs_by_exp.get(e.experiment_id, [])
            exp_errors: list[ErrorEvent] = []
            for r in linked:
                exp_errors.extend(errors_by_run.get(r.run_id, ()))
            e_findings = self._audit_single_experiment(
                e,
                linked,
                bundles=bundles,
                error_events=exp_errors,
            )
            exp_findings_map[e.experiment_id].extend(e_findings)

        # Pass 2: Adaptive Learning Engine (fit project baselines + evaluate learned/incident/custom checks)
        learned_model = self._learner_store.load()
        if learn and runs:
            learned_model = self._fit_empirical_project_model(
                learned_model, runs, exp_by_id, bundles, run_findings_map
            )
            learned_model = self._learner_store.save(learned_model)

        learned_run_f, learned_exp_f = self._evaluate_learned_checks(
            learned_model, runs, experiments, exp_by_id, bundles
        )
        for rid, items in learned_run_f.items():
            run_findings_map.setdefault(rid, []).extend(items)
        for eid, items in learned_exp_f.items():
            exp_findings_map.setdefault(eid, []).extend(items)

        # Pass 3: Apply Bayesian precision weights & entity dismissals
        all_findings: list[IntegrityFinding] = []
        for rid in list(run_findings_map):
            calibrated = self._apply_calibration_and_dismissals(run_findings_map[rid], learned_model)
            run_findings_map[rid] = calibrated
            all_findings.extend(calibrated)
        for eid in list(exp_findings_map):
            calibrated = self._apply_calibration_and_dismissals(exp_findings_map[eid], learned_model)
            exp_findings_map[eid] = calibrated
            all_findings.extend(calibrated)

        active_all = [f for f in all_findings if f.dismissed_as is None]
        dismissed_count = len(all_findings) - len(active_all)
        persisted_ids = self._persist_critical_alerts(active_all) if persist_alerts else []

        if log_events:
            now_iso = datetime.now(UTC).isoformat()
            events_to_log: list[IntegrityAuditEvent] = []
            for f in all_findings:
                axis_val: str | None = None
                if f.entity_type == "experiment":
                    exp_obj = exp_by_id.get(f.entity_id)
                    axis_val = exp_obj.axis if exp_obj is not None else None
                elif f.entity_type == "run":
                    run_obj = runs_by_id.get(f.entity_id)
                    if run_obj is not None:
                        exp_obj = exp_by_id.get(run_obj.experiment_id)
                        axis_val = exp_obj.axis if exp_obj is not None else None
                events_to_log.append(
                    IntegrityAuditEvent(
                        event_id=compute_finding_event_id(
                            finding_id=f.finding_id,
                            rule_id=f.rule_id,
                            severity=f.severity,
                            entity_type=f.entity_type,
                            entity_id=f.entity_id,
                            claimed_value=f.claimed_value,
                            observed_value=f.observed_value,
                            dismissed_as=f.dismissed_as,
                        ),
                        event_kind="finding",
                        ts=now_iso,
                        source=event_source,
                        finding_id=f.finding_id,
                        rule_id=f.rule_id,
                        category=f.category,
                        layer=f.layer,
                        severity=f.severity,
                        entity_type=f.entity_type,
                        entity_id=f.entity_id,
                        short_code=f.short_code,
                        axis=axis_val,
                        title=f.title,
                        summary=f.summary,
                        claimed_value=f.claimed_value,
                        observed_value=f.observed_value,
                        remediation=f.remediation,
                        rule_precision=f.rule_precision,
                        dismissed_as=f.dismissed_as,
                        evidence=dict(f.evidence),
                    )
                )
            for run in runs:
                bundle = bundles.get(run.run_id)
                if bundle is None or run.status not in {"completed", "failed", "pruned"}:
                    continue
                if not any(bundle.evidence.rows_by_table.values()):
                    continue
                exp = exp_by_id.get(run.experiment_id)
                snapshot = {
                    "run_id": run.run_id, "status": run.status,
                    **run_provenance(run, exp, fp_by_hash.get(run.fingerprint_hash)),
                    "telemetry": bundle.evidence.model_dump(mode="json"),
                }
                digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
                events_to_log.append(IntegrityAuditEvent(
                    event_id=f"iev_snapshot_{digest[:24]}", event_kind="telemetry_snapshot",
                    ts=now_iso, source=event_source, rule_id="TELEM_RUN_SNAPSHOT",
                    category="telemetry_consistency", layer="dynamic", entity_type="run",
                    entity_id=run.run_id, short_code=exp.short_code if exp else None,
                    axis=exp.axis if exp else None, title="Observed telemetry coverage",
                    summary=" ".join(bundle.evidence.next_actions()), evidence=snapshot,
                ))
            self._event_logger.record_events(events_to_log)

        def _filter_findings(items: Sequence[IntegrityFinding]) -> list[IntegrityFinding]:
            filtered = [
                f
                for f in items
                if (include_info or f.severity != "info")
                and (include_dismissed or f.dismissed_as is None)
            ]
            return sorted(filtered, key=lambda f: (_severity_rank(f.severity), f.rule_id, f.entity_id))

        run_summaries: dict[str, EntityIntegritySummary] = {}
        for r in runs:
            rf = _filter_findings(run_findings_map[r.run_id])
            st, sc, c_cnt, w_cnt, i_cnt = _compute_trust(run_findings_map[r.run_id])
            run_summaries[r.run_id] = EntityIntegritySummary(
                entity_type="run",
                entity_id=r.run_id,
                short_code=run_to_short_code.get(r.run_id),
                label=r.run_id,
                trust_status=st,
                trust_score=sc,
                critical_count=c_cnt,
                warning_count=w_cnt,
                info_count=i_cnt,
                findings=rf,
                telemetry_evidence=bundles[r.run_id].evidence if r.run_id in bundles else None,
            )

        experiment_summaries: dict[str, EntityIntegritySummary] = {}
        for e in experiments:
            combined_e = list(exp_findings_map[e.experiment_id])
            for r in runs_by_exp.get(e.experiment_id, []):
                combined_e.extend(run_findings_map[r.run_id])
            st, sc, c_cnt, w_cnt, i_cnt = _compute_trust(combined_e)
            experiment_summaries[e.experiment_id] = EntityIntegritySummary(
                entity_type="experiment",
                entity_id=e.experiment_id,
                short_code=e.short_code,
                label=f"{e.short_code}: {e.title}",
                trust_status=st,
                trust_score=sc,
                critical_count=c_cnt,
                warning_count=w_cnt,
                info_count=i_cnt,
                findings=_filter_findings(combined_e),
            )

        # Pass 4: Operator / Agent Reliability Ledger grouped by created_by / source_origin
        actor_buckets: dict[str, dict[str, Any]] = {}
        for e in experiments:
            actor = (e.created_by or e.source_origin or "unknown").strip() or "unknown"
            slot = actor_buckets.setdefault(
                actor,
                {
                    "exp": 0,
                    "runs": 0,
                    "ver": 0,
                    "flg": 0,
                    "sus": 0,
                    "crit": 0,
                    "warn": 0,
                    "scores": [],
                },
            )
            esum = experiment_summaries[e.experiment_id]
            slot["exp"] += 1
            slot["runs"] += len(runs_by_exp.get(e.experiment_id, ()))
            slot["scores"].append(esum.trust_score)
            slot["crit"] += esum.critical_count
            slot["warn"] += esum.warning_count
            if esum.trust_status == "verified":
                slot["ver"] += 1
            elif esum.trust_status == "flagged":
                slot["flg"] += 1
            else:
                slot["sus"] += 1

        operator_reliability = [
            OperatorReliabilityItem(
                actor=actor,
                experiments_count=slot["exp"],
                runs_count=slot["runs"],
                verified_entities=slot["ver"],
                flagged_entities=slot["flg"],
                suspect_entities=slot["sus"],
                critical_findings=slot["crit"],
                warning_findings=slot["warn"],
                mean_trust_score=round(sum(slot["scores"]) / len(slot["scores"]), 1),
            )
            for actor, slot in sorted(actor_buckets.items())
            if slot["scores"]
        ]

        visible_findings = _filter_findings(all_findings)
        counts_by_rule: dict[str, int] = {}
        counts_by_category: dict[str, int] = {}
        counts_by_layer: dict[str, int] = {"static": 0, "dynamic": 0, "learned": 0}
        for f in visible_findings:
            counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1
            counts_by_category[f.category] = counts_by_category.get(f.category, 0) + 1
            counts_by_layer[f.layer] = counts_by_layer.get(f.layer, 0) + 1

        all_entity_summaries = [*run_summaries.values(), *experiment_summaries.values()]
        overall_score = (
            round(
                sum(s.trust_score for s in all_entity_summaries) / len(all_entity_summaries),
                1,
            )
            if all_entity_summaries
            else 100.0
        )

        return ArchiveIntegrityReport(
            generated_at=datetime.now(UTC).isoformat(),
            overall_trust_score=overall_score,
            total_experiments_audited=len(experiments),
            total_runs_audited=len(runs),
            verified_count=sum(1 for s in all_entity_summaries if s.trust_status == "verified"),
            flagged_count=sum(1 for s in all_entity_summaries if s.trust_status == "flagged"),
            suspect_count=sum(1 for s in all_entity_summaries if s.trust_status == "suspect"),
            critical_count=sum(1 for f in active_all if f.severity == "critical"),
            warning_count=sum(1 for f in active_all if f.severity == "warning"),
            info_count=sum(1 for f in active_all if f.severity == "info"),
            dismissed_count=dismissed_count,
            counts_by_rule=counts_by_rule,
            counts_by_category=counts_by_category,
            counts_by_layer=counts_by_layer,
            persisted_alert_ids=persisted_ids,
            findings=visible_findings[: max(0, limit_findings)],
            run_summaries=run_summaries,
            experiment_summaries=experiment_summaries,
            operator_reliability=operator_reliability,
            learned_model=learned_model,
        )

    def audit_run(
        self,
        run_id: str,
        *,
        include_info: bool = True,
        learn: bool = False,
        log_events: bool = True,
        event_source: str = "run_audit",
    ) -> EntityIntegritySummary:
        """Audit a single run with all static, dynamic, and learned integrity checks."""
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
        report = self.audit_archive(
            include_info=include_info,
            persist_alerts=False,
            learn=learn,
            log_events=log_events,
            event_source=event_source,
        )
        return report.run_summaries[run_id]

    def audit_experiment(
        self,
        experiment_id_or_code: str,
        *,
        include_info: bool = True,
        learn: bool = False,
        log_events: bool = True,
        event_source: str = "experiment_audit",
    ) -> EntityIntegritySummary:
        """Audit a single experiment (by UUID or short_code like `EXP-0017`) plus its linked runs."""
        cleaned = experiment_id_or_code.strip()
        is_uuid = False
        try:
            canonical_uuid = str(uuid.UUID(cleaned))
            is_uuid = True
        except ValueError:
            canonical_uuid = ""

        with self._db.session() as sess:
            if is_uuid:
                exp = sess.get(Experiment, canonical_uuid)
            else:
                exp = sess.execute(
                    sa.select(Experiment).where(Experiment.short_code == cleaned)
                ).scalars().first()
            if exp is None:
                raise LookupError(f"Experiment '{experiment_id_or_code}' not found.")
            target_id = exp.experiment_id
        report = self.audit_archive(
            include_info=include_info,
            persist_alerts=False,
            learn=learn,
            log_events=log_events,
            event_source=event_source,
        )
        return report.experiment_summaries[target_id]


__all__ = [
    "AdaptiveIntegrityStore",
    "ArchiveIntegrityReport",
    "CustomIntegrityRule",
    "DistributionProfile",
    "EntityIntegritySummary",
    "FeedbackRecord",
    "FeedbackVerdict",
    "IntegrityAuditor",
    "IntegrityCategory",
    "IntegrityFinding",
    "IntegrityLayer",
    "IntegritySeverity",
    "LearnedProjectModel",
    "OperatorReliabilityItem",
    "TrustStatus",
]
