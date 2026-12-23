"""Engineering Incident & Error Event Knowledge Base Repository."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from reishi.common.enums import IncidentCategory, IncidentStatus
from reishi.common.provenance import compute_error_fingerprint
from reishi.storage.database import DatabaseManager
from reishi.storage.embeddings import (
    Embedder,
    LocalSemanticEmbedder,
    cosine_similarity,
)
from reishi.storage.models import ErrorEvent, Incident

ErrorPhase = Literal[
    "dev_local",
    "preflight",
    "kernel_bench",
    "training",
    "eval",
    "data_pipeline",
    "sync_infra",
    "notebook",
]
IncidentSeverity = Literal["low", "medium", "high", "critical"]

_SHORT_CODE_INC_RE = re.compile(r"^INC-(\d+)$")
_RULE_OP_RE = re.compile(r"^(>=|<=|==|!=|>|<)\s*(.+)$")
_AUTO_LINK_SEMANTIC_THRESHOLD = 0.85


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


def _enum_value(value: IncidentCategory | IncidentStatus | str) -> str:
    return str(value.value) if hasattr(value, "value") else str(value)


def _next_incident_short_code(session: Session) -> str:
    existing_codes = session.execute(
        sa.select(Incident.short_code).where(Incident.short_code.like("INC-%"))
    ).scalars()
    max_seq = 0
    for code in existing_codes:
        match = _SHORT_CODE_INC_RE.match(code)
        if match is not None:
            num = int(match.group(1))
            if num > max_seq:
                max_seq = num
    return f"INC-{max_seq + 1:04d}"


def _incident_symptom_text(
    *,
    title: str,
    symptoms_summary: str,
    exception_type: str | None = None,
    affected_components: Sequence[str] = (),
    investigation_notes: str | None = None,
    root_cause: str | None = None,
    resolution_summary: str | None = None,
) -> str:
    parts = [title.strip(), symptoms_summary.strip()]
    if exception_type:
        parts.append(exception_type.strip())
    if affected_components:
        parts.append(" ".join(c.strip() for c in affected_components if c.strip()))
    if investigation_notes:
        parts.append(investigation_notes.strip())
    if root_cause:
        parts.append(root_cause.strip())
    if resolution_summary:
        parts.append(resolution_summary.strip())
    return "\n".join(part for part in parts if part)


def _safe_regex_search(pattern: str | None, text: str) -> bool:
    if not pattern or not text:
        return False
    try:
        return re.search(pattern, text, flags=re.IGNORECASE) is not None
    except re.error:
        return False


def _component_tokens(component: str) -> set[str]:
    norm = component.strip().lower().strip("/\\")
    if not norm:
        return set()
    segments = [seg for seg in re.split(r"[/\\]+", norm) if seg]
    return {norm, *segments}


def _component_overlap_ratio(
    query_components: Sequence[str], incident_components: Sequence[str]
) -> float:
    cleaned_query = [c.strip().lower().strip("/\\") for c in query_components if c.strip()]
    if not cleaned_query or not incident_components:
        return 0.0
    inc_exact = {c.strip().lower().strip("/\\") for c in incident_components if c.strip()}
    inc_tokens: set[str] = set()
    for comp in incident_components:
        inc_tokens.update(_component_tokens(comp))

    hits = 0
    for q in cleaned_query:
        if q in inc_exact or q in inc_tokens or any(q in comp for comp in inc_exact):
            hits += 1
    return hits / len(cleaned_query)


def _parse_bool(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def _compare_values(actual: float | int | bool, op: str, raw_target: Any) -> bool:
    if isinstance(actual, bool):
        if isinstance(raw_target, bool):
            target_bool = raw_target
        elif isinstance(raw_target, str):
            parsed = _parse_bool(raw_target)
            if parsed is None:
                return False
            target_bool = parsed
        else:
            return False
        if op == "==":
            return actual is target_bool
        if op == "!=":
            return actual is not target_bool
        return False

    if isinstance(raw_target, bool):
        return False
    try:
        target_num = float(raw_target)
    except (TypeError, ValueError):
        return False
    actual_num = float(actual)
    if not (math.isfinite(actual_num) and math.isfinite(target_num)):
        return False

    if op == ">":
        return actual_num > target_num
    if op == ">=":
        return actual_num >= target_num
    if op == "<":
        return actual_num < target_num
    if op == "<=":
        return actual_num <= target_num
    if op == "==":
        return actual_num == target_num
    if op == "!=":
        return actual_num != target_num
    return False


def _evaluate_metric_rule(actual: float | int | bool, rule: Any) -> bool:
    if isinstance(rule, str):
        stripped = rule.strip()
        if not stripped:
            return False
        match = _RULE_OP_RE.match(stripped)
        if match is not None:
            return _compare_values(actual, match.group(1), match.group(2))
        return _compare_values(actual, "==", stripped)

    if isinstance(rule, bool):
        return _compare_values(actual, "==", rule)

    if isinstance(rule, (int, float)):
        return _compare_values(actual, "==", rule)

    if isinstance(rule, Mapping):
        op_map = {
            "gt": ">",
            "gte": ">=",
            "min": ">=",
            "lt": "<",
            "lte": "<=",
            "max": "<=",
            "eq": "==",
            "ne": "!=",
        }
        if not rule:
            return False
        for key, target in rule.items():
            op = op_map.get(str(key).strip().lower())
            if op is None or not _compare_values(actual, op, target):
                return False
        return True

    return False


# ---------------------------------------------------------------------------
# Strict Pydantic DTOs
# ---------------------------------------------------------------------------


class ErrorEventCreate(BaseModel):
    """Input payload for logging a raw error event in `reishi.error_events`."""

    model_config = ConfigDict(extra="forbid")

    phase: ErrorPhase
    error_type: str = Field(min_length=1)
    error_message: str = Field(min_length=1)
    stack_trace: str | None = None
    run_id: str | None = None
    experiment_id: str | None = None
    hardware_sku: str | None = None
    git_sha: str | None = None
    context_metrics_json: dict[str, Any] = Field(default_factory=dict)
    raw_log_uri: str | None = None
    auto_link_incident: bool = True


class IncidentUpsert(BaseModel):
    """Input payload for creating or updating an engineering incident in `reishi.incidents`."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    category: IncidentCategory
    symptoms_summary: str = Field(min_length=1)
    severity: IncidentSeverity = "medium"
    status: IncidentStatus = IncidentStatus.OPEN
    short_code: str | None = None
    symptom_metrics_json: dict[str, Any] = Field(default_factory=dict)
    exception_type: str | None = None
    error_signature_regex: str | None = None
    hardware_skus: list[str] = Field(default_factory=list)
    framework_backends: list[str] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)
    first_seen_git_sha: str | None = None
    investigation_notes: str | None = None
    discovered_by: str = "operator"


class IncidentResolution(BaseModel):
    """Resolution details persisted on a fixed/mitigated `Incident`."""

    model_config = ConfigDict(extra="forbid")

    root_cause: str = Field(min_length=1)
    resolution_summary: str = Field(min_length=1)
    fixed_in_git_sha: str | None = None
    fix_patch_uri: str | None = None
    verified_impact_json: dict[str, Any] = Field(default_factory=dict)
    prevention_guard: str | None = None
    resolved_by: str = "operator"
    status: IncidentStatus = IncidentStatus.RESOLVED


class IncidentMatch(BaseModel):
    """Scored incident match returned by `search_incidents` or live symptom matching."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    short_code: str
    title: str
    category: str
    severity: str
    status: str
    match_score: float
    matched_by: list[str] = Field(default_factory=list)
    symptoms_summary: str
    root_cause: str | None = None
    resolution_summary: str | None = None
    verified_impact_json: dict[str, Any] = Field(default_factory=dict)
    prevention_guard: str | None = None
    occurrence_count: int
    fixed_in_git_sha: str | None = None


# ---------------------------------------------------------------------------
# Repository Implementation
# ---------------------------------------------------------------------------


class IncidentRepository:
    """Repository for error-event deduplication, incident lifecycle, and symptom matching."""

    def __init__(self, db: DatabaseManager, embedder: Embedder | None = None) -> None:
        self._db = db
        self._embedder: Embedder = (
            embedder if embedder is not None else LocalSemanticEmbedder(dim=1536)
        )

    def _lookup_incident(
        self, session: Session, incident_id_or_short_code: str
    ) -> Incident | None:
        if _is_valid_uuid(incident_id_or_short_code):
            canonical = str(uuid.UUID(incident_id_or_short_code))
            found = session.get(Incident, canonical)
            if found is not None:
                return found
        return session.execute(
            sa.select(Incident).where(Incident.short_code == incident_id_or_short_code)
        ).scalar_one_or_none()

    def _find_matching_incident(
        self, session: Session, *, fingerprint: str, data: ErrorEventCreate
    ) -> Incident | None:
        # 1. Exact prior error_fingerprint already linked to an incident.
        prior_event = session.execute(
            sa.select(ErrorEvent)
            .where(
                ErrorEvent.error_fingerprint == fingerprint,
                ErrorEvent.incident_id.is_not(None),
            )
            .order_by(ErrorEvent.occurred_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        if prior_event is not None and prior_event.incident_id is not None:
            linked = session.get(Incident, prior_event.incident_id)
            if linked is not None:
                return linked

        # 2. Check existing incidents by regex signature or high semantic similarity.
        incidents = list(session.execute(sa.select(Incident)).scalars())
        if not incidents:
            return None

        full_text = f"{data.error_type}: {data.error_message}\n{data.stack_trace or ''}"
        for inc in incidents:
            if _safe_regex_search(inc.error_signature_regex, full_text):
                return inc

        err_emb = self._embedder.embed(f"{data.error_type} {data.error_message}")
        best_inc: Incident | None = None
        best_sim = _AUTO_LINK_SEMANTIC_THRESHOLD
        for inc in incidents:
            inc_emb = inc.symptom_embedding
            if inc_emb is None or len(inc_emb) != len(err_emb):
                inc_emb = self._embedder.embed(
                    _incident_symptom_text(
                        title=inc.title,
                        symptoms_summary=inc.symptoms_summary,
                        exception_type=inc.exception_type,
                        affected_components=inc.affected_components,
                        investigation_notes=inc.investigation_notes,
                        root_cause=inc.root_cause,
                        resolution_summary=inc.resolution_summary,
                    )
                )
            sim = cosine_similarity(err_emb, inc_emb)
            if sim >= best_sim:
                best_sim = sim
                best_inc = inc
        return best_inc

    def _to_match(
        self, incident: Incident, *, match_score: float, matched_by: list[str]
    ) -> IncidentMatch:
        return IncidentMatch(
            incident_id=incident.incident_id,
            short_code=incident.short_code,
            title=incident.title,
            category=incident.category,
            severity=incident.severity,
            status=incident.status,
            match_score=match_score,
            matched_by=matched_by,
            symptoms_summary=incident.symptoms_summary,
            root_cause=incident.root_cause,
            resolution_summary=incident.resolution_summary,
            verified_impact_json=dict(incident.verified_impact_json),
            prevention_guard=incident.prevention_guard,
            occurrence_count=incident.occurrence_count,
            fixed_in_git_sha=incident.fixed_in_git_sha,
        )

    def log_error_event(self, data: ErrorEventCreate) -> tuple[ErrorEvent, Incident | None]:
        """Log an error event, auto-fingerprinting and linking to any matching incident."""
        fingerprint = compute_error_fingerprint(
            data.error_type, data.error_message, data.stack_trace
        )
        now = _utc_now()
        with self._db.session() as session:
            matched_incident: Incident | None = None
            if data.auto_link_incident:
                matched_incident = self._find_matching_incident(
                    session, fingerprint=fingerprint, data=data
                )
                if matched_incident is not None:
                    matched_incident.occurrence_count += 1
                    matched_incident.last_seen_at = now
                    if (
                        matched_incident.status == IncidentStatus.RESOLVED.value
                        and matched_incident.fixed_in_git_sha is not None
                        and data.git_sha is not None
                        and data.git_sha != matched_incident.fixed_in_git_sha
                    ):
                        matched_incident.status = IncidentStatus.REGRESSED.value

            event = ErrorEvent(
                incident_id=matched_incident.incident_id if matched_incident is not None else None,
                run_id=data.run_id,
                experiment_id=data.experiment_id,
                phase=data.phase,
                error_type=data.error_type,
                error_fingerprint=fingerprint,
                error_message=data.error_message,
                stack_trace=data.stack_trace,
                hardware_sku=data.hardware_sku,
                git_sha=data.git_sha,
                context_metrics_json=dict(data.context_metrics_json),
                raw_log_uri=data.raw_log_uri,
                occurred_at=now,
            )
            session.add(event)
            session.flush()
            session.refresh(event)
            if matched_incident is not None:
                session.refresh(matched_incident)
            return event, matched_incident

    def upsert_incident(self, data: IncidentUpsert) -> Incident:
        """Create a new incident (auto-assigning `INC-XXXX`) or update an existing one by `short_code`."""
        now = _utc_now()
        with self._db.session() as session:
            existing: Incident | None = None
            cleaned_code = (
                data.short_code.strip()
                if data.short_code is not None and data.short_code.strip()
                else None
            )
            if cleaned_code is not None:
                existing = session.execute(
                    sa.select(Incident).where(Incident.short_code == cleaned_code)
                ).scalar_one_or_none()

            if existing is None:
                short_code = (
                    cleaned_code if cleaned_code is not None else _next_incident_short_code(session)
                )
                embedding = self._embedder.embed(
                    _incident_symptom_text(
                        title=data.title,
                        symptoms_summary=data.symptoms_summary,
                        exception_type=data.exception_type,
                        affected_components=data.affected_components,
                        investigation_notes=data.investigation_notes,
                    )
                )
                incident = Incident(
                    short_code=short_code,
                    title=data.title,
                    category=data.category.value,
                    severity=data.severity,
                    status=data.status.value,
                    symptoms_summary=data.symptoms_summary,
                    symptom_metrics_json=dict(data.symptom_metrics_json),
                    exception_type=data.exception_type,
                    error_signature_regex=data.error_signature_regex,
                    hardware_skus=list(data.hardware_skus),
                    framework_backends=list(data.framework_backends),
                    affected_components=list(data.affected_components),
                    first_seen_git_sha=data.first_seen_git_sha,
                    investigation_notes=data.investigation_notes,
                    symptom_embedding=embedding,
                    discovered_by=data.discovered_by,
                    first_seen_at=now,
                    last_seen_at=now,
                )
                session.add(incident)
                session.flush()
                session.refresh(incident)
                return incident

            existing.title = data.title
            existing.category = data.category.value
            existing.severity = data.severity
            existing.status = data.status.value
            existing.symptoms_summary = data.symptoms_summary
            existing.symptom_metrics_json = dict(data.symptom_metrics_json)
            existing.exception_type = data.exception_type
            existing.error_signature_regex = data.error_signature_regex
            existing.hardware_skus = list(data.hardware_skus)
            existing.framework_backends = list(data.framework_backends)
            existing.affected_components = list(data.affected_components)
            if data.first_seen_git_sha is not None:
                existing.first_seen_git_sha = data.first_seen_git_sha
            existing.investigation_notes = data.investigation_notes
            existing.discovered_by = data.discovered_by
            existing.last_seen_at = now
            existing.symptom_embedding = self._embedder.embed(
                _incident_symptom_text(
                    title=existing.title,
                    symptoms_summary=existing.symptoms_summary,
                    exception_type=existing.exception_type,
                    affected_components=existing.affected_components,
                    investigation_notes=existing.investigation_notes,
                    root_cause=existing.root_cause,
                    resolution_summary=existing.resolution_summary,
                )
            )
            session.flush()
            session.refresh(existing)
            return existing

    def get_incident(self, incident_id_or_short_code: str) -> Incident | None:
        """Fetch an incident by canonical UUID `incident_id` or `short_code`."""
        with self._db.session() as session:
            return self._lookup_incident(session, incident_id_or_short_code)

    def resolve_incident(
        self, incident_id_or_short_code: str, resolution: IncidentResolution
    ) -> Incident:
        """Persist root cause, verified impact, prevention guard, and refreshed embedding."""
        now = _utc_now()
        with self._db.session() as session:
            incident = self._lookup_incident(session, incident_id_or_short_code)
            if incident is None:
                raise LookupError(f"Incident '{incident_id_or_short_code}' not found.")

            incident.root_cause = resolution.root_cause
            incident.resolution_summary = resolution.resolution_summary
            incident.fixed_in_git_sha = resolution.fixed_in_git_sha
            incident.fix_patch_uri = resolution.fix_patch_uri
            incident.verified_impact_json = dict(resolution.verified_impact_json)
            incident.prevention_guard = resolution.prevention_guard
            incident.resolved_by = resolution.resolved_by
            incident.status = resolution.status.value
            incident.resolved_at = now
            incident.last_seen_at = now
            incident.symptom_embedding = self._embedder.embed(
                _incident_symptom_text(
                    title=incident.title,
                    symptoms_summary=incident.symptoms_summary,
                    exception_type=incident.exception_type,
                    affected_components=incident.affected_components,
                    investigation_notes=incident.investigation_notes,
                    root_cause=incident.root_cause,
                    resolution_summary=incident.resolution_summary,
                )
            )
            session.flush()
            session.refresh(incident)
            return incident

    def search_incidents(
        self,
        query: str = "",
        *,
        error_fingerprint: str | None = None,
        category: IncidentCategory | str | None = None,
        affected_components: list[str] | None = None,
        statuses: Iterable[IncidentStatus | str] | None = None,
        limit: int = 10,
    ) -> list[IncidentMatch]:
        """Hybrid lookup over incidents combining fingerprint, regex, semantic, and component signals."""
        if limit <= 0:
            return []

        stmt = sa.select(Incident)
        if category is not None:
            stmt = stmt.where(Incident.category == _enum_value(category))
        if statuses is not None:
            status_vals = [_enum_value(s) for s in statuses]
            if not status_vals:
                return []
            stmt = stmt.where(Incident.status.in_(status_vals))

        cleaned_query = query.strip()
        cleaned_components = [c for c in (affected_components or []) if c.strip()]
        has_ranking_criteria = bool(cleaned_query or error_fingerprint or cleaned_components)
        query_emb = self._embedder.embed(cleaned_query) if cleaned_query else None

        with self._db.session() as session:
            incidents = list(session.execute(stmt).scalars())
            if not incidents:
                return []

            fp_incident_ids: set[str] = set()
            if error_fingerprint:
                rows = session.execute(
                    sa.select(ErrorEvent.incident_id).where(
                        ErrorEvent.error_fingerprint == error_fingerprint,
                        ErrorEvent.incident_id.is_not(None),
                    )
                ).scalars()
                fp_incident_ids = {inc_id for inc_id in rows if inc_id is not None}

            if not has_ranking_criteria:
                incidents.sort(
                    key=lambda inc: (
                        -inc.last_seen_at.timestamp(),
                        -inc.occurrence_count,
                        inc.short_code,
                    )
                )
                return [
                    self._to_match(inc, match_score=0.0, matched_by=[])
                    for inc in incidents[:limit]
                ]

            matches: list[IncidentMatch] = []
            for inc in incidents:
                score = 0.0
                matched_by: list[str] = []

                if inc.incident_id in fp_incident_ids:
                    score += 0.5
                    matched_by.append("error_fingerprint")

                if cleaned_query and _safe_regex_search(inc.error_signature_regex, cleaned_query):
                    score += 0.35
                    matched_by.append("regex")

                if query_emb is not None:
                    inc_emb = inc.symptom_embedding
                    if inc_emb is None or len(inc_emb) != len(query_emb):
                        inc_emb = self._embedder.embed(
                            _incident_symptom_text(
                                title=inc.title,
                                symptoms_summary=inc.symptoms_summary,
                                exception_type=inc.exception_type,
                                affected_components=inc.affected_components,
                                investigation_notes=inc.investigation_notes,
                                root_cause=inc.root_cause,
                                resolution_summary=inc.resolution_summary,
                            )
                        )
                    sim = cosine_similarity(query_emb, inc_emb)
                    if sim > 0.05:
                        score += sim
                        matched_by.append("semantic")

                if cleaned_components:
                    overlap = _component_overlap_ratio(cleaned_components, inc.affected_components)
                    if overlap > 0.0:
                        score += 0.25 * overlap
                        matched_by.append("component")

                if matched_by and score > 0.0:
                    matches.append(
                        self._to_match(inc, match_score=score, matched_by=matched_by)
                    )

            matches.sort(
                key=lambda m: (
                    -m.match_score,
                    -m.occurrence_count,
                    m.short_code,
                )
            )
            return matches[:limit]

    def match_live_telemetry_symptoms(
        self,
        live_metrics: Mapping[str, float | int | bool],
        *,
        hardware_sku: str | None = None,
        limit: int = 5,
    ) -> list[IncidentMatch]:
        """Match live telemetry values against quantitative `symptom_metrics_json` incident rules."""
        if limit <= 0 or not live_metrics:
            return []

        sku_norm = hardware_sku.strip().lower() if hardware_sku and hardware_sku.strip() else None

        with self._db.session() as session:
            incidents = list(session.execute(sa.select(Incident)).scalars())

            scored: list[tuple[float, int, int, str, IncidentMatch]] = []
            for inc in incidents:
                rules = inc.symptom_metrics_json
                if not rules:
                    continue
                if sku_norm is not None and inc.hardware_skus:
                    inc_skus = {s.strip().lower() for s in inc.hardware_skus if s.strip()}
                    if inc_skus and sku_norm not in inc_skus:
                        continue

                matched_keys: list[str] = []
                for metric_name, rule in rules.items():
                    if metric_name not in live_metrics:
                        continue
                    if _evaluate_metric_rule(live_metrics[metric_name], rule):
                        matched_keys.append(metric_name)

                if not matched_keys:
                    continue

                fraction = len(matched_keys) / len(rules)
                has_actionable_fix = int(
                    inc.status == IncidentStatus.RESOLVED.value and bool(inc.resolution_summary)
                )
                match = self._to_match(
                    inc,
                    match_score=fraction,
                    matched_by=[f"metric:{key}" for key in matched_keys],
                )
                scored.append(
                    (-fraction, -has_actionable_fix, -inc.occurrence_count, inc.short_code, match)
                )

            scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            return [item[4] for item in scored[:limit]]


__all__ = [
    "ErrorEventCreate",
    "IncidentMatch",
    "IncidentRepository",
    "IncidentResolution",
    "IncidentUpsert",
]
