"""Layer 1 append-only integrity audit event recorder & reader for the ReiShI RSI dataset.

Captures every deterministic integrity finding (`critical`, `warning`, AND `info`),
operator/human feedback (`confirmed_catch`, `false_positive`, `acknowledged`),
and custom project rule lifecycle event (`custom_rule_taught`, `custom_rule_deleted`)
into strict RFC-8259 JSONL files under `./data/integrity/events/` with optional
non-blocking remote `ArtifactStore` (S3/RustFS) mirroring under `integrity_logs/`.

Hard Security Invariant:
- Strictly non-sealed (`reishi.*` / non-sealed Parquet / integrity audit events only).
- NEVER reads or writes `sealed_audit.*` data.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import resolve_path
from reishi.common.provenance import compute_sha256_hex
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy, create_artifact_store

IntegrityEventKind = Literal[
    "telemetry_snapshot",
    "finding",
    "feedback",
    "custom_rule_taught",
    "custom_rule_deleted",
]
IntegrityEventSeverity = Literal["critical", "warning", "info"]
IntegrityEntityType = Literal["run", "experiment", "archive"]
IntegrityFeedbackVerdict = Literal["confirmed_catch", "false_positive", "acknowledged"]

INTEGRITY_LOG_SCHEMA_VERSION = "reishi.integrity_log.v1"
INTEGRITY_LOG_ARTIFACT_PREFIX = "integrity_logs/"
INTEGRITY_LOG_REL_DIR = "./data/integrity/events"
INTEGRITY_LEARNED_MODEL_REL_PATH = "./data/integrity/learned_model.json"
INTEGRITY_LEARNED_MODEL_ARTIFACT_KEY = "integrity/learned_model.json"
DEFAULT_MAX_EVIDENCE_BYTES = 8 * 1024  # 8 KiB per event evidence payload


def _json_safe(value: Any) -> Any:
    """Recursively sanitize arbitrary Python values into strict RFC-8259 JSON types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    return str(value)


def _sanitize_evidence(
    evidence: Mapping[str, Any] | None,
    *,
    max_bytes: int = DEFAULT_MAX_EVIDENCE_BYTES,
) -> dict[str, Any]:
    if not evidence:
        return {}
    cleaned = _json_safe(dict(evidence))
    if not isinstance(cleaned, dict):
        return {}
    encoded = json.dumps(
        cleaned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    preview = encoded[: max(256, max_bytes - 256)].decode("utf-8", errors="ignore")
    return {
        "_truncated": True,
        "_original_bytes": len(encoded),
        "_preview": preview,
    }


def compute_finding_event_id(
    *,
    finding_id: str,
    rule_id: str,
    severity: IntegrityEventSeverity,
    entity_type: IntegrityEntityType,
    entity_id: str,
    claimed_value: str | None = None,
    observed_value: str | None = None,
    dismissed_as: str | None = None,
) -> str:
    """Deterministic content-based event ID so unchanged findings deduplicate across passive scans."""
    raw = "|".join(
        [
            "finding",
            finding_id,
            rule_id,
            severity,
            entity_type,
            entity_id,
            claimed_value or "",
            observed_value or "",
            dismissed_as or "",
        ]
    )
    return f"iev_{compute_sha256_hex(raw)[:20]}"


def compute_feedback_event_id(feedback_id: str) -> str:
    """Deterministic event ID for a persisted integrity feedback verdict."""
    return f"ifb_{compute_sha256_hex(f'feedback|{feedback_id}')[:20]}"


def compute_rule_event_id(
    event_kind: Literal["custom_rule_taught", "custom_rule_deleted"],
    rule_id: str,
    fingerprint: str,
) -> str:
    """Deterministic event ID for a custom integrity rule lifecycle event."""
    return f"irl_{compute_sha256_hex(f'{event_kind}|{rule_id}|{fingerprint}')[:20]}"


class IntegrityAuditEvent(BaseModel):
    """Single append-only integrity audit notice, error, info item, feedback, or custom rule event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = INTEGRITY_LOG_SCHEMA_VERSION
    event_id: str = Field(min_length=1)
    event_kind: IntegrityEventKind
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    source: str = "archive_audit"
    finding_id: str | None = None
    rule_id: str = Field(min_length=1)
    category: str = ""
    layer: str = ""
    severity: IntegrityEventSeverity = "info"
    entity_type: IntegrityEntityType = "archive"
    entity_id: str = ""
    short_code: str | None = None
    axis: str | None = None
    title: str = Field(min_length=1)
    summary: str = ""
    claimed_value: str | None = None
    observed_value: str | None = None
    remediation: str = ""
    rule_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    dismissed_as: IntegrityFeedbackVerdict | None = None
    feedback_verdict: IntegrityFeedbackVerdict | None = None
    recorded_by: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    lab_name: str = ""
    storage_mode: str = "local"


class IntegrityEventLogger:
    """Thread-safe append-only JSONL logger for all integrity findings, feedback & rules."""

    def __init__(
        self,
        cfg: ReishiConfig | None = None,
        *,
        base_dir: Path | None = None,
        log_dir: Path | None = None,
        artifact_store: ArtifactStore | None = None,
        enabled: bool = True,
        sync_to_artifact_store: bool = True,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._enabled = enabled
        self._sync_enabled = sync_to_artifact_store

        if log_dir is not None:
            self._log_dir = log_dir.resolve()
        elif cfg is not None:
            self._log_dir = resolve_path(INTEGRITY_LOG_REL_DIR, base_dir)
        else:
            root = base_dir if base_dir is not None else Path.cwd()
            self._log_dir = (root / "data" / "integrity" / "events").resolve()

        self._artifact_store = artifact_store
        if (
            self._artifact_store is None
            and sync_to_artifact_store
            and cfg is not None
            and cfg.profile.mode == StorageMode.REMOTE
        ):
            with contextlib.suppress(Exception):
                self._artifact_store = create_artifact_store(cfg, base_dir=base_dir)

        self._lock = threading.Lock()
        self._seen_event_ids: set[str] = set()
        self._seen_loaded = False
        self._dirty_files: set[Path] = set()
        self._sync_thread: threading.Thread | None = None
        self._closed = False

    @property
    def log_dir(self) -> Path:
        return self._log_dir

    @property
    def lab_name(self) -> str:
        return self._cfg.profile.lab_name if self._cfg is not None else ""

    @property
    def storage_mode(self) -> str:
        return self._cfg.profile.mode.value if self._cfg is not None else "local"

    def _current_log_file(self) -> Path:
        day_slug = datetime.now(UTC).strftime("%Y%m%d")
        return self._log_dir / f"integrity_events_{day_slug}.jsonl"

    def _load_seen_ids_locked(self) -> None:
        if self._seen_loaded:
            return
        self._seen_loaded = True
        if not self._log_dir.is_dir():
            return
        for path in sorted(self._log_dir.rglob("*.jsonl")):
            if not path.is_file():
                continue
            with contextlib.suppress(OSError):
                for rec in _parse_event_jsonl_bytes(path.read_bytes()):
                    self._seen_event_ids.add(rec.event_id)

    def _schedule_remote_sync_locked(self, target_file: Path) -> None:
        if self._closed or self._artifact_store is None or not self._sync_enabled:
            return
        self._dirty_files.add(target_file)
        if self._sync_thread is not None and self._sync_thread.is_alive():
            return
        self._sync_thread = threading.Thread(
            target=self._run_remote_sync_loop,
            name="reishi-integrity-log-sync",
            daemon=True,
        )
        self._sync_thread.start()

    def _run_remote_sync_loop(self) -> None:
        store = self._artifact_store
        if store is None:
            return
        while True:
            with self._lock:
                if not self._dirty_files:
                    return
                pending = sorted(self._dirty_files)
                self._dirty_files.clear()
            for file_path in pending:
                if not file_path.is_file():
                    continue
                with contextlib.suppress(Exception):
                    payload = file_path.read_bytes()
                    rel_key = f"{INTEGRITY_LOG_ARTIFACT_PREFIX}{file_path.name}"
                    store.put_bytes(
                        rel_key,
                        payload,
                        retention_policy=RetentionPolicy.MILESTONE,
                        kind="integrity_audit_log",
                        metadata={"schema_version": INTEGRITY_LOG_SCHEMA_VERSION},
                    )

    def record_events(self, events: Sequence[IntegrityAuditEvent]) -> int:
        """Append deduplicated integrity events in a single atomic batch write.

        Returns the number of newly persisted events.
        """
        if not self._enabled or not events:
            return 0

        with self._lock:
            self._load_seen_ids_locked()
            to_write: list[IntegrityAuditEvent] = []
            for ev in events:
                if ev.event_id in self._seen_event_ids:
                    continue
                safe_ev = ev.model_copy(
                    update={
                        "evidence": _sanitize_evidence(ev.evidence),
                        "lab_name": ev.lab_name or self.lab_name,
                        "storage_mode": ev.storage_mode or self.storage_mode,
                    }
                )
                self._seen_event_ids.add(safe_ev.event_id)
                to_write.append(safe_ev)

            if not to_write:
                return 0

            target_file = self._current_log_file()
            target_file.parent.mkdir(parents=True, exist_ok=True)
            lines = "".join(
                json.dumps(
                    item.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
                for item in to_write
            )
            with target_file.open("a", encoding="utf-8") as fh:
                fh.write(lines)
                fh.flush()
                if os.name != "nt":
                    with contextlib.suppress(OSError):
                        os.fsync(fh.fileno())

            self._schedule_remote_sync_locked(target_file)
            return len(to_write)

    def record_event(self, event: IntegrityAuditEvent) -> bool:
        """Append a single deduplicated integrity event. Returns True if newly logged."""
        return self.record_events([event]) > 0

    def flush(self, *, timeout_sec: float = 5.0) -> None:
        """Wait for any pending background remote ArtifactStore upload to complete."""
        with self._lock:
            thread = self._sync_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_sec)

    def close(self) -> None:
        """Flush pending remote uploads and mark the logger closed."""
        self.flush()
        with self._lock:
            self._closed = True


def _parse_event_jsonl_bytes(raw_bytes: bytes) -> list[IntegrityAuditEvent]:
    records: list[IntegrityAuditEvent] = []
    for raw_line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        with contextlib.suppress(Exception):
            records.append(IntegrityAuditEvent.model_validate_json(stripped))
    return records


def _synthesize_events_from_learned_model(
    raw_model_json: bytes,
    *,
    lab_name: str,
    storage_mode: str,
) -> list[IntegrityAuditEvent]:
    """Backfill historical feedback & custom rules from `learned_model.json` if not yet in JSONL."""
    events: list[IntegrityAuditEvent] = []
    try:
        data = json.loads(raw_model_json.decode("utf-8"))
    except Exception:
        return events
    if not isinstance(data, dict):
        return events

    calibrations = data.get("rule_calibrations")
    if not isinstance(calibrations, dict):
        calibrations = {}

    feedback_history = data.get("feedback_history")
    if isinstance(feedback_history, list):
        for fb in feedback_history:
            if not isinstance(fb, dict):
                continue
            fb_id = str(fb.get("feedback_id") or "").strip()
            rule_id = str(fb.get("rule_id") or "").strip()
            finding_id = str(fb.get("finding_id") or "").strip()
            verdict_raw = str(fb.get("verdict") or "").strip()
            if not fb_id or not rule_id or verdict_raw not in (
                "confirmed_catch",
                "false_positive",
                "acknowledged",
            ):
                continue
            verdict: IntegrityFeedbackVerdict = verdict_raw  # type: ignore[assignment]
            entity_raw = str(fb.get("entity_type") or "archive").strip()
            entity_type: IntegrityEntityType = (
                entity_raw if entity_raw in ("run", "experiment", "archive") else "archive"  # type: ignore[assignment]
            )
            cal_raw = calibrations.get(rule_id)
            cal: dict[str, Any] = cal_raw if isinstance(cal_raw, dict) else {}
            prec = cal.get("precision")
            prec_f = float(prec) if isinstance(prec, (int, float)) and math.isfinite(float(prec)) else None
            if prec_f is not None:
                prec_f = max(0.0, min(1.0, prec_f))
            note = str(fb.get("note") or "").strip()
            recorded_by = str(fb.get("recorded_by") or "human").strip() or "human"
            recorded_at = str(fb.get("recorded_at") or datetime.now(UTC).isoformat())
            events.append(
                IntegrityAuditEvent(
                    event_id=compute_feedback_event_id(fb_id),
                    event_kind="feedback",
                    ts=recorded_at,
                    source="learned_model_backfill",
                    finding_id=finding_id or None,
                    rule_id=rule_id,
                    category="feedback_calibration",
                    layer="feedback",
                    severity="warning" if verdict == "false_positive" else "info",
                    entity_type=entity_type,
                    entity_id=str(fb.get("entity_id") or ""),
                    title=f"Integrity feedback ({verdict}) on {rule_id}",
                    summary=note or f"Marked finding {finding_id} as {verdict}.",
                    rule_precision=prec_f,
                    feedback_verdict=verdict,
                    recorded_by=recorded_by,
                    evidence=_sanitize_evidence(
                        {
                            "feedback_id": fb_id,
                            "finding_id": finding_id,
                            "verdict": verdict,
                            "note": note,
                            "threshold_scale": cal.get("threshold_scale"),
                        }
                    ),
                    lab_name=lab_name,
                    storage_mode=storage_mode,
                )
            )

    custom_rules = data.get("custom_rules")
    if isinstance(custom_rules, list):
        for rule in custom_rules:
            if not isinstance(rule, dict):
                continue
            rule_id = str(rule.get("rule_id") or "").strip()
            title = str(rule.get("title") or "").strip()
            field_name = str(rule.get("field_name") or "").strip()
            operator = str(rule.get("operator") or "").strip()
            if not rule_id or not title or not field_name or not operator:
                continue
            sev_raw = str(rule.get("severity") or "warning").strip()
            sev: IntegrityEventSeverity = (
                sev_raw if sev_raw in ("critical", "warning", "info") else "warning"  # type: ignore[assignment]
            )
            target_raw = str(rule.get("target") or "run").strip()
            target_entity: IntegrityEntityType = (
                target_raw if target_raw in ("run", "experiment") else "run"  # type: ignore[assignment]
            )
            fp = f"{field_name}|{operator}|{rule.get('threshold_value')}|{rule.get('when_axis') or ''}|{rule.get('when_verdict') or ''}|{rule.get('when_tier') or ''}"
            events.append(
                IntegrityAuditEvent(
                    event_id=compute_rule_event_id("custom_rule_taught", rule_id, fp),
                    event_kind="custom_rule_taught",
                    ts=str(rule.get("created_at") or datetime.now(UTC).isoformat()),
                    source="learned_model_backfill",
                    rule_id=rule_id,
                    category="custom_rule",
                    layer="rule",
                    severity=sev,
                    entity_type=target_entity,
                    entity_id=rule_id,
                    axis=str(rule.get("when_axis")).strip() if rule.get("when_axis") else None,
                    title=title,
                    summary=(
                        f"Project invariant {rule_id}: {target_entity}.{field_name} "
                        f"{operator} {rule.get('threshold_value')!r}"
                    ),
                    remediation=str(rule.get("rationale") or ""),
                    recorded_by=str(rule.get("created_by") or "human"),
                    evidence=_sanitize_evidence(rule),
                    lab_name=lab_name,
                    storage_mode=storage_mode,
                )
            )

    return events


def read_integrity_events(
    cfg: ReishiConfig | None = None,
    *,
    base_dir: Path | None = None,
    log_dir: Path | None = None,
    artifact_store: ArtifactStore | None = None,
    include_remote: bool = True,
    include_learned_model_backfill: bool = True,
    limit: int | None = None,
) -> list[IntegrityAuditEvent]:
    """Read & deduplicate integrity audit events from local JSONL, remote S3, and learned model."""
    by_id: dict[str, IntegrityAuditEvent] = {}

    if log_dir is not None:
        events_root = log_dir.resolve()
    elif cfg is not None:
        events_root = resolve_path(INTEGRITY_LOG_REL_DIR, base_dir)
    else:
        root = base_dir if base_dir is not None else Path.cwd()
        events_root = (root / "data" / "integrity" / "events").resolve()

    if events_root.is_dir():
        for path in sorted(events_root.rglob("*.jsonl")):
            if not path.is_file():
                continue
            with contextlib.suppress(OSError):
                for rec in _parse_event_jsonl_bytes(path.read_bytes()):
                    by_id[rec.event_id] = rec

    eff_store = artifact_store
    if (
        eff_store is None
        and include_remote
        and cfg is not None
        and cfg.profile.mode == StorageMode.REMOTE
    ):
        with contextlib.suppress(Exception):
            eff_store = create_artifact_store(cfg, base_dir=base_dir)

    if eff_store is not None and include_remote:
        with contextlib.suppress(Exception):
            artifacts = eff_store.list_artifacts(prefix=INTEGRITY_LOG_ARTIFACT_PREFIX)
            for art in artifacts:
                if not art.key.endswith(".jsonl"):
                    continue
                with contextlib.suppress(Exception):
                    raw = eff_store.get_bytes(art.key)
                    for rec in _parse_event_jsonl_bytes(raw):
                        by_id.setdefault(rec.event_id, rec)

    if include_learned_model_backfill:
        lab_name = cfg.profile.lab_name if cfg is not None else ""
        storage_mode = cfg.profile.mode.value if cfg is not None else "local"
        model_bytes: bytes | None = None
        model_path = (
            resolve_path(INTEGRITY_LEARNED_MODEL_REL_PATH, base_dir)
            if cfg is not None
            else ((base_dir if base_dir is not None else Path.cwd()) / "data" / "integrity" / "learned_model.json").resolve()
        )
        if model_path.is_file():
            with contextlib.suppress(OSError):
                model_bytes = model_path.read_bytes()
        elif eff_store is not None and include_remote:
            with contextlib.suppress(Exception):
                model_bytes = eff_store.get_bytes(INTEGRITY_LEARNED_MODEL_ARTIFACT_KEY)
        if model_bytes:
            for rec in _synthesize_events_from_learned_model(
                model_bytes,
                lab_name=lab_name,
                storage_mode=storage_mode,
            ):
                by_id.setdefault(rec.event_id, rec)

    ordered = sorted(by_id.values(), key=lambda r: (r.ts, r.event_id))
    if limit is not None and limit >= 0:
        return ordered[-limit:] if limit > 0 else []
    return ordered


__all__ = [
    "DEFAULT_MAX_EVIDENCE_BYTES",
    "INTEGRITY_LEARNED_MODEL_ARTIFACT_KEY",
    "INTEGRITY_LEARNED_MODEL_REL_PATH",
    "INTEGRITY_LOG_ARTIFACT_PREFIX",
    "INTEGRITY_LOG_REL_DIR",
    "INTEGRITY_LOG_SCHEMA_VERSION",
    "IntegrityAuditEvent",
    "IntegrityEntityType",
    "IntegrityEventKind",
    "IntegrityEventLogger",
    "IntegrityEventSeverity",
    "IntegrityFeedbackVerdict",
    "compute_feedback_event_id",
    "compute_finding_event_id",
    "compute_rule_event_id",
    "read_integrity_events",
]
