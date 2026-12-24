"""Layer 1 append-only MCP tool-call trajectory recorder and reader for second-order RSI training.

Captures every MCP tool invocation (`tool_name`, redacted `arguments`, bounded `response`,
`status`, `error`, `latency_ms`, linked entity IDs) into strict RFC-8259 JSONL files under
`cfg.mcp.trace_dir` with optional non-blocking remote `ArtifactStore` (S3/RustFS) mirroring.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import secrets
import threading
from collections.abc import Mapping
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

McpTraceCategory = Literal[
    "observe",
    "archive",
    "incident",
    "execution",
    "sweep",
    "autopilot",
    "sql",
    "other",
]
McpTraceStatus = Literal["ok", "error"]

MCP_TRACE_SCHEMA_VERSION = "reishi.mcp_trace.v1"
MCP_TRACE_ARTIFACT_PREFIX = "mcp_traces/"

_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_)(?:token|secret|password|passwd|api_key|apikey|authorization|credential|private_key|access_key)(?:$|_)",
    re.IGNORECASE,
)

_OBSERVE_TOOLS: frozenset[str] = frozenset(
    {
        "get_research_context",
        "get_frontier_state",
        "get_run_digest",
        "get_run_evidence",
        "render_frontier_chart",
        "compare_runs",
        "inspect_resource_profile",
        "inspect_inference_ptq",
        "inspect_kernel_benchmark",
        "inspect_precision_health",
        "inspect_weight_space",
        "inspect_optimizer_dynamics",
        "inspect_anomaly",
        "query_corpus",
        "evaluate_scaling_decision",
        "get_headroom_attribution",
        "get_budget_and_pool_status",
        "list_runs",
        "list_compute_connectors",
        "list_model_providers",
        "query_literature_feed",
        "search_arxiv_papers",
        "fetch_arxiv_paper_details",
        "recommend_from_literature",
        "check_thread_saturation",
        "check_calibration_canary",
        "check_code_zone_and_preflight",
        "predict_with_surrogate",
        "refresh_telemetry_cache",
        "colab_auth_status",
        "colab_list_sessions",
        "remote_host_probe",
        "remote_host_list_sessions",
        "lightning_auth_status",
        "lightning_list_studios",
        "audit_archive_integrity",
        "audit_run_integrity",
        "audit_experiment_integrity",
        "list_approval_requests",
        "get_harness_state",
        "package_harness_evidence",
        "check_lookahead_budget",
    }
)
_ARCHIVE_TOOLS: frozenset[str] = frozenset(
    {
        "check_idea_prior_art",
        "search_archive",
        "archive_create_experiment",
        "archive_update_experiment",
        "archive_record_verdict",
        "enqueue_idea",
        "list_ideas",
        "update_idea_status",
        "create_research_thread",
        "list_research_threads",
        "record_journal_entry",
        "auto_ingest_artifacts",
        "export_rsi_dataset",
    }
)
_INCIDENT_TOOLS: frozenset[str] = frozenset(
    {
        "search_incidents",
        "log_error_event",
        "upsert_incident",
        "resolve_incident",
    }
)
_EXECUTION_TOOLS: frozenset[str] = frozenset(
    {
        "run_zero_cost_probe",
        "submit_experiment",
        "update_run_summary",
        "steer_run",
        "register_cluster_node",
        "plan_wsd_cooldown_fork",
        "request_promotion",
        "colab_start_session",
        "colab_run_cell",
        "colab_ssh_exec",
        "colab_sync_files",
        "colab_stop_session",
        "remote_host_start_session",
        "remote_host_run_cell",
        "remote_host_ssh_exec",
        "remote_host_sync_files",
        "remote_host_stop_session",
        "lightning_start_studio",
        "lightning_switch_machine",
        "lightning_run_cell",
        "lightning_exec",
        "lightning_sync_files",
        "lightning_stop_studio",
    }
)
_SWEEP_TOOLS: frozenset[str] = frozenset({"plan_sweep", "list_sweeps", "advance_sweep"})
_AUTOPILOT_TOOLS: frozenset[str] = frozenset(
    {
        "run_daemon_tick",
        "run_autopilot_cycle",
        "run_skeptic_audit",
        "submit_skeptic_review",
        "sync_literature_feed",
        "synthesize_paper_combo",
        "check_transfer_drift",
        "evaluate_operator_metrics",
        "record_integrity_feedback",
        "teach_integrity_rule",
        "decide_approval_request",
        "open_graduation_pr",
        "send_notification_webhook",
        "propose_harness_edit",
        "replay_harness_candidate",
        "promote_harness_branch",
        "rollback_harness_version",
        "graft_harness_branches",
        "freeze_campaign_protocol",
    }
)


def classify_mcp_tool_category(tool_name: str) -> McpTraceCategory:
    """Classify an MCP tool name into a coarse research-workflow category."""
    if tool_name == "query_metrics_sql":
        return "sql"
    if tool_name in _OBSERVE_TOOLS:
        return "observe"
    if tool_name in _ARCHIVE_TOOLS:
        return "archive"
    if tool_name in _INCIDENT_TOOLS:
        return "incident"
    if tool_name in _EXECUTION_TOOLS:
        return "execution"
    if tool_name in _SWEEP_TOOLS:
        return "sweep"
    if tool_name in _AUTOPILOT_TOOLS:
        return "autopilot"
    return "other"


def _to_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_safe(v) for v in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_json_safe(model_dump(mode="json"))
    return str(value)


def redact_sensitive_payload(value: Any) -> Any:
    """Recursively sanitize a JSON-like payload, redacting any secret/token fields."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key = str(raw_k)
            if _SENSITIVE_KEY_RE.search(key) and raw_v is not None and str(raw_v).strip():
                out[key] = "***REDACTED***"
            else:
                out[key] = redact_sensitive_payload(raw_v)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_payload(item) for item in value]
    return _to_json_safe(value)


def _strip_image_blobs(value: Any) -> Any:
    """Strip large base64 PNG payloads from MCP content blocks while keeping metadata."""
    if isinstance(value, Mapping):
        if value.get("type") == "image" and isinstance(value.get("data"), str):
            return {
                "type": "image",
                "mime_type": str(value.get("mime_type") or "image/png"),
                "omitted_base64_chars": len(value["data"]),
            }
        out: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key = str(raw_k)
            if key in {"png_base64", "image_png_base64"} and isinstance(raw_v, str):
                out[key] = f"<omitted:{len(raw_v)}_base64_chars>"
            else:
                out[key] = _strip_image_blobs(raw_v)
        return out
    if isinstance(value, list):
        return [_strip_image_blobs(item) for item in value]
    return value


def _normalize_mcp_return_value(raw_result: Any) -> Any:
    """Convert MCP TextContent/ImageContent block lists into structured JSON-safe data."""
    if isinstance(raw_result, list):
        parsed_blocks: list[Any] = []
        for block in raw_result:
            block_type = getattr(block, "type", None)
            if block_type == "text" and isinstance(getattr(block, "text", None), str):
                txt = str(block.text)
                try:
                    parsed_blocks.append(json.loads(txt))
                except json.JSONDecodeError:
                    parsed_blocks.append(txt)
            elif block_type == "image":
                data_str = getattr(block, "data", "")
                parsed_blocks.append(
                    {
                        "type": "image",
                        "mime_type": str(getattr(block, "mime_type", "image/png")),
                        "omitted_base64_chars": len(data_str) if isinstance(data_str, str) else 0,
                    }
                )
            else:
                parsed_blocks.append(_to_json_safe(block))
        if len(parsed_blocks) == 1:
            return parsed_blocks[0]
        return parsed_blocks
    return _to_json_safe(raw_result)


def sanitize_mcp_response(
    raw_result: Any,
    *,
    max_bytes: int = 65536,
) -> tuple[Any, bool, str]:
    """Normalize, redact, strip image blobs, and bound an MCP tool response.

    Returns `(bounded_response, was_truncated, sha256_of_full_normalized_json)`.
    """
    normalized = redact_sensitive_payload(_strip_image_blobs(_normalize_mcp_return_value(raw_result)))
    full_encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = compute_sha256_hex(full_encoded)
    encoded_bytes = full_encoded.encode("utf-8")
    if len(encoded_bytes) <= max_bytes:
        return normalized, False, digest

    preview_limit = max(256, max_bytes - 256)
    preview = encoded_bytes[:preview_limit].decode("utf-8", errors="ignore")
    bounded: dict[str, Any] = {
        "_truncated": True,
        "original_bytes": len(encoded_bytes),
        "preview": preview,
    }
    if isinstance(normalized, Mapping):
        bounded["top_level_keys"] = sorted(str(k) for k in normalized)[:40]
    return bounded, True, digest


def extract_linked_entity_ids(
    arguments: Mapping[str, Any],
    response: Any,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract unique `(experiment_ids, run_ids, incident_ids, sweep_ids)` from args & response."""
    exp_ids: list[str] = []
    run_ids: list[str] = []
    inc_ids: list[str] = []
    sweep_ids: list[str] = []

    def _add(target: list[str], raw: Any) -> None:
        if isinstance(raw, str):
            cleaned = raw.strip()
            if cleaned and cleaned not in target and len(target) < 32:
                target.append(cleaned)
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    cleaned = item.strip()
                    if cleaned and cleaned not in target and len(target) < 32:
                        target.append(cleaned)

    def _walk(node: Any, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(node, Mapping):
            for k, v in node.items():
                key = str(k)
                if key in {
                    "experiment_id",
                    "linked_experiment_id",
                    "spawned_experiment_id",
                    "parent_experiment_id",
                    "related_experiment_ids",
                }:
                    _add(exp_ids, v)
                elif key in {
                    "run_id",
                    "run_ids",
                    "linked_run_id",
                    "parent_run_id",
                    "branch_run_id",
                    "frontier_run_id",
                    "promoted_from_run_id",
                    "related_run_ids",
                    "affected_run_ids",
                }:
                    _add(run_ids, v)
                elif key in {"incident_id", "incident_ids"}:
                    _add(inc_ids, v)
                elif key in {"sweep_id", "sweep_ids", "sweeps_advanced"}:
                    _add(sweep_ids, v)
                if isinstance(v, (Mapping, list)):
                    _walk(v, depth + 1)
        elif isinstance(node, list):
            for item in node[:50]:
                if isinstance(item, (Mapping, list)):
                    _walk(item, depth + 1)

    _walk(arguments)
    _walk(response)
    return exp_ids, run_ids, inc_ids, sweep_ids


class McpToolTraceRecord(BaseModel):
    """Single logged MCP tool invocation stored as JSONL for second-order RSI training."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = MCP_TRACE_SCHEMA_VERSION
    trace_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    seq: int = Field(ge=1)
    ts: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    tool_category: McpTraceCategory = "other"
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: McpTraceStatus
    error_type: str | None = None
    error_message: str | None = None
    latency_ms: float = Field(ge=0.0)
    response: Any = None
    response_truncated: bool = False
    response_sha256: str = ""
    linked_experiment_ids: list[str] = Field(default_factory=list)
    linked_run_ids: list[str] = Field(default_factory=list)
    linked_incident_ids: list[str] = Field(default_factory=list)
    linked_sweep_ids: list[str] = Field(default_factory=list)
    idempotency_key: str | None = None
    lab_name: str = "osailabs"
    storage_mode: str = "local"


class McpTraceLogger:
    """Thread-safe JSONL trace recorder with optional non-blocking remote ArtifactStore sync."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        session_id: str | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._enabled = bool(cfg.mcp.record_tool_traces)
        self._max_response_bytes = int(cfg.mcp.trace_max_response_bytes)
        self._trace_dir = resolve_path(cfg.mcp.trace_dir, base_dir)
        now = datetime.now(UTC)
        self._date_slug = now.strftime("%Y-%m-%d")
        self.session_id = (
            session_id.strip()
            if session_id and session_id.strip()
            else f"mcp_{now.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(4)}"
        )
        self._session_file = self._trace_dir / self._date_slug / f"{self.session_id}.jsonl"
        self._artifact_key = f"{MCP_TRACE_ARTIFACT_PREFIX}{self._date_slug}/{self.session_id}.jsonl"

        self._artifact_store: ArtifactStore | None = artifact_store
        if (
            self._artifact_store is None
            and self._enabled
            and cfg.mcp.trace_sync_to_artifact_store
            and cfg.profile.mode == StorageMode.REMOTE
        ):
            with contextlib.suppress(Exception):
                self._artifact_store = create_artifact_store(cfg, base_dir=base_dir)

        self._lock = threading.Lock()
        self._seq = 0
        self._sync_thread: threading.Thread | None = None
        self._sync_dirty = False
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def session_file(self) -> Path:
        return self._session_file

    @property
    def artifact_key(self) -> str:
        return self._artifact_key

    def _schedule_remote_sync_locked(self) -> None:
        if self._artifact_store is None or self._closed:
            return
        self._sync_dirty = True
        if self._sync_thread is not None and self._sync_thread.is_alive():
            return
        self._sync_thread = threading.Thread(
            target=self._sync_worker,
            name=f"reishi-mcp-trace-sync-{self.session_id[:12]}",
            daemon=True,
        )
        self._sync_thread.start()

    def _sync_worker(self) -> None:
        while True:
            with self._lock:
                if not self._sync_dirty or self._artifact_store is None:
                    return
                self._sync_dirty = False
                store = self._artifact_store
                path = self._session_file
            with contextlib.suppress(Exception):
                if path.is_file():
                    payload = path.read_bytes()
                    store.put_bytes(
                        self._artifact_key,
                        payload,
                        retention_policy=RetentionPolicy.MILESTONE,
                        kind="mcp_tool_trace",
                        metadata={
                            "session_id": self.session_id,
                            "lab_name": self._cfg.profile.lab_name,
                            "schema_version": MCP_TRACE_SCHEMA_VERSION,
                        },
                    )

    def record(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        status: McpTraceStatus,
        latency_ms: float,
        raw_result: Any = None,
        error: BaseException | None = None,
    ) -> McpToolTraceRecord | None:
        """Append a single MCP tool call to the session JSONL log and schedule remote sync."""
        if not self._enabled:
            return None

        redacted_args = redact_sensitive_payload(dict(arguments))
        if not isinstance(redacted_args, dict):
            redacted_args = {"_raw": redacted_args}

        idem_raw = redacted_args.get("idempotency_key")
        idem_key = str(idem_raw).strip() if isinstance(idem_raw, str) and idem_raw.strip() else None

        if status == "ok":
            bounded_resp, truncated, resp_sha = sanitize_mcp_response(
                raw_result, max_bytes=self._max_response_bytes
            )
            err_type: str | None = None
            err_msg: str | None = None
        else:
            bounded_resp = None
            truncated = False
            resp_sha = ""
            err_type = type(error).__name__ if error is not None else "Error"
            err_msg = str(error)[:2000] if error is not None else "Unknown error"

        exp_ids, run_ids, inc_ids, sweep_ids = extract_linked_entity_ids(
            redacted_args, bounded_resp
        )
        safe_latency = round(max(0.0, float(latency_ms)), 3) if math.isfinite(latency_ms) else 0.0

        with self._lock:
            self._seq += 1
            seq = self._seq
            now_iso = datetime.now(UTC).isoformat()
            trace_id = f"{self.session_id}_s{seq:05d}"
            rec = McpToolTraceRecord(
                trace_id=trace_id,
                session_id=self.session_id,
                seq=seq,
                ts=now_iso,
                tool_name=tool_name,
                tool_category=classify_mcp_tool_category(tool_name),
                arguments=redacted_args,
                status=status,
                error_type=err_type,
                error_message=err_msg,
                latency_ms=safe_latency,
                response=bounded_resp,
                response_truncated=truncated,
                response_sha256=resp_sha,
                linked_experiment_ids=exp_ids,
                linked_run_ids=run_ids,
                linked_incident_ids=inc_ids,
                linked_sweep_ids=sweep_ids,
                idempotency_key=idem_key,
                lab_name=self._cfg.profile.lab_name,
                storage_mode=self._cfg.profile.mode.value,
            )
            line = (
                json.dumps(
                    rec.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            self._session_file.parent.mkdir(parents=True, exist_ok=True)
            with self._session_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                if os.name != "nt":
                    with contextlib.suppress(OSError):
                        os.fsync(fh.fileno())
            self._schedule_remote_sync_locked()
            return rec

    def flush(self, *, timeout_sec: float = 5.0) -> None:
        """Wait for any pending remote ArtifactStore upload to complete."""
        with self._lock:
            thread = self._sync_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_sec)

    def close(self) -> None:
        """Flush pending remote uploads and mark the logger closed."""
        self.flush()
        with self._lock:
            self._closed = True


def _parse_jsonl_bytes(raw_bytes: bytes) -> list[McpToolTraceRecord]:
    records: list[McpToolTraceRecord] = []
    for raw_line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        with contextlib.suppress(Exception):
            records.append(McpToolTraceRecord.model_validate_json(stripped))
    return records


def read_mcp_traces(
    cfg: ReishiConfig,
    *,
    base_dir: Path | None = None,
    artifact_store: ArtifactStore | None = None,
    include_remote: bool = True,
    limit: int | None = None,
) -> list[McpToolTraceRecord]:
    """Read and deduplicate MCP tool traces from local JSONL dir and optional remote ArtifactStore."""
    by_id: dict[str, McpToolTraceRecord] = {}

    trace_root = resolve_path(cfg.mcp.trace_dir, base_dir)
    if trace_root.is_dir():
        for path in sorted(trace_root.rglob("*.jsonl")):
            if not path.is_file():
                continue
            with contextlib.suppress(OSError):
                for rec in _parse_jsonl_bytes(path.read_bytes()):
                    by_id[rec.trace_id] = rec

    eff_store = artifact_store
    if (
        eff_store is None
        and include_remote
        and cfg.mcp.trace_sync_to_artifact_store
        and cfg.profile.mode == StorageMode.REMOTE
    ):
        with contextlib.suppress(Exception):
            eff_store = create_artifact_store(cfg, base_dir=base_dir)

    if eff_store is not None and include_remote:
        with contextlib.suppress(Exception):
            artifacts = eff_store.list_artifacts(prefix=MCP_TRACE_ARTIFACT_PREFIX)
            for art in artifacts:
                if not art.key.endswith(".jsonl"):
                    continue
                with contextlib.suppress(Exception):
                    raw = eff_store.get_bytes(art.key)
                    for rec in _parse_jsonl_bytes(raw):
                        by_id.setdefault(rec.trace_id, rec)

    ordered = sorted(by_id.values(), key=lambda r: (r.ts, r.session_id, r.seq))
    if limit is not None and limit >= 0:
        return ordered[-limit:] if limit > 0 else []
    return ordered


def group_traces_by_session(
    traces: list[McpToolTraceRecord],
) -> dict[str, list[McpToolTraceRecord]]:
    """Group MCP traces by `session_id`, preserving exact execution order within each session."""
    grouped: dict[str, list[McpToolTraceRecord]] = {}
    for rec in traces:
        grouped.setdefault(rec.session_id, []).append(rec)
    for recs in grouped.values():
        recs.sort(key=lambda r: (r.seq, r.ts))
    return grouped


__all__ = [
    "MCP_TRACE_ARTIFACT_PREFIX",
    "MCP_TRACE_SCHEMA_VERSION",
    "McpToolTraceRecord",
    "McpTraceCategory",
    "McpTraceLogger",
    "McpTraceStatus",
    "classify_mcp_tool_category",
    "extract_linked_entity_ids",
    "group_traces_by_session",
    "read_mcp_traces",
    "redact_sensitive_payload",
    "sanitize_mcp_response",
]
