"""Universal multi-format auto-ingestion for training logs, JSON/JSONL, YAML, TOML, and CSV.

Parses heterogeneous real research artifacts into canonical ReiShI archive records
(`Experiment`, `Run`, `EvalSuite`, `Incident`, `ErrorEvent`) and Hive-partitioned Parquet
telemetry (`step_metrics`, `eval_results`, `resource_profiles`, `loss_anomalies`) so
Frontier, Monorepo Log-PPL, Runs & Telemetry, and Incident views auto-populate immediately.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import statistics
import tomllib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExitClassification,
    ExperimentAxis,
    IncidentCategory,
    IncidentStatus,
    RunStatus,
    RunTier,
    SchedulePhase,
    StorageMode,
    Verdict,
)
from reishi.common.flops import nll_to_bpb, nll_to_log_ppl
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.common.provenance import compute_sha256_hex
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    EvalSuiteKind,
    ExperimentCreate,
    ExternalModelUpsert,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.incident_repo import (
    ErrorEventCreate,
    IncidentRepository,
    IncidentResolution,
    IncidentSeverity,
    IncidentUpsert,
)
from reishi.storage.models import ErrorEvent
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher
from reishi.storage.run_evidence import comparable_bpb
from reishi.storage.telemetry_query import DuckDBTelemetryReader

IngestFormat = Literal["auto", "log", "json", "jsonl", "yaml", "toml", "csv", "tsv"]

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".log", ".txt", ".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".toml", ".csv", ".tsv"}
)
_GENERIC_FILENAMES: frozenset[str] = frozenset(
    {
        "train",
        "training",
        "metrics",
        "eval",
        "evals",
        "results",
        "config",
        "summary",
        "run",
        "output",
        "stdout",
        "stderr",
        "log",
        "logs",
    }
)
_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache", ".mypy_cache", "dist"}
)
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_KV_RE = re.compile(
    r"""(?<![A-Za-z0-9_./])([A-Za-z][A-Za-z0-9_./-]{0,40})\s*(?:=|:)\s*([+-]?(?:nan|inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s*(?:%|k|K|m|M|b|B|t|T|ms|s|GB|gb|MB|mb|C|W|tok/s))?)"""
)
_STEP_INLINE_RE = re.compile(r"\b(?:step|iter|iteration|global_step)\s*[=:#\s]\s*(\d+)\b", re.IGNORECASE)
_LAUNCH_BANNER_RE = re.compile(
    r"Launching\s+(EXP-\d+)\s+\[([A-Za-z0-9._-]+)\]\s+@\s+([0-9a-fA-F]+)\s+for\s+([\d,]+)\s+tokens",
    re.IGNORECASE,
)
_DEVICE_LINE_RE = re.compile(r"^Device:\s*(.+?)(?:\s*\(sm_\d+\))?\s*$")
_BACKBONE_PARAMS_RE = re.compile(r"backbone\s*=\s*([\d,]+)\s*params", re.IGNORECASE)
_PIPE_STEP_RE = re.compile(
    r"step\s*=\s*(\d+)/(\d+)\s*\|\s*\+\s*([\d.]+)\s*([kKmMbBtT]?)\s*tok\b",
    re.IGNORECASE,
)
_PIPE_TOK_S_RE = re.compile(
    r"step\s*=\s*([\d.]+)\s*([kKmM]?)\s*\(\s*avg\s*=\s*([\d.]+)\s*([kKmM]?)\s*\)\s*tok/s",
    re.IGNORECASE,
)
_PIPE_MOE_RE = re.compile(r"moe\s*=\s*(\{[^}]+\})")
_PIPE_ELAPSED_MIN_RE = re.compile(r"\|\s*([\d.]+)m\s*$")
_EVAL_BRACKET_RE = re.compile(
    r"\[EVAL\s+step=(\d+)\s+t=([\d.]+)s\s+peak=([\d.]+)GB\]",
    re.IGNORECASE,
)
_TRACEBACK_START_RE = re.compile(r"^Traceback \(most recent call last\):")
_EXC_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Fault|Abort))\s*:\s*(.+)$")
_FATAL_LOG_PATTERNS: tuple[tuple[re.Pattern[str], IncidentCategory, IncidentSeverity, str], ...] = (
    (
        re.compile(r"cuda out of memory|outofmemoryerror|oom\b|cudnn_status_alloc_failed", re.IGNORECASE),
        IncidentCategory.OOM_MEMORY,
        "high",
        "CUDAOutOfMemoryError",
    ),
    (
        re.compile(r"nccl.*(?:timeout|unhandled|error|watchdog)|processgroupnccl|collective.*timed out", re.IGNORECASE),
        IncidentCategory.DISTRIBUTED_NCCL,
        "critical",
        "NCCLRuntimeError",
    ),
    (
        re.compile(r"\bxid\s+\d+|cudaerrorillegaladdress|ecc error|gpu fallen off the bus", re.IGNORECASE),
        IncidentCategory.HARDWARE_DRIVER,
        "critical",
        "HardwareXIDError",
    ),
    (
        re.compile(
            r"triton.*(?:error|compilation failed)|tritoncompilationerror|ptxas.*error|kernel.*mismatch",
            re.IGNORECASE,
        ),
        IncidentCategory.KERNEL_BUG,
        "high",
        "TritonCompilationError",
    ),
    (
        re.compile(
            r"internaltorchdynamoerror|torchdynamo.*error|aspythonconstantnotimplementederror|inductor.*error",
            re.IGNORECASE,
        ),
        IncidentCategory.RUNTIME_CRASH,
        "high",
        "InternalTorchDynamoError",
    ),
    (
        re.compile(r"(?:loss|grad(?:_norm)?)\s*[=:]\s*(?:nan|inf|-inf)\b|detected nan|non-finite loss", re.IGNORECASE),
        IncidentCategory.NUMERICAL_INSTABILITY,
        "high",
        "NaNDivergenceError",
    ),
    (
        re.compile(r"^(?:\[?(?:ERROR|FATAL|CRITICAL)\]?)\s*[:\-]\s*(.+)$", re.IGNORECASE),
        IncidentCategory.RUNTIME_CRASH,
        "high",
        "LogError",
    ),
)
_WARNING_LOG_PATTERNS: tuple[tuple[re.Pattern[str], IncidentCategory, IncidentSeverity, str], ...] = (
    (
        re.compile(
            r"(?:torch\.compile|dynamo|inductor).*(?:recompil|graph break|fallback|cache_size_limit|warning)",
            re.IGNORECASE,
        ),
        IncidentCategory.PERF_DEGRADATION,
        "medium",
        "TorchCompileWarning",
    ),
    (
        re.compile(r"(?:UserWarning|RuntimeWarning|FutureWarning|DeprecationWarning)\s*:\s*(.+)$"),
        IncidentCategory.TOOLING_INFRA,
        "low",
        "PythonWarning",
    ),
    (
        re.compile(r"^(?:\[?(?:WARNING|WARN)\]?)\s*[:\-]\s*(.+)$", re.IGNORECASE),
        IncidentCategory.TOOLING_INFRA,
        "medium",
        "LogWarning",
    ),
    (
        re.compile(r"\b(?:warning|warn)\b.*(?:throttl|slowdown|stall|truncat|overflow|underflow|dropped|retry|timeout|fallback)", re.IGNORECASE),
        IncidentCategory.PERF_DEGRADATION,
        "medium",
        "RuntimeWarning",
    ),
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestArtifactInput(_StrictModel):
    """Single uploaded or pasted file/payload for universal auto-ingestion."""

    filename: str = Field(min_length=1)
    content: str
    format: IngestFormat = "auto"
    source_path: str | None = None


class ParsedErrorSignal(_StrictModel):
    error_type: str
    error_message: str
    category: IncidentCategory = IncidentCategory.RUNTIME_CRASH
    severity: IncidentSeverity = "medium"
    stack_trace: str | None = None
    phase: Literal[
        "dev_local",
        "preflight",
        "kernel_bench",
        "training",
        "eval",
        "data_pipeline",
        "sync_infra",
        "notebook",
    ] = "training"
    line_number: int | None = None
    is_warning: bool = False
    symptom_metrics: dict[str, Any] = Field(default_factory=dict)


class ParsedArtifactBundle(_StrictModel):
    """Intermediate normalized representation extracted from one or more raw artifacts."""

    source_names: list[str] = Field(default_factory=list)
    content_sha256: str
    run_id: str
    experiment_short_code: str | None = None
    title: str
    hypothesis: str
    axis: ExperimentAxis = ExperimentAxis.ARCHITECTURE
    verdict: Verdict | None = None
    diagnosis: str | None = None
    failure_mode_tags: list[str] = Field(default_factory=list)
    status: RunStatus = RunStatus.COMPLETED
    exit_classification: ExitClassification | None = None
    exit_reason: str | None = None
    tier: RunTier = RunTier.T1_PROXY
    schedule_phase: SchedulePhase = SchedulePhase.DECAYED
    hardware_sku: str = "auto-ingested-host"
    eval_suite_id: str = "uncheatable_v1"
    dataset_snapshot_id: str = "auto_ingest_default"
    n_active_params: int = 50_000_000
    n_total_params: int = 50_000_000
    target_tokens: int = 0
    realized_tokens: int = 0
    direct_flops: float = 0.0
    all_in_flops: float = 0.0
    wallclock_gpu_hours: float = 0.0
    mean_mfu: float | None = None
    final_uncheatable_bpb: float | None = None
    final_monorepo_pretrain_log_ppl: float | None = None
    final_monorepo_eval_log_ppl: float | None = None
    m_flop: float | None = None
    m_wallclock: float | None = None
    is_pareto_frontier: bool = False
    base_git_sha: str = "auto-ingest"
    config_json: dict[str, Any] = Field(default_factory=dict)
    step_metrics: list[dict[str, Any]] = Field(default_factory=list)
    eval_results: list[dict[str, Any]] = Field(default_factory=list)
    resource_profiles: list[dict[str, Any]] = Field(default_factory=list)
    loss_anomalies: list[dict[str, Any]] = Field(default_factory=list)
    external_models: list[dict[str, Any]] = Field(default_factory=list)
    error_signals: list[ParsedErrorSignal] = Field(default_factory=list)
    explicit_incidents: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AutoIngestFileResult(_StrictModel):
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


class AutoIngestReport(_StrictModel):
    """Structured receipt emitted by universal auto-ingestion (dry-run or persisted)."""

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
    file_results: list[AutoIngestFileResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _sanitize_id(raw: str, fallback: str = "auto_run") -> str:
    cleaned = _SAFE_ID_RE.sub("-", raw.strip()).strip("-.")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:96]


def _parse_numeric_token(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val
    text = str(raw).strip()
    if not text:
        return None
    lower = text.lower()
    if lower in {"nan", "+nan", "-nan"}:
        return float("nan")
    if lower in {"inf", "+inf", "infinity"}:
        return float("inf")
    if lower in {"-inf", "-infinity"}:
        return float("-inf")

    mult = 1.0
    is_pct = False
    if lower.endswith("tok/s"):
        text = text[:-5].strip()
    elif lower.endswith(("ms", "gb")):
        text = text[:-2].strip()
    elif lower.endswith("mb"):
        text = text[:-2].strip()
        mult = 1.0 / 1024.0
    elif lower.endswith("%"):
        text = text[:-1].strip()
        is_pct = True
    elif lower.endswith(("c", "w", "s")) and len(text) > 1 and text[-2].isdigit():
        text = text[:-1].strip()
    elif len(text) > 1 and text[-1] in {"k", "K", "m", "M", "b", "B", "t", "T"} and (
        text[-2].isdigit() or text[-2] == "."
    ):
        suffix = text[-1].lower()
        text = text[:-1].strip()
        mult = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}[suffix]

    try:
        out = float(text) * mult
    except ValueError:
        return None
    if is_pct:
        return out
    return out


def _finite_float(raw: Any) -> float | None:
    val = _parse_numeric_token(raw)
    if val is None or not math.isfinite(val):
        return None
    return val


def _finite_int(raw: Any) -> int | None:
    val = _finite_float(raw)
    if val is None:
        return None
    return round(val)


def _optional_bool(value: Any) -> bool | None:
    """Handle boolean strings from CSV and logs without treating 'false' as true."""
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None and mapping[k] != "":
            return mapping[k]
    return None


def _flatten_scalar_dict(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flatten_scalar_dict(v, key))
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[key] = v
    return out


def _detect_format(filename: str, content: str, requested: IngestFormat) -> str:
    if requested != "auto":
        return requested
    ext = Path(filename).suffix.lower()
    if ext == ".json":
        return "json"
    if ext in {".jsonl", ".ndjson"}:
        return "jsonl"
    if ext in {".yaml", ".yml"}:
        return "yaml"
    if ext == ".toml":
        return "toml"
    if ext == ".csv":
        return "csv"
    if ext == ".tsv":
        return "tsv"

    stripped = content.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(content)
            return "json"
        except json.JSONDecodeError:
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            if lines and all(ln.startswith("{") for ln in lines[:5]):
                return "jsonl"
    return "log"


def _simple_yaml_fallback(text: str) -> Any:
    """Minimal safe fallback parser for simple key: value YAML when PyYAML is unavailable."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if ":" not in line:
            continue
        key, val_raw = line.split(":", 1)
        key = key.strip().strip('"').strip("'")
        val_str = val_raw.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val_str:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
            continue
        val_clean = val_str.strip('"').strip("'")
        lower = val_clean.lower()
        if lower == "true":
            parent[key] = True
        elif lower == "false":
            parent[key] = False
        elif lower in {"null", "none", "~"}:
            parent[key] = None
        else:
            num = _finite_float(val_clean)
            if num is not None and re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", val_clean):
                parent[key] = int(val_clean) if val_clean.lstrip("+-").isdigit() else num
            else:
                parent[key] = val_clean
    return root


def _parse_yaml_text(text: str) -> Any:
    try:
        import yaml

        docs = [d for d in yaml.safe_load_all(text) if d is not None]
        if not docs:
            return {}
        return docs[0] if len(docs) == 1 else docs
    except ImportError:
        return _simple_yaml_fallback(text)


def _infer_axis(text: str) -> ExperimentAxis:
    lower = text.lower()
    checks: tuple[tuple[tuple[str, ...], ExperimentAxis], ...] = (
        (("muon", "adam", "adamw", "optimizer", "schedule", "wsd", "cooldown", "lr_"), ExperimentAxis.OPTIMIZER_SCHEDULE),
        (("triton", "cuda", "kernel", "flash", "pallas", "gemm"), ExperimentAxis.KERNELS),
        (("fp8", "fp4", "mxfp8", "nvfp4", "bf16", "precision", "quant", "nan"), ExperimentAxis.PRECISION_STABILITY),
        (("attn", "attention", "rope", "mla", "gqa", "lens", "gaussian"), ExperimentAxis.ATTENTION),
        (("corpus", "dataset", "primer", "data_mix", "curriculum", "tokenizer"), ExperimentAxis.CORPUS),
        (("weight", "spectral", "grok", "nudge", "soup", "cpt"), ExperimentAxis.WEIGHT_SPACE),
        (("rlvr", "grpo", "ppo", "dpo", "posttrain", "sft"), ExperimentAxis.POSTTRAIN_RLVR),
        (("nccl", "fsdp", "distributed", "ddp", "pipeline"), ExperimentAxis.SYSTEMS_DISTRIBUTED),
        (("harness", "rsi", "operator", "autonomy"), ExperimentAxis.HARNESS_RSI),
    )
    for keywords, axis in checks:
        if any(kw in lower for kw in keywords):
            return axis
    return ExperimentAxis.ARCHITECTURE


def _infer_suite_kind(eval_suite_id: str) -> EvalSuiteKind:
    lower = eval_suite_id.lower()
    if "monorepo_pretrain" in lower:
        return "monorepo_pretrain"
    if "monorepo_eval" in lower or "monorepo" in lower:
        return "monorepo_eval"
    if "probe" in lower:
        return "micro_probes"
    if "downstream" in lower:
        return "continuous_downstream"
    if "exec" in lower or "rlvr" in lower:
        return "execution_verified"
    return "uncheatable"


def _parse_iso_ts(raw: Any, fallback: datetime) -> datetime:
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=UTC) if raw.tzinfo is None else raw.astimezone(UTC)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 1_000_000_000:
        return datetime.fromtimestamp(float(raw), tz=UTC)
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        except ValueError:
            return fallback
    return fallback


def _extract_metadata_from_dict(
    data: Mapping[str, Any],
    meta: dict[str, Any],
) -> None:
    flat = _flatten_scalar_dict(data)
    key_aliases: dict[str, tuple[str, ...]] = {
        "run_id": ("run_id", "tag", "run.id", "run.run_id", "run_name", "name", "id"),
        "experiment_short_code": ("short_code", "experiment_short_code", "experiment.short_code"),
        "title": ("title", "experiment.title", "experiment_title", "run_title", "name"),
        "hypothesis": ("hypothesis", "experiment.hypothesis", "description", "notes"),
        "axis": ("axis", "experiment.axis", "category"),
        "verdict": ("verdict", "experiment.verdict"),
        "diagnosis": ("diagnosis", "experiment.diagnosis", "summary"),
        "status": ("status", "run.status", "state"),
        "exit_classification": ("exit_classification", "exit_status"),
        "exit_reason": ("exit_reason", "failure_reason"),
        "tier": ("tier", "run.tier"),
        "schedule_phase": ("schedule_phase", "phase", "run.schedule_phase"),
        "hardware_sku": ("hardware_sku", "hardware.sku", "gpu", "gpu_sku", "device"),
        "eval_suite_id": ("eval_suite_id", "eval.suite_id", "suite_id", "benchmark"),
        "dataset_snapshot_id": ("dataset_snapshot_id", "dataset.snapshot_id", "dataset_id"),
        "base_git_sha": ("base_git_sha", "git_sha", "commit", "git.sha"),
        "n_active_params": (
            "n_active_params",
            "bb_params",
            "model.n_active_params",
            "active_params",
            "n_params",
            "model.n_params",
            "params",
            "num_params",
        ),
        "n_total_params": (
            "n_total_params",
            "tot_params",
            "model.n_total_params",
            "total_params",
            "n_params",
            "params",
        ),
        "target_tokens": ("target_tokens", "train.target_tokens", "max_tokens", "total_tokens"),
        "realized_tokens": ("realized_tokens", "tokens_seen", "trained_tokens"),
        "direct_flops": ("direct_flops", "total_flops", "flops", "pretrain_flops"),
        "all_in_flops": ("all_in_flops",),
        "wallclock_gpu_hours": ("wallclock_gpu_hours", "gpu_hours"),
        "mean_mfu": ("mean_mfu", "mfu"),
        "final_uncheatable_bpb": ("final_uncheatable_bpb", "final_bpb"),
        "final_monorepo_pretrain_log_ppl": (
            "final_monorepo_pretrain_log_ppl",
            "monorepo_pretrain_log_ppl",
            "pretrain_log_ppl",
        ),
        "final_monorepo_eval_log_ppl": (
            "final_monorepo_eval_log_ppl",
            "monorepo_eval_log_ppl",
            "eval_log_ppl",
        ),
        "m_flop": ("m_flop", "compute_multiplier"),
        "m_wallclock": ("m_wallclock", "wallclock_multiplier"),
        "is_pareto_frontier": ("is_pareto_frontier", "pareto", "is_pareto"),
    }
    for target_key, aliases in key_aliases.items():
        if target_key in meta and meta[target_key] is not None:
            continue
        val = _first_present(data, aliases)
        if val is None:
            val = _first_present(flat, aliases)
        if val is not None:
            meta[target_key] = val

    # Capture failure_mode_tags list if present
    tags = data.get("failure_mode_tags")
    if isinstance(tags, list):
        existing_tags = meta.setdefault("failure_mode_tags", [])
        for t in tags:
            s = str(t).strip()
            if s and s not in existing_tags:
                existing_tags.append(s)

    # Merge config keys for traceability
    cfg_acc = meta.setdefault("config_json", {})
    for k, v in data.items():
        if k in {
            "steps",
            "step_metrics",
            "metrics",
            "history",
            "eval_results",
            "evals",
            "results",
            "resource_profiles",
            "profiles",
            "anomalies",
            "loss_anomalies",
            "incidents",
            "errors",
            "error_events",
            "external_models",
            "baselines",
            "runs",
        }:
            continue
        if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
            cfg_acc[str(k)] = v


def _classify_and_append_record(
    rec: Mapping[str, Any],
    *,
    run_id: str,
    default_eval_suite: str,
    default_hardware_sku: str,
    default_schedule_phase: str,
    n_active_params: int,
    now: datetime,
    step_metrics: list[dict[str, Any]],
    eval_results: list[dict[str, Any]],
    resource_profiles: list[dict[str, Any]],
    loss_anomalies: list[dict[str, Any]],
    external_models: list[dict[str, Any]],
    error_signals: list[ParsedErrorSignal],
    explicit_incidents: list[dict[str, Any]],
    default_final_step: int = 0,
) -> None:
    # 1. External baseline model record
    if "model_id" in rec and ("estimated_pretraining_flops" in rec or "pretrain_flops" in rec) and "bpb" in rec:
        flops = _finite_float(rec.get("estimated_pretraining_flops") or rec.get("pretrain_flops"))
        bpb = _finite_float(rec.get("bpb"))
        if flops and flops > 0 and bpb is not None:
            prov_raw = str(rec.get("tokens_provenance") or rec.get("flops_source_type") or "estimated").lower()
            external_models.append(
                {
                    "model_id": str(rec["model_id"]).strip(),
                    "eval_suite_id": str(rec.get("eval_suite_id") or default_eval_suite).strip(),
                    "display_name": str(rec.get("display_name") or rec.get("model_name") or rec["model_id"]).strip(),
                    "organization": str(rec.get("organization") or "external").strip(),
                    "tokens_provenance": "published" if prov_raw == "published" else "estimated",
                    "estimated_pretraining_flops": flops,
                    "bpb": bpb,
                }
            )
            return

    # 2. Explicit Incident or ErrorEvent record
    if "symptoms_summary" in rec or ("title" in rec and "category" in rec and ("root_cause" in rec or "severity" in rec)):
        explicit_incidents.append(dict(rec))
        return
    if "error_type" in rec and ("error_message" in rec or "message" in rec):
        msg = str(rec.get("error_message") or rec.get("message") or "").strip()
        if msg:
            err_type = str(rec["error_type"]).strip()
            cat = IncidentCategory.RUNTIME_CRASH
            sev: IncidentSeverity = "medium"
            for pat, p_cat, p_sev, _ in _FATAL_LOG_PATTERNS:
                if pat.search(f"{err_type} {msg}"):
                    cat = p_cat
                    sev = p_sev
                    break
            error_signals.append(
                ParsedErrorSignal(
                    error_type=err_type,
                    error_message=msg[:2000],
                    category=cat,
                    severity=sev,
                    stack_trace=str(rec["stack_trace"])[:8000] if rec.get("stack_trace") else None,
                )
            )
            return

    # 3. Loss anomaly record
    if "anomaly_type" in rec:
        anom_step = _finite_int(_first_present(rec, ("step", "iter", "global_step"))) or 0
        loss_anomalies.append(
            {
                "run_id": str(rec.get("run_id") or run_id),
                "step": anom_step,
                "ts": _parse_iso_ts(rec.get("ts") or rec.get("timestamp"), now),
                "anomaly_type": str(rec["anomaly_type"]).strip(),
                "delta_loss": _finite_float(rec.get("delta_loss")),
                "recovery_steps": _finite_int(rec.get("recovery_steps")),
                "suspected_cause": str(rec["suspected_cause"]) if rec.get("suspected_cause") else None,
                "first_bad_tensor": str(rec["first_bad_tensor"]) if rec.get("first_bad_tensor") else None,
                "batch_hash": str(rec["batch_hash"]) if rec.get("batch_hash") else None,
            }
        )
        return

    rec_run_id = _sanitize_id(str(rec.get("run_id") or rec.get("tag") or run_id), run_id)
    step = _finite_int(_first_present(rec, ("step", "eval_step", "iter", "iteration", "global_step")))
    ts = _parse_iso_ts(_first_present(rec, ("ts", "timestamp", "time", "created_at")), now)
    tokens_seen = _finite_int(
        _first_present(rec, ("tokens_seen", "tokens", "total_tokens", "new_tokens", "realized_tokens", "num_tokens"))
    ) or 0
    direct_flops = _finite_float(_first_present(rec, ("direct_flops", "flops", "total_flops", "cum_flops")))
    if direct_flops is None:
        direct_flops = float(6 * n_active_params * tokens_seen) if (n_active_params > 0 and tokens_seen > 0) else 0.0
    all_in_flops = _finite_float(rec.get("all_in_flops"))
    if all_in_flops is None:
        all_in_flops = direct_flops
    gpu_hours = _finite_float(_first_present(rec, ("wallclock_gpu_hours", "gpu_hours")))
    if gpu_hours is None:
        elapsed_sec = _finite_float(_first_present(rec, ("elapsed_sec", "steady_train_s")))
        gpu_hours = (elapsed_sec / 3600.0) if elapsed_sec is not None else None
    step_gpu_hours = gpu_hours
    # Evaluation rows still require a numeric axis in the historical schema.
    if gpu_hours is None:
        gpu_hours = 0.0
    sched = str(rec.get("schedule_phase") or default_schedule_phase).strip() or default_schedule_phase

    # 3b. OSAI / model1-recipe structured eval lines (`eval_step` + `val_r2`/`val_r3`/`val_r4` or `extrap` / `reasoning_swa`)
    def _summary_step() -> int:
        if step is not None:
            return step
        return max(
            default_final_step,
            max((int(e["step"]) for e in eval_results), default=0),
            max((int(r["step"]) for r in step_metrics), default=0),
        )

    canonical_val_block = (
        rec.get("val_r3_swa")
        or rec.get("val_r3")
        or rec.get("val_r2_swa")
        or rec.get("val_r2")
    )
    if isinstance(canonical_val_block, Mapping):
        ev_step = _summary_step()
        suite_for_osai = str(rec.get("eval_suite_id") or "osai_stem_4dom_v1").strip()
        for dom_key, dom_obj in canonical_val_block.items():
            if not isinstance(dom_obj, Mapping):
                continue
            dom_bpb = _finite_float(dom_obj.get("bpb"))
            if dom_bpb is None:
                continue
            dom_name = "overall" if str(dom_key).lower() == "mean" else str(dom_key).strip().lower()
            eval_results.append(
                {
                    "run_id": rec_run_id,
                    "step": ev_step,
                    "ts": ts,
                    "tokens_seen": tokens_seen,
                    "direct_flops": direct_flops,
                    "all_in_flops": all_in_flops,
                    "wallclock_gpu_hours": gpu_hours,
                    "schedule_phase": sched,
                    "is_wsd_cooldown": False,
                    "eval_suite_id": suite_for_osai,
                    "domain": dom_name,
                    "metric_name": "bpb",
                    "context_mode": "file",
                    "value": dom_bpb,
                }
            )

        # Extrapolation R2 / R4 / R5 / R6 mean BPB points
        for r_key, dom_label in (
            ("val_r2_swa", "r2"),
            ("val_r2", "r2"),
            ("val_r4_swa", "r4"),
            ("val_r4", "r4"),
        ):
            blk = rec.get(r_key)
            if isinstance(blk, Mapping) and isinstance(blk.get("mean"), Mapping):
                mbpb = _finite_float(blk["mean"].get("bpb"))
                if mbpb is not None:
                    eval_results.append(
                        {
                            "run_id": rec_run_id,
                            "step": ev_step,
                            "ts": ts,
                            "tokens_seen": tokens_seen,
                            "direct_flops": direct_flops,
                            "all_in_flops": all_in_flops,
                            "wallclock_gpu_hours": gpu_hours,
                            "schedule_phase": sched,
                            "is_wsd_cooldown": False,
                            "eval_suite_id": "osai_stem_extrap_v1",
                            "domain": dom_label,
                            "metric_name": "bpb",
                            "context_mode": "file",
                            "value": mbpb,
                        }
                    )

    if isinstance(rec.get("extrap"), Mapping):
        ev_step = _summary_step()
        for r_key, r_blk in rec["extrap"].items():
            if not isinstance(r_blk, Mapping):
                continue
            r_norm = str(r_key).strip().lower()
            if r_norm == "r3":
                for dom_key, dom_obj in r_blk.items():
                    if isinstance(dom_obj, Mapping):
                        dom_bpb = _finite_float(dom_obj.get("bpb"))
                        if dom_bpb is not None:
                            dom_name = "overall" if str(dom_key).lower() == "mean" else str(dom_key).strip().lower()
                            eval_results.append(
                                {
                                    "run_id": rec_run_id,
                                    "step": ev_step,
                                    "ts": ts,
                                    "tokens_seen": tokens_seen,
                                    "direct_flops": direct_flops,
                                    "all_in_flops": all_in_flops,
                                    "wallclock_gpu_hours": gpu_hours,
                                    "schedule_phase": sched,
                                    "is_wsd_cooldown": False,
                                    "eval_suite_id": "osai_stem_4dom_v1",
                                    "domain": dom_name,
                                    "metric_name": "bpb",
                                    "context_mode": "file",
                                    "value": dom_bpb,
                                }
                            )
            elif isinstance(r_blk.get("mean"), Mapping):
                mbpb = _finite_float(r_blk["mean"].get("bpb"))
                if mbpb is not None:
                    eval_results.append(
                        {
                            "run_id": rec_run_id,
                            "step": ev_step,
                            "ts": ts,
                            "tokens_seen": tokens_seen,
                            "direct_flops": direct_flops,
                            "all_in_flops": all_in_flops,
                            "wallclock_gpu_hours": gpu_hours,
                            "schedule_phase": sched,
                            "is_wsd_cooldown": False,
                            "eval_suite_id": "osai_stem_extrap_v1",
                            "domain": r_norm,
                            "metric_name": "bpb",
                            "context_mode": "file",
                            "value": mbpb,
                        }
                    )

    reas_block = rec.get("reasoning_swa") or rec.get("reasoning")
    if isinstance(reas_block, Mapping) and isinstance(reas_block.get("R3"), Mapping):
        r3_mean = reas_block["R3"].get("mean")
        if isinstance(r3_mean, Mapping):
            ev_step = _summary_step()
            acc = _finite_float(r3_mean.get("acc"))
            nll = _finite_float(r3_mean.get("nll"))
            for m_name, m_val in (("acc_pct", acc), ("nll", nll)):
                if m_val is not None:
                    eval_results.append(
                        {
                            "run_id": rec_run_id,
                            "step": ev_step,
                            "ts": ts,
                            "tokens_seen": tokens_seen,
                            "direct_flops": direct_flops,
                            "all_in_flops": all_in_flops,
                            "wallclock_gpu_hours": gpu_hours,
                            "schedule_phase": sched,
                            "is_wsd_cooldown": False,
                            "eval_suite_id": "osai_ood_160_v1",
                            "domain": "overall",
                            "metric_name": m_name,
                            "context_mode": "file",
                            "value": m_val,
                        }
                    )

    # Preserve explicit claims for auditing. Only derive a score if it was omitted.
    if "metric_name" in rec:
        metric = str(rec["metric_name"]).strip()
        val = _finite_float(rec.get("value"))
        nll_sum = _finite_float(rec.get("nll_sum"))
        byte_count = _finite_int(rec.get("byte_count"))
        token_count = _finite_int(rec.get("token_count"))
        if rec.get("value") is None and nll_sum is not None and nll_sum >= 0:
            if metric == "bpb" and byte_count and byte_count > 0:
                val = nll_to_bpb(nll_sum, byte_count)
            elif metric == "log_ppl" and token_count and token_count > 0:
                val = nll_to_log_ppl(nll_sum, token_count)
        if val is not None:
            eval_results.append(
                {
                    "run_id": rec_run_id,
                    "step": step if step is not None else 0,
                    "ts": ts,
                    "tokens_seen": tokens_seen,
                    "direct_flops": direct_flops,
                    "all_in_flops": all_in_flops,
                    "wallclock_gpu_hours": gpu_hours,
                    "schedule_phase": sched,
                    "is_wsd_cooldown": _optional_bool(rec.get("is_wsd_cooldown")) is True,
                    "eval_suite_id": str(rec.get("eval_suite_id") or rec.get("suite_id") or default_eval_suite).strip(),
                    "domain": str(rec.get("domain") or "overall").strip() or "overall",
                    "metric_name": metric,
                    "context_mode": str(rec.get("context_mode") or "file").strip(),
                    "value": val,
                    "eval_context_len": _finite_int(rec.get("eval_context_len")),
                    "n_samples": _finite_int(rec.get("n_samples")),
                    "ci_low": _finite_float(rec.get("ci_low")),
                    "ci_high": _finite_float(rec.get("ci_high")),
                    "nll_sum": nll_sum,
                    "byte_count": byte_count,
                    "token_count": token_count,
                }
            )
            return

    # 5. Step telemetry record
    raw_loss = _first_present(rec, ("train_loss", "loss", "ce", "ce_loss", "ce_ema", "nll"))
    raw_bpb = _first_present(rec, ("train_bpb", "bpb"))
    raw_val_bpb = _first_present(rec, ("val_bpb_overall", "val_bpb", "eval_bpb"))
    raw_grad = _first_present(rec, ("grad_norm_global", "grad_norm", "gnorm", "grad_l2"))
    raw_lr = _first_present(rec, ("lr", "learning_rate", "lr_scale"))

    loss_num = _parse_numeric_token(raw_loss)
    bpb_num = _parse_numeric_token(raw_bpb)
    val_bpb_num = _parse_numeric_token(raw_val_bpb)
    grad_num = _parse_numeric_token(raw_grad)

    has_step_signal = any(
        x is not None for x in (loss_num, bpb_num, val_bpb_num, grad_num)
    ) or (step is not None and raw_lr is not None)

    if has_step_signal and ("eval_step" not in rec or val_bpb_num is not None):
        step_val = step if step is not None else len(step_metrics) + 1
        nan_detected = any(
            x is not None and not math.isfinite(x) for x in (loss_num, bpb_num, val_bpb_num, grad_num)
        )
        if nan_detected:
            loss_anomalies.append(
                {
                    "run_id": rec_run_id,
                    "step": step_val,
                    "ts": ts,
                    "anomaly_type": "nan_loss",
                    "delta_loss": None,
                    "suspected_cause": "non_finite_metric_in_ingested_artifact",
                }
            )
        else:
            # Nats/token alone cannot determine BPB. Keep missing observations null.
            lr_val = _finite_float(raw_lr)
            mfu_raw = _finite_float(rec.get("mfu"))
            if mfu_raw is not None and mfu_raw > 1.0:
                mfu_raw = mfu_raw / 100.0
            tok_s = _finite_float(
                _first_present(
                    rec,
                    (
                        "tokens_per_sec_per_gpu",
                        "win_tok_per_s",
                        "tok_per_s",
                        "tok_per_sec",
                        "tok/s",
                        "tokens_per_sec",
                        "tps",
                    ),
                )
            )
            if tok_s is None and rec.get("steady_tok_s_k") is not None:
                sk = _finite_float(rec.get("steady_tok_s_k"))
                if sk is not None:
                    tok_s = sk * 1000.0

            aux_dict: dict[str, Any] = {}
            for aux_k in ("ce_ema", "jepa_ema", "aux", "r", "elapsed_sec", "tok_per_s", "win_tok_per_s"):
                av = _finite_float(rec.get(aux_k))
                if av is not None:
                    aux_dict[aux_k] = av
            moe_val = rec.get("moe")
            if isinstance(moe_val, Mapping):
                for mk, mv in moe_val.items():
                    mf = _finite_float(mv)
                    if mf is not None:
                        aux_dict[f"moe_{mk}"] = mf

            domain_bpbs = rec.get("val_bpb_by_domain") or rec.get("domains")
            step_row: dict[str, Any] = {
                "run_id": rec_run_id,
                "step": step_val,
                "ts": ts,
                "tokens_seen": tokens_seen,
                "direct_flops": direct_flops,
                "all_in_flops": all_in_flops,
                "wallclock_gpu_hours": step_gpu_hours,
                "schedule_phase": sched,
                "is_wsd_cooldown": _optional_bool(rec.get("is_wsd_cooldown")) is True,
                "train_loss": loss_num,
                "train_bpb": bpb_num,
                "val_bpb_overall": float(val_bpb_num) if val_bpb_num is not None else None,
                "val_bpb_by_domain": domain_bpbs if isinstance(domain_bpbs, (dict, str)) else None,
                "aux_losses": aux_dict if aux_dict else None,
                "lr": lr_val,
                "grad_norm_global": float(grad_num) if grad_num is not None else None,
                "nan_inf_count": _finite_int(rec.get("nan_inf_count")) or 0,
                "tokens_per_sec_per_gpu": tok_s,
                "mfu": mfu_raw,
            }
            for key in (
                "loss_p50", "loss_p90", "loss_p99", "pred_entropy", "calibration_gap",
                "decision_tok_nll", "boilerplate_tok_nll", "icl_context_slope", "top1_acc",
                "top5_acc", "true_tok_mrr", "logit_z_loss", "excess_rho_loss",
                "memorization_canary_nll", "grad_clip_rate", "loss_scale", "hfu",
                "joules_per_token", "jit_compile_sec",
            ):
                if key in rec:
                    step_row[key] = _finite_float(rec[key])
            if isinstance(rec.get("aux_losses"), Mapping):
                step_row["aux_losses"] = {**aux_dict, **rec["aux_losses"]}
            if "fp8_overflow_count" in rec:
                step_row["fp8_overflow_count"] = _finite_int(rec["fp8_overflow_count"])
            if isinstance(rec.get("loss_by_pos_bucket"), (dict, str)):
                step_row["loss_by_pos_bucket"] = rec["loss_by_pos_bucket"]
            step_metrics.append(step_row)

            # Auto-emit overall & per-domain eval_results so BPB vs FLOPs graphs populate automatically!
            if val_bpb_num is not None:
                eval_results.append(
                    {
                        "run_id": rec_run_id,
                        "step": step_val,
                        "ts": ts,
                        "tokens_seen": tokens_seen,
                        "direct_flops": direct_flops,
                        "all_in_flops": all_in_flops,
                        "wallclock_gpu_hours": gpu_hours,
                        "schedule_phase": sched,
                        "is_wsd_cooldown": _optional_bool(rec.get("is_wsd_cooldown")) is True,
                        "eval_suite_id": str(rec.get("eval_suite_id") or default_eval_suite).strip(),
                        "domain": str(rec.get("domain") or "overall").strip() or "overall",
                        "metric_name": "bpb",
                        "context_mode": str(rec.get("context_mode") or "file"),
                        "eval_context_len": _finite_int(rec.get("eval_context_len")),
                        "value": float(val_bpb_num),
                        "n_samples": _finite_int(rec.get("eval_n_samples")),
                        "ci_low": _finite_float(rec.get("val_bpb_ci_low")),
                        "ci_high": _finite_float(rec.get("val_bpb_ci_high")),
                        "nll_sum": _finite_float(rec.get("eval_nll_sum")),
                        "byte_count": _finite_int(rec.get("eval_byte_count")),
                        "token_count": _finite_int(rec.get("eval_token_count")),
                    }
                )
            if isinstance(domain_bpbs, Mapping):
                for dom, dom_val in domain_bpbs.items():
                    dom_f = _finite_float(dom_val)
                    if dom_f is not None:
                        eval_results.append(
                            {
                                "run_id": rec_run_id,
                                "step": step_val,
                                "ts": ts,
                                "tokens_seen": tokens_seen,
                                "direct_flops": direct_flops,
                                "all_in_flops": all_in_flops,
                                "wallclock_gpu_hours": gpu_hours,
                                "schedule_phase": sched,
                                "is_wsd_cooldown": _optional_bool(rec.get("is_wsd_cooldown")) is True,
                                "eval_suite_id": str(rec.get("eval_suite_id") or default_eval_suite).strip(),
                                "domain": str(dom).strip() or "overall",
                                "metric_name": "bpb",
                                "context_mode": str(rec.get("context_mode") or "file"),
                                "eval_context_len": _finite_int(rec.get("eval_context_len")),
                                "value": dom_f,
                            }
                        )

    # 6. Monorepo log-PPL metrics if present on row
    pre_ppl = _finite_float(_first_present(rec, ("pretrain_log_ppl", "monorepo_pretrain_log_ppl")))
    eval_ppl = _finite_float(_first_present(rec, ("eval_log_ppl", "monorepo_eval_log_ppl")))
    if pre_ppl is not None:
        eval_results.append(
            {
                "run_id": rec_run_id,
                "step": step if step is not None else len(step_metrics),
                "ts": ts,
                "tokens_seen": tokens_seen,
                "direct_flops": direct_flops,
                "all_in_flops": all_in_flops,
                "wallclock_gpu_hours": gpu_hours,
                "schedule_phase": sched,
                "is_wsd_cooldown": False,
                "eval_suite_id": "monorepo_pretrain_v1",
                "domain": "overall",
                "metric_name": "log_ppl",
                "context_mode": "file",
                "value": pre_ppl,
            }
        )
    if eval_ppl is not None:
        eval_results.append(
            {
                "run_id": rec_run_id,
                "step": step if step is not None else len(step_metrics),
                "ts": ts,
                "tokens_seen": tokens_seen,
                "direct_flops": direct_flops,
                "all_in_flops": all_in_flops,
                "wallclock_gpu_hours": gpu_hours,
                "schedule_phase": sched,
                "is_wsd_cooldown": False,
                "eval_suite_id": "monorepo_eval_v1",
                "domain": "overall",
                "metric_name": "log_ppl",
                "context_mode": "file",
                "value": eval_ppl,
            }
        )

    # 7. Resource profile metrics if present on row
    gpu_sm = _finite_float(_first_present(rec, ("gpu_sm_util_pct", "gpu_util", "sm_util")))
    hbm_gb = _finite_float(_first_present(rec, ("hbm_alloc_gb", "peak_vram_gb", "hbm_gb", "vram_gb", "hbm")))
    step_ms = _finite_float(_first_present(rec, ("step_time_ms", "step_ms", "iter_ms")))
    temp_c = _finite_float(_first_present(rec, ("gpu_temp_c", "temp_c", "temp")))
    power_w = _finite_float(_first_present(rec, ("gpu_power_w", "power_w", "power")))
    comm_ms = _finite_float(_first_present(rec, ("comm_wait_ms", "comm_ms")))
    dl_ms = _finite_float(_first_present(rec, ("dataloader_stall_ms", "data_ms")))
    mfu_rp = _finite_float(rec.get("mfu"))
    if mfu_rp is not None and mfu_rp > 1.0:
        mfu_rp = mfu_rp / 100.0

    measurements: dict[str, Any] = {
        "gpu_sm_util_pct": gpu_sm,
        "hbm_alloc_gb": hbm_gb,
        "step_time_ms": step_ms,
        "comm_wait_ms": comm_ms,
        "dataloader_stall_ms": dl_ms,
        "gpu_temp_c": temp_c,
        "gpu_power_w": power_w,
        "clock_throttled": _optional_bool(rec.get("clock_throttled")),
        "ecc_xid_count": _finite_int(rec.get("ecc_xid_count")),
        "compile_graph_breaks": _finite_int(rec.get("compile_graph_breaks")),
    }
    for key in (
        "tensor_core_util_pct", "accel_matrix_util_pct", "hbm_reserved_gb", "hbm_frag_ratio",
        "hbm_bw_util_pct", "hbm_read_gbps", "hbm_write_gbps", "l2_hit_rate_pct", "pcie_h2d_gbps",
        "pcie_d2h_gbps", "fwd_ms", "bwd_ms", "opt_ms", "checkpoint_pause_ms", "nvlink_gbps",
        "ib_gbps", "accel_fabric_gbps", "comm_algbw_gbps", "comm_busbw_gbps",
        "comm_hidden_overlap_frac", "straggler_skew_ms", "nvme_read_mbps", "nvme_write_mbps",
        "page_cache_hit_pct", "dataloader_tok_per_s_per_core", "wan_tailscale_mbps",
        "wan_rtt_ms", "cpu_util_pct", "host_ram_gb", "tflops_per_watt", "tok_per_sec_per_watt",
    ):
        if key in rec:
            measurements[key] = _finite_float(rec[key])
    for key in ("comm_op_breakdown_json", "pipeline_stage_ms_json"):
        if isinstance(rec.get(key), (dict, str)):
            measurements[key] = rec[key]
    if any(v is not None for v in measurements.values()) or rec.get("hardware_validity_flag"):
        resource_profiles.append(
            {
                "run_id": rec_run_id,
                "step": _summary_step(),
                "ts": ts,
                "node_id": str(rec.get("node_id") or "auto-ingest-node"),
                "hardware_sku": str(rec.get("hardware_sku") or default_hardware_sku),
                "rank": _finite_int(rec.get("rank")) or 0,
                "mfu": mfu_rp,
                "roofline_regime": str(rec["roofline_regime"]) if rec.get("roofline_regime") else None,
                "hardware_validity_flag": str(rec.get("hardware_validity_flag") or "clean"),
                **measurements,
            }
        )


def _extract_from_structured_payload(
    payload: Any,
    meta: dict[str, Any],
    records_out: list[dict[str, Any]],
) -> None:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, Mapping):
                records_out.append(dict(item))
        return
    if not isinstance(payload, Mapping):
        return

    _extract_metadata_from_dict(payload, meta)

    nested_list_keys = (
        "step_metrics",
        "steps",
        "metrics",
        "history",
        "eval_results",
        "evals",
        "results",
        "resource_profiles",
        "profiles",
        "anomalies",
        "loss_anomalies",
        "incidents",
        "errors",
        "error_events",
        "external_models",
        "baselines",
        "runs",
    )
    found_nested = False
    for list_key in nested_list_keys:
        val = payload.get(list_key)
        if isinstance(val, list):
            found_nested = True
            for item in val:
                if isinstance(item, Mapping):
                    merged = dict(item)
                    if list_key in {"eval_results", "evals", "results"}:
                        for field in ("eval_suite_id", "context_mode", "eval_context_len",
                                      "schedule_phase", "is_wsd_cooldown"):
                            if field in payload:
                                merged.setdefault(field, payload[field])
                    if "run_id" not in merged and "run_id" in payload:
                        merged["run_id"] = payload["run_id"]
                    records_out.append(merged)
        elif isinstance(val, Mapping) and list_key in {"evals", "results", "metrics"}:
            # Handle dict-of-domain-scores like {"evals": {"code": 0.42, "math": 0.55}}
            for k, v in val.items():
                if isinstance(v, Mapping):
                    merged = dict(v)
                    merged.setdefault("domain", str(k))
                    records_out.append(merged)
                else:
                    num = _finite_float(v)
                    if num is not None:
                        records_out.append(
                            {
                                "domain": str(k),
                                "metric_name": "bpb",
                                "value": num,
                            }
                        )

    # Also treat top-level dict itself as a metric/eval/incident record if it has metric keys
    if not found_nested or any(
        k in payload for k in ("train_loss", "loss", "train_bpb", "val_bpb", "eval_bpb", "bpb", "metric_name", "symptoms_summary", "error_type")
    ):
        records_out.append(dict(payload))


def _extract_from_raw_log(
    text: str,
    meta: dict[str, Any],
    records_out: list[dict[str, Any]],
    error_signals: list[ParsedErrorSignal],
) -> None:
    lines = text.splitlines()
    idx = 0
    auto_step = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            idx += 1
            continue

        # 1. Capture Python traceback blocks verbatim as high-signal negative error events
        if _TRACEBACK_START_RE.match(stripped):
            tb_lines = [line]
            start_line = idx + 1
            idx += 1
            exc_type = "RuntimeError"
            exc_msg = "Unhandled Python traceback in training log"
            while idx < len(lines):
                nxt = lines[idx]
                tb_lines.append(nxt)
                m_exc = _EXC_LINE_RE.match(nxt.strip())
                if m_exc is not None:
                    exc_type = m_exc.group(1)
                    exc_msg = m_exc.group(2).strip()
                    idx += 1
                    break
                if nxt and not nxt.startswith((" ", "\t")) and len(tb_lines) > 2:
                    break
                idx += 1
            tb_text = "\n".join(tb_lines)[:8000]
            cat = IncidentCategory.RUNTIME_CRASH
            sev: IncidentSeverity = "high"
            for pat, p_cat, p_sev, _ in _FATAL_LOG_PATTERNS:
                if pat.search(tb_text):
                    cat = p_cat
                    sev = p_sev
                    break
            error_signals.append(
                ParsedErrorSignal(
                    error_type=exc_type,
                    error_message=exc_msg[:2000],
                    category=cat,
                    severity=sev,
                    stack_trace=tb_text,
                    line_number=start_line,
                )
            )
            continue

        # 2. Check standalone fatal hardware / OOM / NCCL / NaN / compiler error lines
        matched_fatal = False
        for pat, p_cat, p_sev, p_type in _FATAL_LOG_PATTERNS:
            if pat.search(stripped):
                error_signals.append(
                    ParsedErrorSignal(
                        error_type=p_type,
                        error_message=stripped[:2000],
                        category=p_cat,
                        severity=p_sev,
                        line_number=idx + 1,
                        is_warning=False,
                    )
                )
                matched_fatal = True
                break

        # 2b. Check explicit warning lines (Python warnings, torch.compile warnings, [WARN], etc.)
        if not matched_fatal:
            for w_pat, w_cat, w_sev, w_type in _WARNING_LOG_PATTERNS:
                if w_pat.search(stripped):
                    error_signals.append(
                        ParsedErrorSignal(
                            error_type=w_type,
                            error_message=stripped[:2000],
                            category=w_cat,
                            severity=w_sev,
                            line_number=idx + 1,
                            is_warning=True,
                        )
                    )
                    break

        # 2c. Extract OSAI / model1-recipe launch banners, device info, and backbone param counts
        m_launch = _LAUNCH_BANNER_RE.search(stripped)
        if m_launch:
            meta.setdefault("experiment_short_code", m_launch.group(1))
            meta.setdefault("run_id", m_launch.group(2))
            meta.setdefault("base_git_sha", m_launch.group(3))
            tok_num = _finite_int(m_launch.group(4).replace(",", ""))
            if tok_num:
                meta.setdefault("target_tokens", tok_num)
            idx += 1
            continue
        m_exp_code = re.search(r">>>\s*(EXP-\d+)\b", stripped)
        if m_exp_code:
            meta.setdefault("experiment_short_code", m_exp_code.group(1))
        m_total_steps = re.search(r"\(\s*(\d+)\s+steps\s*@", stripped)
        if m_total_steps:
            meta["total_steps"] = max(int(meta.get("total_steps") or 0), int(m_total_steps.group(1)))
        m_dev = _DEVICE_LINE_RE.match(stripped)
        if m_dev:
            meta.setdefault("hardware_sku", m_dev.group(1).strip())
            idx += 1
            continue
        m_bb = _BACKBONE_PARAMS_RE.search(stripped)
        if m_bb:
            bb_val = _finite_int(m_bb.group(1).replace(",", ""))
            if bb_val:
                meta.setdefault("n_active_params", bb_val)

        # 2d. Parse OSAI [EVAL step=250 t=178.7s peak=17.56GB] lines
        m_eval = _EVAL_BRACKET_RE.search(stripped)
        if m_eval:
            ev_rec: dict[str, Any] = {
                "eval_step": int(m_eval.group(1)),
                "elapsed_sec": float(m_eval.group(2)),
                "peak_vram_gb": float(m_eval.group(3)),
            }
            m_bpb_r3 = re.search(r"bpb_R3\s*=\s*(\{[^}]+\})", stripped)
            if m_bpb_r3:
                try:
                    dom_map = ast.literal_eval(m_bpb_r3.group(1))
                    if isinstance(dom_map, dict):
                        ev_rec["val_r3"] = {
                            str(k): {"bpb": float(v)} for k, v in dom_map.items() if _finite_float(v) is not None
                        }
                except (SyntaxError, ValueError):
                    pass
            m_r3_mean = re.search(r"R3\s*=\s*(\{[^}]+\})", stripped)
            if m_r3_mean:
                try:
                    mean_map = ast.literal_eval(m_r3_mean.group(1))
                    if isinstance(mean_map, dict):
                        ev_rec.setdefault("val_r3", {})["mean"] = mean_map
                except (SyntaxError, ValueError):
                    pass
            records_out.append(ev_rec)
            idx += 1
            continue

        # 2e. Parse OSAI pipe-delimited step lines cleanly (avoids `step= 25.2k tok/s` clobbering `step= 50/914`)
        m_pipe = _PIPE_STEP_RE.search(stripped)
        if m_pipe:
            step_num = int(m_pipe.group(1))
            meta["total_steps"] = max(int(meta.get("total_steps") or 0), int(m_pipe.group(2)))
            tok_scaled = _parse_numeric_token(f"{m_pipe.group(3)}{m_pipe.group(4)}")
            pipe_rec: dict[str, Any] = {
                "step": step_num,
                "tokens_seen": round(tok_scaled) if tok_scaled is not None and math.isfinite(tok_scaled) else 0,
            }
            m_ce = re.search(r"\bce\s*=\s*([+-]?(?:nan|inf|\d+(?:\.\d+)?))", stripped, re.IGNORECASE)
            if m_ce:
                pipe_rec["ce"] = m_ce.group(1)
            m_aux = re.search(r"\baux\s*=\s*([+-]?\d+(?:\.\d+)?)", stripped, re.IGNORECASE)
            if m_aux:
                pipe_rec["aux"] = float(m_aux.group(1))
            m_r = re.search(r"\bR\s*=\s*(\d+)", stripped)
            if m_r:
                pipe_rec["r"] = int(m_r.group(1))
            m_ts = _PIPE_TOK_S_RE.search(stripped)
            if m_ts:
                win_ts = _parse_numeric_token(f"{m_ts.group(1)}{m_ts.group(2)}")
                avg_ts = _parse_numeric_token(f"{m_ts.group(3)}{m_ts.group(4)}")
                if win_ts is not None and math.isfinite(win_ts):
                    pipe_rec["win_tok_per_s"] = win_ts
                if avg_ts is not None and math.isfinite(avg_ts):
                    pipe_rec["tok_per_s"] = avg_ts
            m_moe = _PIPE_MOE_RE.search(stripped)
            if m_moe:
                try:
                    moe_obj = ast.literal_eval(m_moe.group(1))
                    if isinstance(moe_obj, dict):
                        pipe_rec["moe"] = moe_obj
                except (SyntaxError, ValueError):
                    pass
            m_min = _PIPE_ELAPSED_MIN_RE.search(stripped)
            if m_min:
                pipe_rec["elapsed_sec"] = float(m_min.group(1)) * 60.0
            records_out.append(pipe_rec)
            idx += 1
            continue

        # 3. Extract structured key=value metrics from generic training / eval log line
        rec: dict[str, Any] = {}
        m_step = _STEP_INLINE_RE.search(stripped)
        if m_step is not None:
            rec["step"] = int(m_step.group(1))
        for m_kv in _KV_RE.finditer(stripped):
            k_raw = m_kv.group(1).strip().lower().replace("-", "_")
            v_raw = m_kv.group(2).strip()
            rec[k_raw] = v_raw

        # Extract run_id / eval_suite_id if logged as text
        m_run = re.search(r"\brun_id\s*[=:]\s*([A-Za-z0-9._-]+)", stripped)
        if m_run and "run_id" not in meta:
            meta["run_id"] = m_run.group(1)
        m_suite = re.search(r"\b(?:eval_suite_id|suite)\s*[=:]\s*([A-Za-z0-9._-]+)", stripped)
        if m_suite:
            rec["eval_suite_id"] = m_suite.group(1)
            meta.setdefault("eval_suite_id", m_suite.group(1))

        metric_keys = {
            "loss",
            "train_loss",
            "ce",
            "bpb",
            "train_bpb",
            "val_bpb",
            "val_bpb_overall",
            "eval_bpb",
            "eval_log_ppl",
            "pretrain_log_ppl",
            "grad_norm",
            "grad_norm_global",
            "gnorm",
            "mfu",
            "gpu_util",
            "hbm",
            "hbm_gb",
            "step_ms",
            "step_time_ms",
        }
        if any(k in rec for k in metric_keys):
            if "step" not in rec:
                auto_step += 1
                rec["step"] = auto_step
            records_out.append(rec)

        idx += 1


def _detect_telemetry_warnings(
    raw_step_metrics: Sequence[Mapping[str, Any]],
    deduped_steps: Sequence[Mapping[str, Any]],
    loss_anomalies: Sequence[Mapping[str, Any]],
    error_signals: list[ParsedErrorSignal],
    *,
    run_id: str,
) -> None:
    """Detect quantitative training warnings (restarts, compile/throughput stalls, MoE imbalance, loss spikes)."""
    # 1. Restart / duplicate step reset (elapsed_sec drops on repeated step)
    seen_step_elapsed: dict[int, float] = {}
    for row in raw_step_metrics:
        st = int(row["step"])
        aux = row.get("aux_losses")
        elapsed = float(aux["elapsed_sec"]) if isinstance(aux, Mapping) and "elapsed_sec" in aux else None
        if elapsed is None:
            continue
        prev = seen_step_elapsed.get(st)
        if prev is not None and prev - elapsed > 30.0:
            error_signals.append(
                ParsedErrorSignal(
                    error_type="RunRestartOrCompileStallWarning",
                    error_message=(
                        f"Run {run_id} recorded duplicate step={st} with elapsed time resetting from "
                        f"{prev:.1f}s to {elapsed:.1f}s (indicates a crashed/aborted attempt or heavy initial "
                        "torch.compile stall prior to restart)."
                    ),
                    category=IncidentCategory.TOOLING_INFRA,
                    severity="medium",
                    is_warning=True,
                    symptom_metrics={
                        "step": st,
                        "prior_elapsed_sec": round(prev, 2),
                        "restarted_elapsed_sec": round(elapsed, 2),
                    },
                )
            )
            break
        seen_step_elapsed[st] = elapsed

    # 2. Severe throughput drop / torch.compile recompilation stall warning
    tok_s_series: list[tuple[int, float]] = []
    for row in deduped_steps:
        ts_val = row.get("tokens_per_sec_per_gpu")
        if isinstance(ts_val, (int, float)) and math.isfinite(ts_val) and ts_val > 0.0:
            tok_s_series.append((int(row["step"]), float(ts_val)))
    if len(tok_s_series) >= 5:
        median_tok_s = statistics.median(v for _, v in tok_s_series)
        stalls = [(st, v) for st, v in tok_s_series if st > 1 and v < median_tok_s * 0.35]
        if stalls:
            worst_step, worst_val = min(stalls, key=lambda x: x[1])
            stall_steps = [st for st, _ in stalls[:6]]
            error_signals.append(
                ParsedErrorSignal(
                    error_type="ThroughputStallWarning",
                    error_message=(
                        f"Run {run_id} experienced severe throughput drop(s) at step(s) {stall_steps}: "
                        f"step={worst_step} fell to {worst_val:,.0f} tok/s vs steady median {median_tok_s:,.0f} tok/s "
                        f"({(worst_val / median_tok_s) * 100:.1f}% of steady speed; likely torch.compile warmup/recompilation)."
                    ),
                    category=IncidentCategory.PERF_DEGRADATION,
                    severity="medium",
                    is_warning=True,
                    symptom_metrics={
                        "worst_step": worst_step,
                        "worst_tok_per_s": round(worst_val, 1),
                        "median_tok_per_s": round(median_tok_s, 1),
                        "stall_steps": stall_steps,
                    },
                )
            )

    # 3. MoE routing imbalance or dead-expert warning
    imbalance_hits: list[tuple[int, float]] = []
    dead_expert_hits: list[tuple[int, float, float]] = []
    for row in deduped_steps:
        aux = row.get("aux_losses")
        if not isinstance(aux, Mapping):
            continue
        top1 = _finite_float(aux.get("moe_max_top1_pct"))
        min_act = _finite_float(aux.get("moe_min_active"))
        mean_act = _finite_float(aux.get("moe_mean_active"))
        st = int(row["step"])
        if top1 is not None and top1 >= 30.0:
            imbalance_hits.append((st, top1))
        if min_act is not None and mean_act is not None and mean_act > 0 and min_act < mean_act * 0.75:
            dead_expert_hits.append((st, min_act, mean_act))

    if imbalance_hits:
        peak_step, peak_pct = max(imbalance_hits, key=lambda x: x[1])
        error_signals.append(
            ParsedErrorSignal(
                error_type="MoERouterImbalanceWarning",
                error_message=(
                    f"Run {run_id} hit MoE routing concentration warning: max_top1_pct peaked at "
                    f"{peak_pct:.1f}% at step={peak_step} across {len(imbalance_hits)} logged step(s) (>=30% threshold)."
                ),
                category=IncidentCategory.NUMERICAL_INSTABILITY,
                severity="low",
                is_warning=True,
                symptom_metrics={
                    "peak_step": peak_step,
                    "peak_max_top1_pct": round(peak_pct, 2),
                    "exceedance_steps": [st for st, _ in imbalance_hits[:10]],
                },
            )
        )

    if dead_expert_hits:
        d_step, d_min, d_mean = dead_expert_hits[0]
        error_signals.append(
            ParsedErrorSignal(
                error_type="MoEExpertCollapseWarning",
                error_message=(
                    f"Run {run_id} observed dropped MoE active experts at step={d_step}: "
                    f"min_active={d_min:.1f} vs mean_active={d_mean:.1f}."
                ),
                category=IncidentCategory.NUMERICAL_INSTABILITY,
                severity="high",
                is_warning=True,
                symptom_metrics={"step": d_step, "min_active": d_min, "mean_active": d_mean},
            )
        )

    # 4. Promote statistical loss spikes into warning incidents too
    for anom in loss_anomalies:
        if anom.get("anomaly_type") == "loss_spike":
            error_signals.append(
                ParsedErrorSignal(
                    error_type="LossSpikeWarning",
                    error_message=(
                        f"Loss spike detected in {run_id} at step={anom.get('step')}: "
                        f"delta_loss={anom.get('delta_loss')} ({anom.get('suspected_cause')})."
                    ),
                    category=IncidentCategory.NUMERICAL_INSTABILITY,
                    severity="medium",
                    is_warning=True,
                    symptom_metrics={
                        "step": anom.get("step"),
                        "delta_loss": anom.get("delta_loss"),
                    },
                )
            )


def _detect_statistical_loss_spikes(
    step_metrics: list[dict[str, Any]],
    loss_anomalies: list[dict[str, Any]],
) -> None:
    """Detect real loss spikes (>2.5x rolling median and delta > 0.5) as negative telemetry signals."""
    existing_steps = {int(a["step"]) for a in loss_anomalies}
    history: list[float] = []
    for row in sorted(step_metrics, key=lambda r: int(r["step"])):
        if row.get("train_loss") is None:
            continue
        loss = float(row["train_loss"])
        step = int(row["step"])
        if len(history) >= 5:
            window = history[-20:]
            med = statistics.median(window)
            if med > 0.05 and loss > med * 2.5 and (loss - med) > 0.5 and step not in existing_steps:
                loss_anomalies.append(
                    {
                        "run_id": row["run_id"],
                        "step": step,
                        "ts": row["ts"],
                        "anomaly_type": "loss_spike",
                        "delta_loss": float(loss - med),
                        "suspected_cause": f"auto_detected_loss_spike_vs_median_{med:.4f}",
                    }
                )
                existing_steps.add(step)
        if math.isfinite(loss) and loss > 0.0:
            history.append(loss)


def parse_artifacts_to_bundle(
    artifacts: Sequence[IngestArtifactInput],
    *,
    run_id_override: str | None = None,
    experiment_short_code_override: str | None = None,
    eval_suite_override: str | None = None,
    axis_override: ExperimentAxis | None = None,
    hardware_sku_default: str = "auto-ingested-host",
    default_eval_suite_id: str = "uncheatable_v1",
) -> tuple[ParsedArtifactBundle, dict[str, str]]:
    """Parse one or more heterogeneous files (`.log`, `.json`, `.jsonl`, `.yaml`, `.toml`, `.csv`) into a normalized bundle."""
    if not artifacts:
        raise ValueError("At least one artifact must be supplied for auto-ingestion.")

    now = datetime.now(UTC)
    meta: dict[str, Any] = {}
    raw_records: list[dict[str, Any]] = []
    error_signals: list[ParsedErrorSignal] = []
    warnings: list[str] = []
    detected_formats: dict[str, str] = {}
    hash_parts: list[str] = []

    # Parse raw logs first, then JSONL/CSV streams, then summary JSON/YAML/TOML reports last so summary rows resolve final_step accurately.
    def _artifact_sort_rank(art: IngestArtifactInput) -> tuple[int, str]:
        fmt = _detect_format(art.filename, art.content, art.format)
        if fmt == "log":
            return (0, art.filename)
        if fmt in {"jsonl", "csv", "tsv"}:
            return (1, art.filename)
        return (2, art.filename)

    ordered_artifacts = sorted(artifacts, key=_artifact_sort_rank)
    for art in ordered_artifacts:
        fmt = _detect_format(art.filename, art.content, art.format)
        detected_formats[art.filename] = fmt
        hash_parts.append(f"{art.filename}:{compute_sha256_hex(art.content)}")

        try:
            if fmt == "json":
                payload = json.loads(art.content)
                _extract_from_structured_payload(payload, meta, raw_records)
            elif fmt == "jsonl":
                for line_no, raw_line in enumerate(art.content.splitlines(), start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        warnings.append(f"{art.filename}:{line_no}: skipped malformed JSONL line ({exc})")
                        continue
                    _extract_from_structured_payload(obj, meta, raw_records)
            elif fmt == "yaml":
                payload = _parse_yaml_text(art.content)
                _extract_from_structured_payload(payload, meta, raw_records)
            elif fmt == "toml":
                payload = tomllib.loads(art.content)
                _extract_from_structured_payload(payload, meta, raw_records)
            elif fmt in {"csv", "tsv"}:
                delim = "\t" if fmt == "tsv" else ","
                reader = csv.DictReader(io.StringIO(art.content), delimiter=delim)
                for row in reader:
                    cleaned = {
                        k.strip(): v.strip()
                        for k, v in row.items()
                        if k is not None and v is not None and v.strip() != ""
                    }
                    if cleaned:
                        raw_records.append(cleaned)
            else:
                _extract_from_raw_log(art.content, meta, raw_records, error_signals)
        except Exception as exc:
            warnings.append(f"Failed to parse '{art.filename}' as {fmt}: {exc}")

    combined_sha = compute_sha256_hex("|".join(sorted(hash_parts)))

    # Resolve run_id cleanly from override -> metadata -> meaningful path/stem
    first_art = artifacts[0]
    stem = Path(first_art.filename).stem
    if stem.lower() in _GENERIC_FILENAMES and first_art.source_path:
        parent_name = Path(first_art.source_path).parent.name
        if parent_name and parent_name not in {".", "..", "/"}:
            stem = parent_name
    fallback_run_id = _sanitize_id(f"{stem}-{combined_sha[:8]}", f"auto-{combined_sha[:10]}")
    resolved_run_id = _sanitize_id(
        run_id_override or str(meta.get("run_id") or "") or fallback_run_id,
        fallback_run_id,
    )

    resolved_eval_suite = (
        eval_suite_override
        or str(meta.get("eval_suite_id") or "").strip()
        or default_eval_suite_id
    )
    resolved_sku = str(meta.get("hardware_sku") or "").strip() or hardware_sku_default or "auto-ingested-host"

    n_active = _finite_int(meta.get("n_active_params")) or 50_000_000
    if n_active <= 0:
        n_active = 50_000_000
    n_total = _finite_int(meta.get("n_total_params")) or n_active
    if n_total < n_active:
        n_total = n_active

    sched_raw = str(meta.get("schedule_phase") or SchedulePhase.DECAYED.value).strip()
    try:
        schedule_phase = SchedulePhase(sched_raw)
    except ValueError:
        schedule_phase = SchedulePhase.DECAYED

    tier_raw = str(meta.get("tier") or RunTier.T1_PROXY.value).strip()
    try:
        tier = RunTier(tier_raw)
    except ValueError:
        tier = RunTier.T1_PROXY

    step_metrics: list[dict[str, Any]] = []
    eval_results: list[dict[str, Any]] = []
    resource_profiles: list[dict[str, Any]] = []
    loss_anomalies: list[dict[str, Any]] = []
    external_models: list[dict[str, Any]] = []
    explicit_incidents: list[dict[str, Any]] = []

    default_final_step = _finite_int(meta.get("total_steps")) or 0
    for rec in raw_records:
        _classify_and_append_record(
            rec,
            run_id=resolved_run_id,
            default_eval_suite=resolved_eval_suite,
            default_hardware_sku=resolved_sku,
            default_schedule_phase=schedule_phase.value,
            n_active_params=_finite_int(meta.get("n_active_params")) or 0,
            now=now,
            step_metrics=step_metrics,
            eval_results=eval_results,
            resource_profiles=resource_profiles,
            loss_anomalies=loss_anomalies,
            external_models=external_models,
            error_signals=error_signals,
            explicit_incidents=explicit_incidents,
            default_final_step=default_final_step,
        )

    raw_step_metrics = list(step_metrics)
    _detect_statistical_loss_spikes(step_metrics, loss_anomalies)

    # Deduplicate step_metrics by step (keep latest higher-precision structured row) and sort ascending
    if step_metrics:
        by_step: dict[int, dict[str, Any]] = {}
        for row in step_metrics:
            by_step[int(row["step"])] = row
        step_metrics = [by_step[s] for s in sorted(by_step)]

    # Collapse exact repeats but retain conflicting scores for the integrity auditor.
    if eval_results:
        by_ev: dict[tuple[int, str, str, str, str, int | None, str, bool, float], dict[str, Any]] = {}
        for er in eval_results:
            ev_key = (
                int(er["step"]),
                str(er["eval_suite_id"]),
                str(er["domain"]),
                str(er["metric_name"]),
                str(er["context_mode"]),
                er.get("eval_context_len"),
                er["schedule_phase"],
                er["is_wsd_cooldown"],
                float(er["value"]),
            )
            # Prefer the measurement with arithmetic evidence over a bare summary.
            old = by_ev.get(ev_key)
            if old is None or old.get("nll_sum") is None or er.get("nll_sum") is not None:
                by_ev[ev_key] = er
        eval_results = list(by_ev.values())

    # Rank IDs may be local to a worker, so include the node in the observation key.
    if resource_profiles:
        by_rp: dict[tuple[int, str, int], dict[str, Any]] = {}
        for rp in resource_profiles:
            by_rp[(int(rp["step"]), str(rp["node_id"]), int(rp["rank"]))] = rp
        resource_profiles = [by_rp[k] for k in sorted(by_rp)]

    # Do not flatten competing evaluation protocols into a single training curve.
    if step_metrics and eval_results:
        candidates = [
            er for er in eval_results
            if er["metric_name"] == "bpb"
            and _infer_suite_kind(er["eval_suite_id"]) == "uncheatable"
            and (eval_suite_override is None or er["eval_suite_id"] == eval_suite_override)
            and er["domain"] not in {"r2", "r4", "r5", "r6"}
        ]
        protocols = {
            (er["eval_suite_id"], er["context_mode"], er.get("eval_context_len"),
             er["schedule_phase"], er["is_wsd_cooldown"])
            for er in candidates
        }
        if len(protocols) == 1:
            values: dict[int, dict[str, set[float]]] = {}
            for er in candidates:
                scores = values.setdefault(er["step"], {})
                scores.setdefault(er["domain"], set()).add(er["value"])
            for row in step_metrics:
                scores = values.get(row["step"], {})
                unique = {dom: next(iter(v)) for dom, v in scores.items() if len(v) == 1}
                overall = unique.pop("overall", None)
                if row.get("val_bpb_overall") is None:
                    row["val_bpb_overall"] = overall
                if row.get("val_bpb_by_domain") is None and unique:
                    row["val_bpb_by_domain"] = unique

    # Detect quantitative training warnings (restarts, compile/throughput stalls, MoE imbalance, spikes)
    _detect_telemetry_warnings(
        raw_step_metrics,
        step_metrics,
        loss_anomalies,
        error_signals,
        run_id=resolved_run_id,
    )

    # Derive summary metrics from ingested rows
    realized_tokens = _finite_int(meta.get("realized_tokens")) or 0
    direct_flops = _finite_float(meta.get("direct_flops")) or 0.0
    all_in_flops = _finite_float(meta.get("all_in_flops")) or direct_flops
    gpu_hours = _finite_float(meta.get("wallclock_gpu_hours")) or 0.0

    if step_metrics:
        max_step_tokens = max(int(r["tokens_seen"]) for r in step_metrics)
        max_step_flops = max(float(r["direct_flops"]) for r in step_metrics)
        max_step_all_in = max(float(r["all_in_flops"]) for r in step_metrics)
        max_step_gh = max(float(r["wallclock_gpu_hours"] or 0.0) for r in step_metrics)
        realized_tokens = max(realized_tokens, max_step_tokens)
        direct_flops = max(direct_flops, max_step_flops)
        all_in_flops = max(all_in_flops, max_step_all_in, direct_flops)
        gpu_hours = max(gpu_hours, max_step_gh)

    if eval_results:
        max_ev_tokens = max(int(r["tokens_seen"]) for r in eval_results)
        max_ev_flops = max(float(r["direct_flops"]) for r in eval_results)
        realized_tokens = max(realized_tokens, max_ev_tokens)
        direct_flops = max(direct_flops, max_ev_flops)
        all_in_flops = max(all_in_flops, direct_flops)

    target_tokens = _finite_int(meta.get("target_tokens")) or realized_tokens

    final_bpb = _finite_float(meta.get("final_uncheatable_bpb"))
    bpb_evals = comparable_bpb(
        (r for r in eval_results if _infer_suite_kind(r["eval_suite_id"]) == "uncheatable"),
        suite_id=eval_suite_override,
    )
    if bpb_evals and final_bpb is None:
        final_bpb = float(bpb_evals[-1]["value"])

    final_pre_ppl = _finite_float(meta.get("final_monorepo_pretrain_log_ppl"))
    final_eval_ppl = _finite_float(meta.get("final_monorepo_eval_log_ppl"))
    for r in eval_results:
        if r["metric_name"] == "log_ppl":
            if "pretrain" in str(r["eval_suite_id"]).lower():
                final_pre_ppl = float(r["value"])
            elif "monorepo" in str(r["eval_suite_id"]).lower():
                final_eval_ppl = float(r["value"])

    mfu_vals = [float(r["mfu"]) for r in step_metrics if r.get("mfu") is not None] + [
        float(r["mfu"]) for r in resource_profiles if r.get("mfu") is not None
    ]
    mean_mfu = _finite_float(meta.get("mean_mfu"))
    if mean_mfu is None and mfu_vals:
        mean_mfu = float(sum(mfu_vals) / len(mfu_vals))
    if mean_mfu is not None and mean_mfu > 1.0:
        mean_mfu = mean_mfu / 100.0

    # Infer failure / status / exit_classification honestly from fatal negative signals (warnings do NOT mark a run failed)
    fatal_errors = [e for e in error_signals if not e.is_warning]
    has_nan_anomaly = any(a.get("anomaly_type") == "nan_loss" for a in loss_anomalies)
    has_oom = any(e.category == IncidentCategory.OOM_MEMORY for e in fatal_errors)
    has_nccl = any(e.category == IncidentCategory.DISTRIBUTED_NCCL for e in fatal_errors)
    has_fatal_error = bool(fatal_errors)

    status_raw = str(meta.get("status") or "").strip().lower()
    run_status: RunStatus
    if status_raw:
        try:
            run_status = RunStatus(status_raw)
        except ValueError:
            run_status = RunStatus.FAILED if (has_fatal_error or has_nan_anomaly) else RunStatus.COMPLETED
    else:
        run_status = RunStatus.FAILED if (has_fatal_error or has_nan_anomaly) else RunStatus.COMPLETED

    exit_cls: ExitClassification | None = None
    exit_cls_raw = str(meta.get("exit_classification") or "").strip().lower()
    if exit_cls_raw:
        try:
            exit_cls = ExitClassification(exit_cls_raw)
        except ValueError:
            exit_cls = None
    if exit_cls is None:
        if has_oom:
            exit_cls = ExitClassification.OOM
        elif has_nccl:
            exit_cls = ExitClassification.NCCL_DEADLOCK
        elif has_nan_anomaly:
            exit_cls = ExitClassification.NAN_DIVERGENCE
        elif has_fatal_error:
            exit_cls = ExitClassification.CODE_ERROR
        elif run_status == RunStatus.COMPLETED:
            exit_cls = ExitClassification.CLEAN

    exit_reason = str(meta.get("exit_reason") or "").strip() or (
        fatal_errors[0].error_message[:300] if fatal_errors else None
    )

    title = str(meta.get("title") or "").strip() or f"Auto-ingested run {resolved_run_id}"
    hypothesis = (
        str(meta.get("hypothesis") or "").strip()
        or f"Auto-ingested telemetry from {', '.join(a.filename for a in artifacts)}."
    )

    axis = axis_override
    if axis is None:
        raw_axis = str(meta.get("axis") or "").strip().lower()
        try:
            axis = ExperimentAxis(raw_axis)
        except ValueError:
            axis = _infer_axis(f"{title} {hypothesis} {resolved_run_id}")

    verdict: Verdict | None = None
    raw_verdict = str(meta.get("verdict") or "").strip().lower()
    if raw_verdict:
        try:
            verdict = Verdict(raw_verdict)
        except ValueError:
            verdict = None
    elif run_status == RunStatus.FAILED:
        verdict = Verdict.REFUTED

    failure_tags: list[str] = list(meta.get("failure_mode_tags") or [])
    if has_nan_anomaly and "nan_divergence" not in failure_tags:
        failure_tags.append("nan_divergence")
    if has_oom and "oom" not in failure_tags:
        failure_tags.append("oom")
    if has_nccl and "nccl_deadlock" not in failure_tags:
        failure_tags.append("nccl_deadlock")

    config_json = dict(meta.get("config_json") or {})
    config_json["_auto_ingest_sources"] = [a.filename for a in artifacts]
    config_json["_auto_ingest_sha256"] = combined_sha

    bundle = ParsedArtifactBundle(
        source_names=[a.filename for a in artifacts],
        content_sha256=combined_sha,
        run_id=resolved_run_id,
        experiment_short_code=experiment_short_code_override or (
            str(meta["experiment_short_code"]).strip() if meta.get("experiment_short_code") else None
        ),
        title=title,
        hypothesis=hypothesis,
        axis=axis,
        verdict=verdict,
        diagnosis=str(meta["diagnosis"]).strip() if meta.get("diagnosis") else exit_reason,
        failure_mode_tags=failure_tags,
        status=run_status,
        exit_classification=exit_cls,
        exit_reason=exit_reason,
        tier=tier,
        schedule_phase=schedule_phase,
        hardware_sku=resolved_sku,
        eval_suite_id=resolved_eval_suite,
        dataset_snapshot_id=str(meta.get("dataset_snapshot_id") or "auto_ingest_default").strip(),
        n_active_params=n_active,
        n_total_params=n_total,
        target_tokens=target_tokens,
        realized_tokens=realized_tokens,
        direct_flops=direct_flops,
        all_in_flops=all_in_flops,
        wallclock_gpu_hours=gpu_hours,
        mean_mfu=mean_mfu,
        final_uncheatable_bpb=final_bpb,
        final_monorepo_pretrain_log_ppl=final_pre_ppl,
        final_monorepo_eval_log_ppl=final_eval_ppl,
        m_flop=_finite_float(meta.get("m_flop")),
        m_wallclock=_finite_float(meta.get("m_wallclock")),
        is_pareto_frontier=bool(meta.get("is_pareto_frontier", False)),
        base_git_sha=str(meta.get("base_git_sha") or "auto-ingest").strip(),
        config_json=config_json,
        step_metrics=step_metrics,
        eval_results=eval_results,
        resource_profiles=resource_profiles,
        loss_anomalies=loss_anomalies,
        external_models=external_models,
        error_signals=error_signals,
        explicit_incidents=explicit_incidents,
        warnings=warnings,
    )
    return bundle, detected_formats


_REPLAY_KEYS = {
    "step_metrics": ("step",),
    "eval_results": (
        "step", "eval_suite_id", "domain", "metric_name", "context_mode", "eval_context_len",
        "schedule_phase", "is_wsd_cooldown", "value", "nll_sum", "byte_count", "token_count",
        "n_samples", "ci_low", "ci_high",
    ),
    "resource_profiles": ("step", "node_id", "rank"),
    "loss_anomalies": ("step", "anomaly_type"),
}


def _exclude_replays(
    reader: DuckDBTelemetryReader,
    table: str,
    run_id: str,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Check the incoming step range against all pages, retaining new evaluation evidence."""
    if not rows:
        return []
    columns = _REPLAY_KEYS[table]
    keys = [tuple(row.get(col) for col in columns) for row in rows]
    first_step = min(int(row["step"]) for row in rows)
    last_step = max(int(row["step"]) for row in rows)
    unseen = set(keys)
    escaped = run_id.replace("'", "''")
    sql = (
        f"SELECT DISTINCT {', '.join(columns)} FROM {table} WHERE run_id = '{escaped}' "
        f"AND step BETWEEN {first_step} AND {last_step} ORDER BY ALL"
    )
    offset = 0
    while unseen:
        page = reader.query_metrics_sql(
            f"{sql} OFFSET {offset}", limit=10_000, max_bytes=4 * 1024 * 1024,
        )
        unseen.difference_update(tuple(row) for row in page.rows)
        if not page.truncated:
            break
        if not page.rows:
            raise ValueError(f"A {table} replay key exceeds the query byte limit")
        offset += len(page.rows)
    return [row for key, row in zip(keys, rows, strict=True) if key in unseen]


class UniversalAutoIngester:
    """Persists parsed multi-format artifacts into ReiShI Postgres/SQLite + Parquet/S3."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        db: DatabaseManager | None = None,
        flusher: TelemetrySpoolFlusher | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._owns_db = db is None
        self._db = (
            db
            if db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=base_dir)
        )
        self._archive = ArchiveRepository(self._db)
        self._incidents = IncidentRepository(self._db)
        self._flusher = flusher

    def close(self) -> None:
        if self._owns_db:
            self._db.dispose()

    def _state_path(self) -> Path:
        return resolve_path(self._cfg.auto_ingest.state_file, self._base_dir)

    def _load_state(self) -> dict[str, dict[str, Any]]:
        path = self._state_path()
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_state(self, state: dict[str, dict[str, Any]]) -> None:
        path = self._state_path()
        atomic_write_text(path, json.dumps(state, indent=2, sort_keys=True))

    def _ensure_prereqs(self, bundle: ParsedArtifactBundle) -> str:
        # Dataset snapshot
        self._archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id=bundle.dataset_snapshot_id,
                name=f"Auto-Ingested Corpus ({bundle.dataset_snapshot_id})",
                tokenizer_id="auto_ingest",
                tokenizer_hash=compute_sha256_hex(bundle.dataset_snapshot_id),
                total_tokens=max(1, bundle.target_tokens or bundle.realized_tokens or 1_000_000),
                mixture_spec={"auto_ingested": 1.0},
            ),
            update_existing=False,
        )

        # Env fingerprint
        fp_hash = f"fp_auto_{compute_sha256_hex(f'{bundle.hardware_sku}:{bundle.dataset_snapshot_id}')[:16]}"
        self._archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash=fp_hash,
                hardware_sku=bundle.hardware_sku,
                gpu_count=1,
                interconnect="local",
                container_digest="auto-ingest",
                framework_version="auto-ingest",
                driver_or_runtime_version="auto-ingest",
                dataset_snapshot_id=bundle.dataset_snapshot_id,
                tokenizer_hash=compute_sha256_hex(bundle.dataset_snapshot_id),
                eval_harness_sha=compute_sha256_hex("auto-ingest-harness"),
                dataloader_seed=0,
            ),
            update_existing=False,
        )

        # Eval suites referenced by bundle & eval rows
        suite_ids: set[str] = {bundle.eval_suite_id}
        for row in bundle.eval_results:
            suite_ids.add(str(row["eval_suite_id"]))
        for ext in bundle.external_models:
            suite_ids.add(str(ext["eval_suite_id"]))
        for suite_id in sorted(suite_ids):
            self._archive.upsert_eval_suite(
                EvalSuiteCreate(
                    eval_suite_id=suite_id,
                    suite_kind=_infer_suite_kind(suite_id),
                    manifest_sha256=compute_sha256_hex(f"suite:{suite_id}"),
                ),
                update_existing=False,
            )
        return fp_hash

    def ingest_artifacts(
        self,
        artifacts: Sequence[IngestArtifactInput],
        *,
        run_id: str | None = None,
        experiment_short_code: str | None = None,
        eval_suite_id: str | None = None,
        axis: ExperimentAxis | None = None,
        dry_run: bool = False,
        auto_create_incidents: bool | None = None,
    ) -> AutoIngestReport:
        """Parse and optionally persist a batch of raw artifacts (logs/json/yaml/toml/csv)."""
        default_sku = (
            self._cfg.auto_ingest.default_hardware_sku
            or self._cfg.runner.bare_metal_torchrun.hardware_sku
            or "auto-ingested-host"
        )
        bundle, detected_formats = parse_artifacts_to_bundle(
            artifacts,
            run_id_override=run_id,
            experiment_short_code_override=experiment_short_code,
            eval_suite_override=eval_suite_id,
            axis_override=axis,
            hardware_sku_default=default_sku,
            default_eval_suite_id=self._cfg.auto_ingest.default_eval_suite_id,
        )

        create_inc = (
            self._cfg.auto_ingest.auto_create_incidents
            if auto_create_incidents is None
            else auto_create_incidents
        )

        # Resolve existing Run / Experiment up front so both dry-run and live mode accurately preview & avoid clobbering
        existing_run = self._archive.get_run(bundle.run_id)

        # Deduplicate against already-persisted Parquet rows for existing runs so charts never get duplicate points
        steps_to_write = list(bundle.step_metrics)
        evals_to_write = list(bundle.eval_results)
        profiles_to_write = list(bundle.resource_profiles)
        anomalies_to_write = list(bundle.loss_anomalies)
        if existing_run is not None and any((steps_to_write, evals_to_write, profiles_to_write, anomalies_to_write)):
            with DuckDBTelemetryReader.from_config(self._cfg, base_dir=self._base_dir) as reader:
                rid = bundle.run_id
                steps_to_write = _exclude_replays(reader, "step_metrics", rid, steps_to_write)
                evals_to_write = _exclude_replays(reader, "eval_results", rid, evals_to_write)
                profiles_to_write = _exclude_replays(reader, "resource_profiles", rid, profiles_to_write)
                anomalies_to_write = _exclude_replays(reader, "loss_anomalies", rid, anomalies_to_write)

        if dry_run:
            file_results = [
                AutoIngestFileResult(
                    filename=art.filename,
                    detected_format=detected_formats.get(art.filename, "log"),
                    run_id=bundle.run_id,
                    experiment_short_code=bundle.experiment_short_code,
                    step_metrics_rows=len(steps_to_write) if i == 0 else 0,
                    eval_results_rows=len(evals_to_write) if i == 0 else 0,
                    resource_profile_rows=len(profiles_to_write) if i == 0 else 0,
                    loss_anomalies_rows=len(anomalies_to_write) if i == 0 else 0,
                    incidents_created_or_linked=(
                        len(bundle.explicit_incidents) + (len(bundle.error_signals) if create_inc else 0)
                    )
                    if i == 0
                    else 0,
                    error_events_logged=len(bundle.error_signals) if i == 0 else 0,
                    external_models_upserted=len(bundle.external_models) if i == 0 else 0,
                    warnings=list(bundle.warnings) if i == 0 else [],
                )
                for i, art in enumerate(artifacts)
            ]
            return AutoIngestReport(
                dry_run=True,
                files_processed=len(artifacts),
                step_metrics_written=len(steps_to_write),
                eval_results_written=len(evals_to_write),
                resource_profiles_written=len(profiles_to_write),
                loss_anomalies_written=len(anomalies_to_write),
                error_events_logged=len(bundle.error_signals),
                incidents_created_or_linked=len(bundle.explicit_incidents)
                + (len(bundle.error_signals) if create_inc else 0),
                external_models_upserted=len(bundle.external_models),
                affected_run_ids=[bundle.run_id],
                file_results=file_results,
                warnings=list(bundle.warnings),
            )

        exp_created = 0
        exp_updated = 0
        runs_created = 0
        runs_updated = 0

        # Ensure prerequisite dataset/env/eval_suite rows only when creating a new run (avoid polluting existing runs)
        fp_hash = ""
        if existing_run is None:
            fp_hash = self._ensure_prereqs(bundle)
        else:
            for suite_id in sorted(
                {str(row["eval_suite_id"]) for row in evals_to_write}
                | {str(ext["eval_suite_id"]) for ext in bundle.external_models}
            ):
                self._archive.upsert_eval_suite(
                    EvalSuiteCreate(
                        eval_suite_id=suite_id,
                        suite_kind=_infer_suite_kind(suite_id),
                        manifest_sha256=compute_sha256_hex(f"suite:{suite_id}"),
                    ),
                    update_existing=False,
                )

        exp_obj = None
        if existing_run is not None:
            exp_obj = self._archive.get_experiment(existing_run.experiment_id)
        if exp_obj is None and bundle.experiment_short_code:
            exp_obj = self._archive.get_experiment(bundle.experiment_short_code)

        if exp_obj is None:
            exp_idem = f"auto_ingest:exp:{bundle.run_id}"
            exp_obj, _prior_art = self._archive.create_experiment(
                ExperimentCreate(
                    title=bundle.title,
                    axis=bundle.axis,
                    hypothesis=bundle.hypothesis,
                    minimal_diff_summary=f"Auto-ingested from {', '.join(bundle.source_names)}",
                    base_git_sha=bundle.base_git_sha,
                    config_json=bundle.config_json,
                    short_code=bundle.experiment_short_code,
                    idempotency_key=exp_idem,
                    source_origin="human",
                    created_by="auto_ingest",
                )
            )
            exp_created = 1
        else:
            exp_updated = 1

        if bundle.verdict is not None and exp_obj.verdict in {"pending", "running"}:
            self._archive.record_verdict(
                exp_obj.experiment_id,
                verdict=bundle.verdict,
                diagnosis=bundle.diagnosis or f"Auto-ingested status={bundle.status.value}",
                failure_mode_tags=bundle.failure_mode_tags,
            )

        # Create or safely enrich Run idempotently
        if existing_run is None:
            self._archive.create_run(
                RunCreate(
                    run_id=bundle.run_id,
                    experiment_id=exp_obj.experiment_id,
                    fingerprint_hash=fp_hash,
                    dataset_snapshot_id=bundle.dataset_snapshot_id,
                    runner_adapter="auto_ingest",
                    hardware_sku=bundle.hardware_sku,
                    tier=bundle.tier,
                    schedule_phase=bundle.schedule_phase,
                    n_active_params=bundle.n_active_params,
                    n_total_params=bundle.n_total_params,
                    target_tokens=bundle.target_tokens,
                    idempotency_key=f"auto_ingest:run:{bundle.run_id}",
                    status=bundle.status,
                )
            )
            runs_created = 1
            update_kwargs: dict[str, Any] = {
                "status": bundle.status,
                "exit_classification": bundle.exit_classification,
                "exit_reason": bundle.exit_reason,
                "realized_tokens": bundle.realized_tokens,
                "direct_flops": bundle.direct_flops,
                "all_in_flops": bundle.all_in_flops,
                "wallclock_gpu_hours": bundle.wallclock_gpu_hours,
                "mean_mfu": bundle.mean_mfu,
                "final_uncheatable_bpb": bundle.final_uncheatable_bpb,
                "final_monorepo_pretrain_log_ppl": bundle.final_monorepo_pretrain_log_ppl,
                "final_monorepo_eval_log_ppl": bundle.final_monorepo_eval_log_ppl,
                "m_flop": bundle.m_flop,
                "m_wallclock": bundle.m_wallclock,
            }
            if bundle.is_pareto_frontier:
                update_kwargs["is_pareto_frontier"] = True
            self._archive.update_run(bundle.run_id, RunSummaryUpdate(**update_kwargs))
        else:
            runs_updated = 1
            # Scale per-step FLOPs to match authoritative run direct_flops / realized_tokens when available
            if existing_run.direct_flops > 0 and existing_run.realized_tokens > 0:
                flops_per_tok = float(existing_run.direct_flops) / float(existing_run.realized_tokens)
                all_in_ratio = (
                    float(existing_run.all_in_flops) / float(existing_run.direct_flops)
                    if existing_run.all_in_flops >= existing_run.direct_flops
                    else 1.0
                )
                for row in steps_to_write:
                    tok = int(row.get("tokens_seen") or 0)
                    if tok > 0:
                        row["direct_flops"] = float(tok) * flops_per_tok
                        row["all_in_flops"] = row["direct_flops"] * all_in_ratio
                for er in evals_to_write:
                    tok = int(er.get("tokens_seen") or 0)
                    if tok > 0:
                        er["direct_flops"] = float(tok) * flops_per_tok
                        er["all_in_flops"] = er["direct_flops"] * all_in_ratio

            # Fill only missing summary fields on an existing run (never clobber authoritative metrics)
            enrich_kwargs: dict[str, Any] = {}
            if existing_run.status in {"queued", "preflight", "running"} and bundle.status in {
                RunStatus.COMPLETED,
                RunStatus.FAILED,
            }:
                enrich_kwargs["status"] = bundle.status
            if existing_run.realized_tokens == 0 and bundle.realized_tokens > 0:
                enrich_kwargs["realized_tokens"] = bundle.realized_tokens
            if existing_run.direct_flops <= 0.0 and bundle.direct_flops > 0.0:
                enrich_kwargs["direct_flops"] = bundle.direct_flops
                enrich_kwargs["all_in_flops"] = bundle.all_in_flops
            if existing_run.wallclock_gpu_hours <= 0.0 and bundle.wallclock_gpu_hours > 0.0:
                enrich_kwargs["wallclock_gpu_hours"] = bundle.wallclock_gpu_hours
            if existing_run.final_uncheatable_bpb is None and bundle.final_uncheatable_bpb is not None:
                enrich_kwargs["final_uncheatable_bpb"] = bundle.final_uncheatable_bpb
            if (
                existing_run.final_monorepo_pretrain_log_ppl is None
                and bundle.final_monorepo_pretrain_log_ppl is not None
            ):
                enrich_kwargs["final_monorepo_pretrain_log_ppl"] = bundle.final_monorepo_pretrain_log_ppl
            if (
                existing_run.final_monorepo_eval_log_ppl is None
                and bundle.final_monorepo_eval_log_ppl is not None
            ):
                enrich_kwargs["final_monorepo_eval_log_ppl"] = bundle.final_monorepo_eval_log_ppl
            if enrich_kwargs:
                self._archive.update_run(bundle.run_id, RunSummaryUpdate(**enrich_kwargs))

        # Upsert any external reference models parsed from baseline files
        ext_count = 0
        for ext in bundle.external_models:
            self._archive.upsert_external_model(ExternalModelUpsert(**ext))
            ext_count += 1

        # Write Parquet telemetry & flush to local + optional remote RustFS S3
        parquet_files_flushed = 0
        has_parquet = any((steps_to_write, evals_to_write, profiles_to_write, anomalies_to_write))
        if has_parquet:
            writer = ParquetTelemetryWriter.from_config(self._cfg, base_dir=self._base_dir)
            if steps_to_write:
                writer.write_rows("step_metrics", steps_to_write)
            if evals_to_write:
                writer.write_rows("eval_results", evals_to_write)
            if profiles_to_write:
                writer.write_rows("resource_profiles", profiles_to_write)
            if anomalies_to_write:
                writer.write_rows("loss_anomalies", anomalies_to_write)
            writer.flush()

            flusher = (
                self._flusher
                if self._flusher is not None
                else TelemetrySpoolFlusher.from_config(self._cfg, base_dir=self._base_dir)
            )
            flush_report = flusher.flush_once()
            parquet_files_flushed = flush_report.files_flushed
            if flush_report.failed_files:
                bundle.warnings.append(
                    f"Failed to flush {len(flush_report.failed_files)} Parquet segment(s): {flush_report.failed_files}"
                )

        # Log negative error events & create/link engineering incidents
        error_events_logged = 0
        incidents_touched: set[str] = set()
        for inc_raw in bundle.explicit_incidents:
            try:
                cat_raw = str(inc_raw.get("category") or "other").strip().lower()
                try:
                    cat_enum = IncidentCategory(cat_raw)
                except ValueError:
                    cat_enum = IncidentCategory.OTHER
                status_raw = str(inc_raw.get("status") or "open").strip().lower()
                try:
                    status_enum = IncidentStatus(status_raw)
                except ValueError:
                    status_enum = IncidentStatus.OPEN
                sev_raw = str(inc_raw.get("severity") or "medium").strip().lower()
                sev_val: IncidentSeverity = (
                    sev_raw if sev_raw in {"low", "medium", "high", "critical"} else "medium"  # type: ignore[assignment]
                )
                inc = self._incidents.upsert_incident(
                    IncidentUpsert(
                        title=str(inc_raw.get("title") or f"Auto-ingested incident ({bundle.run_id})"),
                        category=cat_enum,
                        symptoms_summary=str(
                            inc_raw.get("symptoms_summary")
                            or inc_raw.get("symptoms")
                            or inc_raw.get("message")
                            or "Auto-ingested incident"
                        ),
                        severity=sev_val,
                        status=status_enum,
                        short_code=str(inc_raw["short_code"]).strip() if inc_raw.get("short_code") else None,
                        affected_components=list(inc_raw.get("affected_components") or []),
                        hardware_skus=list(inc_raw.get("hardware_skus") or [bundle.hardware_sku]),
                        discovered_by="auto_ingest",
                    )
                )
                incidents_touched.add(inc.incident_id)
            except Exception as exc:
                bundle.warnings.append(f"Skipped malformed incident record: {exc}")

        seen_error_sigs: set[tuple[str, str]] = set()
        for err in bundle.error_signals:
            sig = (err.error_type, err.error_message[:200])
            if sig in seen_error_sigs:
                continue
            seen_error_sigs.add(sig)
            with self._db.session() as sess:
                existing_evt = sess.execute(
                    sa.select(ErrorEvent).where(
                        ErrorEvent.run_id == bundle.run_id,
                        ErrorEvent.error_type == err.error_type,
                        ErrorEvent.error_message == err.error_message,
                    )
                ).scalars().first()
                existing_evt_inc_id = existing_evt.incident_id if existing_evt is not None else None
            if existing_evt is not None and existing_evt_inc_id is not None:
                incidents_touched.add(existing_evt_inc_id)
                continue

            evt, matched_inc = self._incidents.log_error_event(
                ErrorEventCreate(
                    phase=err.phase,
                    error_type=err.error_type,
                    error_message=err.error_message,
                    stack_trace=err.stack_trace,
                    run_id=bundle.run_id,
                    experiment_id=exp_obj.experiment_id,
                    hardware_sku=bundle.hardware_sku,
                    git_sha=bundle.base_git_sha,
                    context_metrics_json=dict(err.symptom_metrics),
                    auto_link_incident=True,
                )
            )
            error_events_logged += 1
            if matched_inc is not None:
                incidents_touched.add(matched_inc.incident_id)
            elif create_inc:
                kind_tag = "Warning" if err.is_warning else "Error"
                created_inc = self._incidents.upsert_incident(
                    IncidentUpsert(
                        title=f"[{err.error_type}] {kind_tag} detected in {bundle.run_id}",
                        category=err.category,
                        symptoms_summary=err.error_message[:600],
                        severity=err.severity,
                        status=IncidentStatus.OPEN,
                        symptom_metrics_json=dict(err.symptom_metrics),
                        exception_type=err.error_type,
                        error_signature_regex=re.escape(err.error_type),
                        hardware_skus=[bundle.hardware_sku],
                        affected_components=["training", bundle.axis.value],
                        first_seen_git_sha=bundle.base_git_sha,
                        investigation_notes=(
                            f"Auto-extracted from {', '.join(bundle.source_names)}"
                            + (f" (line {err.line_number})" if err.line_number else "")
                        ),
                        discovered_by="auto_ingest",
                    )
                )
                with self._db.session() as sess:
                    ev_row = sess.get(ErrorEvent, evt.event_id)
                    if ev_row is not None and ev_row.incident_id is None:
                        ev_row.incident_id = created_inc.incident_id
                incidents_touched.add(created_inc.incident_id)

        file_results = [
            AutoIngestFileResult(
                filename=art.filename,
                detected_format=detected_formats.get(art.filename, "log"),
                run_id=bundle.run_id,
                experiment_short_code=exp_obj.short_code,
                step_metrics_rows=len(steps_to_write) if i == 0 else 0,
                eval_results_rows=len(evals_to_write) if i == 0 else 0,
                resource_profile_rows=len(profiles_to_write) if i == 0 else 0,
                loss_anomalies_rows=len(anomalies_to_write) if i == 0 else 0,
                incidents_created_or_linked=len(incidents_touched) if i == 0 else 0,
                error_events_logged=error_events_logged if i == 0 else 0,
                external_models_upserted=ext_count if i == 0 else 0,
                warnings=list(bundle.warnings) if i == 0 else [],
            )
            for i, art in enumerate(artifacts)
        ]

        return AutoIngestReport(
            dry_run=False,
            files_processed=len(artifacts),
            experiments_created=exp_created,
            experiments_updated=exp_updated,
            runs_created=runs_created,
            runs_updated=runs_updated,
            step_metrics_written=len(steps_to_write),
            eval_results_written=len(evals_to_write),
            resource_profiles_written=len(profiles_to_write),
            loss_anomalies_written=len(anomalies_to_write),
            error_events_logged=error_events_logged,
            incidents_created_or_linked=len(incidents_touched),
            external_models_upserted=ext_count,
            parquet_files_flushed=parquet_files_flushed,
            affected_run_ids=[bundle.run_id],
            file_results=file_results,
            warnings=list(bundle.warnings),
        )

    def scan_path(
        self,
        target: Path,
        *,
        recursive: bool = True,
        dry_run: bool = False,
        force: bool = False,
        eval_suite_id: str | None = None,
        axis: ExperimentAxis | None = None,
        max_file_bytes: int = 25 * 1024 * 1024,
    ) -> AutoIngestReport:
        """Scan a single file or directory tree, grouping sibling artifacts per directory and skipping unchanged files."""
        resolved = target.expanduser().resolve()
        if not resolved.exists():
            return AutoIngestReport(
                dry_run=dry_run,
                warnings=[f"Path does not exist: {resolved}"],
            )

        allowed_exts = {ext.lower() for ext in self._cfg.auto_ingest.include_extensions} or set(SUPPORTED_EXTENSIONS)
        candidate_files: list[Path] = []
        if resolved.is_file():
            candidate_files = [resolved]
        else:
            iterator = resolved.rglob("*") if recursive else resolved.glob("*")
            for p in sorted(iterator):
                if not p.is_file():
                    continue
                if any(part in _SKIP_DIRS for part in p.relative_to(resolved).parts[:-1]):
                    continue
                if p.suffix.lower() in allowed_exts:
                    candidate_files.append(p)

        state = self._load_state()
        warnings: list[str] = []

        # Group files by parent directory when scanning a directory with generic names
        grouped: dict[Path, list[Path]] = {}
        for p in candidate_files:
            try:
                st = p.stat()
            except OSError as exc:
                warnings.append(f"Cannot stat {p}: {exc}")
                continue
            if st.st_size == 0:
                continue
            if st.st_size > max_file_bytes:
                warnings.append(f"Skipped oversized file (> {max_file_bytes} bytes): {p}")
                continue
            grouped.setdefault(p.parent, []).append(p)

        total_processed = 0
        total_skipped = 0
        exp_created = 0
        exp_updated = 0
        runs_created = 0
        runs_updated = 0
        step_written = 0
        eval_written = 0
        rp_written = 0
        anom_written = 0
        err_logged = 0
        inc_touched = 0
        ext_upserted = 0
        pq_flushed = 0
        affected_runs: list[str] = []
        file_results: list[AutoIngestFileResult] = []
        state_dirty = False

        for parent_dir, paths in grouped.items():
            # Split into standalone files vs co-located run bundle (e.g., config.yaml + train.log + eval.json)
            has_generic = any(p.stem.lower() in _GENERIC_FILENAMES for p in paths)
            batches: list[list[Path]] = [paths] if (has_generic and len(paths) > 1 and parent_dir != resolved) else [[p] for p in paths]

            for batch in batches:
                inputs: list[IngestArtifactInput] = []
                batch_keys: list[tuple[str, int, int, str]] = []
                all_unchanged = True
                for p in batch:
                    key = str(p)
                    st = p.stat()
                    prev = state.get(key)
                    if (
                        not force
                        and isinstance(prev, dict)
                        and prev.get("mtime_ns") == st.st_mtime_ns
                        and prev.get("size") == st.st_size
                    ):
                        continue
                    content = p.read_text(encoding="utf-8", errors="replace")
                    sha = compute_sha256_hex(content)
                    if not force and isinstance(prev, dict) and prev.get("sha256") == sha:
                        state[key] = {**prev, "mtime_ns": st.st_mtime_ns, "size": st.st_size}
                        state_dirty = True
                        continue
                    all_unchanged = False
                    inputs.append(
                        IngestArtifactInput(
                            filename=p.name,
                            content=content,
                            source_path=str(p),
                        )
                    )
                    batch_keys.append((key, st.st_mtime_ns, st.st_size, sha))

                if all_unchanged or not inputs:
                    total_skipped += len(batch)
                    for p in batch:
                        prev_run = str((state.get(str(p)) or {}).get("run_id") or "")
                        file_results.append(
                            AutoIngestFileResult(
                                filename=p.name,
                                detected_format=_detect_format(p.name, "", "auto"),
                                run_id=prev_run,
                                skipped_unchanged=True,
                            )
                        )
                    continue

                # If co-located bundle had unchanged config siblings, include them for metadata context
                if len(batch) > len(inputs):
                    included_paths = {inp.source_path for inp in inputs}
                    for p in batch:
                        if str(p) not in included_paths and p.suffix.lower() in {".yaml", ".yml", ".toml", ".json"}:
                            inputs.insert(
                                0,
                                IngestArtifactInput(
                                    filename=p.name,
                                    content=p.read_text(encoding="utf-8", errors="replace"),
                                    source_path=str(p),
                                ),
                            )

                sub_report = self.ingest_artifacts(
                    inputs,
                    eval_suite_id=eval_suite_id,
                    axis=axis,
                    dry_run=dry_run,
                )
                total_processed += sub_report.files_processed
                exp_created += sub_report.experiments_created
                exp_updated += sub_report.experiments_updated
                runs_created += sub_report.runs_created
                runs_updated += sub_report.runs_updated
                step_written += sub_report.step_metrics_written
                eval_written += sub_report.eval_results_written
                rp_written += sub_report.resource_profiles_written
                anom_written += sub_report.loss_anomalies_written
                err_logged += sub_report.error_events_logged
                inc_touched += sub_report.incidents_created_or_linked
                ext_upserted += sub_report.external_models_upserted
                pq_flushed += sub_report.parquet_files_flushed
                for rid in sub_report.affected_run_ids:
                    if rid not in affected_runs:
                        affected_runs.append(rid)
                file_results.extend(sub_report.file_results)
                warnings.extend(sub_report.warnings)

                if not dry_run:
                    now_iso = datetime.now(UTC).isoformat()
                    primary_run = sub_report.affected_run_ids[0] if sub_report.affected_run_ids else ""
                    for key, mtime_ns, size, sha in batch_keys:
                        state[key] = {
                            "mtime_ns": mtime_ns,
                            "size": size,
                            "sha256": sha,
                            "run_id": primary_run,
                            "ingested_at": now_iso,
                        }
                    state_dirty = True

        if not dry_run and state_dirty:
            self._save_state(state)

        return AutoIngestReport(
            dry_run=dry_run,
            files_processed=total_processed,
            files_skipped_unchanged=total_skipped,
            experiments_created=exp_created,
            experiments_updated=exp_updated,
            runs_created=runs_created,
            runs_updated=runs_updated,
            step_metrics_written=step_written,
            eval_results_written=eval_written,
            resource_profiles_written=rp_written,
            loss_anomalies_written=anom_written,
            error_events_logged=err_logged,
            incidents_created_or_linked=inc_touched,
            external_models_upserted=ext_upserted,
            parquet_files_flushed=pq_flushed,
            affected_run_ids=affected_runs,
            file_results=file_results,
            warnings=warnings,
        )

    def scan_configured_watch_dirs(self, *, dry_run: bool = False) -> AutoIngestReport:
        """Scan all watch directories declared in `cfg.auto_ingest.watch_dirs`."""
        watch_dirs = [d.strip() for d in self._cfg.auto_ingest.watch_dirs if d.strip()]
        if not watch_dirs:
            return AutoIngestReport(dry_run=dry_run)

        agg = AutoIngestReport(dry_run=dry_run)
        affected: list[str] = []
        file_results: list[AutoIngestFileResult] = []
        warnings: list[str] = []

        for raw_dir in watch_dirs:
            path = resolve_path(raw_dir, self._base_dir)
            if not path.exists():
                warnings.append(f"Configured watch_dir does not exist: {path}")
                continue
            rep = self.scan_path(path, recursive=True, dry_run=dry_run)
            agg = AutoIngestReport(
                dry_run=dry_run,
                files_processed=agg.files_processed + rep.files_processed,
                files_skipped_unchanged=agg.files_skipped_unchanged + rep.files_skipped_unchanged,
                experiments_created=agg.experiments_created + rep.experiments_created,
                experiments_updated=agg.experiments_updated + rep.experiments_updated,
                runs_created=agg.runs_created + rep.runs_created,
                runs_updated=agg.runs_updated + rep.runs_updated,
                step_metrics_written=agg.step_metrics_written + rep.step_metrics_written,
                eval_results_written=agg.eval_results_written + rep.eval_results_written,
                resource_profiles_written=agg.resource_profiles_written + rep.resource_profiles_written,
                loss_anomalies_written=agg.loss_anomalies_written + rep.loss_anomalies_written,
                error_events_logged=agg.error_events_logged + rep.error_events_logged,
                incidents_created_or_linked=agg.incidents_created_or_linked + rep.incidents_created_or_linked,
                external_models_upserted=agg.external_models_upserted + rep.external_models_upserted,
                parquet_files_flushed=agg.parquet_files_flushed + rep.parquet_files_flushed,
                affected_run_ids=[],
                file_results=[],
                warnings=[],
            )
            for rid in rep.affected_run_ids:
                if rid not in affected:
                    affected.append(rid)
            file_results.extend(rep.file_results)
            warnings.extend(rep.warnings)

        return agg.model_copy(
            update={
                "affected_run_ids": affected,
                "file_results": file_results,
                "warnings": warnings,
            }
        )

    def sync_unlinked_error_events_to_incidents(self, *, dry_run: bool = False) -> list[str]:
        """Promote any `reishi.error_events` with `incident_id IS NULL` into categorized `reishi.incidents`."""
        with self._db.session() as sess:
            unlinked = list(
                sess.execute(
                    sa.select(ErrorEvent)
                    .where(ErrorEvent.incident_id.is_(None))
                    .order_by(ErrorEvent.occurred_at.asc())
                ).scalars()
            )
            events_data: list[dict[str, Any]] = [
                {
                    "event_id": str(e.event_id),
                    "run_id": e.run_id,
                    "phase": str(e.phase),
                    "error_type": str(e.error_type),
                    "error_fingerprint": str(e.error_fingerprint),
                    "error_message": str(e.error_message),
                    "hardware_sku": e.hardware_sku,
                    "git_sha": e.git_sha,
                    "context_metrics_json": dict(e.context_metrics_json or {}),
                }
                for e in unlinked
            ]

        if not events_data:
            return []
        if dry_run:
            return [str(e["event_id"]) for e in events_data]

        touched_short_codes: list[str] = []
        for ev in events_data:
            msg = str(ev["error_message"])
            etype = str(ev["error_type"])
            combined = f"{etype}: {msg}"
            cat = IncidentCategory.RUNTIME_CRASH
            sev: IncidentSeverity = "high"
            for pat, p_cat, p_sev, _ in _FATAL_LOG_PATTERNS:
                if pat.search(combined):
                    cat = p_cat
                    sev = p_sev
                    break
            else:
                for w_pat, w_cat, w_sev, _ in _WARNING_LOG_PATTERNS:
                    if w_pat.search(combined):
                        cat = w_cat
                        sev = w_sev
                        break

            # Try matching an existing incident first by fingerprint/query
            existing_matches = self._incidents.search_incidents(
                f"{etype} {msg[:180]}",
                error_fingerprint=str(ev["error_fingerprint"]),
                limit=1,
            )
            linked_inc = None
            if existing_matches and existing_matches[0].match_score >= 0.85:
                linked_inc = self._incidents.get_incident(existing_matches[0].incident_id)

            if linked_inc is None:
                # Extract clean concise title and check if message already documents root cause & fix
                run_suffix = f" ({ev['run_id']})" if ev["run_id"] else ""
                short_summary = msg.split(";")[0].strip()
                if len(short_summary) > 110:
                    short_summary = short_summary[:107].rstrip() + "..."
                title = f"{etype}: {short_summary}{run_suffix}"

                linked_inc = self._incidents.upsert_incident(
                    IncidentUpsert(
                        title=title,
                        category=cat,
                        symptoms_summary=msg[:1000],
                        severity=sev,
                        status=IncidentStatus.OPEN,
                        symptom_metrics_json=dict(ev["context_metrics_json"]),
                        exception_type=etype,
                        error_signature_regex=re.escape(etype),
                        hardware_skus=[str(ev["hardware_sku"])] if ev["hardware_sku"] else [],
                        affected_components=[str(ev["phase"])],
                        first_seen_git_sha=str(ev["git_sha"]) if ev["git_sha"] else None,
                        discovered_by="auto_ingest",
                    )
                )

                # If the logged error message itself documents an applied fix (`fixed ...`), resolve cleanly
                fix_match = re.search(r";\s*(fixed\b.+)$", msg, flags=re.IGNORECASE)
                if fix_match is not None:
                    cause_part = msg[: fix_match.start()].strip()
                    fix_part = fix_match.group(1).strip()
                    linked_inc = self._incidents.resolve_incident(
                        linked_inc.incident_id,
                        IncidentResolution(
                            root_cause=cause_part,
                            resolution_summary=fix_part,
                            fixed_in_git_sha=str(ev["git_sha"]) if ev["git_sha"] else None,
                            resolved_by="auto_ingest",
                            status=IncidentStatus.RESOLVED,
                        ),
                    )

            with self._db.session() as sess:
                ev_row = sess.get(ErrorEvent, str(ev["event_id"]))
                if ev_row is not None:
                    ev_row.incident_id = linked_inc.incident_id
            if linked_inc.short_code not in touched_short_codes:
                touched_short_codes.append(linked_inc.short_code)

        return touched_short_codes

    def scan_s3_artifacts(
        self,
        *,
        prefix: str = "runs/",
        dry_run: bool = False,
        force: bool = False,
        sync_error_events: bool = True,
        max_file_bytes: int = 25 * 1024 * 1024,
    ) -> AutoIngestReport:
        """Scan remote S3/RustFS artifact bucket (`cfg.artifact_store.remote_uri`) for uploaded run logs & reports."""
        remote_uri = self._cfg.artifact_store.remote_uri.strip()
        if self._cfg.profile.mode != StorageMode.REMOTE or not remote_uri.startswith("s3://"):
            return AutoIngestReport(
                dry_run=dry_run,
                warnings=["Remote S3 artifact store is not configured (profile.mode != 'remote')."],
            )

        parsed = urlparse(remote_uri)
        bucket = parsed.netloc
        base_prefix = parsed.path.strip("/")
        full_prefix = f"{base_prefix}/{prefix.lstrip('/')}" if base_prefix else prefix.lstrip("/")

        import boto3  # Lazy optional S3 client

        kwargs: dict[str, Any] = {"region_name": self._cfg.analytics_db.s3_region}
        if self._cfg.analytics_db.s3_endpoint:
            kwargs["endpoint_url"] = self._cfg.analytics_db.s3_endpoint
        ak = self._cfg.resolve_secret(self._cfg.analytics_db.s3_access_key_env, base_dir=self._base_dir)
        sk = self._cfg.resolve_secret(self._cfg.analytics_db.s3_secret_key_env, base_dir=self._base_dir)
        if ak and sk:
            kwargs["aws_access_key_id"] = ak
            kwargs["aws_secret_access_key"] = sk
        s3 = boto3.client("s3", **kwargs)

        allowed_exts = {ext.lower() for ext in self._cfg.auto_ingest.include_extensions} or set(SUPPORTED_EXTENSIONS)
        grouped: dict[str, list[dict[str, Any]]] = {}
        warnings: list[str] = []

        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                key = str(obj["Key"])
                size = int(obj["Size"])
                ext = Path(key).suffix.lower()
                if size == 0 or ext not in allowed_exts:
                    continue
                if size > max_file_bytes:
                    warnings.append(f"Skipped oversized S3 artifact (> {max_file_bytes} bytes): s3://{bucket}/{key}")
                    continue
                rel_key = key[len(full_prefix) :].lstrip("/") if key.startswith(full_prefix) else key
                parts = rel_key.split("/")
                run_group = parts[0] if len(parts) >= 2 else Path(key).stem
                grouped.setdefault(run_group, []).append(
                    {
                        "key": key,
                        "filename": Path(key).name,
                        "size": size,
                        "etag": str(obj.get("ETag", "")).strip('"'),
                    }
                )

        state = self._load_state()
        state_dirty = False
        total_processed = 0
        total_skipped = 0
        exp_created = 0
        exp_updated = 0
        runs_created = 0
        runs_updated = 0
        step_written = 0
        eval_written = 0
        rp_written = 0
        anom_written = 0
        err_logged = 0
        inc_touched = 0
        ext_upserted = 0
        pq_flushed = 0
        affected_runs: list[str] = []
        file_results: list[AutoIngestFileResult] = []

        for run_group, objs in sorted(grouped.items()):
            needs_ingest = force or any(
                not isinstance(state.get(f"s3://{bucket}/{o['key']}"), dict)
                or state[f"s3://{bucket}/{o['key']}"].get("etag") != o["etag"]
                or state[f"s3://{bucket}/{o['key']}"].get("size") != o["size"]
                for o in objs
            )
            if not needs_ingest:
                total_skipped += len(objs)
                for o in objs:
                    file_results.append(
                        AutoIngestFileResult(
                            filename=o["filename"],
                            detected_format=_detect_format(o["filename"], "", "auto"),
                            run_id=run_group,
                            skipped_unchanged=True,
                        )
                    )
                continue

            inputs: list[IngestArtifactInput] = []
            for o in objs:
                body = s3.get_object(Bucket=bucket, Key=o["key"])["Body"].read().decode("utf-8", errors="replace")
                inputs.append(
                    IngestArtifactInput(
                        filename=o["filename"],
                        content=body,
                        source_path=f"s3://{bucket}/{o['key']}",
                    )
                )

            sub_report = self.ingest_artifacts(
                inputs,
                run_id=run_group if run_group else None,
                dry_run=dry_run,
            )
            total_processed += sub_report.files_processed
            exp_created += sub_report.experiments_created
            exp_updated += sub_report.experiments_updated
            runs_created += sub_report.runs_created
            runs_updated += sub_report.runs_updated
            step_written += sub_report.step_metrics_written
            eval_written += sub_report.eval_results_written
            rp_written += sub_report.resource_profiles_written
            anom_written += sub_report.loss_anomalies_written
            err_logged += sub_report.error_events_logged
            inc_touched += sub_report.incidents_created_or_linked
            ext_upserted += sub_report.external_models_upserted
            pq_flushed += sub_report.parquet_files_flushed
            for rid in sub_report.affected_run_ids:
                if rid not in affected_runs:
                    affected_runs.append(rid)
            file_results.extend(sub_report.file_results)
            warnings.extend(sub_report.warnings)

            if not dry_run:
                now_iso = datetime.now(UTC).isoformat()
                for o in objs:
                    state[f"s3://{bucket}/{o['key']}"] = {
                        "etag": o["etag"],
                        "size": o["size"],
                        "run_id": sub_report.affected_run_ids[0] if sub_report.affected_run_ids else run_group,
                        "ingested_at": now_iso,
                    }
                state_dirty = True

        if sync_error_events:
            promoted_codes = self.sync_unlinked_error_events_to_incidents(dry_run=dry_run)
            inc_touched += len(promoted_codes)

        if not dry_run and state_dirty:
            self._save_state(state)

        return AutoIngestReport(
            dry_run=dry_run,
            files_processed=total_processed,
            files_skipped_unchanged=total_skipped,
            experiments_created=exp_created,
            experiments_updated=exp_updated,
            runs_created=runs_created,
            runs_updated=runs_updated,
            step_metrics_written=step_written,
            eval_results_written=eval_written,
            resource_profiles_written=rp_written,
            loss_anomalies_written=anom_written,
            error_events_logged=err_logged,
            incidents_created_or_linked=inc_touched,
            external_models_upserted=ext_upserted,
            parquet_files_flushed=pq_flushed,
            affected_run_ids=affected_runs,
            file_results=file_results,
            warnings=warnings,
        )


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "AutoIngestFileResult",
    "AutoIngestReport",
    "IngestArtifactInput",
    "IngestFormat",
    "ParsedArtifactBundle",
    "ParsedErrorSignal",
    "UniversalAutoIngester",
    "parse_artifacts_to_bundle",
]
