"""Deterministic provenance hashing and normalized error fingerprinting."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from reishi.common.enums import AcceleratorFamily, FrameworkBackend

_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_LINE_NUM_RE = re.compile(r"(line\s+)\d+", re.IGNORECASE)
_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)[\w.\-/\\]+?([^/\\]+\.py)\b")
_WS_RE = re.compile(r"\s+")


class EnvFingerprintInput(BaseModel):
    """Canonical tuple uniquely identifying an execution environment for Archive-as-Baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hardware_sku: str
    accelerator_family: AcceleratorFamily
    framework_backend: FrameworkBackend
    gpu_count: int
    interconnect: str
    container_digest: str
    framework_version: str
    driver_or_runtime_version: str
    dataset_snapshot_id: str
    tokenizer_hash: str
    eval_harness_sha: str
    dataloader_seed: int


def canonical_json(data: Any) -> str:
    """Serialize arbitrarily nested data to canonical, deterministic UTF-8 JSON."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_sha256_hex(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_env_fingerprint(env: EnvFingerprintInput) -> str:
    """Compute immutable SHA-256 fingerprint for Archive-as-Baseline drift detection."""
    return compute_sha256_hex(canonical_json(env.model_dump(mode="json")))


def compute_config_hash(config_dict: dict[str, Any]) -> str:
    """Compute immutable SHA-256 hash of an experiment config dictionary."""
    return compute_sha256_hex(canonical_json(config_dict))


def normalize_error_text(text: str) -> str:
    """Strip volatile memory addresses, UUIDs, timestamps, and OS-specific absolute paths."""
    out = _HEX_ADDR_RE.sub("<ADDR>", text)
    out = _UUID_RE.sub("<UUID>", out)
    out = _ISO_TS_RE.sub("<TS>", out)
    out = _LINE_NUM_RE.sub(r"\1<N>", out)
    out = _ABS_PATH_RE.sub(r"<PATH>/\1", out)
    out = _WS_RE.sub(" ", out).strip()
    return out


def compute_error_fingerprint(
    error_type: str,
    error_message: str,
    stack_trace: str | None = None,
) -> str:
    """Deterministically fingerprint an error across OSes/runs for incident auto-grouping."""
    norm_msg = normalize_error_text(error_message)
    # Keep last 6 non-empty normalized frames so root failure frame dominates grouping
    frame_tail = ""
    if stack_trace:
        lines = [normalize_error_text(line) for line in stack_trace.splitlines() if line.strip()]
        frame_tail = "\n".join(lines[-6:])
    payload = canonical_json(
        {
            "error_type": error_type.strip(),
            "message": norm_msg,
            "frames": frame_tail,
        }
    )
    return compute_sha256_hex(payload)
