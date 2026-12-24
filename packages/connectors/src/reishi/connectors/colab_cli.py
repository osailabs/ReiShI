"""Layer 2 Google Colab CLI orchestrator, OAuth/keychain manager, OpenSSH ProxyCommand manager, and notebook bridge.

Wraps the official `google-colab-cli` (v0.8+) safely across OSes without ever invoking
interactive TTY subcommands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`).
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.paths import atomic_write_text
from reishi.connectors.auto_ingest import (
    IngestArtifactInput,
    UniversalAutoIngester,
    parse_artifacts_to_bundle,
)
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy
from reishi.storage.database import DatabaseManager
from reishi.storage.models import ClusterNode, Notebook
from reishi.storage.notebook_store import (
    append_executed_cell_to_notebook,
    create_notebook_record,
    find_notebook_for_kernel_target,
    make_stream_outputs,
)

VALID_COLAB_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})
VALID_COLAB_TPUS: frozenset[str] = frozenset({"v5e1", "v6e1"})
VALID_AUTH_STRATEGIES: frozenset[str] = frozenset({"oauth2", "adc"})

_SESSION_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
_OAUTH_URL_RE = re.compile(r"https://accounts\.google\.com/[^\s\"'<>]+")
_HTTPS_URL_RE = re.compile(r"https://[^\s\"'<>]+")
_SCOPE_URL_RE = re.compile(r"https://www\.googleapis\.com/auth/[\w.-]+")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")

_SSH_KEY_FILENAMES: tuple[str, ...] = (
    "id_ed25519",
    "id_ed25519.pub",
    "id_rsa",
    "id_rsa.pub",
    "id_ecdsa",
    "id_ecdsa.pub",
)

_SSH_TRANSPORT_ERROR_MARKERS: tuple[str, ...] = (
    "no ssh key",
    "ssh key",
    "publickey",
    "permission denied (publickey",
    "authorized_keys",
    "identity file",
    "429",
    "too many requests",
    "rate limit",
    "ssh is not available",
    "ssh not available",
    "ssh unavailable",
    "ssh not enabled",
    "ssh not supported",
    "ssh disabled",
    "ssh failed",
    "connection refused",
    "connection closed",
    "kex_exchange",
    "proxycommand",
    "proxy-mode",
    "tunnel failed",
)


class ColabCliError(RuntimeError):
    """Raised when a Google Colab CLI operation fails or the CLI binary is unavailable."""


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ColabAuthStatus(_StrictFrozenModel):
    """Structured authentication, CLI installation, and quota status for Google Colab CLI."""

    cli_installed: bool
    cli_path: str | None = None
    cli_version: str | None = None
    authenticated: bool = False
    auth_strategy: Literal["oauth2", "adc"] = "oauth2"
    email: str | None = None
    scopes: list[str] = Field(default_factory=list)
    keychain_backed: bool = False
    usage_summary: str | None = None
    oauth_flow_state: Literal["idle", "pending_consent", "authenticated", "error"] = "idle"
    oauth_auth_url: str | None = None
    detail: str = ""


class ColabOAuthStartResult(_StrictFrozenModel):
    """Result of initiating the non-blocking Google Colab OAuth2 consent flow."""

    started: bool
    already_authenticated: bool = False
    auth_url: str | None = None
    email: str | None = None
    state: Literal["pending_consent", "authenticated", "error"]
    detail: str


class ColabSessionInfo(_StrictFrozenModel):
    """Metadata and connection details for a provisioned Google Colab session."""

    session_name: str
    hardware: str = "CPU"
    gpu: str | None = None
    tpu: str | None = None
    high_mem: bool = False
    status: str = "running"
    ssh_host_alias: str | None = None
    ssh_command: str | None = None
    ssh_key_available: bool = False
    colab_url: str | None = None
    notebook_id: str | None = None
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    bootstrap_ok: bool | None = None
    raw_status: str = ""


class ColabExecResult(_StrictFrozenModel):
    """Execution result from a Colab Python kernel cell or one-shot SSH command."""

    session_name: str
    mode: Literal["kernel_exec", "ssh_exec", "kernel_fallback"]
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


class ColabSyncResult(_StrictFrozenModel):
    """Receipt returned by `colab upload` / `colab download` file transfers."""

    session_name: str
    direction: Literal["upload", "download"]
    local_path: str
    remote_path: str
    ok: bool
    detail: str


def validate_session_name(name: str) -> str:
    """Validate a Colab session name so it is safe for CLI flags, filenames, and SSH aliases."""
    if not isinstance(name, str) or not _SESSION_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid Colab session name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$."
        )
    return name


def validate_hardware_selection(
    gpu: str | None = None,
    tpu: str | None = None,
) -> tuple[str | None, str | None]:
    """Validate and normalize Colab `--gpu` / `--tpu` selections.

    Explicitly rejects unknown GPU/TPU strings so `google-colab-cli` can never silently
    fall back to an unexpected expensive accelerator such as A100.
    """
    norm_gpu: str | None = None
    norm_tpu: str | None = None

    if gpu is not None and gpu.strip():
        candidate_gpu = gpu.strip().upper()
        if candidate_gpu not in VALID_COLAB_GPUS:
            allowed_gpus = ", ".join(sorted(VALID_COLAB_GPUS))
            raise ValueError(
                f"Unsupported Colab GPU {gpu!r}; valid values are: {allowed_gpus}."
            )
        norm_gpu = candidate_gpu

    if tpu is not None and tpu.strip():
        candidate_tpu = tpu.strip().lower()
        if candidate_tpu not in VALID_COLAB_TPUS:
            allowed_tpus = ", ".join(sorted(VALID_COLAB_TPUS))
            raise ValueError(
                f"Unsupported Colab TPU {tpu!r}; valid values are: {allowed_tpus}."
            )
        norm_tpu = candidate_tpu

    if norm_gpu is not None and norm_tpu is not None:
        raise ValueError(
            f"Cannot specify both gpu={norm_gpu!r} and tpu={norm_tpu!r} for a single Colab session."
        )
    return norm_gpu, norm_tpu


def ssh_host_alias_for(session_name: str) -> str:
    """Return the canonical OpenSSH `Host` alias for a ReiShI-managed Colab session."""
    validated = validate_session_name(session_name)
    return f"reishi-colab-{validated}"


def _quote_proxy_binary(binary: str) -> str:
    cleaned = binary.strip()
    if not cleaned:
        raise ValueError("colab_binary must not be empty.")
    if os.name == "nt":
        if any(ch.isspace() for ch in cleaned):
            escaped = cleaned.replace('"', '\\"')
            return f'"{escaped}"'
        return cleaned
    return shlex.quote(cleaned)


def _ssh_block_markers(alias: str) -> tuple[str, str]:
    return f"# >>> {alias} >>>", f"# <<< {alias} <<<"


def upsert_ssh_config_entry(
    ssh_config_path: Path,
    session_name: str,
    *,
    colab_binary: str,
    auth_strategy: str = "oauth2",
    gpu: str | None = None,
    tpu: str | None = None,
    high_mem: bool = False,
) -> str:
    """Atomically insert or replace a delimited `reishi-colab-<session>` block in `~/.ssh/config`.

    Preserves all unrelated `~/.ssh/config` content untouched, enforces `0600` permissions on
    POSIX, and returns the `Host` alias (`reishi-colab-<session_name>`).
    """
    validated_name = validate_session_name(session_name)
    if auth_strategy not in VALID_AUTH_STRATEGIES:
        allowed = ", ".join(sorted(VALID_AUTH_STRATEGIES))
        raise ValueError(
            f"Invalid Colab auth strategy {auth_strategy!r}; expected one of: {allowed}."
        )
    norm_gpu, norm_tpu = validate_hardware_selection(gpu, tpu)

    alias = ssh_host_alias_for(validated_name)
    quoted_bin = _quote_proxy_binary(colab_binary)
    proxy_parts = [
        quoted_bin,
        f"--auth={auth_strategy}",
        "ssh",
        "--proxy-mode",
        "-s",
        validated_name,
    ]
    if norm_gpu is not None:
        proxy_parts.extend(["--gpu", norm_gpu])
    if norm_tpu is not None:
        proxy_parts.extend(["--tpu", norm_tpu])
    if high_mem:
        proxy_parts.append("--high-mem")
    proxy_cmd = " ".join(proxy_parts)

    start_marker, end_marker = _ssh_block_markers(alias)
    block_lines = [
        start_marker,
        f"Host {alias}",
        f"    ProxyCommand {proxy_cmd}",
        "    User root",
        "    StrictHostKeyChecking no",
        "    UserKnownHostsFile /dev/null",
        "    ServerAliveInterval 30",
        end_marker,
    ]

    target = ssh_config_path.expanduser()
    parent_existed = target.parent.exists()
    existing_lines: list[str] = []
    if target.is_file():
        existing_lines = target.read_text(encoding="utf-8").splitlines()

    start_idx: int | None = None
    end_idx: int | None = None
    for idx, line in enumerate(existing_lines):
        if line.strip() == start_marker:
            start_idx = idx
            for j in range(idx + 1, len(existing_lines)):
                if existing_lines[j].strip() == end_marker:
                    end_idx = j
                    break
            break

    if start_idx is not None and end_idx is not None:
        new_lines = existing_lines[:start_idx] + block_lines + existing_lines[end_idx + 1 :]
    else:
        new_lines = list(existing_lines)
        if new_lines and new_lines[-1].strip() != "":
            new_lines.append("")
        new_lines.extend(block_lines)

    payload = "\n".join(new_lines) + "\n"
    atomic_write_text(target, payload)
    if os.name == "posix":
        if not parent_existed:
            with suppress(OSError):
                os.chmod(target.parent, 0o700)
        with suppress(OSError):
            os.chmod(target, 0o600)
    return alias


def remove_ssh_config_entry(ssh_config_path: Path, session_name: str) -> bool:
    """Atomically remove the delimited `reishi-colab-<session>` block from `~/.ssh/config`."""
    validated_name = validate_session_name(session_name)
    alias = ssh_host_alias_for(validated_name)
    target = ssh_config_path.expanduser()
    if not target.is_file():
        return False

    existing_lines = target.read_text(encoding="utf-8").splitlines()
    start_marker, end_marker = _ssh_block_markers(alias)

    start_idx: int | None = None
    end_idx: int | None = None
    for idx, line in enumerate(existing_lines):
        if line.strip() == start_marker:
            start_idx = idx
            for j in range(idx + 1, len(existing_lines)):
                if existing_lines[j].strip() == end_marker:
                    end_idx = j
                    break
            break

    if start_idx is None or end_idx is None:
        return False

    before = existing_lines[:start_idx]
    after = existing_lines[end_idx + 1 :]
    if before and before[-1].strip() == "" and (not after or after[0].strip() == ""):
        before = before[:-1]
    elif not before and after and after[0].strip() == "":
        after = after[1:]

    remaining = before + after
    payload = ("\n".join(remaining) + "\n") if remaining else ""
    atomic_write_text(target, payload)
    if os.name == "posix":
        with suppress(OSError):
            os.chmod(target, 0o600)
    return True


def _ssh_config_has_alias(ssh_config_path: Path, alias: str) -> bool:
    target = ssh_config_path.expanduser()
    if not target.is_file():
        return False
    start_marker, _ = _ssh_block_markers(alias)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return False
    return start_marker in text


def build_reishi_export_cell(
    session_name: str,
    *,
    run_id: str | None = None,
    experiment_id: str | None = None,
    relay_url: str = "",
) -> str:
    """Generate a zero-extra-dependency Python bootstrap cell for a Google Colab kernel.

    The cell probes the active GPU/VRAM, prints a ReiShI-parseable `Device:` line, defines
    `reishi_log_step(...)` and `reishi_export_log_file(...)` (emitting `UniversalAutoIngester`-
    compatible lines and optionally posting to `REISHI_RELAY_URL` when `REISHI_WORKER_TOKEN`
    is present), and prints the `REISHI_COLAB_BRIDGE_READY` readiness marker.
    """
    validated_name = validate_session_name(session_name)
    session_lit = repr(validated_name)
    run_lit = repr(run_id)
    exp_lit = repr(experiment_id)
    relay_lit = repr(relay_url.strip())

    return f'''# ReiShI Auto-Export Bridge (zero extra dependencies)
import datetime as _reishi_dt
import json as _reishi_json
import os as _reishi_os
import re as _reishi_re
import subprocess as _reishi_subprocess
import sys as _reishi_sys
import urllib.error as _reishi_urlerror
import urllib.request as _reishi_urlreq

REISHI_SESSION_NAME = {session_lit}
REISHI_RUN_ID = {run_lit}
REISHI_EXPERIMENT_ID = {exp_lit}
REISHI_RELAY_URL = {relay_lit}


def _reishi_detect_gpu():
    """Probe GPU model + VRAM via nvidia-smi or torch.cuda without hard dependencies."""
    try:
        out = _reishi_subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=_reishi_subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            first = out.splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            name = parts[0] if parts else "GPU"
            if len(parts) >= 2 and parts[1]:
                try:
                    vram_gb = float(parts[1]) / 1024.0
                    return f"{{name}} ({{vram_gb:.1f}}GB)"
                except ValueError:
                    return f"{{name}} ({{parts[1]}})"
            return name
    except Exception:
        pass
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(getattr(props, "total_memory", 0)) / (1024.0 ** 3)
            return f"{{name}} ({{vram_gb:.1f}}GB)" if vram_gb > 0 else name
    except Exception:
        pass
    return "CPU"


def _reishi_post_relay(rows, *, table_name="step_metrics"):
    """Optionally push telemetry rows to ReiShI relay if URL and worker token are configured."""
    base_url = (_reishi_os.environ.get("REISHI_RELAY_URL") or REISHI_RELAY_URL or "").strip()
    token = _reishi_os.environ.get("REISHI_WORKER_TOKEN", "").strip()
    target_run = (_reishi_os.environ.get("REISHI_RUN_ID") or REISHI_RUN_ID or "").strip()
    if not (base_url and token and target_run and rows):
        return False
    url = f"{{base_url.rstrip('/')}}/api/relay/runs/{{target_run}}/telemetry"
    body = _reishi_json.dumps({{"table_name": table_name, "rows": rows}}).encode("utf-8")
    req = _reishi_urlreq.Request(
        url,
        data=body,
        headers={{
            "Content-Type": "application/json",
            "Authorization": f"Bearer {{token}}",
        }},
        method="POST",
    )
    try:
        with _reishi_urlreq.urlopen(req, timeout=10):
            return True
    except (_reishi_urlerror.URLError, TimeoutError, OSError) as exc:
        print(f"[reishi-bridge] relay post skipped: {{exc}}", file=_reishi_sys.stderr, flush=True)
        return False


def reishi_log_step(
    step,
    loss,
    *,
    val_bpb=None,
    train_bpb=None,
    lr=None,
    tokens=None,
    flops=None,
    mfu=None,
    step_ms=None,
):
    """Emit a ReiShI UniversalAutoIngester-parseable step line and optionally post to relay."""
    parts = [f"step={{int(step)}}", f"loss={{float(loss):.6f}}"]
    if train_bpb is not None:
        parts.append(f"train_bpb={{float(train_bpb):.8g}}")
    if val_bpb is not None:
        parts.append(f"val_bpb={{float(val_bpb):.6f}}")
    if lr is not None:
        parts.append(f"lr={{float(lr):.8g}}")
    if tokens is not None:
        parts.append(f"tokens={{int(tokens)}}")
    if flops is not None:
        parts.append(f"flops={{float(flops):.6e}}")
    if mfu is not None:
        parts.append(f"mfu={{float(mfu):.4f}}")
    if step_ms is not None:
        parts.append(f"step_ms={{float(step_ms):.3f}}")
    line = " | ".join(parts)
    print(line, flush=True)

    target_run = (_reishi_os.environ.get("REISHI_RUN_ID") or REISHI_RUN_ID or "").strip()
    if target_run:
        row = {{
            "run_id": target_run,
            "step": int(step),
            "ts": _reishi_dt.datetime.now(_reishi_dt.timezone.utc).isoformat(),
            "tokens_seen": int(tokens) if tokens is not None else 0,
            "direct_flops": float(flops) if flops is not None else 0.0,
            "all_in_flops": float(flops) if flops is not None else 0.0,
            "train_loss": float(loss),
            "train_bpb": float(train_bpb) if train_bpb is not None else None,
        }}
        if val_bpb is not None:
            row["val_bpb_overall"] = float(val_bpb)
        if lr is not None:
            row["lr"] = float(lr)
        if mfu is not None:
            row["mfu"] = float(mfu)
        if step_ms is not None:
            row["step_time_ms"] = float(step_ms)
        _reishi_post_relay([row], table_name="step_metrics")
    return line


def reishi_export_log_file(path):
    """Stream a training log file to stdout for ReiShI auto-ingest and optional relay push."""
    exported = 0
    relay_rows = []
    kv_re = _reishi_re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([+-]?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)")
    target_run = (_reishi_os.environ.get("REISHI_RUN_ID") or REISHI_RUN_ID or "").strip()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            text = raw_line.rstrip("\\r\\n")
            if not text:
                continue
            print(text, flush=True)
            exported += 1
            if target_run:
                kv = {{m.group(1).lower(): m.group(2) for m in kv_re.finditer(text)}}
                if "step" in kv and ("loss" in kv or "train_loss" in kv):
                    loss_val = float(kv.get("loss", kv.get("train_loss", "0")))
                    row = {{
                        "run_id": target_run,
                        "step": int(float(kv["step"])),
                        "ts": _reishi_dt.datetime.now(_reishi_dt.timezone.utc).isoformat(),
                        "tokens_seen": int(float(kv["tokens"])) if "tokens" in kv else 0,
                        "direct_flops": float(kv["flops"]) if "flops" in kv else 0.0,
                        "all_in_flops": float(kv["flops"]) if "flops" in kv else 0.0,
                        "train_loss": loss_val,
                        "train_bpb": float(kv["train_bpb"]) if "train_bpb" in kv else None,
                    }}
                    if "val_bpb" in kv:
                        row["val_bpb_overall"] = float(kv["val_bpb"])
                    if "lr" in kv:
                        row["lr"] = float(kv["lr"])
                    if "mfu" in kv:
                        row["mfu"] = float(kv["mfu"])
                    if "step_ms" in kv:
                        row["step_time_ms"] = float(kv["step_ms"])
                    relay_rows.append(row)
    if relay_rows:
        _reishi_post_relay(relay_rows, table_name="step_metrics")
    return exported


REISHI_DETECTED_GPU = _reishi_detect_gpu()
print(f"Device: {{REISHI_DETECTED_GPU}}", flush=True)
print(
    f"REISHI_COLAB_BRIDGE_READY session={{REISHI_SESSION_NAME}} "
    f"gpu={{REISHI_DETECTED_GPU}} run_id={{REISHI_RUN_ID or 'auto'}}",
    flush=True,
)
'''


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _strip_colab_chatter_lines(text: str) -> list[str]:
    """Strip ANSI codes and remove `[colab]` CLI update-banner chatter lines."""
    cleaned = _strip_ansi(text)
    out: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[colab]"):
            continue
        out.append(line)
    return out


def _extract_email(text: str) -> str | None:
    match = _EMAIL_RE.search(text)
    return match.group(0) if match else None


def _extract_oauth_url(text: str) -> str | None:
    match = _OAUTH_URL_RE.search(text)
    return match.group(0).rstrip(".,);]") if match else None


def _extract_https_url(text: str) -> str | None:
    match = _HTTPS_URL_RE.search(text)
    return match.group(0).rstrip(".,);]") if match else None


def _extract_scopes(text: str) -> list[str]:
    scopes: list[str] = []
    for m in _SCOPE_URL_RE.finditer(text):
        val = m.group(0)
        if val not in scopes:
            scopes.append(val)
    for line in text.splitlines():
        if re.match(r"^\s*scopes?\s*:", line, flags=re.IGNORECASE):
            after = line.split(":", 1)[1]
            for raw in re.split(r"[,\s]+", after.strip()):
                tok = raw.strip().strip("\"'[]()")
                if tok and tok not in scopes:
                    scopes.append(tok)
    return scopes


def _looks_unauthenticated(text: str) -> bool:
    lower = text.lower()
    markers = (
        "not authenticated",
        "unauthenticated",
        "not logged in",
        "not signed in",
        "no credentials",
        "credentials not found",
        "please authenticate",
        "run colab auth",
        "run `colab auth`",
        "login required",
        "invalid_grant",
        "token expired",
    )
    return any(m in lower for m in markers)


def _is_ssh_transport_failure(returncode: int, stdout: str, stderr: str) -> bool:
    if returncode == 0:
        return False
    if returncode == 255:
        return True
    combined = f"{stdout}\n{stderr}".lower()
    return any(marker in combined for marker in _SSH_TRANSPORT_ERROR_MARKERS)


def _parse_hardware_from_text(text: str) -> tuple[str, str | None, str | None, bool]:
    upper = text.upper()
    high_mem = bool(re.search(r"high[\s_-]?mem", text, flags=re.IGNORECASE))
    for gpu in ("H100", "A100", "L4", "G4", "T4"):
        if re.search(rf"\b{gpu}\b", upper):
            return gpu, gpu, None, high_mem
    lower = text.lower()
    for tpu in ("v6e1", "v5e1"):
        if re.search(rf"\b{tpu}\b", lower):
            return tpu, None, tpu, high_mem
    return "CPU", None, None, high_mem


def _parse_sessions_output(raw: str) -> list[dict[str, Any]]:
    """Parse active sessions from `colab sessions` (JSON, table, or line-oriented formats)."""
    cleaned = _strip_ansi(raw).strip()
    if not cleaned:
        return []
    lower_all = cleaned.lower()
    if "no active sessions" in lower_all or "no sessions" in lower_all:
        return []

    # 1. JSON format (list of dicts or {"sessions": [...]})
    if cleaned.startswith(("{", "[")):
        with suppress(json.JSONDecodeError):
            parsed = json.loads(cleaned)
            items: list[Any] = []
            if isinstance(parsed, list):
                items = parsed
            elif isinstance(parsed, dict) and isinstance(parsed.get("sessions"), list):
                items = parsed["sessions"]
            results: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                raw_name = str(item.get("session_name") or item.get("name") or item.get("session") or "").strip()
                if not raw_name or not _SESSION_NAME_RE.fullmatch(raw_name) or raw_name in seen:
                    continue
                seen.add(raw_name)
                hw_blob = " ".join(
                    str(item.get(k) or "")
                    for k in ("hardware", "gpu", "tpu", "accelerator", "runtime_type")
                )
                hardware, gpu, tpu, high_mem = _parse_hardware_from_text(hw_blob)
                if item.get("high_mem") is not None:
                    high_mem = bool(item.get("high_mem"))
                results.append(
                    {
                        "session_name": raw_name,
                        "hardware": hardware,
                        "gpu": gpu,
                        "tpu": tpu,
                        "high_mem": high_mem,
                        "status": str(item.get("status") or item.get("state") or "running").strip().lower(),
                        "colab_url": str(item.get("colab_url") or item.get("url") or "").strip() or None,
                        "raw_status": json.dumps(dict(item), sort_keys=True),
                    }
                )
            return results

    # 2. Table / line-oriented text format
    results = []
    seen = set()
    header_words = {"name", "session", "session_name", "id", "runtime", "hardware", "gpu", "tpu", "status", "state"}
    known_statuses = ("running", "idle", "busy", "starting", "stopped", "offline", "connected", "active")

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip table border / rule lines
        if re.fullmatch(r"[-=+_|│─┌┐└┘├┤┬┴┼\s]+", line):
            continue

        # Normalize leading bullet markers
        line_no_bullet = re.sub(r"^[-*•]\s+", "", line)

        # Key=value line like `session=exp1 gpu=T4 status=running`
        kv_name = re.search(r"\b(?:session|session_name|name)\s*=\s*([A-Za-z0-9][A-Za-z0-9._-]{0,63})", line_no_bullet)
        if kv_name:
            name_candidate = kv_name.group(1)
            cols = [name_candidate, line_no_bullet]
        elif "|" in line_no_bullet or "│" in line_no_bullet:
            cols = [c.strip() for c in re.split(r"[|│]", line_no_bullet) if c.strip()]
        else:
            cols = [c.strip() for c in re.split(r"\s{2,}|\t+", line_no_bullet) if c.strip()]
            if len(cols) == 1:
                cols = [c.strip(":(),[]") for c in line_no_bullet.split() if c.strip(":(),[]")]

        if not cols:
            continue

        lower_cols = [c.lower() for c in cols]
        if lower_cols[0] in {"name", "session", "session_name", "id"} and sum(
            1 for c in lower_cols if c in header_words
        ) >= 2:
            continue

        name_candidate = cols[0].strip(":(),[]")
        if name_candidate.lower() in {"total", "active", "none", "sessions", "session"}:
            continue
        if not _SESSION_NAME_RE.fullmatch(name_candidate) or name_candidate in seen:
            continue

        seen.add(name_candidate)
        rest_text = " ".join(cols[1:]) if len(cols) > 1 else line_no_bullet
        hardware, gpu, tpu, high_mem = _parse_hardware_from_text(rest_text)
        status_val = "running"
        rest_lower = rest_text.lower()
        for st in known_statuses:
            if re.search(rf"\b{st}\b", rest_lower):
                status_val = "running" if st in {"active", "connected"} else st
                break

        results.append(
            {
                "session_name": name_candidate,
                "hardware": hardware,
                "gpu": gpu,
                "tpu": tpu,
                "high_mem": high_mem,
                "status": status_val,
                "colab_url": _extract_https_url(line_no_bullet),
                "raw_status": line,
            }
        )
    return results


def _format_timeout_arg(timeout_sec: float) -> str:
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}.")
    if float(timeout_sec).is_integer():
        return str(int(timeout_sec))
    return f"{timeout_sec:g}"


def _build_session_intro_markdown(
    *,
    session_name: str,
    hardware: str,
    high_mem: bool,
    colab_url: str | None,
    ssh_host_alias: str | None,
    linked_experiment_id: str | None,
    linked_run_id: str | None,
) -> str:
    lines = [
        f"# ReiShI Colab Session: `{session_name}`",
        "",
        f"- **Kernel Target:** `colab:{session_name}`",
        f"- **Hardware:** `{hardware}`" + (" (high-mem)" if high_mem else ""),
        f"- **Colab URL:** {colab_url or '_unavailable_'}",
        f"- **OpenSSH Alias:** `{ssh_host_alias}` (`ssh {ssh_host_alias}`)"
        if ssh_host_alias
        else "- **OpenSSH Alias:** _not configured_",
    ]
    if linked_experiment_id:
        lines.append(f"- **Linked Experiment:** `{linked_experiment_id}`")
    if linked_run_id:
        lines.append(f"- **Linked Run:** `{linked_run_id}`")
    lines.extend(
        [
            "",
            "Cell 1 bootstraps `reishi_log_step(...)` and `reishi_export_log_file(...)` so all",
            "stdout/stderr metrics automatically ingest into ReiShI telemetry & incidents.",
        ]
    )
    return "\n".join(lines)


class ColabCliManager:
    """Orchestrates Google Colab CLI sessions, OAuth/keychain flows, SSH ProxyCommand, and `.ipynb` mirrors."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        db: DatabaseManager | None = None,
        artifact_store: ArtifactStore | None = None,
        binary: str | None = None,
        ssh_config_path: Path | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._db = db
        self._artifact_store = artifact_store
        self._explicit_binary = binary
        self._ssh_config_path = (
            ssh_config_path.expanduser()
            if ssh_config_path is not None
            else Path(cfg.connectors.colab.ssh_config_path).expanduser()
        )
        self._has_custom_runner = subprocess_runner is not None
        self._run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = (
            subprocess_runner if subprocess_runner is not None else subprocess.run
        )
        self._popen_factory: Callable[..., Any] = (
            popen_factory if popen_factory is not None else subprocess.Popen
        )
        self._auth_strategy: Literal["oauth2", "adc"] = cfg.connectors.colab.auth_strategy

        self._oauth_lock = threading.Lock()
        self._oauth_state: Literal["idle", "pending_consent", "authenticated", "error"] = "idle"
        self._oauth_auth_url: str | None = None
        self._oauth_email: str | None = None
        self._oauth_detail: str = ""
        self._oauth_proc: Any | None = None
        self._oauth_thread: threading.Thread | None = None

    @property
    def ssh_config_path(self) -> Path:
        return self._ssh_config_path

    def find_cli_binary(self) -> str | None:
        """Locate the `colab` executable from explicit override, PATH, or standard install dirs."""
        if self._explicit_binary is not None:
            cleaned = self._explicit_binary.strip()
            if not cleaned:
                return None
            if self._has_custom_runner:
                return cleaned
            candidate = Path(cleaned).expanduser()
            if candidate.is_file():
                return str(candidate)
            resolved = shutil.which(cleaned)
            return resolved

        configured = self._cfg.connectors.colab.cli_binary.strip() or "colab"
        resolved = shutil.which(configured)
        if resolved:
            return resolved

        fallbacks: list[Path] = [Path.home() / ".local" / "bin" / "colab"]
        if os.name == "nt":
            fallbacks.append(Path.home() / ".local" / "bin" / "colab.exe")
        else:
            fallbacks.append(Path("/usr/local/bin/colab"))

        for path in fallbacks:
            if path.is_file():
                return str(path)
        return None

    def _has_ssh_key(self) -> bool:
        ssh_dir = self._ssh_config_path.parent
        return any((ssh_dir / name).is_file() for name in _SSH_KEY_FILENAMES)

    def _build_cmd(
        self,
        binary: str,
        subcommand_args: Sequence[str],
        *,
        with_auth: bool = True,
        auth_strategy: Literal["oauth2", "adc"] | None = None,
    ) -> list[str]:
        cmd = [binary]
        if with_auth:
            strat = auth_strategy or self._auth_strategy
            cmd.append(f"--auth={strat}")
        cmd.extend(subcommand_args)
        return cmd

    def _run_cli(
        self,
        subcommand_args: Sequence[str],
        *,
        with_auth: bool = True,
        auth_strategy: Literal["oauth2", "adc"] | None = None,
        input_text: str | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[str]:
        binary = self.find_cli_binary()
        if not binary:
            raise ColabCliError(
                f"Google Colab CLI binary ({self._cfg.connectors.colab.cli_binary!r}) is not installed. "
                "Install `google-colab-cli` (v0.8+) or configure `[connectors.colab].cli_binary`."
            )
        cmd = self._build_cmd(
            binary,
            subcommand_args,
            with_auth=with_auth,
            auth_strategy=auth_strategy,
        )
        try:
            return self._run_subprocess(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ColabCliError(
                f"Colab CLI command timed out after {timeout:.1f}s: {shlex.join(cmd)}"
            ) from exc
        except FileNotFoundError as exc:
            raise ColabCliError(f"Colab CLI binary not found: {binary}") from exc
        except OSError as exc:
            raise ColabCliError(f"Failed to execute Colab CLI ({binary}): {exc}") from exc

    def _get_cli_version(self) -> str | None:
        try:
            res = self._run_cli(["version"], with_auth=False, timeout=5.0)
        except ColabCliError:
            return None
        if res.returncode != 0:
            return None
        lines = _strip_colab_chatter_lines(res.stdout or res.stderr or "")
        if not lines:
            return None
        return lines[0]

    def _get_usage_summary(self) -> str | None:
        try:
            res = self._run_cli(["usage"], timeout=10.0)
        except ColabCliError:
            return None
        if res.returncode != 0:
            return None
        lines = _strip_colab_chatter_lines(res.stdout or res.stderr or "")
        if not lines:
            return None
        return " · ".join(lines)

    def _snapshot_oauth_state(
        self,
    ) -> tuple[
        Literal["idle", "pending_consent", "authenticated", "error"],
        str | None,
        str | None,
        str,
        Any | None,
    ]:
        with self._oauth_lock:
            return (
                self._oauth_state,
                self._oauth_auth_url,
                self._oauth_email,
                self._oauth_detail,
                self._oauth_proc,
            )

    def get_auth_status(self, *, include_usage: bool = True) -> ColabAuthStatus:
        """Inspect Colab CLI installation, version, OAuth/ADC credentials, keychain state, and usage."""
        binary = self.find_cli_binary()
        if not binary:
            return ColabAuthStatus(
                cli_installed=False,
                cli_path=None,
                authenticated=False,
                auth_strategy=self._auth_strategy,
                oauth_flow_state="idle",
                detail="Google Colab CLI is not installed.",
            )

        cli_version = self._get_cli_version()

        with self._oauth_lock:
            flow_state = self._oauth_state
            flow_url = self._oauth_auth_url
            flow_detail = self._oauth_detail
            flow_proc = self._oauth_proc

        if flow_state == "pending_consent" and flow_proc is not None and flow_proc.poll() is None:
            return ColabAuthStatus(
                cli_installed=True,
                cli_path=binary,
                cli_version=cli_version,
                authenticated=False,
                auth_strategy=self._auth_strategy,
                keychain_backed=False,
                oauth_flow_state="pending_consent",
                oauth_auth_url=flow_url,
                detail=flow_detail or "Waiting for Google OAuth consent in browser.",
            )

        try:
            res = self._run_cli(["whoami"], timeout=10.0)
        except ColabCliError as exc:
            return ColabAuthStatus(
                cli_installed=True,
                cli_path=binary,
                cli_version=cli_version,
                authenticated=False,
                auth_strategy=self._auth_strategy,
                oauth_flow_state="error" if flow_state == "error" else flow_state,
                oauth_auth_url=flow_url,
                detail=str(exc),
            )

        combined = _strip_ansi(f"{res.stdout or ''}\n{res.stderr or ''}").strip()
        email = _extract_email(combined)
        scopes = _extract_scopes(combined)
        auth_url = _extract_oauth_url(combined) or flow_url

        authenticated = (
            res.returncode == 0
            and not _looks_unauthenticated(combined)
            and (email is not None or bool(combined))
        )
        keychain_backed = self._auth_strategy == "oauth2" and authenticated
        usage_summary = self._get_usage_summary() if (authenticated and include_usage) else None

        effective_flow_state: Literal["idle", "pending_consent", "authenticated", "error"]
        if authenticated:
            effective_flow_state = "authenticated"
            with self._oauth_lock:
                self._oauth_state = "authenticated"
                if email:
                    self._oauth_email = email
                self._oauth_detail = f"Authenticated as {email or 'Google Colab user'}."
        elif flow_state in {"pending_consent", "error"}:
            effective_flow_state = flow_state
        else:
            effective_flow_state = "idle"

        detail = (
            f"Authenticated as {email or 'Google Colab user'} via {self._auth_strategy}."
            if authenticated
            else (combined or flow_detail or "Not authenticated with Google Colab CLI.")
        )
        return ColabAuthStatus(
            cli_installed=True,
            cli_path=binary,
            cli_version=cli_version,
            authenticated=authenticated,
            auth_strategy=self._auth_strategy,
            email=email,
            scopes=scopes,
            keychain_backed=keychain_backed,
            usage_summary=usage_summary,
            oauth_flow_state=effective_flow_state,
            oauth_auth_url=None if authenticated else auth_url,
            detail=detail,
        )

    def start_oauth_login(self, *, wait_sec: float = 2.0) -> ColabOAuthStartResult:
        """Start Google Colab CLI's InstalledAppFlow OAuth2 login in a background thread.

        Captures any `https://accounts.google.com/...` URL printed by `colab --auth=oauth2 whoami`
        so UIs can show a clickable link alongside the auto-opened browser tab while `colab` stores
        the refresh token directly in the OS keychain via `keyring`.
        """
        binary = self.find_cli_binary()
        if not binary:
            return ColabOAuthStartResult(
                started=False,
                already_authenticated=False,
                state="error",
                detail="Google Colab CLI is not installed.",
            )

        status = self.get_auth_status(include_usage=False)
        if status.authenticated:
            return ColabOAuthStartResult(
                started=False,
                already_authenticated=True,
                email=status.email,
                state="authenticated",
                detail=f"Already authenticated as {status.email or 'Google Colab user'}.",
            )
        if status.oauth_flow_state == "pending_consent":
            with self._oauth_lock:
                still_running = self._oauth_proc is not None and self._oauth_proc.poll() is None
                cur_url = self._oauth_auth_url
                cur_detail = self._oauth_detail
            if still_running:
                return ColabOAuthStartResult(
                    started=True,
                    already_authenticated=False,
                    auth_url=cur_url,
                    state="pending_consent",
                    detail=cur_detail or "Google OAuth consent flow is already in progress.",
                )

        cmd = self._build_cmd(binary, ["whoami"], with_auth=True, auth_strategy="oauth2")
        try:
            proc = self._popen_factory(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            with self._oauth_lock:
                self._oauth_state = "error"
                self._oauth_detail = f"Failed to launch OAuth flow: {exc}"
                self._oauth_proc = None
            return ColabOAuthStartResult(
                started=False,
                already_authenticated=False,
                state="error",
                detail=f"Failed to launch OAuth flow: {exc}",
            )

        signal_event = threading.Event()
        with self._oauth_lock:
            self._oauth_state = "pending_consent"
            self._oauth_auth_url = None
            self._oauth_email = None
            self._oauth_detail = "Google Colab OAuth consent flow started."
            self._oauth_proc = proc

        def _watch_oauth() -> None:
            collected: list[str] = []
            found_url: str | None = None
            found_email: str | None = None
            try:
                stream = getattr(proc, "stdout", None)
                if stream is not None:
                    for raw_line in stream:
                        line = _strip_ansi(str(raw_line))
                        collected.append(line)
                        if found_url is None:
                            url_hit = _extract_oauth_url(line)
                            if url_hit:
                                found_url = url_hit
                                with self._oauth_lock:
                                    self._oauth_auth_url = found_url
                                    self._oauth_detail = (
                                        "Open the Google OAuth URL to authorize Colab CLI."
                                    )
                                signal_event.set()
                        if found_email is None:
                            email_hit = _extract_email(line)
                            if email_hit:
                                found_email = email_hit
                rc = proc.wait()
                combined = "".join(collected).strip()
                if found_email is None:
                    found_email = _extract_email(combined)
                if found_url is None:
                    found_url = _extract_oauth_url(combined)

                succeeded = (
                    rc == 0
                    and not _looks_unauthenticated(combined)
                    and (found_email is not None or bool(combined))
                )
                with self._oauth_lock:
                    if succeeded:
                        self._oauth_state = "authenticated"
                        self._oauth_email = found_email
                        self._oauth_auth_url = found_url
                        self._oauth_detail = (
                            f"Authenticated as {found_email or 'Google Colab user'} "
                            "and stored credentials in the OS keychain."
                        )
                    else:
                        self._oauth_state = "error"
                        self._oauth_auth_url = found_url
                        self._oauth_detail = (
                            combined or f"Colab OAuth login exited with status {rc}."
                        )
                    self._oauth_proc = None
            except Exception as exc:
                with self._oauth_lock:
                    self._oauth_state = "error"
                    self._oauth_detail = f"OAuth monitor error: {exc}"
                    self._oauth_proc = None
            finally:
                signal_event.set()

        thread = threading.Thread(
            target=_watch_oauth,
            name="reishi-colab-oauth",
            daemon=True,
        )
        with self._oauth_lock:
            self._oauth_thread = thread
        thread.start()

        signal_event.wait(timeout=max(0.0, float(wait_sec)))

        state, auth_url, email, detail, _ = self._snapshot_oauth_state()

        if state == "authenticated":
            return ColabOAuthStartResult(
                started=True,
                already_authenticated=False,
                auth_url=auth_url,
                email=email,
                state="authenticated",
                detail=detail,
            )
        if state == "error":
            return ColabOAuthStartResult(
                started=False,
                already_authenticated=False,
                auth_url=auth_url,
                email=email,
                state="error",
                detail=detail,
            )
        return ColabOAuthStartResult(
            started=True,
            already_authenticated=False,
            auth_url=auth_url,
            email=email,
            state="pending_consent",
            detail=detail or "Complete Google OAuth consent in your browser.",
        )

    def _update_notebook_cell_output(
        self,
        notebook_id: str,
        cell_index: int,
        *,
        stdout: str,
        stderr: str,
        execution_count: int = 1,
        image_png_base64: str | None = None,
    ) -> None:
        if self._db is None or self._artifact_store is None:
            return
        with self._db.session() as sess:
            row = sess.get(Notebook, notebook_id)
            if row is None:
                return
            uri = row.notebook_uri
            kernel_target = row.kernel_target
            linked_run_id = row.linked_run_id
            title = row.title

        raw_bytes = self._artifact_store.get_bytes(uri)
        doc = json.loads(raw_bytes.decode("utf-8"))
        cells: list[dict[str, Any]] = list(doc.get("cells") or [])
        if not (0 <= cell_index < len(cells)):
            return
        cells[cell_index]["execution_count"] = execution_count
        cells[cell_index]["outputs"] = make_stream_outputs(
            stdout,
            stderr,
            image_png_base64=image_png_base64,
        )
        doc["cells"] = cells

        self._artifact_store.put_bytes(
            uri,
            json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8"),
            retention_policy=RetentionPolicy.MILESTONE,
            run_id=linked_run_id,
            kind="notebook",
            metadata={
                "notebook_id": notebook_id,
                "title": title,
                "kernel_target": kernel_target,
            },
        )
        now = datetime.now(UTC)
        with self._db.session() as sess:
            row2 = sess.get(Notebook, notebook_id)
            if row2 is not None:
                row2.last_executed_at = now
                row2.updated_at = now
                sess.flush()

    def _upsert_cluster_node(
        self,
        session_name: str,
        *,
        hardware: str,
        gpu: str | None,
        tpu: str | None,
        high_mem: bool,
        colab_url: str | None,
        ssh_host_alias: str | None,
        notebook_id: str | None,
    ) -> None:
        if self._db is None:
            return
        node_id = f"colab:{session_name}"
        has_accel = bool(gpu or tpu)
        # ClusterNode enforces `CHECK (total_gpus > 0)` and `CHECK (free_gpus >= 0)`.
        # Represent a CPU-only Colab worker with 1 logical slot and `free_gpus=0` so GPU
        # pool routers do not dispatch GPU jobs to it while staying schema-valid.
        total_gpus = 1
        free_gpus = 1 if has_accel else 0
        allowed_tiers = [t.value for t in self._cfg.connectors.colab.allowed_tiers]
        hardware_sku = f"Colab-{hardware}"
        now = datetime.now(UTC)
        telemetry: dict[str, Any] = {
            "session_name": session_name,
            "hardware": hardware,
            "gpu": gpu,
            "tpu": tpu,
            "high_mem": high_mem,
            "accelerator_count": 1 if has_accel else 0,
            "colab_url": colab_url,
            "ssh_host_alias": ssh_host_alias,
            "notebook_id": notebook_id,
        }

        with self._db.session() as sess:
            node = sess.get(ClusterNode, node_id)
            if node is None:
                node = ClusterNode(
                    node_id=node_id,
                    connector_kind="colab_pull",
                    dispatch_mode="pull_ephemeral",
                    hardware_sku=hardware_sku,
                    allowed_tiers=allowed_tiers,
                    total_gpus=total_gpus,
                    free_gpus=free_gpus,
                    session_started_at=now,
                    health_status="healthy",
                    last_heartbeat_at=now,
                    live_telemetry=telemetry,
                )
                sess.add(node)
            else:
                node.connector_kind = "colab_pull"
                node.dispatch_mode = "pull_ephemeral"
                node.hardware_sku = hardware_sku
                node.allowed_tiers = allowed_tiers
                node.total_gpus = total_gpus
                node.free_gpus = free_gpus
                node.session_started_at = now
                node.health_status = "healthy"
                node.last_heartbeat_at = now
                node.live_telemetry = telemetry
            sess.flush()

    def start_session(
        self,
        session_name: str,
        *,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        experiment_id: str | None = None,
        run_id: str | None = None,
        configure_ssh: bool | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        created_by: str = "operator",
    ) -> ColabSessionInfo:
        """Provision a Google Colab session, configure OpenSSH ProxyCommand, create live `.ipynb`, and bootstrap bridge."""
        validated_name = validate_session_name(session_name)
        norm_gpu, norm_tpu = validate_hardware_selection(gpu, tpu)
        hardware = norm_gpu or norm_tpu or "CPU"

        new_args = ["new", "-s", validated_name]
        if norm_gpu is not None:
            new_args.extend(["--gpu", norm_gpu])
        if norm_tpu is not None:
            new_args.extend(["--tpu", norm_tpu])
        if high_mem:
            new_args.append("--high-mem")

        new_res = self._run_cli(new_args, timeout=120.0)
        if new_res.returncode != 0:
            err_detail = _strip_ansi((new_res.stderr or new_res.stdout or "").strip())
            raise ColabCliError(
                f"Failed to start Colab session '{validated_name}' (rc={new_res.returncode}): "
                f"{err_detail or 'unknown error'}"
            )
        raw_status = _strip_ansi((new_res.stdout or new_res.stderr or "").strip())

        colab_url: str | None = None
        try:
            url_res = self._run_cli(["url", "-s", validated_name], timeout=15.0)
            if url_res.returncode == 0:
                colab_url = _extract_https_url(f"{url_res.stdout or ''}\n{url_res.stderr or ''}")
        except ColabCliError:
            colab_url = None

        do_ssh = (
            self._cfg.connectors.colab.auto_configure_ssh
            if configure_ssh is None
            else configure_ssh
        )
        ssh_alias: str | None = None
        ssh_command: str | None = None
        if do_ssh:
            cli_bin = self.find_cli_binary() or self._cfg.connectors.colab.cli_binary
            ssh_alias = upsert_ssh_config_entry(
                self._ssh_config_path,
                validated_name,
                colab_binary=cli_bin,
                auth_strategy=self._auth_strategy,
                gpu=norm_gpu,
                tpu=norm_tpu,
                high_mem=high_mem,
            )
            ssh_command = f"ssh {ssh_alias}"

        ssh_key_available = self._has_ssh_key()

        export_code = build_reishi_export_cell(
            validated_name,
            run_id=run_id,
            experiment_id=experiment_id,
            relay_url=self._cfg.connectors.ephemeral_relay.relay_url,
        )

        notebook_id: str | None = None
        if create_notebook and self._db is not None and self._artifact_store is not None:
            intro_md = _build_session_intro_markdown(
                session_name=validated_name,
                hardware=hardware,
                high_mem=high_mem,
                colab_url=colab_url,
                ssh_host_alias=ssh_alias,
                linked_experiment_id=experiment_id,
                linked_run_id=run_id,
            )
            nb_row = create_notebook_record(
                self._cfg,
                self._db,
                self._artifact_store,
                title=f"Colab Session: {validated_name} ({hardware})",
                notebook_kind="colab_worker",
                kernel_target=f"colab:{validated_name}",
                cells=[
                    {
                        "cell_type": "markdown",
                        "source": intro_md,
                        "metadata": {"reishi_role": "colab_session_header"},
                    },
                    {
                        "cell_type": "code",
                        "source": export_code,
                        "execution_count": None,
                        "outputs": [],
                        "metadata": {"reishi_role": "colab_export_bootstrap"},
                    },
                ],
                linked_experiment_id=experiment_id,
                linked_run_id=run_id,
                summary=f"Live ReiShI mirror for Google Colab session '{validated_name}' ({hardware}).",
                created_by=created_by,
                extra_metadata={
                    "session_name": validated_name,
                    "hardware": hardware,
                    "gpu": norm_gpu,
                    "tpu": norm_tpu,
                    "high_mem": high_mem,
                    "colab_url": colab_url,
                    "ssh_host_alias": ssh_alias,
                },
            )
            notebook_id = nb_row.notebook_id

        bootstrap_ok: bool | None = None
        if bootstrap_export_cell:
            try:
                boot_res = self._run_cli(
                    ["exec", "-s", validated_name, "--timeout", "60"],
                    input_text=export_code,
                    timeout=75.0,
                )
                bootstrap_ok = boot_res.returncode == 0
                boot_stdout = boot_res.stdout or ""
                boot_stderr = boot_res.stderr or ""
            except ColabCliError as exc:
                bootstrap_ok = False
                boot_stdout = ""
                boot_stderr = str(exc)

            if notebook_id is not None:
                self._update_notebook_cell_output(
                    notebook_id,
                    1,
                    stdout=boot_stdout,
                    stderr=boot_stderr,
                    execution_count=1,
                )

        self._upsert_cluster_node(
            validated_name,
            hardware=hardware,
            gpu=norm_gpu,
            tpu=norm_tpu,
            high_mem=high_mem,
            colab_url=colab_url,
            ssh_host_alias=ssh_alias,
            notebook_id=notebook_id,
        )

        return ColabSessionInfo(
            session_name=validated_name,
            hardware=hardware,
            gpu=norm_gpu,
            tpu=norm_tpu,
            high_mem=high_mem,
            status="running",
            ssh_host_alias=ssh_alias,
            ssh_command=ssh_command,
            ssh_key_available=ssh_key_available,
            colab_url=colab_url,
            notebook_id=notebook_id,
            linked_experiment_id=experiment_id,
            linked_run_id=run_id,
            bootstrap_ok=bootstrap_ok,
            raw_status=raw_status,
        )

    def list_sessions(self) -> dict[str, Any]:
        """List active Colab sessions enriched with ReiShI `Notebook` and `ClusterNode` metadata."""
        binary = self.find_cli_binary()
        if not binary:
            return {
                "cli_installed": False,
                "authenticated": False,
                "usage_summary": None,
                "sessions": [],
            }

        try:
            sess_res = self._run_cli(["sessions"], timeout=15.0)
        except ColabCliError:
            return {
                "cli_installed": True,
                "authenticated": False,
                "usage_summary": None,
                "sessions": [],
            }

        combined = _strip_ansi(f"{sess_res.stdout or ''}\n{sess_res.stderr or ''}").strip()
        if sess_res.returncode != 0 or _looks_unauthenticated(combined):
            return {
                "cli_installed": True,
                "authenticated": False,
                "usage_summary": None,
                "sessions": [],
            }

        usage_summary = self._get_usage_summary()
        raw_sessions = _parse_sessions_output(sess_res.stdout or "")
        ssh_key_available = self._has_ssh_key()
        enriched: list[dict[str, Any]] = []

        for item in raw_sessions:
            name = str(item["session_name"])
            hardware = str(item["hardware"])
            gpu: str | None = item.get("gpu")
            tpu: str | None = item.get("tpu")
            high_mem = bool(item.get("high_mem", False))
            status_str = str(item.get("status") or "running")
            colab_url: str | None = item.get("colab_url")
            notebook_id: str | None = None
            linked_experiment_id: str | None = None
            linked_run_id: str | None = None

            alias_candidate = ssh_host_alias_for(name)
            ssh_alias = (
                alias_candidate if _ssh_config_has_alias(self._ssh_config_path, alias_candidate) else None
            )
            ssh_command = f"ssh {ssh_alias}" if ssh_alias else None

            if self._db is not None:
                nb = find_notebook_for_kernel_target(self._db, f"colab:{name}")
                if nb is not None:
                    notebook_id = nb.notebook_id
                    linked_experiment_id = nb.linked_experiment_id
                    linked_run_id = nb.linked_run_id

                with self._db.session() as db_sess:
                    node = db_sess.get(ClusterNode, f"colab:{name}")
                    if node is not None:
                        telem = dict(node.live_telemetry or {})
                        if colab_url is None and isinstance(telem.get("colab_url"), str):
                            colab_url = telem["colab_url"]
                        if ssh_alias is None and isinstance(telem.get("ssh_host_alias"), str):
                            ssh_alias = telem["ssh_host_alias"]
                            ssh_command = f"ssh {ssh_alias}"
                        if hardware == "CPU" and node.hardware_sku.startswith("Colab-"):
                            sku_hw = node.hardware_sku.removeprefix("Colab-")
                            hw2, gpu2, tpu2, hm2 = _parse_hardware_from_text(sku_hw)
                            hardware = hw2
                            gpu = gpu or gpu2
                            tpu = tpu or tpu2
                            high_mem = high_mem or hm2

            info = ColabSessionInfo(
                session_name=name,
                hardware=hardware,
                gpu=gpu,
                tpu=tpu,
                high_mem=high_mem,
                status=status_str,
                ssh_host_alias=ssh_alias,
                ssh_command=ssh_command,
                ssh_key_available=ssh_key_available,
                colab_url=colab_url,
                notebook_id=notebook_id,
                linked_experiment_id=linked_experiment_id,
                linked_run_id=linked_run_id,
                raw_status=str(item.get("raw_status") or ""),
            )
            enriched.append(info.model_dump())

        return {
            "cli_installed": True,
            "authenticated": True,
            "usage_summary": usage_summary,
            "sessions": enriched,
        }

    def _resolve_notebook_target(
        self,
        session_name: str,
        notebook_id: str | None,
    ) -> tuple[str | None, str | None]:
        """Return `(notebook_id, linked_run_id)` for a session when `db` is configured."""
        if self._db is None:
            return notebook_id, None
        if notebook_id is not None:
            with self._db.session() as sess:
                row = sess.get(Notebook, notebook_id)
                if row is not None:
                    return row.notebook_id, row.linked_run_id
            return notebook_id, None
        nb = find_notebook_for_kernel_target(self._db, f"colab:{session_name}")
        if nb is not None:
            return nb.notebook_id, nb.linked_run_id
        return None, None

    def _maybe_ingest_output(
        self,
        session_name: str,
        stdout: str,
        stderr: str,
        *,
        run_id: str | None,
        eval_suite_id: str | None,
        ingest_logs: bool | None,
    ) -> tuple[int, int, int]:
        do_ingest = (
            self._cfg.connectors.colab.auto_ingest_logs
            if ingest_logs is None
            else ingest_logs
        )
        if not do_ingest or self._db is None:
            return 0, 0, 0

        combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part).strip()
        if not combined:
            return 0, 0, 0

        artifact = IngestArtifactInput(
            filename=f"colab_{session_name}.log",
            content=combined,
            format="log",
        )
        try:
            bundle, _ = parse_artifacts_to_bundle(
                [artifact],
                run_id_override=run_id,
                eval_suite_override=eval_suite_id,
                hardware_sku_default=f"Colab-{session_name}",
                default_eval_suite_id=self._cfg.auto_ingest.default_eval_suite_id,
            )
            has_signals = bool(
                bundle.step_metrics
                or bundle.eval_results
                or bundle.resource_profiles
                or bundle.loss_anomalies
                or bundle.error_signals
                or bundle.explicit_incidents
                or bundle.external_models
            )
            if not has_signals:
                return 0, 0, 0

            ingester = UniversalAutoIngester(
                self._cfg,
                base_dir=self._base_dir,
                db=self._db,
            )
            report = ingester.ingest_artifacts(
                [artifact],
                run_id=run_id,
                eval_suite_id=eval_suite_id,
            )
            return (
                report.step_metrics_written,
                report.eval_results_written,
                report.incidents_created_or_linked,
            )
        except Exception:
            return 0, 0, 0

    def _maybe_append_notebook_cell(
        self,
        session_name: str,
        *,
        notebook_id: str | None,
        append_to_notebook: bool,
        source: str,
        stdout: str,
        stderr: str,
        image_png_base64: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, int | None]:
        if not append_to_notebook or self._db is None or self._artifact_store is None:
            return notebook_id, None
        resolved_nb_id, _ = self._resolve_notebook_target(session_name, notebook_id)
        if resolved_nb_id is None:
            return None, None
        try:
            cell_idx = append_executed_cell_to_notebook(
                self._db,
                self._artifact_store,
                resolved_nb_id,
                source=source,
                cell_type="code",
                stdout=stdout,
                stderr=stderr,
                image_png_base64=image_png_base64,
                metadata=metadata,
            )
            return resolved_nb_id, cell_idx
        except LookupError:
            return None, None

    def exec_kernel(
        self,
        session_name: str,
        code: str,
        *,
        timeout_sec: float = 120.0,
        env: Mapping[str, str] | None = None,
        capture_image: bool = False,
        notebook_id: str | None = None,
        append_to_notebook: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        ingest_logs: bool | None = None,
    ) -> ColabExecResult:
        """Execute Python code on a Colab session's live kernel via `colab exec` (stdin)."""
        validated_name = validate_session_name(session_name)
        timeout_arg = _format_timeout_arg(timeout_sec)

        args = ["exec", "-s", validated_name, "--timeout", timeout_arg]
        if env:
            for key, val in env.items():
                if not _ENV_KEY_RE.fullmatch(key):
                    raise ValueError(f"Invalid environment variable name: {key!r}")
                if "\x00" in val or "\n" in val:
                    raise ValueError(f"Invalid control character in env value for {key!r}")
                args.extend(["--env", f"{key}={val}"])

        image_png_base64: str | None = None
        t0 = time.perf_counter()
        if capture_image:
            with tempfile.TemporaryDirectory(prefix="reishi_colab_img_") as tmpdir:
                img_path = Path(tmpdir) / "output.png"
                args_with_img = [*args, "--output-image", str(img_path)]
                res = self._run_cli(
                    args_with_img,
                    input_text=code,
                    timeout=timeout_sec + 15.0,
                )
                if img_path.is_file() and img_path.stat().st_size > 0:
                    image_png_base64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        else:
            res = self._run_cli(args, input_text=code, timeout=timeout_sec + 15.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        stdout = res.stdout or ""
        stderr = res.stderr or ""

        resolved_nb_id, nb_linked_run_id = self._resolve_notebook_target(validated_name, notebook_id)
        effective_run_id = run_id or nb_linked_run_id

        ingested_steps, ingested_evals, ingested_incidents = self._maybe_ingest_output(
            validated_name,
            stdout,
            stderr,
            run_id=effective_run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        final_nb_id, cell_index = self._maybe_append_notebook_cell(
            validated_name,
            notebook_id=resolved_nb_id,
            append_to_notebook=append_to_notebook,
            source=code,
            stdout=stdout,
            stderr=stderr,
            image_png_base64=image_png_base64,
            metadata={"reishi_mode": "kernel_exec", "returncode": res.returncode},
        )

        return ColabExecResult(
            session_name=validated_name,
            mode="kernel_exec",
            source=code,
            stdout=stdout,
            stderr=stderr,
            returncode=res.returncode,
            elapsed_ms=round(elapsed_ms, 3),
            image_png_base64=image_png_base64,
            ingested_steps=ingested_steps,
            ingested_evals=ingested_evals,
            ingested_incidents=ingested_incidents,
            notebook_id=final_nb_id,
            cell_index=cell_index,
        )

    def exec_ssh(
        self,
        session_name: str,
        command: str | Sequence[str],
        *,
        timeout_sec: float = 120.0,
        fallback_to_kernel: bool = True,
        notebook_id: str | None = None,
        append_to_notebook: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        ingest_logs: bool | None = None,
    ) -> ColabExecResult:
        """Run a one-shot non-interactive SSH command via `colab ssh -s <name> -- ...`.

        Transparently falls back to `exec_kernel` (wrapping `subprocess.run` via JSON-serialized
        argv, never raw shell interpolation) when SSH fails due to missing SSH key, HTTP 429, or
        SSH unavailability and `fallback_to_kernel=True`.
        """
        validated_name = validate_session_name(session_name)
        _format_timeout_arg(timeout_sec)

        if isinstance(command, str):
            cmd_display = command.strip()
            if not cmd_display:
                raise ValueError("SSH command must not be empty.")
            remote_argv: list[str] = ["bash", "-lc", command]
        else:
            remote_argv = [str(arg) for arg in command]
            if not remote_argv:
                raise ValueError("SSH command argv must not be empty.")
            cmd_display = shlex.join(remote_argv)

        ssh_args = ["ssh", "-s", validated_name, "--", *remote_argv]
        mode: Literal["ssh_exec", "kernel_fallback"] = "ssh_exec"
        t0 = time.perf_counter()
        res = self._run_cli(ssh_args, timeout=timeout_sec + 15.0)
        stdout = res.stdout or ""
        stderr = res.stderr or ""
        returncode = res.returncode

        if fallback_to_kernel and _is_ssh_transport_failure(returncode, stdout, stderr):
            mode = "kernel_fallback"
            argv_json_literal = json.dumps(json.dumps(remote_argv))
            fallback_code = (
                "import json as _r_json, subprocess as _r_sp, sys as _r_sys\n"
                f"_r_cmd = _r_json.loads({argv_json_literal})\n"
                f"_r_proc = _r_sp.run(_r_cmd, capture_output=True, text=True, timeout={float(timeout_sec)!r})\n"
                "if _r_proc.stdout:\n"
                "    _r_sys.stdout.write(_r_proc.stdout)\n"
                "if _r_proc.stderr:\n"
                "    _r_sys.stderr.write(_r_proc.stderr)\n"
                "if _r_proc.returncode != 0:\n"
                "    _r_sys.exit(_r_proc.returncode)\n"
            )
            kernel_res = self.exec_kernel(
                validated_name,
                fallback_code,
                timeout_sec=timeout_sec,
                append_to_notebook=False,
                ingest_logs=False,
            )
            stdout = kernel_res.stdout
            stderr = kernel_res.stderr
            returncode = kernel_res.returncode

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cell_source = f"# %% [ssh] {cmd_display}"

        resolved_nb_id, nb_linked_run_id = self._resolve_notebook_target(validated_name, notebook_id)
        effective_run_id = run_id or nb_linked_run_id

        ingested_steps, ingested_evals, ingested_incidents = self._maybe_ingest_output(
            validated_name,
            stdout,
            stderr,
            run_id=effective_run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        final_nb_id, cell_index = self._maybe_append_notebook_cell(
            validated_name,
            notebook_id=resolved_nb_id,
            append_to_notebook=append_to_notebook,
            source=cell_source,
            stdout=stdout,
            stderr=stderr,
            metadata={
                "reishi_mode": mode,
                "reishi_ssh_command": cmd_display,
                "returncode": returncode,
            },
        )

        return ColabExecResult(
            session_name=validated_name,
            mode=mode,
            source=cell_source,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            elapsed_ms=round(elapsed_ms, 3),
            ingested_steps=ingested_steps,
            ingested_evals=ingested_evals,
            ingested_incidents=ingested_incidents,
            notebook_id=final_nb_id,
            cell_index=cell_index,
        )

    def sync_files(
        self,
        session_name: str,
        direction: Literal["upload", "download"],
        local_path: str | Path,
        remote_path: str,
        *,
        timeout_sec: float = 300.0,
    ) -> ColabSyncResult:
        """Transfer a file or directory to/from a Colab runtime via `colab upload` or `colab download`."""
        validated_name = validate_session_name(session_name)
        if direction not in ("upload", "download"):
            raise ValueError(f"Invalid sync direction {direction!r}; expected 'upload' or 'download'.")

        local_str = str(Path(local_path).expanduser())
        remote_str = remote_path.strip()
        if not local_str or not remote_str:
            raise ValueError("Both local_path and remote_path must be non-empty.")

        if direction == "upload":
            args = ["upload", "-s", validated_name, local_str, remote_str]
        else:
            args = ["download", "-s", validated_name, remote_str, local_str]

        res = self._run_cli(args, timeout=timeout_sec)
        ok = res.returncode == 0
        detail = _strip_ansi((res.stdout or res.stderr or "").strip())
        if not detail:
            detail = f"{direction} completed." if ok else f"{direction} failed with rc={res.returncode}."

        return ColabSyncResult(
            session_name=validated_name,
            direction=direction,
            local_path=local_str,
            remote_path=remote_str,
            ok=ok,
            detail=detail,
        )

    def restart_kernel(
        self,
        session_name: str,
        *,
        timeout_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Restart the Python kernel of a running Colab session via `colab restart-kernel`."""
        validated_name = validate_session_name(session_name)
        res = self._run_cli(["restart-kernel", "-s", validated_name], timeout=timeout_sec)
        if res.returncode != 0:
            err_detail = _strip_ansi((res.stderr or res.stdout or "").strip())
            raise ColabCliError(
                f"Failed to restart kernel for Colab session '{validated_name}' "
                f"(rc={res.returncode}): {err_detail or 'unknown error'}"
            )

        if self._db is not None:
            now = datetime.now(UTC)
            with self._db.session() as sess:
                node = sess.get(ClusterNode, f"colab:{validated_name}")
                if node is not None:
                    node.last_heartbeat_at = now
                    sess.flush()

        detail = _strip_ansi((res.stdout or res.stderr or "").strip()) or "Kernel restarted."
        return {
            "session_name": validated_name,
            "restarted": True,
            "detail": detail,
        }

    def stop_session(
        self,
        session_name: str,
        *,
        remove_ssh_config: bool = True,
        timeout_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Stop a Colab session, clean up its `~/.ssh/config` block, and mark its `ClusterNode` offline."""
        validated_name = validate_session_name(session_name)
        res = self._run_cli(["stop", "-s", validated_name], timeout=timeout_sec)
        if res.returncode != 0:
            err_detail = _strip_ansi((res.stderr or res.stdout or "").strip())
            raise ColabCliError(
                f"Failed to stop Colab session '{validated_name}' "
                f"(rc={res.returncode}): {err_detail or 'unknown error'}"
            )

        ssh_removed = (
            remove_ssh_config_entry(self._ssh_config_path, validated_name)
            if remove_ssh_config
            else False
        )

        node_marked_offline = False
        if self._db is not None:
            now = datetime.now(UTC)
            with self._db.session() as sess:
                node = sess.get(ClusterNode, f"colab:{validated_name}")
                if node is not None:
                    node.health_status = "offline"
                    node.free_gpus = 0
                    node.last_heartbeat_at = now
                    sess.flush()
                    node_marked_offline = True

        detail = _strip_ansi((res.stdout or res.stderr or "").strip()) or "Session stopped."
        return {
            "session_name": validated_name,
            "stopped": True,
            "ssh_config_removed": ssh_removed,
            "cluster_node_offline": node_marked_offline,
            "detail": detail,
        }


__all__ = [
    "VALID_AUTH_STRATEGIES",
    "VALID_COLAB_GPUS",
    "VALID_COLAB_TPUS",
    "ColabAuthStatus",
    "ColabCliError",
    "ColabCliManager",
    "ColabExecResult",
    "ColabOAuthStartResult",
    "ColabSessionInfo",
    "ColabSyncResult",
    "build_reishi_export_cell",
    "remove_ssh_config_entry",
    "ssh_host_alias_for",
    "upsert_ssh_config_entry",
    "validate_hardware_selection",
    "validate_session_name",
]
