"""Layer 2 Lightning AI CLI orchestrator, OAuth/keychain manager, OpenSSH manager, and persistent notebook kernel bridge.

Wraps the official `lightning` CLI (`https://lightning.ai/cli/install.sh`) safely across OSes:
- Non-blocking browser OAuth2 login (`lightning login`) saving to OS keychain, plus `LIGHTNING_API_KEY` fallback
- Full Studio lifecycle (`list`, `start --create --machine ...`, `switch-machine`, `stop`)
- OpenSSH config management via `lightning ssh generate` into delimited `~/.ssh/config` blocks
- Zero-dependency persistent Python Unix-socket kernel inside the Studio (Colab-identical state across cells + PNG plots)
- Automatic ReiShI log ingestion via `UniversalAutoIngester` and live `.ipynb` mirroring
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from reishi.common.config import ReishiConfig
from reishi.common.paths import atomic_write_text
from reishi.connectors.auto_ingest import (
    IngestArtifactInput,
    UniversalAutoIngester,
    parse_artifacts_to_bundle,
)
from reishi.connectors.ssh_host import _REMOTE_CLIENT_SCRIPT, _REMOTE_KERNEL_SCRIPT
from reishi.storage.artifacts import ArtifactStore
from reishi.storage.database import DatabaseManager
from reishi.storage.models import ClusterNode
from reishi.storage.notebook_store import (
    append_executed_cell_to_notebook,
    create_notebook_record,
    find_notebook_for_kernel_target,
    make_stream_outputs,
)

LIGHTNING_KERNEL_PREFIX = "lightning:"

VALID_LIGHTNING_MACHINES: frozenset[str] = frozenset(
    {
        "A100",
        "A100_X_2",
        "A100_X_4",
        "A100_X_8",
        "B200",
        "B200_X_8",
        "CPU",
        "CPU_SMALL",
        "CPU_X_2",
        "CPU_X_4",
        "CPU_X_8",
        "CPU_X_16",
        "DATA_PREP",
        "DATA_PREP_MAX",
        "DATA_PREP_ULTRA",
        "H100",
        "H100_X_2",
        "H100_X_4",
        "H100_X_8",
        "H200",
        "H200_X_2",
        "H200_X_4",
        "H200_X_8",
        "L4",
        "L4_X_2",
        "L4_X_4",
        "L4_X_8",
        "L40S",
        "L40S_X_2",
        "L40S_X_4",
        "L40S_X_8",
        "RTXP_6000",
        "RTXP_6000_X_2",
        "RTXP_6000_X_4",
        "RTXP_6000_X_8",
        "T4",
        "T4_SMALL",
        "T4_X_2",
        "T4_X_4",
        "T4_X_8",
    }
)

_STUDIO_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_TEAMSPACE_RE = re.compile(r"\A[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?\Z")
_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
_HTTPS_URL_RE = re.compile(r"https://[^\s\"'<>]+")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SAFE_SOCK_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_LK_START_MARKER = "<<<REISHI_LK_JSON>>>"
_LK_END_MARKER = "<<<END_REISHI_LK_JSON>>>"


class LightningCliError(RuntimeError):
    """Raised when a Lightning AI CLI operation fails or the CLI binary is unavailable."""


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LightningAuthStatus(_StrictFrozenModel):
    """Structured authentication, CLI installation, and OAuth state for Lightning AI CLI."""

    cli_installed: bool
    cli_path: str | None = None
    cli_version: str | None = None
    authenticated: bool = False
    auth_source: Literal["keychain", "api_key", "file", "none"] = "none"
    username: str | None = None
    email: str | None = None
    user_id: str | None = None
    teamspace: str | None = None
    keychain_backed: bool = False
    expires_at: str | None = None
    oauth_flow_state: Literal["idle", "pending_consent", "authenticated", "error"] = "idle"
    oauth_auth_url: str | None = None
    needs_return_code: bool = False
    detail: str = ""


class LightningOAuthStartResult(_StrictFrozenModel):
    """Result of initiating non-blocking Lightning AI browser OAuth2 login."""

    started: bool
    already_authenticated: bool = False
    auth_url: str | None = None
    username: str | None = None
    email: str | None = None
    state: Literal["pending_consent", "authenticated", "error"]
    needs_return_code: bool = False
    detail: str


class LightningStudioInfo(_StrictFrozenModel):
    """Metadata and connection details for a Lightning AI Studio."""

    studio_name: str
    studio_id: str | None = None
    teamspace: str | None = None
    machine: str = "CPU"
    interruptible: bool = False
    status: str = "running"
    public_ip: str | None = None
    ssh_host_alias: str | None = None
    ssh_command: str | None = None
    studio_url: str | None = None
    notebook_id: str | None = None
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    bootstrap_ok: bool | None = None
    raw_status: str = ""


class LightningExecResult(_StrictFrozenModel):
    """Execution result from a Lightning Studio persistent Python cell or shell command."""

    studio_name: str
    mode: Literal["kernel_exec", "studio_run", "ssh_exec"]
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


class LightningSyncResult(_StrictFrozenModel):
    """Receipt returned by Lightning Studio file/folder transfer operations."""

    studio_name: str
    direction: Literal["upload", "download"]
    local_path: str
    remote_path: str
    ok: bool
    detail: str


def validate_studio_name(name: str) -> str:
    """Validate a Lightning Studio name so it is safe for CLI args, sockets, and SSH aliases."""
    if not isinstance(name, str) or not _STUDIO_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid Lightning Studio name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$."
        )
    return name


def validate_teamspace(teamspace: str | None) -> str | None:
    """Validate an optional Lightning teamspace slug (`name` or `owner/name`)."""
    if teamspace is None:
        return None
    cleaned = teamspace.strip()
    if not cleaned:
        return None
    if not _TEAMSPACE_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid Lightning teamspace {teamspace!r}: expected 'teamspace' or 'owner/teamspace'."
        )
    return cleaned


def validate_lightning_machine(machine: str) -> str:
    """Validate and normalize a Lightning AI machine name (rejects unknown machine names)."""
    if not isinstance(machine, str) or not machine.strip():
        raise ValueError("Lightning machine name must not be empty.")
    norm = re.sub(r"[\s-]+", "_", machine.strip().upper())
    if norm not in VALID_LIGHTNING_MACHINES:
        sample = ", ".join(
            ("CPU", "T4", "L4", "L40S", "A100", "H100", "H200", "B200", "RTXP_6000")
        )
        raise ValueError(
            f"Unsupported Lightning machine {machine!r}. Examples: {sample} (plus _X_2/_X_4/_X_8)."
        )
    return norm


def lightning_kernel_target_for(studio_name: str) -> str:
    """Return canonical notebook `kernel_target` for a Lightning Studio (`lightning:<studio>`)."""
    return f"{LIGHTNING_KERNEL_PREFIX}{validate_studio_name(studio_name)}"


def parse_lightning_kernel_target(kernel_target: str) -> str | None:
    """Extract `<studio_name>` from `lightning:<studio_name>`, or `None` if unmatched."""
    if not isinstance(kernel_target, str) or not kernel_target.startswith(LIGHTNING_KERNEL_PREFIX):
        return None
    raw = kernel_target[len(LIGHTNING_KERNEL_PREFIX) :].strip()
    try:
        return validate_studio_name(raw)
    except ValueError:
        return None


def lightning_ssh_host_alias_for(studio_name: str) -> str:
    """Return the canonical ReiShI-managed OpenSSH `Host` alias for a Lightning Studio."""
    return f"reishi-lightning-{validate_studio_name(studio_name)}"


def _machine_gpu_count(machine: str) -> tuple[int, bool]:
    """Return `(gpu_slots, is_gpu_machine)` for `ClusterNode` accounting."""
    upper = machine.strip().upper()
    if upper.startswith(("CPU", "DATA_PREP")):
        return 1, False
    match = re.search(r"_X_(\d+)$", upper)
    if match:
        return max(1, int(match.group(1))), True
    return 1, True


def _ssh_block_markers(alias: str) -> tuple[str, str]:
    return f"# >>> {alias} >>>", f"# <<< {alias} <<<"


def upsert_lightning_ssh_config_entry(
    ssh_config_path: Path,
    studio_name: str,
    ssh_config_snippet: str,
) -> str:
    """Atomically upsert a delimited `reishi-lightning-<studio>` block in `~/.ssh/config`.

    Normalizes the generated snippet's `Host` directive to `reishi-lightning-<studio>` while
    preserving all directives (`HostName`, `User`, `IdentityFile`, `Port`, etc.) and leaving
    unrelated `~/.ssh/config` entries untouched. Enforces `0600` POSIX permissions.
    """
    validated = validate_studio_name(studio_name)
    alias = lightning_ssh_host_alias_for(validated)

    cleaned_lines: list[str] = []
    saw_host = False
    for raw_line in _strip_ansi(ssh_config_snippet).splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.lower().startswith("host "):
            if not saw_host:
                cleaned_lines.append(f"Host {alias}")
                saw_host = True
            continue
        cleaned_lines.append(f"    {stripped}")

    if not saw_host:
        cleaned_lines.insert(0, f"Host {alias}")

    start_marker, end_marker = _ssh_block_markers(alias)
    block_lines = [start_marker, *cleaned_lines, end_marker]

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

    atomic_write_text(target, "\n".join(new_lines) + "\n")
    if os.name == "posix":
        if not parent_existed:
            with suppress(OSError):
                os.chmod(target.parent, 0o700)
        with suppress(OSError):
            os.chmod(target, 0o600)
    return alias


def remove_lightning_ssh_config_entry(ssh_config_path: Path, studio_name: str) -> bool:
    """Atomically remove the delimited `reishi-lightning-<studio>` block from `~/.ssh/config`."""
    validated = validate_studio_name(studio_name)
    alias = lightning_ssh_host_alias_for(validated)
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
    atomic_write_text(target, ("\n".join(remaining) + "\n") if remaining else "")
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
        return start_marker in target.read_text(encoding="utf-8")
    except OSError:
        return False


def build_lightning_export_cell(
    studio_name: str,
    *,
    machine: str = "T4",
    run_id: str | None = None,
    experiment_id: str | None = None,
    relay_url: str = "",
) -> str:
    """Generate a zero-extra-dependency Python bootstrap cell for a Lightning AI Studio kernel.

    Probes active GPU/VRAM (`nvidia-smi` or `torch.cuda`), defines `reishi_log_step(...)`
    and `reishi_export_log_file(...)`, and prints `REISHI_LIGHTNING_BRIDGE_READY`.
    """
    validated = validate_studio_name(studio_name)
    return f'''# ReiShI Lightning.ai Studio Auto-Export Bridge (zero extra dependencies)
import datetime as _reishi_dt
import json as _reishi_json
import os as _reishi_os
import platform as _reishi_platform
import subprocess as _reishi_subprocess
import sys as _reishi_sys
import urllib.error as _reishi_urlerror
import urllib.request as _reishi_urlreq

REISHI_STUDIO_NAME = {validated!r}
REISHI_LIGHTNING_MACHINE = {machine!r}
REISHI_RUN_ID = {run_id!r}
REISHI_EXPERIMENT_ID = {experiment_id!r}
REISHI_RELAY_URL = {relay_url.strip()!r}


def _reishi_detect_gpu():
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
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            first = [p.strip() for p in lines[0].split(",")]
            name = first[0] if first else "GPU"
            vram = f" ({{float(first[1]) / 1024.0:.1f}}GB)" if len(first) >= 2 and first[1] else ""
            prefix = f"{{len(lines)}}x " if len(lines) > 1 else ""
            return f"{{prefix}}{{name}}{{vram}}"
    except Exception:
        pass
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            cnt = torch.cuda.device_count()
            name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(getattr(props, "total_memory", 0)) / (1024.0 ** 3)
            prefix = f"{{cnt}}x " if cnt > 1 else ""
            return f"{{prefix}}{{name}} ({{vram_gb:.1f}}GB)" if vram_gb > 0 else f"{{prefix}}{{name}}"
    except Exception:
        pass
    return f"Lightning {{REISHI_LIGHTNING_MACHINE}} ({{_reishi_os.cpu_count() or 1}} CPUs)"


def _reishi_post_relay(rows, *, table_name="step_metrics"):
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
        headers={{"Content-Type": "application/json", "Authorization": f"Bearer {{token}}"}},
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
    """Stream a training log file to stdout for ReiShI auto-ingest."""
    exported = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            text = raw_line.rstrip("\\r\\n")
            if text:
                print(text, flush=True)
                exported += 1
    return exported


REISHI_DETECTED_GPU = _reishi_detect_gpu()
print(f"Python: {{_reishi_sys.executable}} ({{_reishi_platform.python_version()}})", flush=True)
print(f"Device: {{REISHI_DETECTED_GPU}}", flush=True)
print(
    f"REISHI_LIGHTNING_BRIDGE_READY studio={{REISHI_STUDIO_NAME}} "
    f"machine={{REISHI_LIGHTNING_MACHINE}} gpu={{REISHI_DETECTED_GPU}} "
    f"run_id={{REISHI_RUN_ID or 'auto'}}",
    flush=True,
)
'''


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _extract_email(text: str) -> str | None:
    match = _EMAIL_RE.search(text)
    return match.group(0) if match else None


def _extract_https_url(text: str) -> str | None:
    match = _HTTPS_URL_RE.search(text)
    return match.group(0).rstrip(".,);]") if match else None


def _try_parse_json(raw: str) -> Any | None:
    cleaned = _strip_ansi(raw).strip()
    if not cleaned:
        return None
    with suppress(json.JSONDecodeError):
        return json.loads(cleaned)
    # Try parsing the last JSON object/array line if status banners preceded it
    for line in reversed(cleaned.splitlines()):
        s = line.strip()
        if s.startswith(("{", "[")):
            with suppress(json.JSONDecodeError):
                return json.loads(s)
    return None


def _extract_run_output_and_exit_code(
    proc: subprocess.CompletedProcess[str],
) -> tuple[str, str, int]:
    """Parse stdout/stderr/exit_code from `lightning studio run-with-exit-code -o json` or raw text."""
    parsed = _try_parse_json(proc.stdout)
    if isinstance(parsed, Mapping):
        if "error" in parsed and isinstance(parsed["error"], Mapping):
            msg = str(parsed["error"].get("message") or proc.stderr or proc.stdout)
            return "", msg.strip(), proc.returncode or 1
        out_val = parsed.get("output")
        if out_val is None:
            out_val = parsed.get("stdout", "")
        err_val = parsed.get("stderr", "")
        raw_rc = parsed.get("exit_code")
        if raw_rc is None:
            raw_rc = parsed.get("exitCode", proc.returncode)
        rc = int(raw_rc) if isinstance(raw_rc, int) else (proc.returncode or 0)
        return str(out_val or ""), str(err_val or proc.stderr or ""), rc
    return proc.stdout, proc.stderr, proc.returncode


class LightningCliManager:
    """Manages official Lightning AI CLI authentication, Studios, SSH, persistent kernels, and auto-ingest."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        db: DatabaseManager | None = None,
        artifact_store: ArtifactStore | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._db = db
        self._artifact_store = artifact_store
        self._run_proc = subprocess_runner or subprocess.run
        self._popen = popen_factory or subprocess.Popen
        self._oauth_lock = threading.Lock()
        self._oauth_state: Literal["idle", "pending_consent", "authenticated", "error"] = "idle"
        self._oauth_url: str | None = None
        self._oauth_detail: str = ""
        self._oauth_needs_code: bool = False
        self._oauth_proc: Any | None = None
        self._oauth_feedback_evt = threading.Event()
        self._studio_cache: dict[str, LightningStudioInfo] = {}

    @property
    def ssh_config_path(self) -> Path:
        return Path(self._cfg.connectors.lightning.ssh_config_path).expanduser()

    def _resolve_cli_binary(self) -> str | None:
        configured = self._cfg.connectors.lightning.cli_binary.strip() or "lightning"
        found = shutil.which(configured)
        if found:
            return found
        if os.path.isabs(configured) and Path(configured).is_file():
            return configured
        # Official installer writes to ~/.local/bin/lightning even if daemon PATH omits it
        local_bin = Path.home() / ".local" / "bin" / ("lightning.exe" if os.name == "nt" else "lightning")
        if local_bin.is_file():
            return str(local_bin)
        return None

    def _build_cli_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["NO_COLOR"] = "1"
        env["TERM"] = "dumb"
        api_key = self._cfg.resolve_secret(
            self._cfg.connectors.lightning.api_key_env,
            base_dir=self._base_dir,
        )
        if api_key and not env.get("LIGHTNING_API_KEY"):
            env["LIGHTNING_API_KEY"] = api_key
        if self._cfg.connectors.lightning.default_teamspace and not env.get("LIGHTNING_TEAMSPACE"):
            env["LIGHTNING_TEAMSPACE"] = self._cfg.connectors.lightning.default_teamspace
        return env

    def _run_cli(
        self,
        args: list[str],
        *,
        timeout_sec: float = 60.0,
    ) -> subprocess.CompletedProcess[str]:
        binary = self._resolve_cli_binary()
        if binary is None:
            raise LightningCliError(
                "Lightning AI CLI binary (`lightning`) is not installed. "
                "Install it with: curl -LsSf https://lightning.ai/cli/install.sh | sh"
            )
        cmd = [binary, *args]
        try:
            return self._run_proc(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=self._build_cli_env(),
                check=False,
            )
        except FileNotFoundError as exc:
            raise LightningCliError(
                f"Lightning AI CLI binary {binary!r} could not be executed."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise LightningCliError(
                f"Lightning CLI command timed out after {timeout_sec:.1f}s."
            ) from exc

    def _studio_socket_path(self, studio_name: str) -> str:
        safe = _SAFE_SOCK_RE.sub("_", studio_name)[:48]
        return f"/tmp/reishi_lk_{safe}.sock"

    def _upsert_cluster_node(
        self,
        studio_name: str,
        *,
        machine: str,
        health_status: str = "healthy",
        busy: bool = True,
    ) -> None:
        if self._db is None:
            return
        node_id = f"lightning-{studio_name}"
        now = datetime.now(UTC)
        total_gpus, is_gpu = _machine_gpu_count(machine)
        free_gpus = 0 if (busy or not is_gpu) else total_gpus
        allowed_tiers = [t.value for t in self._cfg.connectors.lightning.allowed_tiers]
        sku = f"Lightning-{machine}"

        with self._db.session() as sess:
            node = sess.get(ClusterNode, node_id)
            if node is None:
                node = ClusterNode(
                    node_id=node_id,
                    connector_kind="bare_metal",
                    dispatch_mode="push",
                    hardware_sku=sku,
                    total_gpus=total_gpus,
                    free_gpus=free_gpus,
                    allowed_tiers=allowed_tiers,
                    health_status=health_status,
                    session_started_at=now,
                    last_heartbeat_at=now,
                )
                sess.add(node)
            else:
                node.hardware_sku = sku
                node.total_gpus = total_gpus
                node.free_gpus = free_gpus
                if allowed_tiers:
                    node.allowed_tiers = allowed_tiers
                node.health_status = health_status
                node.last_heartbeat_at = now
            sess.flush()

    def get_auth_status(self) -> LightningAuthStatus:
        """Inspect Lightning CLI availability, OS keychain/API-key auth, and OAuth flow state."""
        binary = self._resolve_cli_binary()
        with self._oauth_lock:
            flow_state = self._oauth_state
            flow_url = self._oauth_url
            flow_detail = self._oauth_detail
            flow_needs_code = self._oauth_needs_code
            if (
                flow_state == "pending_consent"
                and self._oauth_proc is not None
                and self._oauth_proc.poll() is not None
            ):
                # Subprocess exited without completing auth
                self._oauth_needs_code = False
                flow_needs_code = False

        api_key = self._cfg.resolve_secret(
            self._cfg.connectors.lightning.api_key_env,
            base_dir=self._base_dir,
        )

        if binary is None:
            return LightningAuthStatus(
                cli_installed=False,
                authenticated=bool(api_key),
                auth_source="api_key" if api_key else "none",
                teamspace=self._cfg.connectors.lightning.default_teamspace or None,
                oauth_flow_state=flow_state,
                oauth_auth_url=flow_url,
                detail=(
                    "Lightning CLI not found on PATH. Install via "
                    "`curl -LsSf https://lightning.ai/cli/install.sh | sh`."
                ),
            )

        version_str: str | None = None
        with suppress(LightningCliError):
            ver_proc = self._run_cli(["--version"], timeout_sec=10.0)
            if ver_proc.returncode == 0 and ver_proc.stdout.strip():
                version_str = _strip_ansi(ver_proc.stdout).strip().splitlines()[0]

        authenticated = False
        auth_source: Literal["keychain", "api_key", "file", "none"] = "none"
        username: str | None = None
        email: str | None = None
        user_id: str | None = None
        teamspace: str | None = self._cfg.connectors.lightning.default_teamspace or None
        keychain_backed = False
        expires_at: str | None = None
        detail = ""

        # 1. Primary: `lightning auth status -o json`
        try:
            proc = self._run_cli(["auth", "status", "-o", "json"], timeout_sec=15.0)
            combined = f"{proc.stdout}\n{proc.stderr}".strip()
            parsed = _try_parse_json(proc.stdout) or _try_parse_json(proc.stderr)
            if isinstance(parsed, Mapping) and "error" not in parsed and proc.returncode == 0:
                authenticated = True
                username = (
                    str(parsed.get("username") or parsed.get("user") or parsed.get("name") or "")
                    .strip()
                    or None
                )
                email = str(parsed.get("email") or "").strip() or _extract_email(combined)
                user_id = str(parsed.get("user_id") or parsed.get("id") or "").strip() or None
                ts = str(parsed.get("teamspace") or parsed.get("default_teamspace") or "").strip()
                if ts:
                    teamspace = ts
                expires_at = str(parsed.get("expires_at") or parsed.get("expires") or "").strip() or None
                src_raw = str(parsed.get("source") or parsed.get("storage") or "").lower()
                if "keychain" in src_raw or "keyring" in src_raw:
                    auth_source = "keychain"
                    keychain_backed = True
                elif "api" in src_raw or "env" in src_raw or api_key:
                    auth_source = "api_key"
                elif "file" in src_raw:
                    auth_source = "file"
                else:
                    auth_source = "keychain" if self._cfg.connectors.lightning.use_keychain else "file"
                    keychain_backed = auth_source == "keychain"
                detail = f"Authenticated as {username or email or user_id or 'Lightning user'} ({auth_source})."
            elif isinstance(parsed, Mapping) and isinstance(parsed.get("error"), Mapping):
                detail = str(parsed["error"].get("message") or "Not logged in to Lightning AI.")
            elif proc.returncode == 0 and combined and "not logged in" not in combined.lower():
                authenticated = True
                email = _extract_email(combined)
                auth_source = "api_key" if api_key else "keychain"
                keychain_backed = auth_source == "keychain"
                detail = _strip_ansi(combined).splitlines()[0]
            else:
                detail = _strip_ansi(combined).splitlines()[0] if combined else "Not authenticated."
        except LightningCliError as exc:
            detail = str(exc)

        # 2. Fallback: `lightning auth whoami --json` if status didn't authenticate
        if not authenticated:
            with suppress(LightningCliError):
                w_proc = self._run_cli(["auth", "whoami", "--json"], timeout_sec=12.0)
                w_parsed = _try_parse_json(w_proc.stdout)
                if isinstance(w_parsed, Mapping) and "error" not in w_parsed and w_proc.returncode == 0:
                    authenticated = True
                    username = (
                        str(w_parsed.get("username") or w_parsed.get("name") or "").strip() or None
                    )
                    email = str(w_parsed.get("email") or "").strip() or None
                    user_id = str(w_parsed.get("user_id") or w_parsed.get("id") or "").strip() or None
                    auth_source = "api_key" if api_key else "keychain"
                    keychain_backed = auth_source == "keychain"
                    detail = f"Authenticated as {username or email or user_id or 'Lightning user'}."

        if authenticated:
            with self._oauth_lock:
                self._oauth_state = "authenticated"
                self._oauth_url = None
                self._oauth_needs_code = False
                flow_state = "authenticated"
                flow_url = None
                flow_needs_code = False
        elif flow_detail:
            detail = flow_detail

        return LightningAuthStatus(
            cli_installed=True,
            cli_path=binary,
            cli_version=version_str,
            authenticated=authenticated,
            auth_source=auth_source,
            username=username,
            email=email,
            user_id=user_id,
            teamspace=teamspace,
            keychain_backed=keychain_backed,
            expires_at=expires_at,
            oauth_flow_state=flow_state,
            oauth_auth_url=flow_url,
            needs_return_code=flow_needs_code,
            detail=detail,
        )

    def _terminate_oauth_proc_locked(self) -> None:
        proc = self._oauth_proc
        self._oauth_proc = None
        self._oauth_needs_code = False
        if proc is None:
            return
        with suppress(Exception):
            stdin_stream = getattr(proc, "stdin", None)
            if stdin_stream is not None:
                stdin_stream.close()
        with suppress(Exception):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()

    def start_oauth_login(self, *, force_restart: bool = False) -> LightningOAuthStartResult:
        """Launch non-blocking `lightning login --no-browser` OAuth flow saving to OS keychain."""
        current = self.get_auth_status()
        if not current.cli_installed or not current.cli_path:
            return LightningOAuthStartResult(
                started=False,
                already_authenticated=False,
                state="error",
                detail=(
                    "Lightning CLI (`lightning`) is not installed. "
                    "Install via: curl -LsSf https://lightning.ai/cli/install.sh | sh"
                ),
            )
        if current.authenticated and not force_restart:
            return LightningOAuthStartResult(
                started=False,
                already_authenticated=True,
                username=current.username,
                email=current.email,
                state="authenticated",
                detail=current.detail or "Already authenticated with Lightning AI.",
            )

        with self._oauth_lock:
            if (
                not force_restart
                and self._oauth_state == "pending_consent"
                and self._oauth_proc is not None
                and self._oauth_proc.poll() is None
            ):
                return LightningOAuthStartResult(
                    started=True,
                    already_authenticated=False,
                    auth_url=self._oauth_url,
                    state="pending_consent",
                    needs_return_code=self._oauth_needs_code,
                    detail=(
                        self._oauth_detail
                        or "Lightning AI OAuth login is already in progress. Open the link and paste the return code."
                    ),
                )

            if force_restart:
                self._terminate_oauth_proc_locked()

            cmd = [current.cli_path, "login", "--no-browser"]
            if not self._cfg.connectors.lightning.use_keychain:
                cmd.append("--no-keychain")

            try:
                proc = self._popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=self._build_cli_env(),
                )
            except OSError as exc:
                self._oauth_state = "error"
                self._oauth_needs_code = False
                self._oauth_detail = f"Failed to launch `lightning login`: {exc}"
                return LightningOAuthStartResult(
                    started=False,
                    state="error",
                    detail=self._oauth_detail,
                )

            self._oauth_proc = proc
            self._oauth_state = "pending_consent"
            self._oauth_url = None
            self._oauth_needs_code = True
            self._oauth_feedback_evt.clear()
            self._oauth_detail = (
                "Open the Lightning AI sign-in link in your browser, approve access, "
                "then paste the return code below to save credentials to OS keychain."
            )

        url_found_evt = threading.Event()

        def _watch_login() -> None:
            collected: list[str] = []
            try:
                stream = getattr(proc, "stdout", None)
                if stream is not None:
                    for raw_line in iter(stream.readline, ""):
                        clean = _strip_ansi(raw_line).strip()
                        if not clean:
                            continue
                        collected.append(clean)
                        url = _extract_https_url(clean)
                        if url and "lightning.ai" in url.lower():
                            with self._oauth_lock:
                                if self._oauth_proc is proc:
                                    self._oauth_url = url
                                    self._oauth_needs_code = True
                            url_found_evt.set()
                        else:
                            lower = clean.lower()
                            if (
                                "not accepted" in lower
                                or "try again" in lower
                                or "invalid" in lower
                                or "expired" in lower
                                or "failed" in lower
                            ):
                                with self._oauth_lock:
                                    if self._oauth_proc is proc:
                                        self._oauth_detail = clean
                                self._oauth_feedback_evt.set()
                rc = proc.wait(timeout=300)
                with self._oauth_lock:
                    if self._oauth_proc is proc:
                        self._oauth_needs_code = False
                        if rc == 0:
                            self._oauth_state = "authenticated"
                            self._oauth_url = None
                            self._oauth_detail = "Lightning AI login saved to OS keychain."
                        else:
                            msg = (
                                collected[-1]
                                if collected
                                else f"`lightning login` exited with code {rc}."
                            )
                            self._oauth_state = "error"
                            self._oauth_detail = msg
            except Exception as exc:
                with self._oauth_lock:
                    if self._oauth_proc is proc:
                        self._oauth_needs_code = False
                        self._oauth_state = "error"
                        self._oauth_detail = f"Lightning login failed: {exc}"
            finally:
                url_found_evt.set()
                self._oauth_feedback_evt.set()

        thread = threading.Thread(
            target=_watch_login,
            name="reishi-lightning-oauth",
            daemon=True,
        )
        thread.start()
        url_found_evt.wait(timeout=2.5)

        with self._oauth_lock:
            state: str = self._oauth_state
            url = self._oauth_url
            detail = self._oauth_detail
            needs_code = self._oauth_needs_code

        if state == "authenticated":
            refreshed = self.get_auth_status()
            return LightningOAuthStartResult(
                started=True,
                already_authenticated=False,
                username=refreshed.username,
                email=refreshed.email,
                state="authenticated",
                needs_return_code=False,
                detail=refreshed.detail or detail,
            )
        if state == "error":
            return LightningOAuthStartResult(
                started=False,
                state="error",
                needs_return_code=False,
                detail=detail,
            )
        return LightningOAuthStartResult(
            started=True,
            already_authenticated=False,
            auth_url=url,
            state="pending_consent",
            needs_return_code=needs_code,
            detail=detail,
        )

    def complete_oauth_login(
        self,
        code: str,
        *,
        timeout_sec: float = 15.0,
    ) -> LightningAuthStatus:
        """Submit the browser return code to a waiting `lightning login --no-browser` process."""
        cleaned = code.strip()
        if not cleaned:
            raise ValueError("Return code must not be empty.")
        if "\n" in cleaned or "\r" in cleaned:
            raise ValueError("Return code must be a single line.")

        with self._oauth_lock:
            proc = self._oauth_proc
            if proc is None or proc.poll() is not None:
                self._oauth_needs_code = False
                raise LightningCliError(
                    "No active Lightning AI OAuth login is waiting for a return code. "
                    "Click 'Connect Lightning.ai (OAuth)' to generate a fresh sign-in link."
                )
            stdin_stream = getattr(proc, "stdin", None)
            if stdin_stream is None or getattr(stdin_stream, "closed", False):
                raise LightningCliError(
                    "Active Lightning AI OAuth session cannot accept a return code. Restart OAuth."
                )
            self._oauth_feedback_evt.clear()
            try:
                stdin_stream.write(f"{cleaned}\n")
                stdin_stream.flush()
            except OSError as exc:
                self._oauth_state = "error"
                self._oauth_needs_code = False
                self._oauth_detail = f"Failed to send return code to `lightning login`: {exc}"
                raise LightningCliError(self._oauth_detail) from exc

        # Wait for CLI to accept code & exit 0, or print a rejection/retry prompt
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        while time.monotonic() < deadline:
            if self._oauth_feedback_evt.wait(timeout=0.2):
                break
            if proc.poll() is not None:
                break

        # Brief settle so _watch_login updates _oauth_state after proc exits
        if proc.poll() is not None:
            self._oauth_feedback_evt.wait(timeout=1.0)

        return self.get_auth_status()

    def _studio_from_json_entry(
        self,
        item: Mapping[str, Any],
        *,
        default_teamspace: str | None = None,
    ) -> LightningStudioInfo | None:
        raw_name = str(item.get("name") or item.get("studio_name") or "").strip()
        if not raw_name:
            return None
        try:
            v_name = validate_studio_name(raw_name)
        except ValueError:
            return None

        machine = str(item.get("machine") or "CPU").strip().upper() or "CPU"
        status_val = str(item.get("status") or "unknown").strip().lower() or "unknown"
        studio_id = str(item.get("id") or "").strip() or None
        raw_ts = item.get("teamspace")
        if isinstance(raw_ts, Mapping):
            ts_str = str(raw_ts.get("name") or raw_ts.get("slug") or "").strip() or default_teamspace
        else:
            ts_str = str(raw_ts or "").strip() or default_teamspace

        alias = lightning_ssh_host_alias_for(v_name)
        has_alias = _ssh_config_has_alias(self.ssh_config_path, alias)
        nb_id: str | None = None
        linked_exp: str | None = None
        linked_run: str | None = None
        if self._db is not None:
            nb = find_notebook_for_kernel_target(self._db, lightning_kernel_target_for(v_name))
            if nb is not None:
                nb_id = nb.notebook_id
                linked_exp = nb.linked_experiment_id
                linked_run = nb.linked_run_id

        cached = self._studio_cache.get(v_name)
        return LightningStudioInfo(
            studio_name=v_name,
            studio_id=studio_id or (cached.studio_id if cached else None),
            teamspace=ts_str or (cached.teamspace if cached else None),
            machine=machine,
            interruptible=bool(item.get("interruptible", False)),
            status=status_val,
            public_ip=str(item.get("public_ip") or "").strip() or None,
            ssh_host_alias=alias if has_alias else (cached.ssh_host_alias if cached else None),
            ssh_command=(
                f"ssh {alias}"
                if has_alias
                else (cached.ssh_command if cached else f"lightning studio ssh {v_name}")
            ),
            studio_url=(
                f"https://lightning.ai/studios/{studio_id}"
                if studio_id
                else (cached.studio_url if cached else None)
            ),
            notebook_id=nb_id or (cached.notebook_id if cached else None),
            linked_experiment_id=linked_exp or (cached.linked_experiment_id if cached else None),
            linked_run_id=linked_run or (cached.linked_run_id if cached else None),
            bootstrap_ok=cached.bootstrap_ok if cached else None,
            raw_status=json.dumps(dict(item), sort_keys=True),
        )

    def list_studios(self, *, teamspace: str | None = None) -> dict[str, Any]:
        """List Lightning Studios enriched with ReiShI Notebook IDs and OpenSSH aliases."""
        auth = self.get_auth_status()
        eff_ts = validate_teamspace(teamspace) or validate_teamspace(
            self._cfg.connectors.lightning.default_teamspace
        )
        if not auth.cli_installed:
            return {
                "cli_installed": False,
                "authenticated": auth.authenticated,
                "username": auth.username,
                "email": auth.email,
                "teamspace": eff_ts,
                "studios": [],
            }

        args = ["studio", "list", "-o", "json"]
        if eff_ts:
            args.extend(["--teamspace", eff_ts])
        else:
            args.append("--all")

        studios: list[LightningStudioInfo] = []
        seen: set[str] = set()
        with suppress(LightningCliError):
            proc = self._run_cli(args, timeout_sec=30.0)
            if proc.returncode == 0:
                parsed = _try_parse_json(proc.stdout)
                items: list[Any] = []
                if isinstance(parsed, list):
                    items = parsed
                elif isinstance(parsed, Mapping) and isinstance(parsed.get("studios"), list):
                    items = parsed["studios"]
                for entry in items:
                    if not isinstance(entry, Mapping):
                        continue
                    info = self._studio_from_json_entry(entry, default_teamspace=eff_ts)
                    if info is not None and info.studio_name not in seen:
                        seen.add(info.studio_name)
                        self._studio_cache[info.studio_name] = info
                        studios.append(info)

        return {
            "cli_installed": True,
            "authenticated": auth.authenticated,
            "username": auth.username,
            "email": auth.email,
            "teamspace": eff_ts or auth.teamspace,
            "studios": [s.model_dump(mode="json") for s in studios],
        }

    def _deploy_and_start_kernel(self, studio_name: str) -> None:
        """Deploy the zero-dep persistent Python Unix-socket kernel daemon inside a Lightning Studio."""
        kernel_b64 = base64.b64encode(_REMOTE_KERNEL_SCRIPT.encode("utf-8")).decode("ascii")
        client_b64 = base64.b64encode(_REMOTE_CLIENT_SCRIPT.encode("utf-8")).decode("ascii")
        sock_path = self._studio_socket_path(studio_name)

        deploy_cmd = (
            f'set -e; KDIR="$HOME/.reishi_lightning_kernels/{studio_name}"; '
            f'mkdir -p "$KDIR"; '
            f'printf %s {shlex.quote(kernel_b64)} | base64 -d > "$KDIR/kernel.py"; '
            f'printf %s {shlex.quote(client_b64)} | base64 -d > "$KDIR/client.py"; '
            f'chmod 700 "$KDIR"; chmod 600 "$KDIR/kernel.py" "$KDIR/client.py"; '
            f'if [ -f "$KDIR/kernel.pid" ]; then kill "$(cat "$KDIR/kernel.pid")" 2>/dev/null || true; fi; '
            f'rm -f {shlex.quote(sock_path)}; '
            f'nohup python3 "$KDIR/kernel.py" {shlex.quote(sock_path)} "$HOME" '
            f'>"$KDIR/kernel.log" 2>&1 </dev/null & '
            f'echo $! > "$KDIR/kernel.pid"'
        )
        proc = self._run_cli(
            ["studio", "run-with-exit-code", "-o", "json", studio_name, deploy_cmd],
            timeout_sec=60.0,
        )
        out, err, rc = _extract_run_output_and_exit_code(proc)
        if rc != 0:
            raise LightningCliError(
                f"Failed deploying persistent kernel on Lightning Studio '{studio_name}': "
                f"{(err or out).strip()}"
            )

        last_err = ""
        for attempt in range(10):
            try:
                pong = self._send_kernel_request(
                    studio_name,
                    {"action": "ping"},
                    timeout_sec=15.0,
                )
                if pong.get("ok") and pong.get("pong"):
                    return
            except LightningCliError as exc:
                last_err = str(exc)
                if attempt < 9:
                    time.sleep(0.35)
        raise LightningCliError(
            f"Persistent kernel on Lightning Studio '{studio_name}' failed readiness ping: {last_err}"
        )

    def _send_kernel_request(
        self,
        studio_name: str,
        payload: Mapping[str, Any],
        *,
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        req_b64 = base64.b64encode(
            json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        sock_path = self._studio_socket_path(studio_name)
        remote_cmd = (
            f'printf %s {shlex.quote(_LK_START_MARKER)}; '
            f'printf %s {shlex.quote(req_b64)} | base64 -d | '
            f'python3 "$HOME/.reishi_lightning_kernels/{studio_name}/client.py" '
            f'{shlex.quote(sock_path)} {float(timeout_sec):.1f}; '
            f'printf %s {shlex.quote(_LK_END_MARKER)}'
        )
        proc = self._run_cli(
            ["studio", "run-with-exit-code", "-o", "json", studio_name, remote_cmd],
            timeout_sec=float(timeout_sec) + 30.0,
        )
        out, err, rc = _extract_run_output_and_exit_code(proc)
        if rc != 0:
            raise LightningCliError(
                f"Kernel request to Lightning Studio '{studio_name}' failed (exit {rc}): "
                f"{(err or out).strip()}"
            )

        s_idx = out.find(_LK_START_MARKER)
        e_idx = out.find(_LK_END_MARKER, s_idx + len(_LK_START_MARKER)) if s_idx != -1 else -1
        raw_json = out[s_idx + len(_LK_START_MARKER) : e_idx] if (s_idx != -1 and e_idx != -1) else out.strip()
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise LightningCliError(
                f"Invalid JSON from Lightning Studio '{studio_name}' kernel: {raw_json[:200]!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise LightningCliError(
                f"Unexpected kernel response type from Lightning Studio '{studio_name}'."
            )
        return parsed

    def start_studio(
        self,
        studio_name: str,
        *,
        machine: str | None = None,
        teamspace: str | None = None,
        interruptible: bool | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        configure_ssh: bool | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        created_by: str = "operator",
    ) -> LightningStudioInfo:
        """Create/start a Lightning Studio, configure SSH, boot persistent kernel, and mirror `.ipynb`."""
        v_name = validate_studio_name(studio_name)
        eff_machine = validate_lightning_machine(
            machine or self._cfg.connectors.lightning.default_machine or "T4"
        )
        eff_ts = validate_teamspace(teamspace) or validate_teamspace(
            self._cfg.connectors.lightning.default_teamspace
        )
        eff_spot = (
            self._cfg.connectors.lightning.default_interruptible
            if interruptible is None
            else bool(interruptible)
        )
        do_ssh = (
            self._cfg.connectors.lightning.auto_configure_ssh
            if configure_ssh is None
            else bool(configure_ssh)
        )

        # If a specific teamspace was given, try creating first (ignore already-exists errors)
        if eff_ts:
            with suppress(LightningCliError):
                self._run_cli(
                    [
                        "studio",
                        "create",
                        "--name",
                        v_name,
                        "--teamspace",
                        eff_ts,
                        "-o",
                        "json",
                    ],
                    timeout_sec=60.0,
                )

        start_args = [
            "studio",
            "start",
            v_name,
            "--create",
            "--machine",
            eff_machine,
            "--interruptible",
            "true" if eff_spot else "false",
            "-o",
            "json",
        ]
        start_proc = self._run_cli(start_args, timeout_sec=300.0)
        if start_proc.returncode != 0:
            err_msg = _strip_ansi(start_proc.stderr or start_proc.stdout).strip()
            raise LightningCliError(
                f"Failed to start Lightning Studio '{v_name}' on {eff_machine}: {err_msg}"
            )

        parsed_start = _try_parse_json(start_proc.stdout)
        studio_id: str | None = None
        public_ip: str | None = None
        if isinstance(parsed_start, Mapping):
            studio_id = str(parsed_start.get("id") or "").strip() or None
            public_ip = str(parsed_start.get("public_ip") or "").strip() or None
            raw_m = str(parsed_start.get("machine") or "").strip()
            if raw_m:
                eff_machine = raw_m.upper()

        # Optional OpenSSH config management via `lightning ssh generate`
        ssh_alias: str | None = None
        ssh_cmd = f"lightning studio ssh {v_name}"
        if do_ssh:
            ssh_gen_args = ["ssh", "generate", "--name", v_name]
            if eff_ts:
                ssh_gen_args.extend(["--teamspace", eff_ts])
            with suppress(LightningCliError):
                gen_proc = self._run_cli(ssh_gen_args, timeout_sec=20.0)
                if gen_proc.returncode == 0 and gen_proc.stdout.strip():
                    ssh_alias = upsert_lightning_ssh_config_entry(
                        self.ssh_config_path,
                        v_name,
                        gen_proc.stdout,
                    )
                    ssh_cmd = f"ssh {ssh_alias}"

        # Deploy and start persistent Python kernel daemon inside Studio
        self._deploy_and_start_kernel(v_name)

        # Run auto-export bridge bootstrap cell on the persistent kernel
        export_cell = build_lightning_export_cell(
            v_name,
            machine=eff_machine,
            run_id=run_id,
            experiment_id=experiment_id,
            relay_url=self._cfg.connectors.ephemeral_relay.relay_url,
        )
        bootstrap_ok: bool | None = None
        boot_stdout = ""
        boot_stderr = ""
        if bootstrap_export_cell:
            try:
                boot_resp = self._send_kernel_request(
                    v_name,
                    {"action": "exec", "code": export_cell, "capture_image": False},
                    timeout_sec=60.0,
                )
                boot_stdout = str(boot_resp.get("stdout") or "")
                boot_stderr = str(boot_resp.get("stderr") or "")
                bootstrap_ok = (
                    int(boot_resp.get("returncode", 1)) == 0
                    and "REISHI_LIGHTNING_BRIDGE_READY" in boot_stdout
                )
            except LightningCliError as exc:
                boot_stderr = str(exc)
                bootstrap_ok = False

        # Create live .ipynb mirror in reishi.notebooks
        k_target = lightning_kernel_target_for(v_name)
        notebook_id: str | None = None
        if create_notebook and self._db is not None and self._artifact_store is not None:
            header_md = "\n".join(
                [
                    f"# Lightning.ai Studio: `{v_name}`",
                    "",
                    f"- **Machine**: `{eff_machine}`"
                    + (" (interruptible / spot)" if eff_spot else " (on-demand)"),
                    *([f"- **Teamspace**: `{eff_ts}`"] if eff_ts else []),
                    f"- **SSH**: `{ssh_cmd}`",
                    f"- **Kernel Target**: `{k_target}`",
                    *([f"- **Experiment**: `{experiment_id}`"] if experiment_id else []),
                    *([f"- **Run**: `{run_id}`"] if run_id else []),
                ]
            )
            cells: list[dict[str, Any]] = [
                {"cell_type": "markdown", "source": header_md},
                {
                    "cell_type": "code",
                    "source": export_cell,
                    "execution_count": 1 if bootstrap_export_cell else None,
                    "outputs": (
                        make_stream_outputs(boot_stdout, boot_stderr)
                        if bootstrap_export_cell
                        else []
                    ),
                },
            ]
            nb = create_notebook_record(
                self._cfg,
                self._db,
                self._artifact_store,
                title=f"Lightning: {v_name} [{eff_machine}]",
                notebook_kind="workbench_analysis",
                kernel_target=k_target,
                cells=cells,
                linked_experiment_id=experiment_id,
                linked_run_id=run_id,
                summary=f"Live Lightning.ai Studio ({eff_machine}) with persistent Python kernel.",
                created_by=created_by,
                extra_metadata={
                    "studio_name": v_name,
                    "studio_id": studio_id,
                    "teamspace": eff_ts,
                    "machine": eff_machine,
                    "interruptible": eff_spot,
                },
            )
            notebook_id = nb.notebook_id

        self._upsert_cluster_node(v_name, machine=eff_machine, health_status="healthy", busy=True)

        info = LightningStudioInfo(
            studio_name=v_name,
            studio_id=studio_id,
            teamspace=eff_ts,
            machine=eff_machine,
            interruptible=eff_spot,
            status="running",
            public_ip=public_ip,
            ssh_host_alias=ssh_alias,
            ssh_command=ssh_cmd,
            studio_url=f"https://lightning.ai/studios/{studio_id}" if studio_id else None,
            notebook_id=notebook_id,
            linked_experiment_id=experiment_id,
            linked_run_id=run_id,
            bootstrap_ok=bootstrap_ok,
            raw_status=start_proc.stdout.strip(),
        )
        self._studio_cache[v_name] = info
        return info

    def switch_machine(
        self,
        studio_name: str,
        machine: str,
        *,
        interruptible: bool = False,
    ) -> LightningStudioInfo:
        """Hot-switch a running Lightning Studio to a new machine (e.g. CPU -> L4 / H100 / B200)."""
        v_name = validate_studio_name(studio_name)
        eff_machine = validate_lightning_machine(machine)
        proc = self._run_cli(
            [
                "studio",
                "switch-machine",
                v_name,
                eff_machine,
                "--interruptible",
                "true" if interruptible else "false",
                "-o",
                "json",
            ],
            timeout_sec=300.0,
        )
        if proc.returncode != 0:
            err = _strip_ansi(proc.stderr or proc.stdout).strip()
            raise LightningCliError(
                f"Failed switching Lightning Studio '{v_name}' to {eff_machine}: {err}"
            )

        # Re-start persistent kernel daemon on the newly provisioned machine
        self._deploy_and_start_kernel(v_name)
        self._upsert_cluster_node(v_name, machine=eff_machine, health_status="healthy", busy=True)

        cached = self._studio_cache.get(v_name)
        nb_id = cached.notebook_id if cached else None
        if nb_id is None and self._db is not None:
            nb = find_notebook_for_kernel_target(self._db, lightning_kernel_target_for(v_name))
            if nb is not None:
                nb_id = nb.notebook_id

        info = LightningStudioInfo(
            studio_name=v_name,
            studio_id=cached.studio_id if cached else None,
            teamspace=cached.teamspace if cached else None,
            machine=eff_machine,
            interruptible=bool(interruptible),
            status="running",
            public_ip=cached.public_ip if cached else None,
            ssh_host_alias=cached.ssh_host_alias if cached else None,
            ssh_command=(
                cached.ssh_command if cached and cached.ssh_command else f"lightning studio ssh {v_name}"
            ),
            studio_url=cached.studio_url if cached else None,
            notebook_id=nb_id,
            linked_experiment_id=cached.linked_experiment_id if cached else None,
            linked_run_id=cached.linked_run_id if cached else None,
            bootstrap_ok=cached.bootstrap_ok if cached else None,
            raw_status=proc.stdout.strip(),
        )
        self._studio_cache[v_name] = info
        return info

    def _auto_ingest_output(
        self,
        studio_name: str,
        *,
        stdout: str,
        stderr: str,
        run_id: str | None,
        eval_suite_id: str | None,
        ingest_logs: bool | None,
    ) -> tuple[int, int, int]:
        do_ingest = (
            self._cfg.connectors.lightning.auto_ingest_logs
            if ingest_logs is None
            else bool(ingest_logs)
        )
        if not do_ingest or self._db is None:
            return 0, 0, 0
        combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
        if not combined:
            return 0, 0, 0

        cached = self._studio_cache.get(studio_name)
        sku = f"Lightning-{cached.machine}" if cached else f"Lightning-{studio_name}"
        artifact = IngestArtifactInput(
            filename=f"lightning_{studio_name}.log",
            content=combined,
            format="log",
        )
        bundle, _ = parse_artifacts_to_bundle(
            [artifact],
            run_id_override=run_id,
            eval_suite_override=eval_suite_id,
            hardware_sku_default=sku,
            default_eval_suite_id=self._cfg.auto_ingest.default_eval_suite_id,
        )
        if not (
            bundle.step_metrics
            or bundle.eval_results
            or bundle.resource_profiles
            or bundle.loss_anomalies
            or bundle.error_signals
            or bundle.explicit_incidents
            or bundle.external_models
        ):
            return 0, 0, 0

        ingester = UniversalAutoIngester(self._cfg, base_dir=self._base_dir, db=self._db)
        report = ingester.ingest_artifacts(
            [artifact],
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            auto_create_incidents=self._cfg.auto_ingest.auto_create_incidents,
        )
        return (
            report.step_metrics_written,
            report.eval_results_written,
            report.incidents_created_or_linked,
        )

    def _mirror_cell(
        self,
        studio_name: str,
        *,
        source: str,
        stdout: str,
        stderr: str,
        image_png_base64: str | None,
        notebook_id: str | None,
        append_to_notebook: bool,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, int | None]:
        if not append_to_notebook or self._db is None or self._artifact_store is None:
            return notebook_id, None

        target_nb = notebook_id
        if target_nb is None:
            nb = find_notebook_for_kernel_target(self._db, lightning_kernel_target_for(studio_name))
            if nb is not None:
                target_nb = nb.notebook_id
        if target_nb is None:
            return None, None

        try:
            idx = append_executed_cell_to_notebook(
                self._db,
                self._artifact_store,
                target_nb,
                source=source,
                stdout=stdout,
                stderr=stderr,
                image_png_base64=image_png_base64,
                metadata=metadata,
            )
            return target_nb, idx
        except LookupError:
            return target_nb, None

    def exec_kernel(
        self,
        studio_name: str,
        code: str,
        *,
        timeout_sec: float = 300.0,
        env: Mapping[str, str] | None = None,
        capture_image: bool = True,
        notebook_id: str | None = None,
        append_to_notebook: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        ingest_logs: bool | None = None,
    ) -> LightningExecResult:
        """Execute Python code on the persistent Studio kernel, auto-ingest logs, and mirror to `.ipynb`."""
        v_name = validate_studio_name(studio_name)
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}.")

        clean_env: dict[str, str] | None = None
        if env:
            clean_env = {}
            for k, v in env.items():
                if not _ENV_KEY_RE.fullmatch(k):
                    raise ValueError(f"Invalid environment variable name: {k!r}")
                clean_env[k] = str(v)

        req_payload: dict[str, Any] = {
            "action": "exec",
            "code": code,
            "capture_image": bool(capture_image),
        }
        if clean_env:
            req_payload["env"] = clean_env

        t0 = time.perf_counter()
        try:
            resp = self._send_kernel_request(v_name, req_payload, timeout_sec=timeout_sec)
        except LightningCliError:
            # Auto-heal if Studio was restarted/woken and persistent kernel daemon wasn't running yet
            self._deploy_and_start_kernel(v_name)
            resp = self._send_kernel_request(v_name, req_payload, timeout_sec=timeout_sec)

        elapsed_ms = float(resp.get("elapsed_ms") or ((time.perf_counter() - t0) * 1000.0))
        stdout = str(resp.get("stdout") or "")
        stderr = str(resp.get("stderr") or "")
        returncode = int(resp.get("returncode", 0 if resp.get("ok") else 1))
        raw_img = resp.get("image_png_base64")
        img_b64 = str(raw_img) if isinstance(raw_img, str) and raw_img else None

        cached = self._studio_cache.get(v_name)
        eff_run_id = run_id or (cached.linked_run_id if cached else None)
        steps, evals, incs = self._auto_ingest_output(
            v_name,
            stdout=stdout,
            stderr=stderr,
            run_id=eff_run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        nb_id, cell_idx = self._mirror_cell(
            v_name,
            source=code,
            stdout=stdout,
            stderr=stderr,
            image_png_base64=img_b64,
            notebook_id=notebook_id or (cached.notebook_id if cached else None),
            append_to_notebook=append_to_notebook,
            metadata={"mode": "kernel_exec", "studio_name": v_name},
        )
        return LightningExecResult(
            studio_name=v_name,
            mode="kernel_exec",
            source=code,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            elapsed_ms=round(elapsed_ms, 2),
            image_png_base64=img_b64,
            ingested_steps=steps,
            ingested_evals=evals,
            ingested_incidents=incs,
            notebook_id=nb_id,
            cell_index=cell_idx,
        )

    def exec_shell(
        self,
        studio_name: str,
        command: str,
        *,
        timeout_sec: float = 300.0,
        notebook_id: str | None = None,
        append_to_notebook: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        ingest_logs: bool | None = None,
    ) -> LightningExecResult:
        """Run a shell/training command on a Lightning Studio via `lightning studio run-with-exit-code`."""
        v_name = validate_studio_name(studio_name)
        if not command.strip():
            raise ValueError("Shell command must not be empty.")
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}.")

        t0 = time.perf_counter()
        proc = self._run_cli(
            ["studio", "run-with-exit-code", "-o", "json", v_name, command],
            timeout_sec=timeout_sec,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stdout, stderr, returncode = _extract_run_output_and_exit_code(proc)

        cached = self._studio_cache.get(v_name)
        eff_run_id = run_id or (cached.linked_run_id if cached else None)
        steps, evals, incs = self._auto_ingest_output(
            v_name,
            stdout=stdout,
            stderr=stderr,
            run_id=eff_run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        nb_id, cell_idx = self._mirror_cell(
            v_name,
            source=f"# %% [lightning:{v_name}]\n{command}",
            stdout=stdout,
            stderr=stderr,
            image_png_base64=None,
            notebook_id=notebook_id or (cached.notebook_id if cached else None),
            append_to_notebook=append_to_notebook,
            metadata={"mode": "studio_run", "studio_name": v_name},
        )
        return LightningExecResult(
            studio_name=v_name,
            mode="studio_run",
            source=command,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            elapsed_ms=round(elapsed_ms, 2),
            ingested_steps=steps,
            ingested_evals=evals,
            ingested_incidents=incs,
            notebook_id=nb_id,
            cell_index=cell_idx,
        )

    def sync_files(
        self,
        studio_name: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
        *,
        teamspace: str | None = None,
    ) -> LightningSyncResult:
        """Upload or download a file or directory between local disk and a Lightning Studio."""
        v_name = validate_studio_name(studio_name)
        if direction not in ("upload", "download"):
            raise ValueError(f"Invalid sync direction {direction!r}; expected 'upload' or 'download'.")
        if not local_path.strip() or not remote_path.strip():
            raise ValueError("Both local_path and remote_path must be non-empty.")

        eff_ts = validate_teamspace(teamspace) or validate_teamspace(
            self._cfg.connectors.lightning.default_teamspace
        )
        resolved_local = Path(local_path).expanduser()
        if not resolved_local.is_absolute() and self._base_dir is not None:
            resolved_local = (self._base_dir / resolved_local).resolve()
        else:
            resolved_local = resolved_local.resolve()

        if direction == "upload":
            if not resolved_local.exists():
                raise ValueError(f"Local path does not exist for upload: {resolved_local}")
            subcmd = "upload-folder" if resolved_local.is_dir() else "upload-file"
            args = ["studio", "files", subcmd, v_name, str(resolved_local), remote_path.strip()]
        else:
            is_dir_target = resolved_local.is_dir() or remote_path.strip().endswith("/")
            subcmd = "download-folder" if is_dir_target else "download-file"
            if is_dir_target:
                resolved_local.mkdir(parents=True, exist_ok=True)
            else:
                resolved_local.parent.mkdir(parents=True, exist_ok=True)
            args = ["studio", "files", subcmd, v_name, remote_path.strip(), str(resolved_local)]

        if eff_ts:
            args.extend(["--teamspace", eff_ts])

        proc = self._run_cli(args, timeout_sec=300.0)
        ok = proc.returncode == 0
        detail = (
            _strip_ansi(proc.stdout or proc.stderr).strip() or f"{subcmd} completed."
            if ok
            else _strip_ansi(proc.stderr or proc.stdout).strip() or f"{subcmd} failed."
        )
        return LightningSyncResult(
            studio_name=v_name,
            direction=direction,
            local_path=str(resolved_local),
            remote_path=remote_path.strip(),
            ok=ok,
            detail=detail,
        )

    def restart_kernel(self, studio_name: str) -> dict[str, Any]:
        """Restart only the persistent Python kernel inside a running Lightning Studio."""
        v_name = validate_studio_name(studio_name)
        with suppress(LightningCliError):
            self._send_kernel_request(v_name, {"action": "shutdown"}, timeout_sec=10.0)
        self._deploy_and_start_kernel(v_name)
        cached = self._studio_cache.get(v_name)
        export_cell = build_lightning_export_cell(
            v_name,
            machine=cached.machine if cached else self._cfg.connectors.lightning.default_machine,
            run_id=cached.linked_run_id if cached else None,
            experiment_id=cached.linked_experiment_id if cached else None,
            relay_url=self._cfg.connectors.ephemeral_relay.relay_url,
        )
        with suppress(LightningCliError):
            self._send_kernel_request(
                v_name,
                {"action": "exec", "code": export_cell, "capture_image": False},
                timeout_sec=60.0,
            )
        return {
            "studio_name": v_name,
            "restarted": True,
            "detail": f"Restarted persistent Python kernel on Lightning Studio '{v_name}'.",
        }

    def stop_studio(
        self,
        studio_name: str,
        *,
        remove_ssh_config: bool = True,
    ) -> dict[str, Any]:
        """Stop (sleep) a Lightning Studio to halt compute billing, clean SSH config, and mark node offline."""
        v_name = validate_studio_name(studio_name)
        with suppress(LightningCliError):
            self._send_kernel_request(v_name, {"action": "shutdown"}, timeout_sec=8.0)

        proc = self._run_cli(["studio", "stop", v_name, "-o", "json"], timeout_sec=180.0)
        if proc.returncode != 0:
            err = _strip_ansi(proc.stderr or proc.stdout).strip()
            raise LightningCliError(f"Failed stopping Lightning Studio '{v_name}': {err}")

        ssh_removed = (
            remove_lightning_ssh_config_entry(self.ssh_config_path, v_name)
            if remove_ssh_config
            else False
        )
        cached = self._studio_cache.pop(v_name, None)
        machine = cached.machine if cached else self._cfg.connectors.lightning.default_machine
        self._upsert_cluster_node(v_name, machine=machine, health_status="offline", busy=True)
        return {
            "studio_name": v_name,
            "stopped": True,
            "ssh_config_removed": ssh_removed,
            "cluster_node_offline": self._db is not None,
            "detail": f"Stopped Lightning Studio '{v_name}' (files & packages preserved).",
        }


__all__ = [
    "LIGHTNING_KERNEL_PREFIX",
    "VALID_LIGHTNING_MACHINES",
    "LightningAuthStatus",
    "LightningCliError",
    "LightningCliManager",
    "LightningExecResult",
    "LightningOAuthStartResult",
    "LightningStudioInfo",
    "LightningSyncResult",
    "build_lightning_export_cell",
    "lightning_kernel_target_for",
    "lightning_ssh_host_alias_for",
    "parse_lightning_kernel_target",
    "remove_lightning_ssh_config_entry",
    "upsert_lightning_ssh_config_entry",
    "validate_lightning_machine",
    "validate_studio_name",
    "validate_teamspace",
]
