"""Layer 2 Tailscale / OpenSSH Colab-style persistent notebook & accelerator host manager.

Turns any SSH-reachable host (e.g. a Tailscale devbox with a Tenstorrent Blackhole p150a,
NVIDIA GPU workstation, or CPU server) into a persistent, Colab-like Python kernel and
training host driven over standard OpenSSH (`BatchMode=yes`), with:

- Zero extra remote dependencies (pure Python stdlib persistent Unix-socket kernel daemon)
- Dual runtime modes: bare host Python (`host`) OR detached accelerator Docker container
  (e.g. Tenstorrent `tt-metalium` with `/dev/tenstorrent` + `/dev/hugepages-1G`)
- Live hardware & `tt-smi` / `nvidia-smi` telemetry probing and `ClusterNode` registration
- Automatic ReiShI log ingestion via `UniversalAutoIngester` (step metrics, evals, incidents)
- Live `.ipynb` notebook mirroring so humans can watch agent execution in ReiShI's UI
"""

from __future__ import annotations

import base64
import json
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig, RemoteSshHostConfig
from reishi.connectors.auto_ingest import (
    IngestArtifactInput,
    UniversalAutoIngester,
    parse_artifacts_to_bundle,
)
from reishi.storage.artifacts import ArtifactStore
from reishi.storage.database import DatabaseManager
from reishi.storage.models import ClusterNode
from reishi.storage.notebook_store import (
    append_executed_cell_to_notebook,
    create_notebook_record,
    find_notebook_for_kernel_target,
    make_stream_outputs,
)

_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SSH_TARGET_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._@:+-]{0,254}\Z")
_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_DOCKER_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")

SSH_KERNEL_PREFIX = "ssh:"


class RemoteSshHostError(RuntimeError):
    """Raised when a Tailscale/OpenSSH remote notebook host operation fails."""


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TenstorrentDeviceTelemetry(_StrictFrozenModel):
    """Decoded `tt-smi -s` telemetry snapshot for a single Tenstorrent accelerator."""

    device_index: int = 0
    board_id: str | None = None
    aiclk_mhz: int | None = None
    tdp_watts: int | None = None
    tdc_amps: int | None = None
    asic_temp_c: float | None = None
    fan_rpm: int | None = None
    ddr_status: str | None = None
    enabled_tensix_cols: str | None = None


class RemoteHostProbe(_StrictFrozenModel):
    """Live hardware, storage, container, and accelerator probe for a configured SSH host."""

    host_id: str
    label: str = ""
    ssh_target: str
    port: int = 22
    reachable: bool
    hostname: str | None = None
    tailscale_ip: str | None = None
    os_pretty: str | None = None
    kernel: str | None = None
    cpu_model: str | None = None
    cpu_cores: int | None = None
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    disk_total_gb: float | None = None
    disk_free_gb: float | None = None
    hardware_sku: str
    accelerator_family: str
    connector_kind: str
    default_runtime_mode: str
    docker_image: str = ""
    docker_available: bool = False
    docker_image_present: bool = False
    tenstorrent_devices: list[str] = Field(default_factory=list)
    tenstorrent_driver: str | None = None
    tenstorrent_telemetry: list[TenstorrentDeviceTelemetry] = Field(default_factory=list)
    nvidia_gpus: list[str] = Field(default_factory=list)
    active_sessions: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    detail: str = ""


class RemoteSessionInfo(_StrictFrozenModel):
    """Metadata and connection details for a persistent remote SSH/Docker notebook session."""

    host_id: str
    session_name: str
    ssh_target: str
    ssh_command: str
    kernel_target: str
    runtime_mode: Literal["host", "docker"]
    docker_container: str | None = None
    docker_image: str | None = None
    hardware_sku: str
    accelerator_family: str
    status: str = "running"
    work_dir: str = ""
    notebook_id: str | None = None
    linked_experiment_id: str | None = None
    linked_run_id: str | None = None
    bootstrap_ok: bool | None = None
    pid: int | None = None
    created_at: str | None = None


class RemoteExecResult(_StrictFrozenModel):
    """Result from executing a persistent Python cell or SSH/Docker shell command."""

    host_id: str
    session_name: str
    mode: Literal["kernel_exec", "ssh_exec", "docker_exec"]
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


class RemoteSyncResult(_StrictFrozenModel):
    """Receipt returned by `scp` file/directory sync with a Tailscale SSH host."""

    host_id: str
    ssh_target: str
    direction: Literal["upload", "download"]
    local_path: str
    remote_path: str
    ok: bool
    detail: str


def validate_host_id(host_id: str) -> str:
    """Validate a configured SSH host identifier."""
    if not isinstance(host_id, str) or not _ID_RE.fullmatch(host_id):
        raise ValueError(
            f"Invalid SSH host_id {host_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$."
        )
    return host_id


def validate_ssh_session_name(name: str) -> str:
    """Validate a remote SSH notebook session name."""
    if not isinstance(name, str) or not _ID_RE.fullmatch(name):
        raise ValueError(
            f"Invalid remote session name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$."
        )
    return name


def validate_ssh_target(target: str) -> str:
    """Validate an OpenSSH target string (rejects option injection and shell metacharacters)."""
    cleaned = target.strip() if isinstance(target, str) else ""
    if not cleaned or cleaned.startswith("-") or not _SSH_TARGET_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid ssh_target {target!r}: expected host or user@host without whitespace or shell metacharacters."
        )
    return cleaned


def kernel_target_for(host_id: str, session_name: str) -> str:
    """Return canonical notebook `kernel_target` for a remote SSH session (`ssh:<host>:<session>`)."""
    return f"{SSH_KERNEL_PREFIX}{validate_host_id(host_id)}:{validate_ssh_session_name(session_name)}"


def parse_ssh_kernel_target(kernel_target: str) -> tuple[str, str] | None:
    """Parse `ssh:<host_id>:<session_name>` into `(host_id, session_name)`, or `None` if unmatched."""
    if not isinstance(kernel_target, str) or not kernel_target.startswith(SSH_KERNEL_PREFIX):
        return None
    remainder = kernel_target[len(SSH_KERNEL_PREFIX) :]
    if ":" not in remainder:
        return None
    raw_host, raw_session = remainder.split(":", 1)
    try:
        return validate_host_id(raw_host.strip()), validate_ssh_session_name(raw_session.strip())
    except ValueError:
        return None


def docker_container_name_for(host_id: str, session_name: str) -> str:
    """Return deterministic Docker container name for a remote SSH session."""
    raw = f"reishi-ssh-{validate_host_id(host_id)}-{validate_ssh_session_name(session_name)}"
    return _DOCKER_NAME_SANITIZE_RE.sub("-", raw)[:120]


def _parse_hex_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text, 0)
    except ValueError:
        return None


def parse_tt_smi_snapshot(payload: Any) -> tuple[str | None, list[TenstorrentDeviceTelemetry]]:
    """Extract driver string and decoded per-device telemetry from `tt-smi -s` JSON."""
    if not isinstance(payload, Mapping):
        return None, []
    host_info = payload.get("host_info")
    driver: str | None = None
    if isinstance(host_info, Mapping):
        raw_driver = host_info.get("Driver")
        if isinstance(raw_driver, str) and raw_driver.strip():
            driver = raw_driver.strip()

    raw_devices = payload.get("device_info")
    if not isinstance(raw_devices, list):
        return driver, []

    devices: list[TenstorrentDeviceTelemetry] = []
    for idx, dev in enumerate(raw_devices):
        if not isinstance(dev, Mapping):
            continue
        telem = dev.get("smbus_telem")
        if not isinstance(telem, Mapping):
            telem = {}

        hi = _parse_hex_int(telem.get("BOARD_ID_HIGH"))
        lo = _parse_hex_int(telem.get("BOARD_ID_LOW"))
        board_id: str | None = None
        if hi is not None and lo is not None:
            board_id = f"{hi:x}{lo:08x}"
        elif isinstance(dev.get("board_info"), Mapping):
            raw_bid = dev["board_info"].get("board_id")
            if isinstance(raw_bid, str) and raw_bid.strip():
                board_id = raw_bid.strip()

        aiclk = _parse_hex_int(telem.get("AICLK"))
        tdp_raw = _parse_hex_int(telem.get("TDP"))
        tdc_raw = _parse_hex_int(telem.get("TDC"))
        fan_rpm = _parse_hex_int(telem.get("FAN_RPM"))
        temp_raw = _parse_hex_int(telem.get("ASIC_TEMPERATURE"))

        asic_temp_c: float | None = None
        if temp_raw is not None and temp_raw > 0:
            if temp_raw >= 0x10000:
                asic_temp_c = round(temp_raw / 65536.0, 1)
            elif temp_raw >= 0x100:
                asic_temp_c = round(temp_raw / 16.0, 1)
            else:
                asic_temp_c = float(temp_raw)

        ddr_status = str(telem["DDR_STATUS"]) if telem.get("DDR_STATUS") is not None else None
        tensix_cols = (
            str(telem["ENABLED_TENSIX_COL"])
            if telem.get("ENABLED_TENSIX_COL") is not None
            else None
        )
        devices.append(
            TenstorrentDeviceTelemetry(
                device_index=idx,
                board_id=board_id,
                aiclk_mhz=(aiclk & 0xFFFF) if aiclk is not None else None,
                tdp_watts=(tdp_raw & 0xFFFF) if tdp_raw is not None else None,
                tdc_amps=(tdc_raw & 0xFFFF) if tdc_raw is not None else None,
                asic_temp_c=asic_temp_c,
                fan_rpm=(fan_rpm & 0xFFFF) if fan_rpm is not None else None,
                ddr_status=ddr_status,
                enabled_tensix_cols=tensix_cols,
            )
        )
    return driver, devices


# ---------------------------------------------------------------------------
# Pure-Stdlib Persistent Remote Python Kernel Daemon & Unix-Socket Client
# ---------------------------------------------------------------------------

_REMOTE_KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""ReiShI persistent zero-dependency remote Python kernel daemon (Unix socket, JSON framing)."""
import ast
import base64
import io
import json
import os
import socket
import struct
import sys
import tempfile
import time
import traceback


def _recv_exact(conn, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = conn.recv(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(conn):
    hdr = _recv_exact(conn, 4)
    if hdr is None:
        return None
    length = struct.unpack("!I", hdr)[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Frame too large: {length}")
    payload = _recv_exact(conn, length)
    if payload is None:
        return None
    return json.loads(payload.decode("utf-8"))


def _send_frame(conn, obj):
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def _exec_code(code, ns, *, capture_image=True, env_overrides=None):
    saved_env = {}
    if isinstance(env_overrides, dict):
        for k, v in env_overrides.items():
            saved_env[k] = os.environ.get(k)
            os.environ[str(k)] = str(v)

    t0 = time.perf_counter()
    returncode = 0
    image_png_base64 = None

    # Capture both Python sys.stdout/stderr and native C++ fd 1/2 (e.g. ttnn) via temp files
    sys.stdout.flush()
    sys.stderr.flush()
    orig_fd1 = os.dup(1)
    orig_fd2 = os.dup(2)
    out_tmp = tempfile.TemporaryFile(mode="w+b")
    err_tmp = tempfile.TemporaryFile(mode="w+b")
    try:
        os.dup2(out_tmp.fileno(), 1)
        os.dup2(err_tmp.fileno(), 2)
        try:
            tree = ast.parse(code, filename="<reishi-cell>", mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = tree.body.pop()
            if tree.body:
                compiled_body = compile(tree, "<reishi-cell>", "exec")
                exec(compiled_body, ns, ns)
            if last_expr is not None:
                eval_tree = ast.Expression(body=last_expr.value)
                ast.fix_missing_locations(eval_tree)
                compiled_expr = compile(eval_tree, "<reishi-cell>", "eval")
                val = eval(compiled_expr, ns, ns)
                if val is not None:
                    print(repr(val))
        except SystemExit as exc:
            code_val = exc.code
            if isinstance(code_val, int):
                returncode = code_val
            elif code_val is not None:
                print(str(code_val), file=sys.stderr)
                returncode = 1
        except Exception:
            traceback.print_exc(file=sys.stderr)
            returncode = 1

        if capture_image and "matplotlib.pyplot" in sys.modules:
            try:
                plt = sys.modules["matplotlib.pyplot"]
                fignums = plt.get_fignums()
                if fignums:
                    buf = io.BytesIO()
                    plt.figure(fignums[-1]).savefig(
                        buf, format="png", dpi=140, bbox_inches="tight"
                    )
                    image_png_base64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    plt.close("all")
            except Exception:
                pass
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os.dup2(orig_fd1, 1)
        os.dup2(orig_fd2, 2)
        os.close(orig_fd1)
        os.close(orig_fd2)
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev

    out_tmp.seek(0)
    err_tmp.seek(0)
    stdout_text = out_tmp.read().decode("utf-8", errors="replace")
    stderr_text = err_tmp.read().decode("utf-8", errors="replace")
    out_tmp.close()
    err_tmp.close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": returncode == 0,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "returncode": returncode,
        "elapsed_ms": elapsed_ms,
        "image_png_base64": image_png_base64,
    }


def main():
    if len(sys.argv) < 3:
        sys.exit(2)
    sock_path = sys.argv[1]
    work_dir = os.path.expanduser(sys.argv[2])
    os.makedirs(work_dir, exist_ok=True)
    os.chdir(work_dir)
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)

    if os.path.exists(sock_path):
        try:
            os.unlink(sock_path)
        except OSError:
            pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    try:
        os.chmod(sock_path, 0o600)
    except OSError:
        pass
    srv.listen(4)

    namespace = {"__name__": "__main__", "__doc__": None, "__package__": None}
    should_exit = False
    try:
        while not should_exit:
            conn, _ = srv.accept()
            with conn:
                try:
                    req = _recv_frame(conn)
                except Exception as exc:
                    _send_frame(conn, {"ok": False, "stderr": str(exc), "returncode": 1})
                    continue
                if not isinstance(req, dict):
                    continue
                action = req.get("action")
                if action == "ping":
                    _send_frame(
                        conn,
                        {"ok": True, "pong": True, "pid": os.getpid(), "cwd": os.getcwd()},
                    )
                elif action == "shutdown":
                    _send_frame(conn, {"ok": True, "shutdown": True, "pid": os.getpid()})
                    should_exit = True
                elif action == "exec":
                    res = _exec_code(
                        str(req.get("code") or ""),
                        namespace,
                        capture_image=bool(req.get("capture_image", True)),
                        env_overrides=req.get("env"),
                    )
                    _send_frame(conn, res)
                else:
                    _send_frame(
                        conn,
                        {"ok": False, "stderr": f"Unknown action: {action!r}", "returncode": 1},
                    )
    finally:
        srv.close()
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
'''

_REMOTE_CLIENT_SCRIPT = r'''#!/usr/bin/env python3
"""ReiShI remote Unix-socket kernel client (reads request JSON on stdin, prints response JSON)."""
import socket
import struct
import sys


def _recv_exact(sock, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    if len(sys.argv) < 2:
        sys.exit(2)
    sock_path = sys.argv[1]
    timeout = float(sys.argv[2]) if len(sys.argv) >= 3 else 300.0
    payload = sys.stdin.buffer.read()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(sock_path)
        sock.sendall(struct.pack("!I", len(payload)) + payload)
        hdr = _recv_exact(sock, 4)
        if hdr is None:
            sys.exit(1)
        length = struct.unpack("!I", hdr)[0]
        resp = _recv_exact(sock, length)
        if resp is None:
            sys.exit(1)
        sys.stdout.buffer.write(resp)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
'''

_REMOTE_PROBE_SCRIPT = r'''import glob, json, os, platform, shutil, socket, subprocess, sys

cfg_tt_smi = sys.argv[2] if len(sys.argv) > 2 else ""
cfg_docker_img = sys.argv[3] if len(sys.argv) > 3 else ""

def _run(cmd, timeout=6):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception:
        return 1, "", ""

info = {
    "hostname": socket.gethostname(),
    "kernel": platform.release(),
    "os_pretty": platform.platform(),
    "cpu_model": platform.processor() or None,
    "cpu_cores": os.cpu_count(),
    "ram_total_gb": None,
    "ram_available_gb": None,
    "disk_total_gb": None,
    "disk_free_gb": None,
    "tailscale_ip": None,
    "docker_available": False,
    "docker_image_present": False,
    "tenstorrent_devices": [
        p for p in sorted(glob.glob("/dev/tenstorrent/*")) if not os.path.isdir(p)
    ],
    "tt_smi_json": None,
    "nvidia_gpus": [],
    "active_sessions": [],
}

try:
    with open("/etc/os-release", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("PRETTY_NAME="):
                info["os_pretty"] = line.split("=", 1)[1].strip().strip('"')
                break
except OSError:
    pass

try:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            if line.lower().startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
except OSError:
    pass

try:
    mem = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
                mem[parts[0]] = int(parts[1]) * 1024
    if "MemTotal:" in mem:
        info["ram_total_gb"] = round(mem["MemTotal:"] / (1024 ** 3), 2)
    if "MemAvailable:" in mem:
        info["ram_available_gb"] = round(mem["MemAvailable:"] / (1024 ** 3), 2)
except OSError:
    pass

try:
    usage = shutil.disk_usage(os.path.expanduser("~"))
    info["disk_total_gb"] = round(usage.total / (1024 ** 3), 2)
    info["disk_free_gb"] = round(usage.free / (1024 ** 3), 2)
except OSError:
    pass

rc, ts_out, _ = _run(["tailscale", "ip", "-4"], timeout=4)
if rc == 0 and ts_out:
    info["tailscale_ip"] = ts_out.splitlines()[0].strip()

if shutil.which("docker"):
    rc, _, _ = _run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=5)
    info["docker_available"] = rc == 0
    if info["docker_available"] and cfg_docker_img:
        rc2, _, _ = _run(["docker", "image", "inspect", cfg_docker_img], timeout=5)
        info["docker_image_present"] = rc2 == 0

tt_candidates = []
if cfg_tt_smi:
    tt_candidates.append(os.path.expanduser(cfg_tt_smi))
for fallback in ("~/.tenstorrent-venv/bin/tt-smi", "tt-smi"):
    expanded = os.path.expanduser(fallback) if fallback.startswith("~") else (shutil.which(fallback) or "")
    if expanded and expanded not in tt_candidates:
        tt_candidates.append(expanded)

for cand in tt_candidates:
    if cand and os.path.isfile(cand):
        rc, smi_out, _ = _run([cand, "-s"], timeout=8)
        if rc == 0 and smi_out:
            try:
                info["tt_smi_json"] = json.loads(smi_out)
                break
            except Exception:
                pass

if shutil.which("nvidia-smi"):
    rc, nv_out, _ = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        timeout=5,
    )
    if rc == 0 and nv_out:
        info["nvidia_gpus"] = [ln.strip() for ln in nv_out.splitlines() if ln.strip()]

kroot = os.path.expanduser("~/.reishi_kernels")
if os.path.isdir(kroot):
    for entry in sorted(os.listdir(kroot)):
        meta_path = os.path.join(kroot, entry, "meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as fh:
                    meta = json.load(fh)
                info["active_sessions"].append(meta)
            except Exception:
                pass

print(json.dumps(info))
'''


def build_remote_ssh_export_cell(
    host_id: str,
    session_name: str,
    *,
    hardware_sku: str = "1xCPU",
    runtime_mode: str = "host",
    run_id: str | None = None,
    experiment_id: str | None = None,
    relay_url: str = "",
    tt_smi_bin: str = "",
) -> str:
    """Generate a zero-extra-dependency Python bootstrap cell for a Tailscale SSH / Tenstorrent kernel.

    Probes Tenstorrent (`ttnn` / `tt-smi`), NVIDIA GPU, or CPU hardware, defines
    `reishi_log_step(...)`, `reishi_export_log_file(...)`, and `reishi_tt_telemetry()`,
    and prints the `REISHI_REMOTE_SSH_BRIDGE_READY` readiness marker.
    """
    v_host = validate_host_id(host_id)
    v_sess = validate_ssh_session_name(session_name)
    return f'''# ReiShI Tailscale SSH / Accelerator Auto-Export Bridge (zero extra dependencies)
import datetime as _reishi_dt
import json as _reishi_json
import os as _reishi_os
import platform as _reishi_platform
import re as _reishi_re
import shutil as _reishi_shutil
import socket as _reishi_socket
import subprocess as _reishi_subprocess
import sys as _reishi_sys
import urllib.error as _reishi_urlerror
import urllib.request as _reishi_urlreq

REISHI_HOST_ID = {v_host!r}
REISHI_SESSION_NAME = {v_sess!r}
REISHI_HARDWARE_SKU = {hardware_sku!r}
REISHI_RUNTIME_MODE = {runtime_mode!r}
REISHI_RUN_ID = {run_id!r}
REISHI_EXPERIMENT_ID = {experiment_id!r}
REISHI_RELAY_URL = {relay_url.strip()!r}
REISHI_TT_SMI_BIN = {tt_smi_bin.strip()!r}


def reishi_tt_telemetry():
    """Probe Tenstorrent accelerator availability (`ttnn` / `tt-smi -s`)."""
    summary = {{"ttnn_available": False, "ttnn_version": None, "tt_devices": []}}
    try:
        import ttnn  # type: ignore[import-not-found]

        summary["ttnn_available"] = True
        summary["ttnn_version"] = getattr(ttnn, "__version__", "installed")
    except Exception:
        pass
    for idx in range(16):
        dev_path = f"/dev/tenstorrent/{{idx}}"
        if _reishi_os.path.exists(dev_path):
            summary["tt_devices"].append(dev_path)
    smi_candidates = [
        _reishi_os.path.expanduser(REISHI_TT_SMI_BIN) if REISHI_TT_SMI_BIN else "",
        _reishi_os.path.expanduser("~/.tenstorrent-venv/bin/tt-smi"),
        _reishi_shutil.which("tt-smi") or "",
    ]
    for smi in smi_candidates:
        if smi and _reishi_os.path.isfile(smi):
            try:
                raw = _reishi_subprocess.check_output(
                    [smi, "-s"], stderr=_reishi_subprocess.DEVNULL, text=True, timeout=6
                )
                summary["tt_smi"] = _reishi_json.loads(raw)
                break
            except Exception:
                pass
    return summary


def _reishi_detect_device():
    tt = reishi_tt_telemetry()
    if tt["tt_devices"] or tt["ttnn_available"]:
        ttnn_tag = "ttnn-ready" if tt["ttnn_available"] else "host-kmd"
        return f"{{REISHI_HARDWARE_SKU}} ({{len(tt['tt_devices'])}} TT device(s), {{ttnn_tag}})"
    try:
        out = _reishi_subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=_reishi_subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 2:
                return f"{{parts[0]}} ({{float(parts[1]) / 1024.0:.1f}}GB)"
            return parts[0]
    except Exception:
        pass
    return f"{{REISHI_HARDWARE_SKU}} ({{_reishi_os.cpu_count() or 1}} CPUs, {{_reishi_platform.machine()}})"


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
    """Emit a ReiShI UniversalAutoIngester-parseable step line (auto-ingested into Postgres + S3)."""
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
    """Stream a training log file to stdout so ReiShI auto-ingests all steps, evals, and errors."""
    exported = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            text = raw_line.rstrip("\\r\\n")
            if text:
                print(text, flush=True)
                exported += 1
    return exported


REISHI_DETECTED_DEVICE = _reishi_detect_device()
print(f"Host: {{_reishi_socket.gethostname()}} | Python: {{_reishi_sys.executable}} ({{_reishi_platform.python_version()}})", flush=True)
print(f"Device: {{REISHI_DETECTED_DEVICE}}", flush=True)
print(
    f"REISHI_REMOTE_SSH_BRIDGE_READY host={{REISHI_HOST_ID}} session={{REISHI_SESSION_NAME}} "
    f"mode={{REISHI_RUNTIME_MODE}} run_id={{REISHI_RUN_ID or 'auto'}}",
    flush=True,
)
'''


class RemoteSshHostManager:
    """Manages Colab-style persistent Python kernels and training runs over Tailscale/OpenSSH."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        db: DatabaseManager | None = None,
        artifact_store: ArtifactStore | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._db = db
        self._artifact_store = artifact_store
        self._run_proc = subprocess_runner or subprocess.run
        self._session_cache: dict[tuple[str, str], RemoteSessionInfo] = {}

    def configured_hosts(self) -> dict[str, RemoteSshHostConfig]:
        """Return enabled SSH hosts configured under `[connectors.ssh_hosts.<id>]`."""
        return {
            host_id: host_cfg
            for host_id, host_cfg in self._cfg.connectors.ssh_hosts.items()
            if host_cfg.enabled
        }

    def get_host_config(self, host_id: str) -> RemoteSshHostConfig:
        validated = validate_host_id(host_id)
        host_cfg = self._cfg.connectors.ssh_hosts.get(validated)
        if host_cfg is None:
            known = ", ".join(sorted(self._cfg.connectors.ssh_hosts)) or "<none configured>"
            raise ValueError(
                f"Unknown remote SSH host {validated!r}. Configured hosts: {known}."
            )
        if not host_cfg.enabled:
            raise ValueError(f"Remote SSH host {validated!r} is disabled in config.")
        validate_ssh_target(host_cfg.ssh_target)
        return host_cfg

    def _ssh_base_args(self, host_cfg: RemoteSshHostConfig) -> list[str]:
        target = validate_ssh_target(host_cfg.ssh_target)
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={host_cfg.ssh_connect_timeout_sec}",
            "-o",
            "ServerAliveInterval=30",
        ]
        if host_cfg.port != 22:
            args.extend(["-p", str(host_cfg.port)])
        args.append(target)
        return args

    def _run_ssh(
        self,
        host_cfg: RemoteSshHostConfig,
        remote_command: str,
        *,
        stdin_text: str | None = None,
        timeout_sec: float = 60.0,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*self._ssh_base_args(host_cfg), remote_command]
        try:
            return self._run_proc(
                cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RemoteSshHostError("OpenSSH `ssh` client binary not found on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RemoteSshHostError(
                f"SSH command to '{host_cfg.ssh_target}' timed out after {timeout_sec:.1f}s."
            ) from exc

    def _host_socket_path(self, host_id: str, session_name: str) -> str:
        safe = _DOCKER_NAME_SANITIZE_RE.sub("_", f"{host_id}_{session_name}")[:48]
        return f"/tmp/reishi_kh_{safe}.sock"

    def _docker_socket_path(self, session_name: str) -> str:
        safe = _DOCKER_NAME_SANITIZE_RE.sub("_", session_name)[:48]
        return f"/tmp/reishi_kd_{safe}.sock"

    def _resolve_work_subpath(self, host_cfg: RemoteSshHostConfig, session_name: str) -> tuple[str, str]:
        """Return `(host_shell_expr, docker_container_path)` for the session workspace dir."""
        raw_work = host_cfg.work_dir.strip() or "~/reishi_work"
        mount_home = host_cfg.docker_home_mount_target.rstrip("/") or "/home/user"
        if raw_work == "~":
            return f'"$HOME/{session_name}"', f"{mount_home}/{session_name}"
        if raw_work.startswith("~/"):
            rel = raw_work[2:].strip("/")
            return f'"$HOME/{rel}/{session_name}"', f"{mount_home}/{rel}/{session_name}"
        cleaned = raw_work.rstrip("/")
        return shlex.quote(f"{cleaned}/{session_name}"), f"{cleaned}/{session_name}"

    def _upsert_cluster_node(
        self,
        host_id: str,
        host_cfg: RemoteSshHostConfig,
        *,
        health_status: str = "healthy",
        free_gpus: int | None = None,
        free_disk_gb: float | None = None,
    ) -> None:
        if self._db is None:
            return
        node_id = f"ssh-{host_id}"
        now = datetime.now(UTC)
        total_gpus = max(1, int(host_cfg.gpu_count))
        eff_free = total_gpus if free_gpus is None else max(0, min(total_gpus, int(free_gpus)))
        allowed_tiers = [t.value for t in host_cfg.allowed_tiers]

        with self._db.session() as sess:
            node = sess.get(ClusterNode, node_id)
            if node is None:
                node = ClusterNode(
                    node_id=node_id,
                    connector_kind=host_cfg.connector_kind.value,
                    dispatch_mode="push",
                    hardware_sku=host_cfg.hardware_sku,
                    total_gpus=total_gpus,
                    free_gpus=eff_free,
                    allowed_tiers=allowed_tiers,
                    free_disk_gb=free_disk_gb,
                    health_status=health_status,
                    last_heartbeat_at=now,
                )
                sess.add(node)
            else:
                node.connector_kind = host_cfg.connector_kind.value
                node.dispatch_mode = "push"
                node.hardware_sku = host_cfg.hardware_sku
                node.total_gpus = total_gpus
                node.free_gpus = eff_free
                if allowed_tiers:
                    node.allowed_tiers = allowed_tiers
                if free_disk_gb is not None:
                    node.free_disk_gb = free_disk_gb
                node.health_status = health_status
                node.last_heartbeat_at = now
            sess.flush()

    def probe_host(self, host_id: str) -> RemoteHostProbe:
        """Probe hardware, RAM, RAID/disk, Docker image, and Tenstorrent/GPU status over SSH."""
        v_host = validate_host_id(host_id)
        host_cfg = self.get_host_config(v_host)
        t0 = time.perf_counter()

        script_b64 = base64.b64encode(_REMOTE_PROBE_SCRIPT.encode("utf-8")).decode("ascii")
        remote_cmd = (
            f"python3 -c 'import base64,sys; exec(base64.b64decode(sys.argv[1]).decode())' "
            f"{shlex.quote(script_b64)} "
            f"{shlex.quote(host_cfg.tt_smi_bin)} "
            f"{shlex.quote(host_cfg.docker_image)}"
        )
        try:
            proc = self._run_ssh(
                host_cfg,
                remote_cmd,
                timeout_sec=float(host_cfg.ssh_connect_timeout_sec) + 15.0,
            )
        except RemoteSshHostError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._upsert_cluster_node(v_host, host_cfg, health_status="offline", free_gpus=0)
            return RemoteHostProbe(
                host_id=v_host,
                label=host_cfg.label or v_host,
                ssh_target=host_cfg.ssh_target,
                port=host_cfg.port,
                reachable=False,
                hardware_sku=host_cfg.hardware_sku,
                accelerator_family=host_cfg.accelerator_family,
                connector_kind=host_cfg.connector_kind.value,
                default_runtime_mode=host_cfg.default_runtime_mode,
                docker_image=host_cfg.docker_image,
                latency_ms=round(elapsed_ms, 1),
                detail=str(exc),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"ssh exited with {proc.returncode}").strip()
            self._upsert_cluster_node(v_host, host_cfg, health_status="offline", free_gpus=0)
            return RemoteHostProbe(
                host_id=v_host,
                label=host_cfg.label or v_host,
                ssh_target=host_cfg.ssh_target,
                port=host_cfg.port,
                reachable=False,
                hardware_sku=host_cfg.hardware_sku,
                accelerator_family=host_cfg.accelerator_family,
                connector_kind=host_cfg.connector_kind.value,
                default_runtime_mode=host_cfg.default_runtime_mode,
                docker_image=host_cfg.docker_image,
                latency_ms=round(elapsed_ms, 1),
                detail=err_msg,
            )

        try:
            raw = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            return RemoteHostProbe(
                host_id=v_host,
                label=host_cfg.label or v_host,
                ssh_target=host_cfg.ssh_target,
                port=host_cfg.port,
                reachable=True,
                hardware_sku=host_cfg.hardware_sku,
                accelerator_family=host_cfg.accelerator_family,
                connector_kind=host_cfg.connector_kind.value,
                default_runtime_mode=host_cfg.default_runtime_mode,
                docker_image=host_cfg.docker_image,
                latency_ms=round(elapsed_ms, 1),
                detail=f"Connected, but probe JSON could not be parsed: {exc}",
            )

        tt_driver, tt_telemetry = parse_tt_smi_snapshot(raw.get("tt_smi_json"))
        raw_sessions = raw.get("active_sessions") or []
        active_names: list[str] = []
        for item in raw_sessions:
            if isinstance(item, Mapping):
                sname = str(item.get("session_name") or "").strip()
                if sname:
                    active_names.append(sname)

        disk_free_gb = (
            float(raw["disk_free_gb"]) if isinstance(raw.get("disk_free_gb"), (int, float)) else None
        )
        free_gpus = max(0, host_cfg.gpu_count - len(active_names))
        self._upsert_cluster_node(
            v_host,
            host_cfg,
            health_status="healthy",
            free_gpus=free_gpus,
            free_disk_gb=disk_free_gb,
        )

        return RemoteHostProbe(
            host_id=v_host,
            label=host_cfg.label or v_host,
            ssh_target=host_cfg.ssh_target,
            port=host_cfg.port,
            reachable=True,
            hostname=raw.get("hostname"),
            tailscale_ip=raw.get("tailscale_ip"),
            os_pretty=raw.get("os_pretty"),
            kernel=raw.get("kernel"),
            cpu_model=raw.get("cpu_model"),
            cpu_cores=int(raw["cpu_cores"]) if isinstance(raw.get("cpu_cores"), int) else None,
            ram_total_gb=(
                float(raw["ram_total_gb"])
                if isinstance(raw.get("ram_total_gb"), (int, float))
                else None
            ),
            ram_available_gb=(
                float(raw["ram_available_gb"])
                if isinstance(raw.get("ram_available_gb"), (int, float))
                else None
            ),
            disk_total_gb=(
                float(raw["disk_total_gb"])
                if isinstance(raw.get("disk_total_gb"), (int, float))
                else None
            ),
            disk_free_gb=disk_free_gb,
            hardware_sku=host_cfg.hardware_sku,
            accelerator_family=host_cfg.accelerator_family,
            connector_kind=host_cfg.connector_kind.value,
            default_runtime_mode=host_cfg.default_runtime_mode,
            docker_image=host_cfg.docker_image,
            docker_available=bool(raw.get("docker_available", False)),
            docker_image_present=bool(raw.get("docker_image_present", False)),
            tenstorrent_devices=[str(d) for d in (raw.get("tenstorrent_devices") or [])],
            tenstorrent_driver=tt_driver,
            tenstorrent_telemetry=tt_telemetry,
            nvidia_gpus=[str(g) for g in (raw.get("nvidia_gpus") or [])],
            active_sessions=active_names,
            latency_ms=round(elapsed_ms, 1),
            detail="Connected over Tailscale/OpenSSH.",
        )

    def _send_kernel_request(
        self,
        host_cfg: RemoteSshHostConfig,
        host_id: str,
        session_name: str,
        payload: Mapping[str, Any],
        *,
        runtime_mode: Literal["host", "docker"],
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        req_json = json.dumps(dict(payload), ensure_ascii=False)
        if runtime_mode == "docker":
            container = docker_container_name_for(host_id, session_name)
            mount_home = host_cfg.docker_home_mount_target.rstrip("/") or "/home/user"
            client_path = f"{mount_home}/.reishi_kernels/{session_name}/client.py"
            sock_path = self._docker_socket_path(session_name)
            py_bin = host_cfg.docker_python_bin.strip() or "/opt/venv/bin/python3"
            remote_cmd = (
                f"docker exec -i {shlex.quote(container)} "
                f"{shlex.quote(py_bin)} {shlex.quote(client_path)} "
                f"{shlex.quote(sock_path)} {float(timeout_sec):.1f}"
            )
        else:
            sock_path = self._host_socket_path(host_id, session_name)
            py_bin = host_cfg.python_bin.strip() or "python3"
            remote_cmd = (
                f"{shlex.quote(py_bin)} \"$HOME/.reishi_kernels/{session_name}/client.py\" "
                f"{shlex.quote(sock_path)} {float(timeout_sec):.1f}"
            )

        proc = self._run_ssh(
            host_cfg,
            remote_cmd,
            stdin_text=req_json,
            timeout_sec=float(timeout_sec) + 20.0,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"kernel client exited {proc.returncode}").strip()
            raise RemoteSshHostError(
                f"Failed communicating with persistent kernel '{host_id}:{session_name}': {err}"
            )
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RemoteSshHostError(
                f"Kernel '{host_id}:{session_name}' returned invalid JSON: {proc.stdout[:200]!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise RemoteSshHostError(
                f"Kernel '{host_id}:{session_name}' returned unexpected payload type."
            )
        return parsed

    def _resolve_session_meta(
        self,
        host_id: str,
        session_name: str,
    ) -> RemoteSessionInfo:
        v_host = validate_host_id(host_id)
        v_sess = validate_ssh_session_name(session_name)
        cached = self._session_cache.get((v_host, v_sess))
        if cached is not None:
            return cached

        host_cfg = self.get_host_config(v_host)
        proc = self._run_ssh(
            host_cfg,
            f'cat "$HOME/.reishi_kernels/{v_sess}/meta.json" 2>/dev/null || true',
            timeout_sec=float(host_cfg.ssh_connect_timeout_sec) + 10.0,
        )
        meta: dict[str, Any] = {}
        if proc.returncode == 0 and proc.stdout.strip():
            with suppress(json.JSONDecodeError):
                loaded = json.loads(proc.stdout.strip())
                if isinstance(loaded, dict):
                    meta = loaded

        raw_mode = str(meta.get("runtime_mode") or host_cfg.default_runtime_mode)
        runtime_mode: Literal["host", "docker"] = "docker" if raw_mode == "docker" else "host"
        container = (
            str(meta.get("docker_container") or docker_container_name_for(v_host, v_sess))
            if runtime_mode == "docker"
            else None
        )
        k_target = kernel_target_for(v_host, v_sess)
        nb_id: str | None = None
        linked_exp: str | None = None
        linked_run: str | None = None
        if self._db is not None:
            nb = find_notebook_for_kernel_target(self._db, k_target)
            if nb is not None:
                nb_id = nb.notebook_id
                linked_exp = nb.linked_experiment_id
                linked_run = nb.linked_run_id

        ssh_cmd = (
            f"ssh -p {host_cfg.port} {host_cfg.ssh_target}"
            if host_cfg.port != 22
            else f"ssh {host_cfg.ssh_target}"
        )
        info = RemoteSessionInfo(
            host_id=v_host,
            session_name=v_sess,
            ssh_target=host_cfg.ssh_target,
            ssh_command=ssh_cmd,
            kernel_target=k_target,
            runtime_mode=runtime_mode,
            docker_container=container,
            docker_image=str(meta.get("docker_image") or host_cfg.docker_image or "") or None,
            hardware_sku=host_cfg.hardware_sku,
            accelerator_family=host_cfg.accelerator_family,
            status="running" if meta else "unknown",
            work_dir=str(meta.get("work_dir") or f"{host_cfg.work_dir}/{v_sess}"),
            notebook_id=nb_id,
            linked_experiment_id=linked_exp,
            linked_run_id=linked_run,
            pid=int(meta["pid"]) if isinstance(meta.get("pid"), int) else None,
            created_at=str(meta["created_at"]) if meta.get("created_at") else None,
        )
        if meta:
            self._session_cache[(v_host, v_sess)] = info
        return info

    def start_session(
        self,
        host_id: str,
        session_name: str,
        *,
        runtime_mode: Literal["auto", "host", "docker"] = "auto",
        docker_image: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        created_by: str = "operator",
    ) -> RemoteSessionInfo:
        """Start a persistent Colab-style Python kernel (host or Docker) on a Tailscale SSH host."""
        v_host = validate_host_id(host_id)
        v_sess = validate_ssh_session_name(session_name)
        host_cfg = self.get_host_config(v_host)

        eff_image = (docker_image or host_cfg.docker_image or "").strip()
        eff_mode: Literal["host", "docker"]
        if runtime_mode == "auto":
            eff_mode = (
                "docker"
                if host_cfg.default_runtime_mode == "docker" and bool(eff_image)
                else "host"
            )
        elif runtime_mode == "docker":
            if not eff_image:
                raise ValueError(
                    f"runtime_mode='docker' requested for host '{v_host}', but no docker_image is configured."
                )
            eff_mode = "docker"
        elif runtime_mode == "host":
            eff_mode = "host"
        else:
            raise ValueError(
                f"Invalid runtime_mode {runtime_mode!r}; expected 'auto', 'host', or 'docker'."
            )

        host_work_expr, docker_work_dir = self._resolve_work_subpath(host_cfg, v_sess)
        mount_home = host_cfg.docker_home_mount_target.rstrip("/") or "/home/user"
        container_name = docker_container_name_for(v_host, v_sess) if eff_mode == "docker" else None
        now_iso = datetime.now(UTC).isoformat()

        meta_obj = {
            "host_id": v_host,
            "session_name": v_sess,
            "runtime_mode": eff_mode,
            "docker_container": container_name,
            "docker_image": eff_image if eff_mode == "docker" else None,
            "work_dir": docker_work_dir if eff_mode == "docker" else f"{host_cfg.work_dir}/{v_sess}",
            "created_at": now_iso,
        }

        kernel_b64 = base64.b64encode(_REMOTE_KERNEL_SCRIPT.encode("utf-8")).decode("ascii")
        client_b64 = base64.b64encode(_REMOTE_CLIENT_SCRIPT.encode("utf-8")).decode("ascii")
        meta_b64 = base64.b64encode(json.dumps(meta_obj, indent=2).encode("utf-8")).decode("ascii")

        # Step 1: deploy kernel.py, client.py, meta.json and create work_dir
        deploy_script = (
            f'set -e; KDIR="$HOME/.reishi_kernels/{v_sess}"; '
            f'mkdir -p "$KDIR" {host_work_expr}; '
            f'printf %s {shlex.quote(kernel_b64)} | base64 -d > "$KDIR/kernel.py"; '
            f'printf %s {shlex.quote(client_b64)} | base64 -d > "$KDIR/client.py"; '
            f'printf %s {shlex.quote(meta_b64)} | base64 -d > "$KDIR/meta.json"; '
            f'chmod 700 "$KDIR"; chmod 600 "$KDIR/kernel.py" "$KDIR/client.py" "$KDIR/meta.json"'
        )
        dep_proc = self._run_ssh(
            host_cfg,
            deploy_script,
            timeout_sec=float(host_cfg.ssh_connect_timeout_sec) + 20.0,
        )
        if dep_proc.returncode != 0:
            raise RemoteSshHostError(
                f"Failed deploying remote kernel files to '{host_cfg.ssh_target}': "
                f"{(dep_proc.stderr or dep_proc.stdout).strip()}"
            )

        # Step 2: launch persistent kernel daemon (Docker container OR bare host)
        if eff_mode == "docker":
            assert container_name is not None
            extra_args = " ".join(shlex.quote(arg) for arg in host_cfg.docker_extra_args)
            py_bin = host_cfg.docker_python_bin.strip() or "/opt/venv/bin/python3"
            sock_path = self._docker_socket_path(v_sess)
            c_kdir = f"{mount_home}/.reishi_kernels/{v_sess}"
            c_kernel_py = f"{c_kdir}/kernel.py"
            c_kernel_log = f"{c_kdir}/kernel.log"
            inner_docker_cmd = (
                f"mkdir -p {shlex.quote(docker_work_dir)} && "
                f"{shlex.quote(py_bin)} {shlex.quote(c_kernel_py)} "
                f"{shlex.quote(sock_path)} {shlex.quote(docker_work_dir)} "
                f"> {shlex.quote(c_kernel_log)} 2>&1"
            )
            launch_cmd = (
                f"set -e; "
                f"docker rm -f {shlex.quote(container_name)} >/dev/null 2>&1 || true; "
                f"docker run -d --name {shlex.quote(container_name)} "
                f"{extra_args} "
                f'--volume "$HOME":{shlex.quote(mount_home)} '
                f"--workdir {shlex.quote(mount_home)} "
                f"-e HOME={shlex.quote(mount_home)} "
                f"--entrypoint /bin/bash "
                f"{shlex.quote(eff_image)} -lc 'sleep infinity' >/dev/null; "
                f"docker exec -d {shlex.quote(container_name)} /bin/bash -lc "
                f"{shlex.quote(inner_docker_cmd)}"
            )
        else:
            py_bin = host_cfg.python_bin.strip() or "python3"
            sock_path = self._host_socket_path(v_host, v_sess)
            launch_cmd = (
                f'set -e; KDIR="$HOME/.reishi_kernels/{v_sess}"; '
                f'if [ -f "$KDIR/kernel.pid" ]; then kill "$(cat "$KDIR/kernel.pid")" 2>/dev/null || true; fi; '
                f'rm -f {shlex.quote(sock_path)}; '
                f'nohup {shlex.quote(py_bin)} "$KDIR/kernel.py" {shlex.quote(sock_path)} {host_work_expr} '
                f'>"$KDIR/kernel.log" 2>&1 </dev/null & '
                f'echo $! > "$KDIR/kernel.pid"'
            )

        launch_proc = self._run_ssh(
            host_cfg,
            launch_cmd,
            timeout_sec=float(host_cfg.ssh_connect_timeout_sec) + 45.0,
        )
        if launch_proc.returncode != 0:
            raise RemoteSshHostError(
                f"Failed starting persistent {eff_mode} kernel '{v_host}:{v_sess}': "
                f"{(launch_proc.stderr or launch_proc.stdout).strip()}"
            )

        # Step 3: wait for Unix-socket ping
        pid: int | None = None
        last_err: str = ""
        for attempt in range(12):
            try:
                pong = self._send_kernel_request(
                    host_cfg,
                    v_host,
                    v_sess,
                    {"action": "ping"},
                    runtime_mode=eff_mode,
                    timeout_sec=10.0,
                )
                if pong.get("ok") and pong.get("pong"):
                    raw_pid = pong.get("pid")
                    pid = int(raw_pid) if isinstance(raw_pid, int) else None
                    break
            except RemoteSshHostError as exc:
                last_err = str(exc)
                if attempt < 11:
                    time.sleep(0.35)
        else:
            raise RemoteSshHostError(
                f"Persistent kernel '{v_host}:{v_sess}' failed readiness ping: {last_err}"
            )

        k_target = kernel_target_for(v_host, v_sess)
        ssh_cmd = (
            f"ssh -p {host_cfg.port} {host_cfg.ssh_target}"
            if host_cfg.port != 22
            else f"ssh {host_cfg.ssh_target}"
        )

        # Step 4: create live .ipynb notebook & run auto-export bridge cell
        export_cell_src = build_remote_ssh_export_cell(
            v_host,
            v_sess,
            hardware_sku=host_cfg.hardware_sku,
            runtime_mode=eff_mode,
            run_id=run_id,
            experiment_id=experiment_id,
            relay_url=self._cfg.connectors.ephemeral_relay.relay_url,
            tt_smi_bin=host_cfg.tt_smi_bin,
        )
        bootstrap_ok: bool | None = None
        bootstrap_stdout = ""
        bootstrap_stderr = ""
        if bootstrap_export_cell:
            try:
                boot_resp = self._send_kernel_request(
                    host_cfg,
                    v_host,
                    v_sess,
                    {"action": "exec", "code": export_cell_src, "capture_image": False},
                    runtime_mode=eff_mode,
                    timeout_sec=60.0,
                )
                bootstrap_stdout = str(boot_resp.get("stdout") or "")
                bootstrap_stderr = str(boot_resp.get("stderr") or "")
                bootstrap_ok = (
                    int(boot_resp.get("returncode", 1)) == 0
                    and "REISHI_REMOTE_SSH_BRIDGE_READY" in bootstrap_stdout
                )
            except RemoteSshHostError as exc:
                bootstrap_stderr = str(exc)
                bootstrap_ok = False

        notebook_id: str | None = None
        if create_notebook and self._db is not None and self._artifact_store is not None:
            mode_desc = (
                f"Docker (`{eff_image}`)" if eff_mode == "docker" else f"Host (`{host_cfg.python_bin}`)"
            )
            header_md = "\n".join(
                [
                    f"# Tailscale SSH Runtime: `{v_host}` / `{v_sess}`",
                    "",
                    f"- **Host**: `{host_cfg.ssh_target}` ({host_cfg.label or v_host})",
                    f"- **Hardware**: `{host_cfg.hardware_sku}` (`{host_cfg.accelerator_family}`)",
                    f"- **Runtime Mode**: {mode_desc}",
                    f"- **SSH**: `{ssh_cmd}`",
                    f"- **Kernel Target**: `{k_target}`",
                    *(
                        [f"- **Docker Container**: `{container_name}`"]
                        if container_name
                        else []
                    ),
                    *(
                        [f"- **Experiment**: `{experiment_id}`"]
                        if experiment_id
                        else []
                    ),
                    *([f"- **Run**: `{run_id}`"] if run_id else []),
                ]
            )
            cells: list[dict[str, Any]] = [
                {"cell_type": "markdown", "source": header_md},
                {
                    "cell_type": "code",
                    "source": export_cell_src,
                    "execution_count": 1 if bootstrap_export_cell else None,
                    "outputs": (
                        make_stream_outputs(bootstrap_stdout, bootstrap_stderr)
                        if bootstrap_export_cell
                        else []
                    ),
                },
            ]
            nb = create_notebook_record(
                self._cfg,
                self._db,
                self._artifact_store,
                title=f"SSH ({v_host}): {v_sess} [{host_cfg.hardware_sku}]",
                notebook_kind="workbench_analysis",
                kernel_target=k_target,
                cells=cells,
                linked_experiment_id=experiment_id,
                linked_run_id=run_id,
                summary=f"Live persistent {eff_mode} notebook on {host_cfg.ssh_target} ({host_cfg.hardware_sku}).",
                created_by=created_by,
                extra_metadata={
                    "host_id": v_host,
                    "session_name": v_sess,
                    "ssh_target": host_cfg.ssh_target,
                    "runtime_mode": eff_mode,
                    "docker_container": container_name,
                    "hardware_sku": host_cfg.hardware_sku,
                },
            )
            notebook_id = nb.notebook_id

        self._upsert_cluster_node(
            v_host,
            host_cfg,
            health_status="healthy",
            free_gpus=max(0, host_cfg.gpu_count - 1),
        )

        info = RemoteSessionInfo(
            host_id=v_host,
            session_name=v_sess,
            ssh_target=host_cfg.ssh_target,
            ssh_command=ssh_cmd,
            kernel_target=k_target,
            runtime_mode=eff_mode,
            docker_container=container_name,
            docker_image=eff_image if eff_mode == "docker" else None,
            hardware_sku=host_cfg.hardware_sku,
            accelerator_family=host_cfg.accelerator_family,
            status="running",
            work_dir=str(meta_obj["work_dir"] or ""),
            notebook_id=notebook_id,
            linked_experiment_id=experiment_id,
            linked_run_id=run_id,
            bootstrap_ok=bootstrap_ok,
            pid=pid,
            created_at=now_iso,
        )
        self._session_cache[(v_host, v_sess)] = info
        return info

    def list_sessions(self, host_id: str | None = None) -> dict[str, Any]:
        """List configured SSH hosts and active persistent remote sessions."""
        hosts = self.configured_hosts()
        target_hosts = (
            {validate_host_id(host_id): self.get_host_config(host_id)}
            if host_id is not None
            else hosts
        )
        sessions: list[RemoteSessionInfo] = []
        seen_keys: set[tuple[str, str]] = set()

        for hid, hcfg in target_hosts.items():
            proc: subprocess.CompletedProcess[str] | None = None
            with suppress(RemoteSshHostError):
                proc = self._run_ssh(
                    hcfg,
                    (
                        "python3 -c \"import glob,json,os; "
                        "out=[]; "
                        "[out.append(json.load(open(p))) for p in sorted(glob.glob(os.path.expanduser('~/.reishi_kernels/*/meta.json')))]; "
                        "print(json.dumps(out))\""
                    ),
                    timeout_sec=float(hcfg.ssh_connect_timeout_sec) + 8.0,
                )
            if proc is not None and proc.returncode == 0 and proc.stdout.strip():
                with suppress(json.JSONDecodeError, ValueError):
                    raw_list = json.loads(proc.stdout.strip().splitlines()[-1])
                    if isinstance(raw_list, list):
                        for item in raw_list:
                            if not isinstance(item, Mapping):
                                continue
                            sname = str(item.get("session_name") or "").strip()
                            if not sname:
                                continue
                            try:
                                validate_ssh_session_name(sname)
                            except ValueError:
                                continue
                            raw_mode = str(item.get("runtime_mode") or hcfg.default_runtime_mode)
                            eff_mode: Literal["host", "docker"] = (
                                "docker" if raw_mode == "docker" else "host"
                            )
                            k_target = kernel_target_for(hid, sname)
                            nb_id: str | None = None
                            linked_exp: str | None = None
                            linked_run: str | None = None
                            if self._db is not None:
                                nb = find_notebook_for_kernel_target(self._db, k_target)
                                if nb is not None:
                                    nb_id = nb.notebook_id
                                    linked_exp = nb.linked_experiment_id
                                    linked_run = nb.linked_run_id
                            ssh_cmd = (
                                f"ssh -p {hcfg.port} {hcfg.ssh_target}"
                                if hcfg.port != 22
                                else f"ssh {hcfg.ssh_target}"
                            )
                            info = RemoteSessionInfo(
                                host_id=hid,
                                session_name=sname,
                                ssh_target=hcfg.ssh_target,
                                ssh_command=ssh_cmd,
                                kernel_target=k_target,
                                runtime_mode=eff_mode,
                                docker_container=(
                                    str(item.get("docker_container"))
                                    if item.get("docker_container")
                                    else None
                                ),
                                docker_image=(
                                    str(item.get("docker_image"))
                                    if item.get("docker_image")
                                    else None
                                ),
                                hardware_sku=hcfg.hardware_sku,
                                accelerator_family=hcfg.accelerator_family,
                                status="running",
                                work_dir=str(item.get("work_dir") or ""),
                                notebook_id=nb_id,
                                linked_experiment_id=linked_exp,
                                linked_run_id=linked_run,
                                created_at=(
                                    str(item.get("created_at"))
                                    if item.get("created_at")
                                    else None
                                ),
                            )
                            self._session_cache[(hid, sname)] = info
                            sessions.append(info)
                            seen_keys.add((hid, sname))

        # Include cached sessions not already returned (e.g. offline/fallback visibility)
        for key, cached_info in self._session_cache.items():
            if key not in seen_keys and key[0] in target_hosts:
                sessions.append(cached_info)

        host_summaries = [
            {
                "host_id": hid,
                "label": hcfg.label or hid,
                "ssh_target": hcfg.ssh_target,
                "port": hcfg.port,
                "hardware_sku": hcfg.hardware_sku,
                "accelerator_family": hcfg.accelerator_family,
                "connector_kind": hcfg.connector_kind.value,
                "default_runtime_mode": hcfg.default_runtime_mode,
                "docker_image": hcfg.docker_image,
                "gpu_count": hcfg.gpu_count,
                "work_dir": hcfg.work_dir,
                "allowed_tiers": [t.value for t in hcfg.allowed_tiers],
            }
            for hid, hcfg in sorted(target_hosts.items())
        ]
        return {
            "configured_hosts": host_summaries,
            "sessions": [s.model_dump(mode="json") for s in sessions],
        }

    def _auto_ingest_output(
        self,
        host_id: str,
        session_name: str,
        host_cfg: RemoteSshHostConfig,
        *,
        stdout: str,
        stderr: str,
        run_id: str | None,
        eval_suite_id: str | None,
        ingest_logs: bool | None,
    ) -> tuple[int, int, int]:
        should_ingest = host_cfg.auto_ingest_logs if ingest_logs is None else bool(ingest_logs)
        if not should_ingest or self._db is None:
            return 0, 0, 0
        combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
        if not combined:
            return 0, 0, 0

        artifact = IngestArtifactInput(
            filename=f"ssh_{host_id}_{session_name}.log",
            content=combined,
            format="log",
        )
        bundle, _ = parse_artifacts_to_bundle(
            [artifact],
            run_id_override=run_id,
            eval_suite_override=eval_suite_id,
            hardware_sku_default=host_cfg.hardware_sku,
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

    def _mirror_cell_to_notebook(
        self,
        host_id: str,
        session_name: str,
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

        target_nb_id = notebook_id
        if target_nb_id is None:
            nb = find_notebook_for_kernel_target(
                self._db, kernel_target_for(host_id, session_name)
            )
            if nb is not None:
                target_nb_id = nb.notebook_id
        if target_nb_id is None:
            return None, None

        try:
            cell_idx = append_executed_cell_to_notebook(
                self._db,
                self._artifact_store,
                target_nb_id,
                source=source,
                stdout=stdout,
                stderr=stderr,
                image_png_base64=image_png_base64,
                metadata=metadata,
            )
            return target_nb_id, cell_idx
        except LookupError:
            return target_nb_id, None

    def exec_cell(
        self,
        host_id: str,
        session_name: str,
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
    ) -> RemoteExecResult:
        """Execute Python code in the persistent remote kernel, auto-ingest telemetry, and mirror to `.ipynb`."""
        v_host = validate_host_id(host_id)
        v_sess = validate_ssh_session_name(session_name)
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}.")
        host_cfg = self.get_host_config(v_host)
        sess_info = self._resolve_session_meta(v_host, v_sess)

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
        resp = self._send_kernel_request(
            host_cfg,
            v_host,
            v_sess,
            req_payload,
            runtime_mode=sess_info.runtime_mode,
            timeout_sec=timeout_sec,
        )
        elapsed_ms = float(resp.get("elapsed_ms") or ((time.perf_counter() - t0) * 1000.0))
        stdout = str(resp.get("stdout") or "")
        stderr = str(resp.get("stderr") or "")
        returncode = int(resp.get("returncode", 0 if resp.get("ok") else 1))
        raw_img = resp.get("image_png_base64")
        img_b64 = str(raw_img) if isinstance(raw_img, str) and raw_img else None

        steps, evals, incs = self._auto_ingest_output(
            v_host,
            v_sess,
            host_cfg,
            stdout=stdout,
            stderr=stderr,
            run_id=run_id or sess_info.linked_run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        nb_id, cell_idx = self._mirror_cell_to_notebook(
            v_host,
            v_sess,
            source=code,
            stdout=stdout,
            stderr=stderr,
            image_png_base64=img_b64,
            notebook_id=notebook_id or sess_info.notebook_id,
            append_to_notebook=append_to_notebook,
            metadata={"mode": "kernel_exec", "host_id": v_host, "runtime_mode": sess_info.runtime_mode},
        )
        return RemoteExecResult(
            host_id=v_host,
            session_name=v_sess,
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
        host_id: str,
        session_name: str,
        command: str,
        *,
        in_container: bool | None = None,
        timeout_sec: float = 300.0,
        notebook_id: str | None = None,
        append_to_notebook: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        ingest_logs: bool | None = None,
    ) -> RemoteExecResult:
        """Run a non-interactive shell/training command over SSH (or inside the active Docker container)."""
        v_host = validate_host_id(host_id)
        v_sess = validate_ssh_session_name(session_name)
        if not command.strip():
            raise ValueError("Shell command must not be empty.")
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}.")
        host_cfg = self.get_host_config(v_host)
        sess_info = self._resolve_session_meta(v_host, v_sess)
        host_work_expr, docker_work_dir = self._resolve_work_subpath(host_cfg, v_sess)

        use_container = (
            (sess_info.runtime_mode == "docker") if in_container is None else bool(in_container)
        )
        if use_container:
            container = sess_info.docker_container or docker_container_name_for(v_host, v_sess)
            inner = f"mkdir -p {shlex.quote(docker_work_dir)} && cd {shlex.quote(docker_work_dir)} && {command}"
            remote_cmd = f"docker exec {shlex.quote(container)} /bin/bash -lc {shlex.quote(inner)}"
            mode: Literal["ssh_exec", "docker_exec"] = "docker_exec"
            mirror_header = f"# %% [docker:{container}]"
        else:
            remote_cmd = f"mkdir -p {host_work_expr} && cd {host_work_expr} && {command}"
            mode = "ssh_exec"
            mirror_header = f"# %% [ssh:{host_cfg.ssh_target}]"

        t0 = time.perf_counter()
        proc = self._run_ssh(host_cfg, remote_cmd, timeout_sec=timeout_sec)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        steps, evals, incs = self._auto_ingest_output(
            v_host,
            v_sess,
            host_cfg,
            stdout=proc.stdout,
            stderr=proc.stderr,
            run_id=run_id or sess_info.linked_run_id,
            eval_suite_id=eval_suite_id,
            ingest_logs=ingest_logs,
        )
        nb_id, cell_idx = self._mirror_cell_to_notebook(
            v_host,
            v_sess,
            source=f"{mirror_header}\n{command}",
            stdout=proc.stdout,
            stderr=proc.stderr,
            image_png_base64=None,
            notebook_id=notebook_id or sess_info.notebook_id,
            append_to_notebook=append_to_notebook,
            metadata={"mode": mode, "host_id": v_host},
        )
        return RemoteExecResult(
            host_id=v_host,
            session_name=v_sess,
            mode=mode,
            source=command,
            stdout=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
            elapsed_ms=round(elapsed_ms, 2),
            ingested_steps=steps,
            ingested_evals=evals,
            ingested_incidents=incs,
            notebook_id=nb_id,
            cell_index=cell_idx,
        )

    def sync_files(
        self,
        host_id: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
    ) -> RemoteSyncResult:
        """Upload or download files/directories over Tailscale/OpenSSH using `scp -r`."""
        v_host = validate_host_id(host_id)
        if direction not in ("upload", "download"):
            raise ValueError(f"Invalid sync direction {direction!r}; expected 'upload' or 'download'.")
        if not local_path.strip() or not remote_path.strip():
            raise ValueError("Both local_path and remote_path must be non-empty.")

        host_cfg = self.get_host_config(v_host)
        target = validate_ssh_target(host_cfg.ssh_target)
        resolved_local = Path(local_path).expanduser()
        if not resolved_local.is_absolute() and self._base_dir is not None:
            resolved_local = (self._base_dir / resolved_local).resolve()
        else:
            resolved_local = resolved_local.resolve()

        if direction == "upload" and not resolved_local.exists():
            raise ValueError(f"Local path does not exist for upload: {resolved_local}")
        if direction == "download":
            resolved_local.parent.mkdir(parents=True, exist_ok=True)

        scp_cmd = [
            "scp",
            "-r",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={host_cfg.ssh_connect_timeout_sec}",
        ]
        if host_cfg.port != 22:
            scp_cmd.extend(["-P", str(host_cfg.port)])

        remote_spec = f"{target}:{remote_path.strip()}"
        if direction == "upload":
            scp_cmd.extend([str(resolved_local), remote_spec])
        else:
            scp_cmd.extend([remote_spec, str(resolved_local)])

        try:
            proc = self._run_proc(
                scp_cmd,
                capture_output=True,
                text=True,
                timeout=300.0,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RemoteSshHostError("OpenSSH `scp` binary not found on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RemoteSshHostError("File sync via `scp` timed out after 300s.") from exc

        ok = proc.returncode == 0
        detail = (
            (proc.stdout or proc.stderr or f"{direction} completed.").strip()
            if ok
            else (proc.stderr or proc.stdout or f"scp exited with {proc.returncode}").strip()
        )
        return RemoteSyncResult(
            host_id=v_host,
            ssh_target=target,
            direction=direction,
            local_path=str(resolved_local),
            remote_path=remote_path.strip(),
            ok=ok,
            detail=detail,
        )

    def restart_kernel(self, host_id: str, session_name: str) -> dict[str, Any]:
        """Restart the persistent Python kernel daemon while keeping the session/container workspace."""
        v_host = validate_host_id(host_id)
        v_sess = validate_ssh_session_name(session_name)
        host_cfg = self.get_host_config(v_host)
        sess_info = self._resolve_session_meta(v_host, v_sess)

        with suppress(RemoteSshHostError):
            self._send_kernel_request(
                host_cfg,
                v_host,
                v_sess,
                {"action": "shutdown"},
                runtime_mode=sess_info.runtime_mode,
                timeout_sec=10.0,
            )

        restarted = self.start_session(
            v_host,
            v_sess,
            runtime_mode=sess_info.runtime_mode,
            docker_image=sess_info.docker_image,
            experiment_id=sess_info.linked_experiment_id,
            run_id=sess_info.linked_run_id,
            bootstrap_export_cell=True,
            create_notebook=False,
        )
        # Preserve existing notebook_id linkage in cache
        if sess_info.notebook_id and not restarted.notebook_id:
            restarted = restarted.model_copy(update={"notebook_id": sess_info.notebook_id})
            self._session_cache[(v_host, v_sess)] = restarted

        return {
            "host_id": v_host,
            "session_name": v_sess,
            "restarted": True,
            "runtime_mode": restarted.runtime_mode,
            "pid": restarted.pid,
            "detail": f"Restarted persistent {restarted.runtime_mode} kernel for '{v_host}:{v_sess}'.",
        }

    def stop_session(self, host_id: str, session_name: str) -> dict[str, Any]:
        """Gracefully shut down the persistent kernel, remove any Docker container, and clean metadata."""
        v_host = validate_host_id(host_id)
        v_sess = validate_ssh_session_name(session_name)
        host_cfg = self.get_host_config(v_host)
        sess_info = self._resolve_session_meta(v_host, v_sess)

        with suppress(RemoteSshHostError):
            self._send_kernel_request(
                host_cfg,
                v_host,
                v_sess,
                {"action": "shutdown"},
                runtime_mode=sess_info.runtime_mode,
                timeout_sec=8.0,
            )

        container = sess_info.docker_container or docker_container_name_for(v_host, v_sess)
        host_sock = self._host_socket_path(v_host, v_sess)
        cleanup_parts = [
            f'KDIR="$HOME/.reishi_kernels/{v_sess}"',
            'if [ -f "$KDIR/kernel.pid" ]; then kill "$(cat "$KDIR/kernel.pid")" 2>/dev/null || true; fi',
            f"rm -f {shlex.quote(host_sock)}",
            'rm -rf "$KDIR"',
        ]
        if sess_info.runtime_mode == "docker":
            cleanup_parts.insert(
                0, f"docker rm -f {shlex.quote(container)} >/dev/null 2>&1 || true"
            )
        self._run_ssh(
            host_cfg,
            "; ".join(cleanup_parts),
            timeout_sec=float(host_cfg.ssh_connect_timeout_sec) + 20.0,
        )
        self._session_cache.pop((v_host, v_sess), None)

        remaining = sum(1 for (hid, _) in self._session_cache if hid == v_host)
        self._upsert_cluster_node(
            v_host,
            host_cfg,
            health_status="healthy",
            free_gpus=max(0, host_cfg.gpu_count - remaining),
        )
        return {
            "host_id": v_host,
            "session_name": v_sess,
            "stopped": True,
            "runtime_mode": sess_info.runtime_mode,
            "docker_container_removed": sess_info.runtime_mode == "docker",
            "detail": f"Stopped remote session '{v_host}:{v_sess}'.",
        }


__all__ = [
    "SSH_KERNEL_PREFIX",
    "RemoteExecResult",
    "RemoteHostProbe",
    "RemoteSessionInfo",
    "RemoteSshHostError",
    "RemoteSshHostManager",
    "RemoteSyncResult",
    "TenstorrentDeviceTelemetry",
    "build_remote_ssh_export_cell",
    "docker_container_name_for",
    "kernel_target_for",
    "parse_ssh_kernel_target",
    "parse_tt_smi_snapshot",
    "validate_host_id",
    "validate_ssh_session_name",
    "validate_ssh_target",
]
