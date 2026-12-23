"""Real cross-OS environment, hardware, disk, and config diagnostics for `reishi doctor`."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel, ConfigDict

from reishi.common.auth import ADMIN_TOKEN_KEY, RELAY_SECRET_KEY, detect_tailscale_identity
from reishi.common.config import ReishiConfig, load_config
from reishi.common.enums import StorageMode
from reishi.common.paths import resolve_path


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str
    data: dict[str, Any] = {}


class DoctorReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    os: str
    arch: str
    python_version: str
    config_path: str
    checks: list[CheckResult]

    @property
    def ok(self) -> bool:
        return all(c.status != "fail" for c in self.checks)


def _probe_nvidia_gpus() -> list[dict[str, Any]]:
    """Query real NVIDIA GPUs via `nvidia-smi` if installed; returns [] when absent."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            gpus.append(
                {
                    "index": parts[0],
                    "name": parts[1],
                    "memory_total_mb": parts[2],
                    "memory_free_mb": parts[3],
                }
            )
    return gpus


def _check_tool(name: str, required: bool = True) -> CheckResult:
    path = shutil.which(name)
    if path:
        return CheckResult(name=f"tool:{name}", status="ok", detail=f"found at {path}")
    return CheckResult(
        name=f"tool:{name}",
        status="fail" if required else "warn",
        detail=f"{name} not found on PATH",
    )


def _check_config_and_secrets(
    cfg_path: Path,
    *,
    base_dir: Path | None = None,
) -> tuple[ReishiConfig | None, list[CheckResult]]:
    results: list[CheckResult] = []
    if not cfg_path.exists():
        results.append(
            CheckResult(
                name="config",
                status="fail",
                detail=f"config file not found: {cfg_path} (run `reishi init`)",
            )
        )
        return None, results

    try:
        cfg = load_config(cfg_path)
    except Exception as exc:
        results.append(CheckResult(name="config", status="fail", detail=f"invalid config: {exc}"))
        return None, results

    results.append(
        CheckResult(
            name="config",
            status="ok",
            detail=f"loaded mode={cfg.profile.mode.value}, lab={cfg.profile.lab_name}, autonomous={cfg.profile.autonomous_mode}",
            data={
                "mode": cfg.profile.mode.value,
                "autonomous_mode": cfg.profile.autonomous_mode,
                "providers": sorted(cfg.model_providers.providers().keys()),
            },
        )
    )

    auth_keys = [
        cfg.github.token_env,
        cfg.huggingface.token_env,
        ADMIN_TOKEN_KEY,
        RELAY_SECRET_KEY,
    ]
    auth_statuses = [cfg.inspect_secret(k, base_dir=base_dir) for k in auth_keys if k]
    configured_summary = ", ".join(
        f"{s.name}={s.source}" for s in auth_statuses if s.configured
    )
    missing_summary = [s.name for s in auth_statuses if not s.configured]
    ts_identity = detect_tailscale_identity()
    auth_detail = configured_summary or "no credentials resolved yet"
    if missing_summary:
        auth_detail = f"{auth_detail}; missing: {', '.join(missing_summary)}"
    if ts_identity is not None and ts_identity.login_name:
        auth_detail = f"{auth_detail}; tailscale={ts_identity.login_name}"
    results.append(
        CheckResult(
            name="auth",
            status="ok" if not missing_summary else "warn",
            detail=auth_detail,
            data={
                "credentials": [s.model_dump(mode="json") for s in auth_statuses],
                "tailscale_login": ts_identity.login_name if ts_identity is not None else None,
            },
        )
    )

    if cfg.profile.mode == StorageMode.REMOTE:
        required_envs = [
            cfg.metadata_db.orchestrator_url_env,
            cfg.metadata_db.mcp_readonly_url_env,
            cfg.analytics_db.s3_access_key_env,
            cfg.analytics_db.s3_secret_key_env,
        ]
        missing = [e for e in required_envs if cfg.resolve_secret(e, base_dir=base_dir) is None]
        if missing:
            results.append(
                CheckResult(
                    name="remote_secrets",
                    status="fail",
                    detail=f"missing required remote env vars: {', '.join(missing)}",
                )
            )
        else:
            results.append(
                CheckResult(
                    name="remote_secrets",
                    status="ok",
                    detail="all required remote Tailscale DB/S3 env vars are set",
                )
            )
        results.append(_check_tool("tailscale", required=False))

    return cfg, results


def run_doctor(config_path: Path, repo_root: Path | None = None) -> DoctorReport:
    """Run real cross-OS diagnostics without ever faking hardware or metrics."""
    base = repo_root if repo_root is not None else Path.cwd()
    checks: list[CheckResult] = [
        _check_tool("uv", required=True),
        _check_tool("git", required=True),
    ]

    cfg, cfg_checks = _check_config_and_secrets(config_path, base_dir=base)
    checks.extend(cfg_checks)

    # Host CPU & RAM (real via psutil)
    vmem = psutil.virtual_memory()
    cpu_count = psutil.cpu_count(logical=True) or 0
    total_ram_gb = round(vmem.total / (1024**3), 2)
    avail_ram_gb = round(vmem.available / (1024**3), 2)
    checks.append(
        CheckResult(
            name="host_resources",
            status="ok",
            detail=f"{cpu_count} logical CPUs, {avail_ram_gb}/{total_ram_gb} GiB RAM available",
            data={
                "cpu_logical": cpu_count,
                "ram_total_gb": total_ram_gb,
                "ram_available_gb": avail_ram_gb,
            },
        )
    )

    # Real accelerator detection (NVIDIA GPUs + Tenstorrent CLI presence)
    nvidia_gpus = _probe_nvidia_gpus()
    tt_smi = shutil.which("tt-smi")
    if nvidia_gpus:
        names = ", ".join(f"{g['name']} ({g['memory_total_mb']} MiB)" for g in nvidia_gpus)
        checks.append(
            CheckResult(
                name="accelerators",
                status="ok",
                detail=f"detected {len(nvidia_gpus)} NVIDIA GPU(s): {names}",
                data={"nvidia_gpus": nvidia_gpus, "tt_smi": bool(tt_smi)},
            )
        )
    elif tt_smi:
        checks.append(
            CheckResult(
                name="accelerators",
                status="ok",
                detail=f"Tenstorrent tt-smi detected at {tt_smi}",
                data={"nvidia_gpus": [], "tt_smi": True},
            )
        )
    else:
        checks.append(
            CheckResult(
                name="accelerators",
                status="warn",
                detail="no local NVIDIA GPUs or tt-smi detected (CPU-only / remote-control host)",
                data={"nvidia_gpus": [], "tt_smi": False},
            )
        )

    # Disk space vs configured min_free_disk_gb
    disk_root = base if base.exists() else Path.cwd()
    usage = shutil.disk_usage(disk_root)
    free_gb = round(usage.free / (1024**3), 2)
    min_free = cfg.artifact_store.min_free_disk_gb if cfg is not None else 100.0
    checks.append(
        CheckResult(
            name="disk_space",
            status="ok" if free_gb >= min_free else "warn",
            detail=f"{free_gb} GiB free at {disk_root} (configured floor: {min_free} GiB)",
            data={"free_gb": free_gb, "min_free_disk_gb": min_free},
        )
    )

    # Target model1-recipe checkout presence
    if cfg is not None:
        target_checkout = resolve_path(cfg.target_repo.local_checkout, base_dir=base)
        if target_checkout.exists():
            checks.append(
                CheckResult(
                    name="target_repo",
                    status="ok",
                    detail=f"found target checkout at {target_checkout}",
                )
            )
        else:
            checks.append(
                CheckResult(
                    name="target_repo",
                    status="warn",
                    detail=f"target checkout not yet cloned at {target_checkout} ({cfg.target_repo.repo_url})",
                )
            )

    return DoctorReport(
        os=platform.system(),
        arch=platform.machine(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        config_path=str(config_path),
        checks=checks,
    )
