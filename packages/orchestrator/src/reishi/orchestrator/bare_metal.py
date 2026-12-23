"""v0 Bare-Metal RunnerAdapter with isolated git worktrees, GPU slicing, and cross-OS steering."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from reishi.common.config import ReishiConfig
from reishi.common.enums import ExitClassification, RunStatus
from reishi.common.paths import resolve_path
from reishi.orchestrator.budget_and_reaper import kill_process_tree
from reishi.orchestrator.preflight import run_preflight_gate
from reishi.orchestrator.protocol import (
    ClusterCapacity,
    PreflightReport,
    ReapReport,
    RunHandle,
    RunSpec,
    RunStatusSnapshot,
    SteerAction,
    SteerResult,
)
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand

_BYTES_PER_GB = float(1024**3)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _parse_gpu_devices(spec: str) -> list[int]:
    indices: list[int] = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        indices.append(int(token))
    return indices


def _sanitize_segment(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", raw.strip()).strip("._")
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Invalid identifier for filesystem path segment: {raw!r}")
    return cleaned


def _resolve_patch_path(patch_uri: str) -> Path:
    parsed = urlparse(patch_uri)
    if parsed.scheme == "file":
        raw_path = unquote(parsed.path)
        # Handle Windows file:///C:/path URIs cleanly
        if os.name == "nt" and len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
        return Path(raw_path).resolve()
    if parsed.scheme in ("", "local"):
        return Path(patch_uri).expanduser().resolve()
    raise ValueError(f"Unsupported patch URI scheme: {patch_uri!r}")


def _free_disk_gb_for(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / _BYTES_PER_GB


@dataclass
class _ManagedRun:
    handle: RunHandle
    proc: subprocess.Popen[str]
    spec: RunSpec
    started_monotonic: float
    final_returncode: int | None = None
    exit_classification: ExitClassification | None = None
    gpus_released: bool = False
    reaped: bool = False


class BareMetalRunnerAdapter:
    """Isolated bare-metal subprocess adapter implementing `RunnerAdapter`."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        target_repo_path: Path | None = None,
        control_root: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._bm_cfg = cfg.runner.bare_metal_torchrun
        self.name: str = cfg.runner.adapter or "bare_metal_torchrun"
        self._worktree_root = resolve_path(cfg.runner.worktree_root, base_dir=base_dir)
        self._target_repo_path = (
            resolve_path(target_repo_path, base_dir=base_dir)
            if target_repo_path is not None
            else resolve_path(cfg.target_repo.local_checkout, base_dir=base_dir)
        )
        self._control_root = (
            resolve_path(control_root, base_dir=base_dir)
            if control_root is not None
            else (self._worktree_root / "_control")
        )
        self._available_gpus: list[int] = _parse_gpu_devices(self._bm_cfg.cuda_visible_devices)
        self._allocated_gpus: set[int] = set()
        self._runs: dict[str, _ManagedRun] = {}
        self._idempotency_index: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def control_root(self) -> Path:
        """Shared control root directory matching `FileSteeringChannel` and `REISHI_CONTROL_DIR`."""
        return self._control_root

    def _refresh_locked(self, managed: _ManagedRun) -> RunStatus:
        if managed.final_returncode is not None:
            if managed.reaped:
                return RunStatus.CANCELLED
            return RunStatus.COMPLETED if managed.final_returncode == 0 else RunStatus.FAILED

        rc = managed.proc.poll()
        if rc is None:
            return RunStatus.RUNNING

        managed.final_returncode = rc
        if managed.exit_classification is None:
            managed.exit_classification = (
                ExitClassification.CLEAN if rc == 0 else ExitClassification.CODE_ERROR
            )
        self._release_gpus_locked(managed)
        if managed.reaped:
            return RunStatus.CANCELLED
        return RunStatus.COMPLETED if rc == 0 else RunStatus.FAILED

    def _release_gpus_locked(self, managed: _ManagedRun) -> None:
        if managed.gpus_released:
            return
        for idx in managed.handle.allocated_gpu_indices:
            self._allocated_gpus.discard(idx)
        managed.gpus_released = True

    def cluster_capacity(self) -> ClusterCapacity:
        """Return live GPU slice inventory, disk headroom, and active run IDs."""
        with self._lock:
            active_ids: list[str] = []
            for run_id, managed in self._runs.items():
                if self._refresh_locked(managed) == RunStatus.RUNNING:
                    active_ids.append(run_id)
            allocated = sorted(self._allocated_gpus)
            total_gpus = len(self._available_gpus)
            free_gpus = max(total_gpus - len(allocated), 0)

        free_disk = _free_disk_gb_for(self._worktree_root)
        health: str = (
            "degraded"
            if free_disk < self._cfg.artifact_store.min_free_disk_gb
            else "healthy"
        )
        return ClusterCapacity(
            adapter_name=self.name,
            hardware_sku=self._bm_cfg.hardware_sku,
            total_gpus=total_gpus,
            free_gpus=free_gpus,
            allocated_gpus=allocated,
            free_disk_gb=free_disk,
            active_run_ids=sorted(active_ids),
            health_status="degraded" if health == "degraded" else "healthy",
        )

    def prepare_worktree(
        self,
        experiment_id: str,
        base_sha: str,
        patch_uri: str | None = None,
    ) -> Path:
        """Create an isolated detached git worktree and optionally apply a unified diff patch."""
        safe_id = _sanitize_segment(experiment_id)
        self._worktree_root.mkdir(parents=True, exist_ok=True)
        worktree_path = self._worktree_root / safe_id

        if worktree_path.exists():
            raise FileExistsError(f"Worktree path already exists: {worktree_path}")

        add_proc = subprocess.run(
            [
                "git",
                "-C",
                str(self._target_repo_path),
                "worktree",
                "add",
                "--detach",
                str(worktree_path),
                base_sha,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if add_proc.returncode != 0:
            raise RuntimeError(
                f"git worktree add failed (rc={add_proc.returncode}): {add_proc.stderr.strip()}"
            )

        if patch_uri is not None:
            patch_path = _resolve_patch_path(patch_uri)
            if not patch_path.is_file():
                self.cleanup_worktree(worktree_path)
                raise FileNotFoundError(f"Patch file does not exist: {patch_path}")

            apply_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(worktree_path),
                    "apply",
                    "--whitespace=nowarn",
                    str(patch_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if apply_proc.returncode != 0:
                self.cleanup_worktree(worktree_path)
                raise RuntimeError(
                    f"git apply failed (rc={apply_proc.returncode}): {apply_proc.stderr.strip()}"
                )

        return worktree_path

    def cleanup_worktree(self, worktree_path: Path) -> None:
        """Force-remove an isolated git worktree and prune stale worktree metadata."""
        resolved = worktree_path.expanduser().resolve()
        subprocess.run(
            [
                "git",
                "-C",
                str(self._target_repo_path),
                "worktree",
                "remove",
                "--force",
                str(resolved),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if resolved.exists():
            shutil.rmtree(resolved, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(self._target_repo_path), "worktree", "prune"],
            capture_output=True,
            text=True,
            check=False,
        )

    def run_preflight(self, spec: RunSpec, timeout_sec: int = 60) -> PreflightReport:
        """Delegate pre-flight verification cleanly to `run_preflight_gate`."""
        return run_preflight_gate(spec, self._cfg, timeout_sec=timeout_sec)

    def submit(self, spec: RunSpec) -> RunHandle:
        """Idempotently launch a subprocess run with disjoint GPU slice pinning."""
        with self._lock:
            if spec.idempotency_key is not None:
                existing_run_id = self._idempotency_index.get(spec.idempotency_key)
                if existing_run_id is not None:
                    return self._runs[existing_run_id].handle

            if spec.run_id in self._runs:
                raise ValueError(f"Run ID already registered: {spec.run_id}")

            for managed in self._runs.values():
                self._refresh_locked(managed)

            allocated: list[int] = []
            if spec.gpu_count > 0:
                free = [idx for idx in self._available_gpus if idx not in self._allocated_gpus]
                if len(free) < spec.gpu_count:
                    raise RuntimeError(
                        f"Insufficient free GPUs for run '{spec.run_id}': "
                        f"requested {spec.gpu_count}, available {len(free)}."
                    )
                allocated = free[: spec.gpu_count]
                self._allocated_gpus.update(allocated)

            channel = FileSteeringChannel(
                self._control_root,
                spec.run_id,
                signal_name=self._bm_cfg.posix_wakeup_signal,
            )
            channel.commands_dir.mkdir(parents=True, exist_ok=True)
            control_dir = channel.run_dir

            env = os.environ.copy()
            env.update(spec.env)
            env["REISHI_RUN_ID"] = spec.run_id
            env["REISHI_CONTROL_DIR"] = str(self._control_root)
            if allocated:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in allocated)
            elif "CUDA_VISIBLE_DEVICES" not in spec.env:
                env["CUDA_VISIBLE_DEVICES"] = ""

            popen_kwargs: dict[str, Any] = {
                "cwd": str(spec.working_dir),
                "env": env,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "text": True,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                popen_kwargs["start_new_session"] = True

            started_at = datetime.now(UTC)
            started_mono = time.monotonic()
            try:
                proc: subprocess.Popen[str] = subprocess.Popen(list(spec.command), **popen_kwargs)
            except Exception:
                for idx in allocated:
                    self._allocated_gpus.discard(idx)
                raise

            pgid: int | None = None
            if os.name != "nt":
                try:
                    pgid = os.getpgid(proc.pid)
                except OSError:
                    pgid = None

            handle = RunHandle(
                run_id=spec.run_id,
                adapter_name=self.name,
                pid=proc.pid,
                pgid=pgid,
                allocated_gpu_indices=allocated,
                worktree_path=spec.working_dir,
                control_dir=control_dir,
                started_at=started_at,
            )
            managed_entry = _ManagedRun(
                handle=handle,
                proc=proc,
                spec=spec,
                started_monotonic=started_mono,
            )
            self._runs[spec.run_id] = managed_entry
            if spec.idempotency_key is not None:
                self._idempotency_index[spec.idempotency_key] = spec.run_id
            return handle

    def steer(self, run_id: str, action: SteerAction) -> SteerResult:
        """Enqueue a `SteerCommand` via `FileSteeringChannel` with optional POSIX wakeup."""
        with self._lock:
            managed = self._runs.get(run_id)
            if managed is None:
                return SteerResult(
                    run_id=run_id,
                    accepted=False,
                    detail=f"Unknown run_id: {run_id}",
                )
            pid = managed.handle.pid

        channel = FileSteeringChannel(
            self._control_root,
            run_id,
            signal_name=self._bm_cfg.posix_wakeup_signal,
        )
        cmd = SteerCommand(
            command_id=uuid.uuid4().hex,
            run_id=run_id,
            action=SteerActionKind(action.action),
            payload=dict(action.payload),
        )
        cmd_path = channel.send_command(cmd, target_pid=pid)

        return SteerResult(
            run_id=run_id,
            accepted=True,
            detail=f"Enqueued steering command '{action.action}' (command_id={cmd.command_id}).",
            command_path=str(cmd_path),
        )

    def status(self, run_id: str) -> RunStatusSnapshot:
        """Poll live subprocess state, releasing GPUs automatically after exit."""
        with self._lock:
            managed = self._runs.get(run_id)
            if managed is None:
                raise KeyError(f"Unknown run_id: {run_id}")
            run_status = self._refresh_locked(managed)
            elapsed = max(time.monotonic() - managed.started_monotonic, 0.0)
            return RunStatusSnapshot(
                run_id=run_id,
                status=run_status,
                pid=managed.handle.pid,
                returncode=managed.final_returncode,
                exit_classification=managed.exit_classification,
                elapsed_sec=elapsed,
            )

    def force_reap(self, run_id: str, reason: str) -> ReapReport:
        """Force-terminate a run's process tree, release allocated GPUs, and return report."""
        with self._lock:
            managed = self._runs.get(run_id)
            if managed is None:
                raise KeyError(f"Unknown run_id: {run_id}")
            pid = managed.handle.pid
            pgid = managed.handle.pgid
            proc = managed.proc

        killed_pids: list[int] = []
        if pid is not None:
            killed_pids = kill_process_tree(pid, pgid=pgid)

        rc: int | None
        try:
            rc = proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            rc = proc.poll()

        with self._lock:
            managed.reaped = True
            if rc is not None:
                managed.final_returncode = rc
            lowered = reason.lower()
            if "deadlock" in lowered:
                managed.exit_classification = ExitClassification.NCCL_DEADLOCK
            elif managed.exit_classification is None:
                managed.exit_classification = ExitClassification.USER_CANCELLED
            self._release_gpus_locked(managed)

        return ReapReport(
            run_id=run_id,
            reaped=True,
            killed_pids=killed_pids,
            reason=reason,
            vram_reclaimed=None,
            diagnostics_uri=None,
        )
