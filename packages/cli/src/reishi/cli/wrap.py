"""Zero-code-change training command wrapper (`reishi wrap`).

Launches any external training command as a managed subprocess with:
- Automatic environment fingerprinting (`EnvFingerprint`) and archive registration (`Experiment`, `Run`)
- Live heartbeat, wallclock GPU-hour tracking, and optional host/GPU `ResourceProfiler` sampling
- Cross-OS in-flight steering via `FileSteeringChannel` (honoring `PRUNE` with graceful escalation)
- Post-run universal log auto-ingestion (`step_metrics`, `eval_results`, `loss_anomalies`, `Incident`)
- Optional `runs/{run_id}/wrap.log` artifact persistence via `ArtifactStore`
"""

from __future__ import annotations

import contextlib
import importlib
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    AcceleratorFamily,
    ExitClassification,
    ExperimentAxis,
    FrameworkBackend,
    IncidentCategory,
    IncidentStatus,
    RunStatus,
    RunTier,
    StorageMode,
)
from reishi.common.paths import resolve_path
from reishi.common.provenance import canonical_json, compute_sha256_hex
from reishi.connectors.auto_ingest import IngestArtifactInput, UniversalAutoIngester
from reishi.orchestrator.budget_and_reaper import kill_process_tree
from reishi.sdk.resource_profiler import ResourceProfiler
from reishi.sdk.steering import FileSteeringChannel, SteerAck, SteerActionKind
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    ExperimentCreate,
    JournalEntryCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.artifacts import RetentionPolicy, create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.incident_repo import (
    ErrorEventCreate,
    IncidentRepository,
    IncidentSeverity,
    IncidentUpsert,
)
from reishi.storage.models import ErrorEvent, Run
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher

_ZERO_SHA = "0" * 40
_DATASET_SNAPSHOT_ID = "wrap_default"
_STEP_LINE_RE = re.compile(r"\b(?:step|iter|iteration|global_step)\s*[=:#]\s*(\d+)\b", re.IGNORECASE)
_OOM_RE = re.compile(
    r"cuda out of memory|outofmemoryerror|\boom\b|cudnn_status_alloc_failed",
    re.IGNORECASE,
)
_NCCL_RE = re.compile(
    r"nccl.*(?:timeout|unhandled|error|watchdog)|processgroupnccl|collective.*timed out",
    re.IGNORECASE,
)
_NAN_RE = re.compile(
    r"(?:loss|grad(?:_norm)?)\s*[=:]\s*(?:nan|inf|-inf)\b|detected nan|non-finite loss",
    re.IGNORECASE,
)


class WrapRunOptions(BaseModel):
    """Configuration options for `run_wrapped_command` / `reishi wrap`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str | None = None
    hypothesis: str = "Wrapped training command via reishi wrap."
    axis: ExperimentAxis = ExperimentAxis.ARCHITECTURE
    experiment_short_code: str | None = None
    run_id: str | None = None
    tier: RunTier = RunTier.T1_PROXY
    eval_suite_id: str | None = None
    hardware_sku: str | None = None
    n_active_params: int = Field(default=1, ge=1)
    n_total_params: int = Field(default=1, ge=1)
    target_tokens: int = Field(default=1, ge=1)
    cwd: Path | None = None
    echo_output: bool = True
    poll_interval_sec: float = Field(default=0.5, gt=0.0)
    flush_interval_sec: float = Field(default=5.0, gt=0.0)
    prune_grace_sec: float = Field(default=5.0, ge=0.0)
    store_log_artifact: bool = True
    probe_gpu: bool = True


class WrapRunReport(BaseModel):
    """Structured execution & telemetry receipt returned by `run_wrapped_command`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    experiment_short_code: str
    run_id: str
    command: list[str]
    exit_code: int
    status: str
    exit_classification: str
    wallclock_sec: float
    step_metrics_written: int
    eval_results_written: int
    resource_profiles_written: int
    loss_anomalies_written: int
    incidents_created_or_linked: int
    pruned_by_steering: bool
    steering_acks: list[str]
    log_artifact_key: str | None = None
    warnings: list[str] = Field(default_factory=list)


def _validate_run_id(run_id: str) -> str:
    cleaned = run_id.strip()
    if not cleaned:
        raise ValueError("run_id must be a non-empty string.")
    if cleaned in {".", ".."} or any(sep in cleaned for sep in ("/", "\\", "=", "\x00")):
        raise ValueError(f"Unsafe run_id for filesystem/Parquet partitions: {run_id!r}")
    return cleaned


def _probe_git_head(cwd: Path) -> str:
    git_exe = shutil.which("git")
    if not git_exe:
        return _ZERO_SHA
    try:
        proc = subprocess.run(
            [git_exe, "-C", str(cwd), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return _ZERO_SHA
    sha = proc.stdout.strip()
    if proc.returncode == 0 and sha:
        return sha
    return _ZERO_SHA


def _probe_torch_and_cuda() -> tuple[str | None, str | None]:
    """Lazily inspect optional PyTorch/CUDA versions without top-level heavy imports."""
    try:
        torch_mod = importlib.import_module("torch")
    except Exception:
        return None, None
    torch_ver = getattr(torch_mod, "__version__", None)
    torch_version = str(torch_ver) if torch_ver is not None else None
    cuda_ver_obj = getattr(getattr(torch_mod, "version", None), "cuda", None)
    cuda_version = str(cuda_ver_obj) if cuda_ver_obj else None
    return torch_version, cuda_version


def _probe_nvidia_gpu_names() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _compute_env_fingerprint_hash(
    *,
    hardware_sku: str,
    gpu_count: int,
    os_name: str,
    arch: str,
    python_version: str,
    framework_version: str,
    driver_or_runtime_version: str,
) -> str:
    payload = canonical_json(
        {
            "hardware_sku": hardware_sku,
            "gpu_count": gpu_count,
            "os": os_name,
            "arch": arch,
            "python_version": python_version,
            "framework_version": framework_version,
            "driver_or_runtime_version": driver_or_runtime_version,
        }
    )
    return compute_sha256_hex(payload)


def detect_runtime_environment(cwd: Path, *, fallback_sku: str) -> dict[str, Any]:
    """Safely probe git SHA, Python/optional torch+CUDA versions, GPU SKU, and fingerprint hash."""
    resolved_cwd = cwd.expanduser().resolve()
    git_sha = _probe_git_head(resolved_cwd)
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    os_name = platform.system()
    arch = platform.machine()
    torch_version, cuda_version = _probe_torch_and_cuda()

    gpu_names = _probe_nvidia_gpu_names()
    if gpu_names:
        gpu_count = len(gpu_names)
        primary_name = gpu_names[0]
        hardware_sku = f"{gpu_count}x{primary_name}" if gpu_count > 1 else primary_name
        accelerator_family = AcceleratorFamily.NVIDIA_GPU
    else:
        gpu_count = 1
        cleaned_fallback = fallback_sku.strip()
        hardware_sku = cleaned_fallback if cleaned_fallback else "cpu"
        accelerator_family = (
            AcceleratorFamily.CPU
            if hardware_sku.lower() == "cpu"
            else AcceleratorFamily.NVIDIA_GPU
        )

    if torch_version is not None:
        framework_version = f"torch-{torch_version}"
        framework_backend = (
            FrameworkBackend.PYTORCH_CUDA
            if (cuda_version is not None or gpu_names)
            else FrameworkBackend.PYTORCH_CPU
        )
    else:
        framework_version = f"python-{python_version}"
        framework_backend = FrameworkBackend.PYTORCH_CPU

    driver_or_runtime_version = (
        f"cuda-{cuda_version}" if cuda_version else f"python-{python_version}"
    )

    fingerprint_hash = _compute_env_fingerprint_hash(
        hardware_sku=hardware_sku,
        gpu_count=gpu_count,
        os_name=os_name,
        arch=arch,
        python_version=python_version,
        framework_version=framework_version,
        driver_or_runtime_version=driver_or_runtime_version,
    )

    return {
        "git_sha": git_sha,
        "python_version": python_version,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "framework_version": framework_version,
        "driver_or_runtime_version": driver_or_runtime_version,
        "hardware_sku": hardware_sku,
        "gpu_count": gpu_count,
        "accelerator_family": accelerator_family.value,
        "framework_backend": framework_backend.value,
        "interconnect": "local",
        "os": os_name,
        "arch": arch,
        "fingerprint_hash": fingerprint_hash,
    }


def _classify_crash_log(
    log_tail: str,
) -> tuple[ExitClassification, IncidentCategory, IncidentSeverity, str]:
    if _OOM_RE.search(log_tail):
        return (
            ExitClassification.OOM,
            IncidentCategory.OOM_MEMORY,
            "high",
            "CUDAOutOfMemoryError",
        )
    if _NCCL_RE.search(log_tail):
        return (
            ExitClassification.NCCL_DEADLOCK,
            IncidentCategory.DISTRIBUTED_NCCL,
            "critical",
            "NCCLRuntimeError",
        )
    if _NAN_RE.search(log_tail):
        return (
            ExitClassification.NAN_DIVERGENCE,
            IncidentCategory.NUMERICAL_INSTABILITY,
            "high",
            "NaNDivergenceError",
        )
    return (
        ExitClassification.CODE_ERROR,
        IncidentCategory.RUNTIME_CRASH,
        "high",
        "SubprocessExitError",
    )


def _last_nonempty_line(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _terminate_wrapped_process(
    proc: subprocess.Popen[str],
    *,
    pgid: int | None,
    grace_sec: float,
) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(OSError):
        proc.terminate()
    if grace_sec > 0.0:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=grace_sec)
    if proc.poll() is None:
        kill_process_tree(proc.pid, pgid=pgid, grace_sec=min(max(grace_sec, 0.2), 2.0))


def run_wrapped_command(
    cfg: ReishiConfig,
    command: Sequence[str],
    *,
    options: WrapRunOptions | None = None,
    base_dir: Path | None = None,
    db: DatabaseManager | None = None,
) -> WrapRunReport:
    """Launch, monitor, steer, and auto-ingest a training command with zero code changes."""
    cmd_list = [str(part) for part in command]
    if not cmd_list or not cmd_list[0].strip():
        raise ValueError("command must be a non-empty sequence of arguments.")

    opts = options if options is not None else WrapRunOptions()
    if opts.cwd is not None:
        work_cwd = opts.cwd.expanduser().resolve()
    elif base_dir is not None:
        work_cwd = base_dir.expanduser().resolve()
    else:
        work_cwd = Path.cwd().resolve()

    run_id = (
        _validate_run_id(opts.run_id)
        if opts.run_id is not None
        else f"wrap-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"
    )

    owns_db = db is None
    db_mgr = (
        db
        if db is not None
        else DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=base_dir)
    )

    try:
        if owns_db and cfg.profile.mode == StorageMode.LOCAL:
            db_mgr.create_schema()

        archive = ArchiveRepository(db_mgr)
        incidents = IncidentRepository(db_mgr)

        default_fallback_sku = (
            (opts.hardware_sku or "").strip()
            or cfg.auto_ingest.default_hardware_sku.strip()
            or cfg.runner.bare_metal_torchrun.hardware_sku.strip()
            or "cpu"
        )
        env_info = detect_runtime_environment(work_cwd, fallback_sku=default_fallback_sku)
        detected_sku = (
            opts.hardware_sku.strip()
            if opts.hardware_sku is not None and opts.hardware_sku.strip()
            else str(env_info["hardware_sku"])
        )
        gpu_count = max(1, int(env_info["gpu_count"]))
        fp_hash = (
            str(env_info["fingerprint_hash"])
            if detected_sku == str(env_info["hardware_sku"])
            else _compute_env_fingerprint_hash(
                hardware_sku=detected_sku,
                gpu_count=gpu_count,
                os_name=str(env_info["os"]),
                arch=str(env_info["arch"]),
                python_version=str(env_info["python_version"]),
                framework_version=str(env_info["framework_version"]),
                driver_or_runtime_version=str(env_info["driver_or_runtime_version"]),
            )
        )
        git_sha = str(env_info["git_sha"])

        # Prerequisite DatasetSnapshot and EnvFingerprint (FK order: snapshot first)
        archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id=_DATASET_SNAPSHOT_ID,
                name="Wrapped Training Default Snapshot",
                tokenizer_id="wrap_default",
                tokenizer_hash=compute_sha256_hex("wrap_default_tokenizer"),
                total_tokens=max(1, opts.target_tokens),
                mixture_spec={"wrapped": 1.0},
            )
        )
        archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash=fp_hash,
                hardware_sku=detected_sku,
                gpu_count=gpu_count,
                interconnect=str(env_info["interconnect"]),
                container_digest=f"host:{env_info['os']}-{env_info['arch']}",
                framework_version=str(env_info["framework_version"]),
                driver_or_runtime_version=str(env_info["driver_or_runtime_version"]),
                dataset_snapshot_id=_DATASET_SNAPSHOT_ID,
                tokenizer_hash=compute_sha256_hex("wrap_default_tokenizer"),
                eval_harness_sha=compute_sha256_hex("reishi_wrap"),
                dataloader_seed=0,
                accelerator_family=AcceleratorFamily(str(env_info["accelerator_family"])),
                framework_backend=FrameworkBackend(str(env_info["framework_backend"])),
            )
        )

        # Resolve existing Experiment by short_code or create a new one
        exp = None
        requested_short_code = (
            opts.experiment_short_code.strip()
            if opts.experiment_short_code is not None and opts.experiment_short_code.strip()
            else None
        )
        if requested_short_code is not None:
            exp = archive.get_experiment(requested_short_code)
        if exp is None:
            default_title = f"wrap: {' '.join(cmd_list[:3])}"
            exp_title = opts.title.strip() if opts.title and opts.title.strip() else default_title
            exp_hypothesis = opts.hypothesis.strip() or "Wrapped training command via reishi wrap."
            exp, _prior_art = archive.create_experiment(
                ExperimentCreate(
                    title=exp_title,
                    axis=opts.axis,
                    hypothesis=exp_hypothesis,
                    minimal_diff_summary=f"Wrapped command: {' '.join(cmd_list)}",
                    base_git_sha=git_sha,
                    config_json={"command": list(cmd_list), "cwd": str(work_cwd)},
                    short_code=requested_short_code,
                    source_origin="human",
                    created_by="reishi_wrap",
                )
            )

        now = datetime.now(UTC)
        node_id = socket.gethostname() or "local"
        n_active = max(1, opts.n_active_params)
        n_total = max(n_active, opts.n_total_params)

        archive.create_run(
            RunCreate(
                run_id=run_id,
                experiment_id=exp.experiment_id,
                fingerprint_hash=fp_hash,
                dataset_snapshot_id=_DATASET_SNAPSHOT_ID,
                runner_adapter="reishi_wrap",
                hardware_sku=detected_sku,
                tier=opts.tier,
                node_id=node_id,
                n_active_params=n_active,
                n_total_params=n_total,
                target_tokens=max(1, opts.target_tokens),
                status=RunStatus.RUNNING,
            )
        )
        with db_mgr.session() as sess:
            run_row = sess.get(Run, run_id)
            if run_row is not None:
                run_row.started_at = now
                run_row.heartbeat_at = now

        control_root = resolve_path(cfg.telemetry_sync.spool_dir, base_dir).parent / "control"
        channel = FileSteeringChannel(
            control_root,
            run_id,
            signal_name=cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
        )
        channel.commands_dir.mkdir(parents=True, exist_ok=True)

        child_env = os.environ.copy()
        child_env["REISHI_RUN_ID"] = run_id
        child_env["REISHI_EXPERIMENT_ID"] = exp.experiment_id
        child_env["REISHI_CONTROL_DIR"] = str(control_root)

        popen_kwargs: dict[str, Any] = {
            "cwd": str(work_cwd),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": child_env,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        started_mono = time.monotonic()
        proc: subprocess.Popen[str] = subprocess.Popen(cmd_list, **popen_kwargs)

        pgid: int | None = None
        if os.name != "nt":
            with contextlib.suppress(OSError):
                pgid = os.getpgid(proc.pid)

        with db_mgr.session() as sess:
            run_row = sess.get(Run, run_id)
            if run_row is not None:
                run_row.worker_pgid = pgid if pgid is not None else proc.pid

        captured_lines: list[str] = []
        lines_lock = threading.Lock()
        state_lock = threading.Lock()
        stop_event = threading.Event()

        pruned_by_steering = False
        steering_acks: list[str] = []
        warnings: list[str] = []
        monitor_profiles_written = 0
        latest_step = 0

        def _monitor_loop() -> None:
            nonlocal pruned_by_steering, monitor_profiles_written
            profiler: ResourceProfiler | None = None
            pq_writer: ParquetTelemetryWriter | None = None
            flusher: TelemetrySpoolFlusher | None = None
            buffered_profiles = 0
            sample_idx = 0
            last_profile_mono = 0.0
            last_flush_mono = time.monotonic()
            profile_interval_sec = max(opts.poll_interval_sec, min(opts.flush_interval_sec, 1.0))

            if opts.probe_gpu:
                try:
                    profiler = ResourceProfiler(
                        run_id=run_id,
                        node_id=node_id,
                        hardware_sku=detected_sku,
                        rank=0,
                        gpu_index=0,
                    )
                    pq_writer = ParquetTelemetryWriter.from_config(cfg, base_dir=base_dir)
                    flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=base_dir)
                except Exception as exc:
                    with state_lock:
                        warnings.append(f"ResourceProfiler disabled: {exc}")
                    profiler = None

            try:
                while not stop_event.is_set():
                    tick_mono = time.monotonic()
                    elapsed_sec = max(tick_mono - started_mono, 0.0)
                    gpu_hours = (elapsed_sec / 3600.0) * float(gpu_count)
                    tick_now = datetime.now(UTC)

                    # 1. Heartbeat & live wallclock GPU-hours
                    try:
                        with db_mgr.session() as sess:
                            row = sess.get(Run, run_id)
                            if row is not None and row.status == RunStatus.RUNNING.value:
                                row.heartbeat_at = tick_now
                                row.wallclock_gpu_hours = max(row.wallclock_gpu_hours, gpu_hours)
                    except Exception as exc:
                        with state_lock:
                            warnings.append(f"Heartbeat update warning: {exc}")

                    # 2. Poll FileSteeringChannel
                    try:
                        commands = channel.poll_commands()
                    except Exception as exc:
                        commands = []
                        with state_lock:
                            warnings.append(f"Steering poll warning: {exc}")

                    prune_requested = False
                    for cmd in commands:
                        with state_lock:
                            cur_step = latest_step
                        if cmd.action == SteerActionKind.PRUNE:
                            with state_lock:
                                pruned_by_steering = True
                                steering_acks.append(cmd.command_id)
                            channel.write_ack(
                                SteerAck(
                                    command_id=cmd.command_id,
                                    run_id=run_id,
                                    action=cmd.action,
                                    accepted=True,
                                    step=cur_step,
                                    detail="Terminated wrapped subprocess via PRUNE steering command.",
                                )
                            )
                            with contextlib.suppress(Exception):
                                archive.record_journal_entry(
                                    JournalEntryCreate(
                                        session_id=f"reishi-wrap:{run_id}",
                                        agent_role="orchestrator",
                                        action_type="run_steered",
                                        summary=(
                                            f"Pruned wrapped run '{run_id}' via "
                                            f"FileSteeringChannel PRUNE (command_id={cmd.command_id})."
                                        ),
                                        rationale=str(
                                            cmd.payload.get("reason")
                                            or "In-flight PRUNE command received by reishi wrap."
                                        ),
                                        related_experiment_ids=[exp.experiment_id],
                                        related_run_ids=[run_id],
                                    )
                                )
                            _terminate_wrapped_process(
                                proc, pgid=pgid, grace_sec=opts.prune_grace_sec
                            )
                            prune_requested = True
                            break
                        else:
                            channel.write_ack(
                                SteerAck(
                                    command_id=cmd.command_id,
                                    run_id=run_id,
                                    action=cmd.action,
                                    accepted=True,
                                    step=cur_step,
                                    detail=f"acknowledged ({cmd.action.value})",
                                )
                            )
                            with state_lock:
                                steering_acks.append(cmd.command_id)
                            with contextlib.suppress(Exception):
                                archive.record_journal_entry(
                                    JournalEntryCreate(
                                        session_id=f"reishi-wrap:{run_id}",
                                        agent_role="orchestrator",
                                        action_type="run_steered",
                                        summary=(
                                            f"Acknowledged steering command '{cmd.action.value}' "
                                            f"for wrapped run '{run_id}' (command_id={cmd.command_id})."
                                        ),
                                        rationale="Recorded by reishi wrap monitor loop.",
                                        related_experiment_ids=[exp.experiment_id],
                                        related_run_ids=[run_id],
                                    )
                                )

                    if prune_requested or proc.poll() is not None:
                        break

                    # 3. Periodic ResourceProfiler sampling
                    if (
                        profiler is not None
                        and pq_writer is not None
                        and (last_profile_mono == 0.0 or (tick_mono - last_profile_mono) >= profile_interval_sec)
                    ):
                        try:
                            with state_lock:
                                cur_step = latest_step
                            prof_step = cur_step if cur_step > 0 else sample_idx
                            sample_idx += 1
                            sample = profiler.sample(step=prof_step, probe_gpu=True)
                            pq_writer.write_row("resource_profiles", sample.to_telemetry_row())
                            buffered_profiles += 1
                            monitor_profiles_written += 1
                            last_profile_mono = tick_mono
                        except Exception as exc:
                            with state_lock:
                                warnings.append(f"ResourceProfiler sample skipped: {exc}")

                    if (
                        buffered_profiles > 0
                        and pq_writer is not None
                        and flusher is not None
                        and (tick_mono - last_flush_mono) >= opts.flush_interval_sec
                    ):
                        try:
                            pq_writer.flush()
                            flusher.flush_once()
                            buffered_profiles = 0
                            last_flush_mono = tick_mono
                        except Exception as exc:
                            with state_lock:
                                warnings.append(f"ResourceProfiler flush warning: {exc}")

                    if stop_event.wait(timeout=opts.poll_interval_sec):
                        break
            finally:
                if buffered_profiles > 0 and pq_writer is not None and flusher is not None:
                    with contextlib.suppress(Exception):
                        pq_writer.flush()
                        flusher.flush_once()
                if profiler is not None:
                    profiler.close()

        monitor_thread = threading.Thread(
            target=_monitor_loop,
            name=f"reishi-wrap-monitor-{run_id[:24]}",
            daemon=True,
        )
        monitor_thread.start()

        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    with lines_lock:
                        captured_lines.append(line)
                    m_step = _STEP_LINE_RE.search(line)
                    if m_step is not None:
                        step_num = int(m_step.group(1))
                        with state_lock:
                            if step_num > latest_step:
                                latest_step = step_num
                    if opts.echo_output:
                        sys.stdout.write(line)
                        sys.stdout.flush()
            exit_code = proc.wait()
        except KeyboardInterrupt:
            _terminate_wrapped_process(proc, pgid=pgid, grace_sec=opts.prune_grace_sec)
            stop_event.set()
            monitor_thread.join(timeout=max(opts.prune_grace_sec + 2.0, 5.0))
            interrupted_at = datetime.now(UTC)
            elapsed_int = max(time.monotonic() - started_mono, 0.0)
            archive.update_run(
                run_id,
                RunSummaryUpdate(
                    status=RunStatus.CANCELLED,
                    exit_classification=ExitClassification.USER_CANCELLED,
                    exit_reason="Interrupted by user (KeyboardInterrupt).",
                    ended_at=interrupted_at,
                    wallclock_gpu_hours=(elapsed_int / 3600.0) * float(gpu_count),
                ),
            )
            with db_mgr.session() as sess:
                row = sess.get(Run, run_id)
                if row is not None:
                    row.heartbeat_at = interrupted_at
            raise
        finally:
            stop_event.set()
            monitor_thread.join(timeout=max(opts.prune_grace_sec + 5.0, 10.0))

        wallclock_sec = max(time.monotonic() - started_mono, 0.0)
        wallclock_gpu_hours = (wallclock_sec / 3600.0) * float(gpu_count)
        ended_at = datetime.now(UTC)

        with lines_lock:
            full_log = "".join(captured_lines)

        step_metrics_written = 0
        eval_results_written = 0
        ingest_resource_profiles = 0
        loss_anomalies_written = 0
        incidents_created_or_linked = 0

        if full_log.strip():
            ingester = UniversalAutoIngester(cfg, base_dir=base_dir, db=db_mgr)
            try:
                ingest_report = ingester.ingest_artifacts(
                    [
                        IngestArtifactInput(
                            filename=f"{run_id}.log",
                            content=full_log,
                            format="log",
                        )
                    ],
                    run_id=run_id,
                    experiment_short_code=exp.short_code,
                    eval_suite_id=opts.eval_suite_id,
                    axis=opts.axis,
                    auto_create_incidents=True,
                )
            finally:
                ingester.close()

            step_metrics_written = ingest_report.step_metrics_written
            eval_results_written = ingest_report.eval_results_written
            ingest_resource_profiles = ingest_report.resource_profiles_written
            loss_anomalies_written = ingest_report.loss_anomalies_written
            incidents_created_or_linked = ingest_report.incidents_created_or_linked
            warnings.extend(ingest_report.warnings)

        # Authoritative final RunStatus / ExitClassification / Incident fallback
        final_status: RunStatus
        final_exit_cls: ExitClassification
        final_exit_reason: str

        if pruned_by_steering:
            final_status = RunStatus.PRUNED
            final_exit_cls = ExitClassification.PRUNED_BELOW_FRONTIER
            final_exit_reason = "Terminated via FileSteeringChannel PRUNE command."
        elif exit_code == 0:
            final_status = RunStatus.COMPLETED
            final_exit_cls = ExitClassification.CLEAN
            final_exit_reason = "Wrapped command exited with code 0."
        else:
            log_tail = full_log[-8000:] if full_log else ""
            final_status = RunStatus.FAILED
            final_exit_cls, inc_category, inc_severity, err_type = _classify_crash_log(log_tail)
            last_line = _last_nonempty_line(log_tail)
            if last_line:
                final_exit_reason = (
                    f"Wrapped command exited with code {exit_code} ({final_exit_cls.value}): "
                    f"{last_line[:240]}"
                )
            else:
                final_exit_reason = (
                    f"Wrapped command exited with code {exit_code} ({final_exit_cls.value})."
                )

            if incidents_created_or_linked == 0:
                err_msg = last_line or final_exit_reason
                evt, matched_inc = incidents.log_error_event(
                    ErrorEventCreate(
                        phase="training",
                        error_type=err_type,
                        error_message=err_msg[:2000],
                        stack_trace=log_tail if log_tail.strip() else None,
                        run_id=run_id,
                        experiment_id=exp.experiment_id,
                        hardware_sku=detected_sku,
                        git_sha=git_sha,
                        context_metrics_json={"exit_code": exit_code},
                        auto_link_incident=True,
                    )
                )
                if matched_inc is None:
                    created_inc = incidents.upsert_incident(
                        IncidentUpsert(
                            title=f"[{err_type}] Wrapped command failed in {run_id}",
                            category=inc_category,
                            symptoms_summary=err_msg[:600],
                            severity=inc_severity,
                            status=IncidentStatus.OPEN,
                            exception_type=err_type,
                            error_signature_regex=re.escape(err_type),
                            hardware_skus=[detected_sku],
                            affected_components=["training", opts.axis.value],
                            first_seen_git_sha=git_sha,
                            investigation_notes=(
                                f"Auto-captured from reishi wrap (exit_code={exit_code})."
                            ),
                            discovered_by="reishi_wrap",
                        )
                    )
                    with db_mgr.session() as sess:
                        ev_row = sess.get(ErrorEvent, evt.event_id)
                        if ev_row is not None and ev_row.incident_id is None:
                            ev_row.incident_id = created_inc.incident_id
                incidents_created_or_linked += 1

        existing_run = archive.get_run(run_id)
        effective_gpu_hours = (
            max(float(existing_run.wallclock_gpu_hours), wallclock_gpu_hours)
            if existing_run is not None
            else wallclock_gpu_hours
        )
        archive.update_run(
            run_id,
            RunSummaryUpdate(
                status=final_status,
                exit_classification=final_exit_cls,
                exit_reason=final_exit_reason,
                ended_at=ended_at,
                wallclock_gpu_hours=effective_gpu_hours,
            ),
        )
        with db_mgr.session() as sess:
            row = sess.get(Run, run_id)
            if row is not None:
                row.heartbeat_at = ended_at

        log_artifact_key: str | None = None
        if opts.store_log_artifact and full_log:
            try:
                store = create_artifact_store(cfg, base_dir=base_dir)
                rec = store.put_bytes(
                    f"runs/{run_id}/wrap.log",
                    full_log.encode("utf-8"),
                    retention_policy=RetentionPolicy.EPHEMERAL,
                    run_id=run_id,
                    kind="log",
                    metadata={
                        "command": list(cmd_list),
                        "exit_code": exit_code,
                        "status": final_status.value,
                    },
                )
                log_artifact_key = rec.key
            except Exception as exc:
                warnings.append(f"Failed to store wrap.log artifact: {exc}")

        return WrapRunReport(
            experiment_id=exp.experiment_id,
            experiment_short_code=exp.short_code,
            run_id=run_id,
            command=list(cmd_list),
            exit_code=exit_code,
            status=final_status.value,
            exit_classification=final_exit_cls.value,
            wallclock_sec=round(wallclock_sec, 4),
            step_metrics_written=step_metrics_written,
            eval_results_written=eval_results_written,
            resource_profiles_written=monitor_profiles_written + ingest_resource_profiles,
            loss_anomalies_written=loss_anomalies_written,
            incidents_created_or_linked=incidents_created_or_linked,
            pruned_by_steering=pruned_by_steering,
            steering_acks=list(steering_acks),
            log_artifact_key=log_artifact_key,
            warnings=list(warnings),
        )
    finally:
        if owns_db:
            db_mgr.dispose()


__all__ = [
    "WrapRunOptions",
    "WrapRunReport",
    "detect_runtime_environment",
    "run_wrapped_command",
]
