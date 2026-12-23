"""Strictly typed data contracts and the pluggable `RunnerAdapter` protocol."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.enums import (
    CodeZone,
    ExecutionLane,
    ExitClassification,
    RunStatus,
    RunTier,
    SchedulePhase,
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClusterCapacity(_StrictModel):
    """Live inventory and headroom snapshot returned by a `RunnerAdapter`."""

    adapter_name: str
    hardware_sku: str
    total_gpus: int = Field(ge=0)
    free_gpus: int = Field(ge=0)
    allocated_gpus: list[int] = Field(default_factory=list)
    free_disk_gb: float = Field(ge=0.0)
    active_run_ids: list[str] = Field(default_factory=list)
    health_status: Literal["healthy", "degraded", "draining", "offline"] = "healthy"


class RunSpec(_StrictModel):
    """Immutable launch specification passed to pre-flight and `RunnerAdapter.submit`."""

    run_id: str
    experiment_id: str
    command: list[str] = Field(min_length=1)
    working_dir: Path
    tier: RunTier
    execution_lane: ExecutionLane = ExecutionLane.EXPLORATORY
    schedule_phase: SchedulePhase = SchedulePhase.DECAYED
    gpu_count: int = Field(default=0, ge=0)
    max_gpu_hours: float | None = Field(default=None, gt=0.0)
    env: dict[str, str] = Field(default_factory=dict)
    changed_paths: list[str] = Field(default_factory=list)
    idempotency_key: str | None = None


class PreflightCheckResult(_StrictModel):
    """Outcome of a single check inside the Pre-Flight Verification Gate."""

    name: str
    passed: bool
    detail: str
    elapsed_ms: float = Field(ge=0.0)
    skipped: bool = False


class PreflightReport(_StrictModel):
    """Aggregate report produced by `run_preflight_gate`."""

    passed: bool
    code_zone: CodeZone
    blocked_paths: list[str] = Field(default_factory=list)
    exit_classification: ExitClassification | None = None
    checks: list[PreflightCheckResult] = Field(default_factory=list)
    total_elapsed_ms: float = Field(ge=0.0)


class RunHandle(_StrictModel):
    """Handle returned after a run is accepted and launched by a `RunnerAdapter`."""

    run_id: str
    adapter_name: str
    pid: int | None = None
    pgid: int | None = None
    allocated_gpu_indices: list[int] = Field(default_factory=list)
    worktree_path: Path
    control_dir: Path
    started_at: datetime


class SteerAction(_StrictModel):
    """In-flight control command sent to a running job via cross-OS IPC."""

    action: Literal["prune", "extend_tokens", "fork_wsd_cooldown", "apply_weight_nudge"]
    payload: dict[str, Any] = Field(default_factory=dict)


class SteerResult(_StrictModel):
    """Acknowledgement returned by `RunnerAdapter.steer`."""

    run_id: str
    accepted: bool
    detail: str
    command_path: str | None = None


class RunStatusSnapshot(_StrictModel):
    """Point-in-time lifecycle and exit classification snapshot for a managed run."""

    run_id: str
    status: RunStatus
    pid: int | None = None
    returncode: int | None = None
    exit_classification: ExitClassification | None = None
    elapsed_sec: float = Field(ge=0.0)


class ReapReport(_StrictModel):
    """Outcome of a forced process-tree termination and cleanup operation."""

    run_id: str
    reaped: bool
    killed_pids: list[int] = Field(default_factory=list)
    reason: str
    vram_reclaimed: bool | None = None
    diagnostics_uri: str | None = None


class RunnerAdapter(Protocol):
    """Pluggable compute backend contract (`docs/RUNNER_SPEC.md` Section 1)."""

    name: str

    def cluster_capacity(self) -> ClusterCapacity:
        """Return live GPU inventory, free GPUs, free disk GB, active runs, and health."""
        ...

    def prepare_worktree(
        self, experiment_id: str, base_sha: str, patch_uri: str | None = None
    ) -> Path:
        """Create an isolated git worktree/checkout with immutable provenance."""
        ...

    def run_preflight(self, spec: RunSpec, timeout_sec: int = 60) -> PreflightReport:
        """Execute mandatory pre-flight gate and protected-path checks."""
        ...

    def submit(self, spec: RunSpec) -> RunHandle:
        """Idempotently launch a job and return its live `RunHandle`."""
        ...

    def steer(self, run_id: str, action: SteerAction) -> SteerResult:
        """Send an in-flight control command to a managed run."""
        ...

    def status(self, run_id: str) -> RunStatusSnapshot:
        """Query current lifecycle state, exit code, and classification."""
        ...

    def force_reap(self, run_id: str, reason: str) -> ReapReport:
        """Terminate a hung or cancelled run's process tree and release resources."""
        ...
