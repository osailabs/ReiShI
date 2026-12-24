"""Hard multi-level budget enforcer, deadlock detector, and cross-OS process-tree reaper."""

from __future__ import annotations

import contextlib
import os
import signal
from datetime import UTC, datetime, timedelta

import psutil
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import RunStatus
from reishi.storage.database import DatabaseManager
from reishi.storage.models import BudgetPolicy, Run


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class BudgetCheckResult(BaseModel):
    """Decision packet returned by `BudgetEnforcer.check_launch`."""

    model_config = ConfigDict(extra="forbid")

    allowed: bool
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    daily_gpu_hours_used: float = Field(default=0.0, ge=0.0)
    weekly_gpu_hours_used: float = Field(default=0.0, ge=0.0)
    active_parallel_arms: int = Field(default=0, ge=0)


class LookaheadBudgetResult(BaseModel):
    """Worst-case lookahead affordability check before starting a recursive step."""

    model_config = ConfigDict(extra="forbid")

    affordable: bool
    worst_case_gpu_hours: float = Field(ge=0.0)
    worst_case_api_cost_usd: float = Field(ge=0.0)
    daily_api_cost_used_usd: float = Field(ge=0.0)
    max_daily_api_cost_usd: float = Field(ge=0.0)
    gpu_budget_check: BudgetCheckResult
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class _EffectiveBudgetLimits:
    __slots__ = (
        "max_daily_gpu_hours",
        "max_parallel_arms",
        "max_single_run_gpu_hours",
        "max_sweep_gpu_hours",
        "max_weekly_gpu_hours",
        "warn_threshold_frac",
    )

    def __init__(
        self,
        *,
        max_daily_gpu_hours: float,
        max_weekly_gpu_hours: float,
        max_single_run_gpu_hours: float,
        max_sweep_gpu_hours: float,
        max_parallel_arms: int,
        warn_threshold_frac: float,
    ) -> None:
        self.max_daily_gpu_hours = max_daily_gpu_hours
        self.max_weekly_gpu_hours = max_weekly_gpu_hours
        self.max_single_run_gpu_hours = max_single_run_gpu_hours
        self.max_sweep_gpu_hours = max_sweep_gpu_hours
        self.max_parallel_arms = max_parallel_arms
        self.warn_threshold_frac = warn_threshold_frac


class BudgetEnforcer:
    """Enforces hard rolling GPU-hour and concurrency caps against `reishi.runs`."""

    def __init__(self, cfg: ReishiConfig, db: DatabaseManager) -> None:
        self._cfg = cfg
        self._db = db

    def _load_limits(self) -> _EffectiveBudgetLimits:
        with self._db.session() as sess:
            policy = sess.execute(
                sa.select(BudgetPolicy)
                .where(BudgetPolicy.is_active.is_(True))
                .order_by(BudgetPolicy.updated_at.desc())
            ).scalars().first()
            if policy is not None:
                return _EffectiveBudgetLimits(
                    max_daily_gpu_hours=float(policy.max_daily_gpu_hours),
                    max_weekly_gpu_hours=float(policy.max_weekly_gpu_hours),
                    max_single_run_gpu_hours=float(policy.max_single_run_gpu_hrs),
                    max_sweep_gpu_hours=float(policy.max_sweep_gpu_hours),
                    max_parallel_arms=int(policy.max_parallel_arms),
                    warn_threshold_frac=float(policy.warn_threshold_frac),
                )

        b = self._cfg.budget
        return _EffectiveBudgetLimits(
            max_daily_gpu_hours=b.max_daily_gpu_hours,
            max_weekly_gpu_hours=b.max_weekly_gpu_hours,
            max_single_run_gpu_hours=b.max_single_run_gpu_hours,
            max_sweep_gpu_hours=b.max_sweep_gpu_hours,
            max_parallel_arms=b.max_parallel_arms,
            warn_threshold_frac=b.warn_threshold_frac,
        )

    def check_launch(
        self,
        *,
        requested_gpu_hours: float,
        requested_arms: int = 1,
        sweep_gpu_hours_used: float | None = None,
        now: datetime | None = None,
    ) -> BudgetCheckResult:
        """Check whether launching a run/sweep satisfies all active budget envelopes."""
        if requested_gpu_hours < 0.0:
            raise ValueError("requested_gpu_hours must be non-negative.")
        if requested_arms < 0:
            raise ValueError("requested_arms must be non-negative.")
        if sweep_gpu_hours_used is not None and sweep_gpu_hours_used < 0.0:
            raise ValueError("sweep_gpu_hours_used must be non-negative.")

        ref_now = _ensure_utc(now) if now is not None else datetime.now(UTC)
        day_cutoff = ref_now - timedelta(hours=24)
        week_cutoff = ref_now - timedelta(days=7)

        limits = self._load_limits()

        daily_used = 0.0
        weekly_used = 0.0
        active_running = 0

        with self._db.session() as sess:
            rows = sess.execute(
                sa.select(
                    Run.status,
                    Run.wallclock_gpu_hours,
                    Run.started_at,
                    Run.created_at,
                )
            ).all()
            for status, gpu_hours, started_at, created_at in rows:
                if status == RunStatus.RUNNING.value:
                    active_running += 1
                ts_raw = started_at if started_at is not None else created_at
                if ts_raw is None:
                    continue
                ts = _ensure_utc(ts_raw)
                hours = float(gpu_hours or 0.0)
                if ts >= week_cutoff:
                    weekly_used += hours
                if ts >= day_cutoff:
                    daily_used += hours

        reasons: list[str] = []
        warnings: list[str] = []
        warn = limits.warn_threshold_frac

        # 1. Single-run cap
        if requested_gpu_hours > limits.max_single_run_gpu_hours:
            reasons.append(
                f"Single-run cap exceeded: requested {requested_gpu_hours:.2f} GPU-h > "
                f"cap {limits.max_single_run_gpu_hours:.2f} GPU-h."
            )
        elif requested_gpu_hours >= warn * limits.max_single_run_gpu_hours:
            warnings.append(
                f"Single-run request at {requested_gpu_hours / limits.max_single_run_gpu_hours:.0%} "
                "of single-run cap."
            )

        # 2. Rolling 24h daily cap
        daily_projected = daily_used + requested_gpu_hours
        if daily_projected > limits.max_daily_gpu_hours:
            reasons.append(
                f"Daily 24h cap exceeded: {daily_used:.2f} used + {requested_gpu_hours:.2f} requested "
                f"= {daily_projected:.2f} > cap {limits.max_daily_gpu_hours:.2f} GPU-h."
            )
        elif daily_projected >= warn * limits.max_daily_gpu_hours:
            warnings.append(
                f"Daily 24h budget utilization projected at "
                f"{daily_projected / limits.max_daily_gpu_hours:.0%} "
                f"({daily_projected:.2f}/{limits.max_daily_gpu_hours:.2f} GPU-h)."
            )

        # 3. Rolling 7d weekly cap
        weekly_projected = weekly_used + requested_gpu_hours
        if weekly_projected > limits.max_weekly_gpu_hours:
            reasons.append(
                f"Weekly 7d cap exceeded: {weekly_used:.2f} used + {requested_gpu_hours:.2f} requested "
                f"= {weekly_projected:.2f} > cap {limits.max_weekly_gpu_hours:.2f} GPU-h."
            )
        elif weekly_projected >= warn * limits.max_weekly_gpu_hours:
            warnings.append(
                f"Weekly 7d budget utilization projected at "
                f"{weekly_projected / limits.max_weekly_gpu_hours:.0%} "
                f"({weekly_projected:.2f}/{limits.max_weekly_gpu_hours:.2f} GPU-h)."
            )

        # 4. Max parallel arms cap
        arms_projected = active_running + requested_arms
        if arms_projected > limits.max_parallel_arms:
            reasons.append(
                f"Max parallel arms exceeded: {active_running} running + {requested_arms} requested "
                f"= {arms_projected} > cap {limits.max_parallel_arms}."
            )
        elif arms_projected >= warn * limits.max_parallel_arms:
            warnings.append(
                f"Parallel arms utilization projected at "
                f"{arms_projected / limits.max_parallel_arms:.0%} "
                f"({arms_projected}/{limits.max_parallel_arms})."
            )

        # 5. Optional sweep cap
        if sweep_gpu_hours_used is not None:
            sweep_projected = sweep_gpu_hours_used + requested_gpu_hours
            if sweep_projected > limits.max_sweep_gpu_hours:
                reasons.append(
                    f"Sweep cap exceeded: {sweep_gpu_hours_used:.2f} used + "
                    f"{requested_gpu_hours:.2f} requested = {sweep_projected:.2f} > "
                    f"cap {limits.max_sweep_gpu_hours:.2f} GPU-h."
                )
            elif sweep_projected >= warn * limits.max_sweep_gpu_hours:
                warnings.append(
                    f"Sweep budget utilization projected at "
                    f"{sweep_projected / limits.max_sweep_gpu_hours:.0%} "
                    f"({sweep_projected:.2f}/{limits.max_sweep_gpu_hours:.2f} GPU-h)."
                )

        return BudgetCheckResult(
            allowed=not reasons,
            reasons=reasons,
            warnings=warnings,
            daily_gpu_hours_used=daily_used,
            weekly_gpu_hours_used=weekly_used,
            active_parallel_arms=active_running,
        )

    def check_lookahead_affordability(
        self,
        *,
        candidate_gpu_hours: float,
        confirmation_runs: int = 1,
        eval_gpu_hours_per_run: float = 0.0,
        estimated_api_cost_usd: float = 0.0,
        daily_api_cost_used_usd: float = 0.0,
        requested_arms: int = 1,
        now: datetime | None = None,
    ) -> LookaheadBudgetResult:
        """Verify worst-case remaining candidate + confirmation + eval cost before starting a step."""
        if candidate_gpu_hours < 0.0 or eval_gpu_hours_per_run < 0.0:
            raise ValueError("GPU-hour estimates must be non-negative.")
        if confirmation_runs < 0:
            raise ValueError("confirmation_runs must be non-negative.")
        if estimated_api_cost_usd < 0.0 or daily_api_cost_used_usd < 0.0:
            raise ValueError("API USD cost estimates must be non-negative.")

        total_runs = 1 + confirmation_runs
        worst_case_gpu = float(total_runs * (candidate_gpu_hours + eval_gpu_hours_per_run))
        worst_case_api = float(estimated_api_cost_usd)
        gpu_check = self.check_launch(
            requested_gpu_hours=worst_case_gpu,
            requested_arms=requested_arms,
            now=now,
        )

        reasons = list(gpu_check.reasons)
        warnings = list(gpu_check.warnings)
        max_api = float(self._cfg.budget.max_daily_api_cost_usd)
        projected_api = daily_api_cost_used_usd + worst_case_api
        if max_api > 0.0 and projected_api > max_api:
            reasons.append(
                f"Daily API USD cap exceeded: ${daily_api_cost_used_usd:.2f} used + "
                f"${worst_case_api:.2f} projected = ${projected_api:.2f} > cap ${max_api:.2f}."
            )
        elif max_api > 0.0 and projected_api >= self._cfg.budget.warn_threshold_frac * max_api:
            warnings.append(
                f"Daily API USD utilization projected at {projected_api / max_api:.0%} "
                f"(${projected_api:.2f}/${max_api:.2f})."
            )

        return LookaheadBudgetResult(
            affordable=not reasons,
            worst_case_gpu_hours=worst_case_gpu,
            worst_case_api_cost_usd=worst_case_api,
            daily_api_cost_used_usd=daily_api_cost_used_usd,
            max_daily_api_cost_usd=max_api,
            gpu_budget_check=gpu_check,
            reasons=reasons,
            warnings=warnings,
        )


def detect_deadlocked_runs(
    db: DatabaseManager,
    *,
    hang_timeout_sec: int = 300,
    now: datetime | None = None,
) -> list[str]:
    """Identify running jobs with stale heartbeats or expired leases."""
    if hang_timeout_sec < 0:
        raise ValueError("hang_timeout_sec must be non-negative.")

    ref_now = _ensure_utc(now) if now is not None else datetime.now(UTC)
    stale_cutoff = ref_now - timedelta(seconds=hang_timeout_sec)

    deadlocked: list[str] = []
    with db.session() as sess:
        rows = sess.execute(
            sa.select(
                Run.run_id,
                Run.heartbeat_at,
                Run.started_at,
                Run.lease_expires_at,
            ).where(Run.status == RunStatus.RUNNING.value)
        ).all()
        for run_id, heartbeat_at, started_at, lease_expires_at in rows:
            heartbeat_stale = (
                heartbeat_at is not None and _ensure_utc(heartbeat_at) < stale_cutoff
            ) or (
                heartbeat_at is None
                and started_at is not None
                and _ensure_utc(started_at) < stale_cutoff
            )
            lease_expired = lease_expires_at is not None and _ensure_utc(lease_expires_at) < ref_now
            if heartbeat_stale or lease_expired:
                deadlocked.append(str(run_id))

    deadlocked.sort()
    return deadlocked


def kill_process_tree(
    pid: int,
    *,
    pgid: int | None = None,
    grace_sec: float = 2.0,
) -> list[int]:
    """Terminate a process and all descendants cleanly across Linux, macOS, and Windows."""
    procs_by_pid: dict[int, psutil.Process] = {}
    try:
        root = psutil.Process(pid)
        procs_by_pid[root.pid] = root
        try:
            for child in root.children(recursive=True):
                procs_by_pid[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    targeted_pids: set[int] = set(procs_by_pid.keys())
    wait_timeout = max(grace_sec, 0.0)
    is_posix = os.name != "nt"

    # Phase 1: Graceful termination (SIGTERM / process group on POSIX)
    if is_posix and pgid is not None and pgid > 0:
        try:
            os.killpg(pgid, signal.SIGTERM)
            targeted_pids.add(pid)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    for proc in list(procs_by_pid.values()):
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.terminate()

    # Phase 2: Wait for clean exit
    procs_list = list(procs_by_pid.values())
    _, alive = psutil.wait_procs(procs_list, timeout=wait_timeout) if procs_list else ([], [])

    # Phase 3: Force-kill survivors (SIGKILL on POSIX, proc.kill() everywhere)
    sigkill = getattr(signal, "SIGKILL", None)
    if is_posix and pgid is not None and pgid > 0 and sigkill is not None and alive:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, sigkill)

    for proc in alive:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc.kill()

    if alive:
        psutil.wait_procs(alive, timeout=max(wait_timeout, 1.0))

    return sorted(targeted_pids)
