"""Executable BO/ASHA hyperparameter sweep coordinator with atomic state & steering IPC."""

from __future__ import annotations

import math
import secrets
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import RunStatus, RunTier
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.orchestrator.budget_and_reaper import BudgetEnforcer
from reishi.orchestrator.surrogate import ArchiveSurrogatePrior
from reishi.orchestrator.sweeps import (
    ArmStatus,
    AsyncSuccessiveHalvingScheduler,
    OptLrSweepController,
    SearchDimension,
    compute_lr_basin_width_log10,
)
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import ArchiveRepository, JournalEntryCreate, RunCreate
from reishi.storage.database import DatabaseManager
from reishi.storage.models import DatasetSnapshot, EnvFingerprint, Run
from reishi.storage.telemetry_query import DuckDBTelemetryReader

SweepStatus = Literal["active", "completed", "cancelled"]


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SweepArmRecord(_StrictFrozenModel):
    """Persisted state of an individual hyperparameter arm inside an executable sweep."""

    arm_id: str = Field(min_length=1)
    run_id: str | None = None
    config: dict[str, float]
    predicted_m_flop: float | None = None
    expected_improvement: float | None = None
    rung_index: int = Field(default=0, ge=0)
    resource_spent: float = Field(default=0.0, ge=0.0)
    latest_loss: float | None = None
    status: ArmStatus = "pending"
    pruned_at: datetime | None = None


class SweepState(_StrictFrozenModel):
    """Durable, atomically persisted state of an ASHA / BO hyperparameter sweep."""

    sweep_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    tier: str = Field(min_length=1)
    status: SweepStatus = "active"
    dimensions: list[SearchDimension]
    rungs: list[float]
    reduction_factor: int = Field(default=3, ge=2)
    budget_cap_gpu_hours: float = Field(gt=0.0)
    arms: list[SweepArmRecord]
    best_arm_id: str | None = None
    best_loss: float | None = None
    best_config: dict[str, float] = Field(default_factory=dict)
    lr_basin_width_log10: float = Field(default=0.0, ge=0.0)
    created_at: datetime
    updated_at: datetime


class SweepAdvanceReport(_StrictFrozenModel):
    """Outcome summary emitted after a single `SweepCoordinator.advance_sweep` pass."""

    sweep_id: str
    status: SweepStatus
    decisions: dict[str, str]
    newly_pruned_arms: list[str]
    newly_promoted_arms: list[str]
    completed_arms: list[str]
    steering_commands_sent: list[str]
    best_arm_id: str | None = None
    best_loss: float | None = None
    lr_basin_width_log10: float = Field(default=0.0, ge=0.0)


def _validate_sweep_id(sweep_id: str) -> str:
    cleaned = sweep_id.strip()
    if not cleaned:
        raise ValueError("sweep_id must be a non-empty string.")
    if cleaned in {".", ".."} or any(sep in cleaned for sep in ("/", "\\", "\x00")):
        raise ValueError(f"Unsafe sweep_id: {sweep_id!r}")
    return cleaned


def _esc_sql(value: str) -> str:
    return value.replace("'", "''")


def _highest_rung_index(rungs: Sequence[float], resource: float) -> int:
    idx = 0
    for i, req in enumerate(rungs):
        if resource >= req:
            idx = i
    return idx


def _select_lr_dimension_name(dimensions: Sequence[SearchDimension]) -> str | None:
    lr_dims = [dim.name for dim in dimensions if "lr" in dim.name.lower()]
    if not lr_dims:
        return None
    for preferred in ("lr", "learning_rate"):
        for name in lr_dims:
            if name.lower() == preferred:
                return name
    return lr_dims[0]


class SweepCoordinator:
    """Plans, persists, and advances executable BO/ASHA hyperparameter sweeps."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        *,
        archive: ArchiveRepository | None = None,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        control_root: Path | None = None,
        state_dir: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._archive = archive if archive is not None else ArchiveRepository(db)
        self._telemetry_reader = telemetry_reader
        self._base_dir = base_dir
        self._state_dir = (
            state_dir.expanduser().resolve()
            if state_dir is not None
            else resolve_path(cfg.artifact_store.local_root, base_dir).parent / "sweeps"
        )
        self._control_root = (
            control_root.expanduser().resolve()
            if control_root is not None
            else resolve_path(cfg.telemetry_sync.spool_dir, base_dir).parent / "control"
        )

    @property
    def state_dir(self) -> Path:
        """Directory storing atomically persisted `<sweep_id>.json` state files."""
        return self._state_dir

    @property
    def control_root(self) -> Path:
        """Root directory for `FileSteeringChannel` in-flight PRUNE commands."""
        return self._control_root

    def _state_path(self, sweep_id: str) -> Path:
        return self._state_dir / f"{_validate_sweep_id(sweep_id)}.json"

    def _save_state(self, state: SweepState) -> Path:
        path = self._state_path(state.sweep_id)
        return atomic_write_text(path, state.model_dump_json(indent=2))

    def _resolve_run_prereqs(
        self,
        *,
        fingerprint_hash: str | None,
        dataset_snapshot_id: str | None,
    ) -> tuple[str | None, str | None, str]:
        resolved_fp = fingerprint_hash
        resolved_snap = dataset_snapshot_id
        resolved_sku = self._cfg.runner.bare_metal_torchrun.hardware_sku

        with self._db.session() as sess:
            env_row: EnvFingerprint | None = None
            if resolved_fp is not None:
                env_row = sess.get(EnvFingerprint, resolved_fp)
            else:
                env_row = sess.execute(
                    sa.select(EnvFingerprint).order_by(
                        EnvFingerprint.is_calibrated.desc(),
                        EnvFingerprint.created_at.desc(),
                    )
                ).scalars().first()
                if env_row is not None:
                    resolved_fp = env_row.fingerprint_hash

            if env_row is not None:
                resolved_sku = env_row.hardware_sku
                if resolved_snap is None:
                    resolved_snap = env_row.dataset_snapshot_id

            if resolved_snap is None:
                snap_row = sess.execute(
                    sa.select(DatasetSnapshot).order_by(DatasetSnapshot.created_at.desc())
                ).scalars().first()
                if snap_row is not None:
                    resolved_snap = snap_row.snapshot_id

        return resolved_fp, resolved_snap, resolved_sku

    def _incumbent_best_m_flop(self, axis: str) -> float:
        with self._db.session() as sess:
            best_raw = sess.execute(
                sa.select(sa.func.max(Run.m_flop)).where(Run.m_flop.is_not(None))
            ).scalar_one_or_none()
        if best_raw is not None and math.isfinite(float(best_raw)) and float(best_raw) > 0.0:
            return float(best_raw)
        _ = axis
        return 1.0

    def plan_sweep(
        self,
        experiment_id: str,
        dimensions: Sequence[SearchDimension],
        n_arms: int = 6,
        min_resource: float = 100_000.0,
        max_resource: float = 900_000.0,
        reduction_factor: int = 3,
        tier: RunTier = RunTier.OPT_LR_SWEEP,
        fingerprint_hash: str | None = None,
        dataset_snapshot_id: str | None = None,
        n_active_params: int = 10_000_000,
        n_total_params: int | None = None,
        budget_cap_gpu_hours: float | None = None,
        use_surrogate: bool = True,
        enqueue_runs: bool = True,
        seed: int = 42,
        sweep_id: str | None = None,
        title: str | None = None,
    ) -> SweepState:
        """Plan a budget-capped BO/ASHA sweep, optionally enqueueing runs and persisting state."""
        if n_arms < 1:
            raise ValueError(f"n_arms must be >= 1, got {n_arms}")
        if n_active_params <= 0:
            raise ValueError(f"n_active_params must be > 0, got {n_active_params}")
        resolved_total_params = n_total_params if n_total_params is not None else n_active_params
        if resolved_total_params < n_active_params:
            raise ValueError(
                f"n_total_params ({resolved_total_params}) must be >= "
                f"n_active_params ({n_active_params})."
            )

        experiment = self._archive.get_experiment(experiment_id)
        if experiment is None:
            raise LookupError(f"Experiment '{experiment_id}' not found.")

        resolved_sweep_id = (
            _validate_sweep_id(sweep_id)
            if sweep_id is not None
            else f"sweep_{uuid.uuid4().hex[:10]}"
        )
        dim_list = list(dimensions)
        controller = OptLrSweepController(
            dim_list,
            seed=seed,
            reduction_factor=reduction_factor,
        )
        scheduler = AsyncSuccessiveHalvingScheduler(
            min_resource,
            max_resource,
            reduction_factor=reduction_factor,
        )
        rungs = list(scheduler.rungs)

        enforcer = BudgetEnforcer(self._cfg, self._db)
        limits = enforcer._load_limits()
        if budget_cap_gpu_hours is None:
            effective_budget_cap = float(limits.max_sweep_gpu_hours)
        else:
            if not math.isfinite(budget_cap_gpu_hours) or budget_cap_gpu_hours <= 0.0:
                raise ValueError(
                    f"budget_cap_gpu_hours must be finite and > 0, got {budget_cap_gpu_hours}"
                )
            if budget_cap_gpu_hours > limits.max_sweep_gpu_hours:
                raise ValueError(
                    f"budget_cap_gpu_hours ({budget_cap_gpu_hours:.2f}) exceeds single sweep cap "
                    f"({limits.max_sweep_gpu_hours:.2f} GPU-h)."
                )
            effective_budget_cap = float(budget_cap_gpu_hours)

        per_arm_budget = effective_budget_cap / float(n_arms)
        if enqueue_runs:
            requested_single = min(effective_budget_cap, limits.max_single_run_gpu_hours)
            budget_check = enforcer.check_launch(
                requested_gpu_hours=requested_single,
                requested_arms=1,
                sweep_gpu_hours_used=max(0.0, effective_budget_cap - requested_single),
            )
            extra_reasons: list[str] = []
            if per_arm_budget > limits.max_single_run_gpu_hours:
                extra_reasons.append(
                    f"Per-arm GPU hours ({per_arm_budget:.2f}) exceeds single-run cap "
                    f"({limits.max_single_run_gpu_hours:.2f})."
                )
            if budget_check.daily_gpu_hours_used + effective_budget_cap > limits.max_daily_gpu_hours:
                extra_reasons.append(
                    f"Daily 24h cap exceeded for sweep: {budget_check.daily_gpu_hours_used:.2f} "
                    f"+ {effective_budget_cap:.2f} > {limits.max_daily_gpu_hours:.2f} GPU-h."
                )
            if (
                budget_check.weekly_gpu_hours_used + effective_budget_cap
                > limits.max_weekly_gpu_hours
            ):
                extra_reasons.append(
                    f"Weekly 7d cap exceeded for sweep: {budget_check.weekly_gpu_hours_used:.2f} "
                    f"+ {effective_budget_cap:.2f} > {limits.max_weekly_gpu_hours:.2f} GPU-h."
                )
            if not budget_check.allowed or extra_reasons:
                all_reasons = list(budget_check.reasons)
                for reason in extra_reasons:
                    if reason not in all_reasons:
                        all_reasons.append(reason)
                raise ValueError(
                    f"Budget check failed for sweep '{resolved_sweep_id}': "
                    + "; ".join(all_reasons)
                )
        else:
            enforcer.check_launch(
                requested_gpu_hours=0.0,
                requested_arms=0,
                sweep_gpu_hours_used=0.0,
            )

        est_direct_flops = max(1.0, 6.0 * float(n_active_params) * float(max_resource))
        incumbent_m = self._incumbent_best_m_flop(experiment.axis)

        surrogate: ArchiveSurrogatePrior | None = None
        if use_surrogate:
            fitted = ArchiveSurrogatePrior().fit_from_archive(self._db)
            if fitted.is_fitted:
                surrogate = fitted

        suggested_configs = controller.suggest_configs(
            n_arms,
            surrogate=surrogate,
            axis=experiment.axis,
            direct_flops=est_direct_flops,
            n_active_params=n_active_params,
            incumbent_best_m_flop=incumbent_m,
        )

        resolved_fp: str | None = None
        resolved_snap: str | None = None
        resolved_sku = self._cfg.runner.bare_metal_torchrun.hardware_sku
        if enqueue_runs:
            resolved_fp, resolved_snap, resolved_sku = self._resolve_run_prereqs(
                fingerprint_hash=fingerprint_hash,
                dataset_snapshot_id=dataset_snapshot_id,
            )

        arms: list[SweepArmRecord] = []
        created_run_ids: list[str] = []
        target_tokens = max(1, round(max_resource))

        for idx, raw_cfg in enumerate(suggested_configs):
            arm_id = f"arm_{idx:02d}"
            arm_cfg = {k: float(v) for k, v in raw_cfg.items()}
            predicted_m: float | None = None
            expected_imp: float | None = None
            if surrogate is not None and surrogate.is_fitted:
                pred = surrogate.predict(
                    axis=experiment.axis,
                    direct_flops=est_direct_flops,
                    n_active_params=n_active_params,
                    config_features=arm_cfg,
                    incumbent_best_m_flop=incumbent_m,
                )
                predicted_m = pred.predicted_m_flop
                expected_imp = pred.expected_improvement

            run_id: str | None = None
            if enqueue_runs and resolved_fp is not None and resolved_snap is not None:
                run_id = f"{resolved_sweep_id}_{arm_id}"
                self._archive.create_run(
                    RunCreate(
                        run_id=run_id,
                        experiment_id=experiment.experiment_id,
                        fingerprint_hash=resolved_fp,
                        dataset_snapshot_id=resolved_snap,
                        runner_adapter=self._cfg.runner.adapter,
                        hardware_sku=resolved_sku,
                        tier=tier,
                        n_active_params=n_active_params,
                        n_total_params=resolved_total_params,
                        target_tokens=target_tokens,
                        max_gpu_hours_cap=per_arm_budget,
                        status=RunStatus.QUEUED,
                        optimizer_spec=dict(arm_cfg),
                        preflight_report={
                            "sweep_id": resolved_sweep_id,
                            "arm_id": arm_id,
                            "sweep_arm_config": dict(arm_cfg),
                            "rungs": list(rungs),
                        },
                    )
                )
                created_run_ids.append(run_id)

            arms.append(
                SweepArmRecord(
                    arm_id=arm_id,
                    run_id=run_id,
                    config=arm_cfg,
                    predicted_m_flop=predicted_m,
                    expected_improvement=expected_imp,
                    rung_index=0,
                    resource_spent=0.0,
                    latest_loss=None,
                    status="pending",
                    pruned_at=None,
                )
            )

        now = datetime.now(UTC)
        state = SweepState(
            sweep_id=resolved_sweep_id,
            experiment_id=experiment.experiment_id,
            title=title.strip() if title is not None and title.strip() else f"Sweep: {experiment.title}",
            axis=experiment.axis,
            tier=tier.value,
            status="active",
            dimensions=dim_list,
            rungs=rungs,
            reduction_factor=reduction_factor,
            budget_cap_gpu_hours=effective_budget_cap,
            arms=arms,
            best_arm_id=None,
            best_loss=None,
            best_config={},
            lr_basin_width_log10=0.0,
            created_at=now,
            updated_at=now,
        )
        self._save_state(state)

        self._archive.record_journal_entry(
            JournalEntryCreate(
                session_id="sweep-coordinator",
                agent_role="orchestrator",
                action_type="run_submitted",
                summary=(
                    f"Planned sweep '{resolved_sweep_id}' ({len(arms)} arms, "
                    f"{len(rungs)} ASHA rungs) for experiment {experiment.short_code}."
                ),
                rationale=(
                    f"Dimensions={[d.name for d in dim_list]}; reduction_factor={reduction_factor}; "
                    f"budget_cap_gpu_hours={effective_budget_cap:.2f}; "
                    f"surrogate_used={surrogate is not None}."
                ),
                related_experiment_ids=[experiment.experiment_id],
                related_run_ids=created_run_ids,
            )
        )
        return state

    def list_sweeps(self, *, status: str | None = None) -> list[SweepState]:
        """List persisted sweeps in `state_dir`, optionally filtered by `status`."""
        if not self._state_dir.exists():
            return []
        states: list[SweepState] = []
        for path in sorted(self._state_dir.iterdir()):
            if (
                not path.is_file()
                or not path.name.endswith(".json")
                or path.name.startswith(".")
                or path.name.endswith(".tmp")
            ):
                continue
            state = SweepState.model_validate_json(path.read_text(encoding="utf-8"))
            if status is not None and state.status != status:
                continue
            states.append(state)
        states.sort(key=lambda s: (-s.created_at.timestamp(), s.sweep_id))
        return states

    def get_sweep(self, sweep_id: str) -> SweepState:
        """Load a persisted `SweepState` by ID, raising `LookupError` if missing."""
        path = self._state_path(sweep_id)
        if not path.is_file():
            raise LookupError(f"Sweep '{sweep_id}' not found.")
        return SweepState.model_validate_json(path.read_text(encoding="utf-8"))

    def advance_sweep(
        self,
        sweep_id: str,
        *,
        observations: Mapping[str, tuple[float, float]] | None = None,
        issue_prune_commands: bool = True,
    ) -> SweepAdvanceReport:
        """Advance an active sweep by merging telemetry + observations through ASHA."""
        state = self.get_sweep(sweep_id)
        if state.status != "active":
            existing_decisions = {
                arm.arm_id: (
                    "prune"
                    if arm.status == "pruned"
                    else ("complete" if arm.status == "completed" else "wait")
                )
                for arm in state.arms
            }
            return SweepAdvanceReport(
                sweep_id=state.sweep_id,
                status=state.status,
                decisions=existing_decisions,
                newly_pruned_arms=[],
                newly_promoted_arms=[],
                completed_arms=[arm.arm_id for arm in state.arms if arm.status == "completed"],
                steering_commands_sent=[],
                best_arm_id=state.best_arm_id,
                best_loss=state.best_loss,
                lr_basin_width_log10=state.lr_basin_width_log10,
            )

        arm_by_id = {arm.arm_id: arm for arm in state.arms}
        if observations is not None:
            for obs_arm_id in observations:
                if obs_arm_id not in arm_by_id:
                    raise ValueError(
                        f"Unknown arm_id '{obs_arm_id}' in observations for sweep '{sweep_id}'."
                    )

        merged_obs: dict[str, tuple[float, float]] = {}
        for arm in state.arms:
            if arm.latest_loss is not None and math.isfinite(arm.latest_loss):
                merged_obs[arm.arm_id] = (float(arm.resource_spent), float(arm.latest_loss))

        if self._telemetry_reader is not None:
            self._telemetry_reader.refresh()
            for arm in state.arms:
                if arm.run_id is None:
                    continue
                res = self._telemetry_reader.query_metrics_sql(
                    "SELECT tokens_seen, val_bpb_overall, train_bpb, train_loss "
                    f"FROM step_metrics WHERE run_id = '{_esc_sql(arm.run_id)}' "
                    "ORDER BY step DESC LIMIT 1",
                    limit=1,
                )
                if not res.rows:
                    continue
                tokens_seen, val_bpb, train_bpb, train_loss = res.rows[0]
                raw_loss = (
                    val_bpb
                    if val_bpb is not None
                    else (train_bpb if train_bpb is not None else train_loss)
                )
                if tokens_seen is None or raw_loss is None:
                    continue
                res_val = float(tokens_seen)
                loss_val = float(raw_loss)
                if res_val < 0.0 or not (math.isfinite(res_val) and math.isfinite(loss_val)):
                    continue
                prev = merged_obs.get(arm.arm_id)
                if prev is None or res_val >= prev[0]:
                    merged_obs[arm.arm_id] = (res_val, loss_val)

        if observations is not None:
            for obs_arm_id, (res_raw, loss_raw) in observations.items():
                res_val = float(res_raw)
                loss_val = float(loss_raw)
                if res_val < 0.0 or not math.isfinite(res_val):
                    raise ValueError(
                        f"Observation resource for '{obs_arm_id}' must be finite and >= 0."
                    )
                if not math.isfinite(loss_val):
                    raise ValueError(f"Observation loss for '{obs_arm_id}' must be finite.")
                merged_obs[obs_arm_id] = (res_val, loss_val)

        scheduler = AsyncSuccessiveHalvingScheduler(
            state.rungs[0],
            state.rungs[-1],
            reduction_factor=state.reduction_factor,
        )
        for obs_arm_id, (res_val, loss_val) in merged_obs.items():
            scheduler.record_observation(obs_arm_id, res_val, loss_val)

        now = datetime.now(UTC)
        decisions: dict[str, str] = {}
        newly_pruned: list[str] = []
        newly_promoted: list[str] = []
        completed_arms: list[str] = []
        steering_commands_sent: list[str] = []
        updated_arms: list[SweepArmRecord] = []

        for arm in state.arms:
            obs = merged_obs.get(arm.arm_id)
            obs_res = obs[0] if obs is not None else arm.resource_spent
            obs_loss = obs[1] if obs is not None else arm.latest_loss
            new_rung_idx = (
                max(arm.rung_index, _highest_rung_index(state.rungs, obs_res))
                if obs_loss is not None
                else arm.rung_index
            )

            if arm.status == "pruned":
                decisions[arm.arm_id] = "prune"
                updated_arms.append(
                    arm.model_copy(
                        update={
                            "rung_index": new_rung_idx,
                            "resource_spent": obs_res,
                            "latest_loss": obs_loss,
                        }
                    )
                )
                continue

            if arm.status == "completed":
                decisions[arm.arm_id] = "complete"
                completed_arms.append(arm.arm_id)
                updated_arms.append(
                    arm.model_copy(
                        update={
                            "rung_index": len(state.rungs) - 1,
                            "resource_spent": obs_res,
                            "latest_loss": obs_loss,
                        }
                    )
                )
                continue

            decision = scheduler.decide_arm(arm.arm_id)
            decisions[arm.arm_id] = decision

            new_status: ArmStatus = arm.status
            pruned_at = arm.pruned_at

            if decision == "prune":
                new_status = "pruned"
                pruned_at = now
                newly_pruned.append(arm.arm_id)
                if issue_prune_commands and arm.run_id is not None:
                    channel = FileSteeringChannel(
                        self._control_root,
                        arm.run_id,
                        signal_name=self._cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
                    )
                    already_acked = any(
                        ack.action == SteerActionKind.PRUNE for ack in channel.read_acks()
                    )
                    if not already_acked:
                        cmd_id = f"sweep_prune_{arm.run_id}_{secrets.token_hex(3)}"
                        channel.send_command(
                            SteerCommand(
                                command_id=cmd_id,
                                run_id=arm.run_id,
                                action=SteerActionKind.PRUNE,
                                payload={
                                    "sweep_id": state.sweep_id,
                                    "arm_id": arm.arm_id,
                                    "rung_index": new_rung_idx,
                                    "resource_spent": obs_res,
                                    "latest_loss": obs_loss,
                                    "reason": (
                                        f"ASHA pruned arm '{arm.arm_id}' at rung {new_rung_idx} "
                                        f"(resource={obs_res:.0f}, loss={obs_loss})."
                                    ),
                                    "issued_by": "SweepCoordinator",
                                },
                                issued_at=now,
                            )
                        )
                        steering_commands_sent.append(cmd_id)
                        self._archive.record_journal_entry(
                            JournalEntryCreate(
                                session_id="sweep-coordinator",
                                agent_role="orchestrator",
                                action_type="run_steered",
                                summary=(
                                    f"Issued PRUNE for sweep arm '{arm.arm_id}' "
                                    f"(run '{arm.run_id}') in sweep '{state.sweep_id}'."
                                ),
                                rationale=(
                                    f"ASHA pruned arm '{arm.arm_id}' at rung {new_rung_idx} "
                                    f"(loss={obs_loss}, resource={obs_res:.0f})."
                                ),
                                related_experiment_ids=[state.experiment_id],
                                related_run_ids=[arm.run_id],
                            )
                        )
            elif decision == "complete":
                new_status = "completed"
                new_rung_idx = len(state.rungs) - 1
                completed_arms.append(arm.arm_id)
            elif decision == "promote":
                new_status = "promoted"
                if arm.status != "promoted" or new_rung_idx > arm.rung_index:
                    newly_promoted.append(arm.arm_id)
            elif obs_loss is not None and arm.status == "pending":
                new_status = "running"

            updated_arms.append(
                arm.model_copy(
                    update={
                        "rung_index": new_rung_idx,
                        "resource_spent": obs_res,
                        "latest_loss": obs_loss,
                        "status": new_status,
                        "pruned_at": pruned_at,
                    }
                )
            )

        evaluated = [
            arm
            for arm in updated_arms
            if arm.latest_loss is not None and math.isfinite(arm.latest_loss)
        ]
        if evaluated:
            best_arm = min(
                evaluated,
                key=lambda a: (
                    float(a.latest_loss) if a.latest_loss is not None else float("inf"),
                    a.arm_id,
                ),
            )
            best_arm_id: str | None = best_arm.arm_id
            best_loss: float | None = best_arm.latest_loss
            best_config = dict(best_arm.config)
        else:
            best_arm_id = None
            best_loss = None
            best_config = {}

        lr_dim_name = _select_lr_dimension_name(state.dimensions)
        if lr_dim_name is not None:
            lr_pairs = [
                (float(arm.config[lr_dim_name]), float(arm.latest_loss))
                for arm in evaluated
                if lr_dim_name in arm.config and arm.latest_loss is not None
            ]
            lr_basin = compute_lr_basin_width_log10(lr_pairs)
        else:
            lr_basin = 0.0

        all_terminal = bool(updated_arms) and all(
            arm.status in {"pruned", "completed"} for arm in updated_arms
        )
        new_sweep_status: SweepStatus = "completed" if all_terminal else "active"

        next_state = state.model_copy(
            update={
                "status": new_sweep_status,
                "arms": updated_arms,
                "best_arm_id": best_arm_id,
                "best_loss": best_loss,
                "best_config": best_config,
                "lr_basin_width_log10": lr_basin,
                "updated_at": now,
            }
        )
        self._save_state(next_state)

        return SweepAdvanceReport(
            sweep_id=state.sweep_id,
            status=new_sweep_status,
            decisions=decisions,
            newly_pruned_arms=newly_pruned,
            newly_promoted_arms=newly_promoted,
            completed_arms=completed_arms,
            steering_commands_sent=steering_commands_sent,
            best_arm_id=best_arm_id,
            best_loss=best_loss,
            lr_basin_width_log10=lr_basin,
        )


__all__ = [
    "SweepAdvanceReport",
    "SweepArmRecord",
    "SweepCoordinator",
    "SweepState",
    "SweepStatus",
]
