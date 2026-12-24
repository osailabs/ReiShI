"""Decoupled background orchestration daemon (`ReishiDaemon`) independent of any LLM/MCP client."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ConnectorKind,
    ExecutionLane,
    ExitClassification,
    ExperimentAxis,
    HardwareValidityFlag,
    RunStatus,
    RunTier,
    SchedulePhase,
    StorageMode,
    Verdict,
)
from reishi.common.flops import PowerLawFrontier
from reishi.common.paths import resolve_path
from reishi.connectors.auto_ingest import UniversalAutoIngester
from reishi.connectors.literature_feed import ExternalLiteratureIngester, LiteratureItem
from reishi.connectors.model_providers import ModelProviderRouter
from reishi.orchestrator.anti_goodhart import TransferDriftMonitor
from reishi.orchestrator.bare_metal import BareMetalRunnerAdapter
from reishi.orchestrator.budget_and_reaper import (
    BudgetEnforcer,
    detect_deadlocked_runs,
    kill_process_tree,
)
from reishi.orchestrator.multi_agent import (
    MultiAgentOrchestrator,
    ingest_literature_batch_to_archive,
)
from reishi.orchestrator.pool_router import HeterogeneousPoolRouter
from reishi.orchestrator.promotion import PromotionPipeline
from reishi.orchestrator.protocol import RunSpec
from reishi.orchestrator.scoring import evaluate_scaling_decision
from reishi.orchestrator.sweep_runner import SweepCoordinator
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import ArchiveRepository, FrontierSchedulePhase
from reishi.storage.artifacts import ArtifactStore, create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    AgentReview,
    ApprovalRequest,
    Experiment,
    FrontierAnchor,
    OperatorJournal,
    Run,
    WatchdogAlert,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_DEFAULT_LITERATURE_QUERIES: tuple[str, ...] = (
    "cat:cs.LG AND (pretraining OR optimizer OR scaling laws)",
)
_ALLOWED_FRONTIER_PHASES: frozenset[str] = frozenset({"decayed", "stable_trunk", "anneal"})


@dataclass(frozen=True)
class _QueuedRunCandidate:
    run_id: str
    experiment_id: str
    tier: str
    execution_lane: str
    schedule_phase: str
    node_id: str | None
    max_gpu_hours_cap: float | None
    preflight_report: dict[str, Any]
    idempotency_key: str | None


@dataclass(frozen=True)
class _PromotionCandidate:
    run_id: str
    experiment_id: str
    hardware_sku: str
    schedule_phase: str
    compared_anchor_id: str | None
    m_flop: float
    m_wallclock: float | None
    m_dollar: float | None
    wallclock_gpu_hours: float


class DaemonTickReport(BaseModel):
    """Structured telemetry snapshot emitted after each `ReishiDaemon.run_once()` tick."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tick_at: datetime
    reaped_runs: list[str] = Field(default_factory=list)
    pruned_runs: list[str] = Field(default_factory=list)
    gc_deleted_artifacts: list[str] = Field(default_factory=list)
    gc_freed_bytes: int = Field(default=0, ge=0)
    budget_status: dict[str, Any] = Field(default_factory=dict)
    auto_ingested_files: int = Field(default=0, ge=0)
    auto_ingested_runs: list[str] = Field(default_factory=list)
    watchdog_alerts: list[str] = Field(default_factory=list)
    dispatched_runs: list[str] = Field(default_factory=list)
    autopilot_cycle: dict[str, Any] | None = None
    promoted_runs: list[str] = Field(default_factory=list)
    promotion_requests_created: list[str] = Field(default_factory=list)
    literature_items_ingested: int = Field(default=0, ge=0)
    sweeps_advanced: list[str] = Field(default_factory=list)
    transfer_drift_alerts: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def _extract_power_law_frontier(curve_fit_params: dict[str, Any]) -> PowerLawFrontier | None:
    """Parse a `PowerLawFrontier` from `FrontierAnchor.curve_fit_params`."""
    e_raw: Any = None
    for key in ("irreducible_e", "e", "E"):
        if key in curve_fit_params and curve_fit_params[key] is not None:
            e_raw = curve_fit_params[key]
            break
    a_raw: Any = None
    for key in ("scale_a", "a", "A"):
        if key in curve_fit_params and curve_fit_params[key] is not None:
            a_raw = curve_fit_params[key]
            break
    alpha_raw = curve_fit_params.get("alpha")
    if e_raw is None or a_raw is None or alpha_raw is None:
        return None
    try:
        return PowerLawFrontier(
            irreducible_e=float(e_raw),
            scale_a=float(a_raw),
            alpha=float(alpha_raw),
        )
    except (TypeError, ValueError):
        return None


def _esc(value: str) -> str:
    return value.replace("'", "''")


class ReishiDaemon:
    """Runs deadlock reaping, disk GC, in-flight scaling pruning, and budget checks autonomously."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        db: DatabaseManager | None = None,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        artifact_store: ArtifactStore | None = None,
        control_root: Path | None = None,
        kill_local_pids: bool = False,
        enable_autopilot: bool = False,
        auto_dispatch_queued_runs: bool = False,
        auto_promote_winners: bool = False,
        enable_literature_sync: bool = False,
        auto_advance_sweeps: bool = False,
        router: ModelProviderRouter | None = None,
        runner_adapter: BareMetalRunnerAdapter | None = None,
        sweep_state_dir: Path | None = None,
        literature_queries: Sequence[str] | None = None,
        literature_ingester: ExternalLiteratureIngester | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._db = (
            db
            if db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=base_dir)
        )
        self._telemetry_reader = (
            telemetry_reader
            if telemetry_reader is not None
            else DuckDBTelemetryReader.from_config(cfg, base_dir=base_dir)
        )
        self._artifact_store = (
            artifact_store
            if artifact_store is not None
            else create_artifact_store(cfg, base_dir=base_dir)
        )
        self._control_root = (
            control_root.expanduser().resolve()
            if control_root is not None
            else resolve_path(cfg.telemetry_sync.spool_dir, base_dir).parent / "control"
        )
        self._kill_local_pids = kill_local_pids
        self._enable_autopilot = enable_autopilot
        self._auto_dispatch_queued_runs_enabled = auto_dispatch_queued_runs
        self._auto_promote_winners_enabled = auto_promote_winners
        self._enable_literature_sync = enable_literature_sync
        self._auto_advance_sweeps_enabled = auto_advance_sweeps
        self._router = router
        self._runner_adapter = runner_adapter
        self._sweep_state_dir = (
            sweep_state_dir.expanduser().resolve() if sweep_state_dir is not None else None
        )
        self._literature_queries: tuple[str, ...] = (
            tuple(literature_queries)
            if literature_queries is not None
            else _DEFAULT_LITERATURE_QUERIES
        )
        self._literature_ingester = literature_ingester
        self._archive = ArchiveRepository(self._db)
        self._stop_event = threading.Event()
        self._pruned_run_ids: set[str] = set()
        self._enforcer = BudgetEnforcer(cfg, self._db)

    def stop(self) -> None:
        """Signal `run_forever` to exit cleanly after the current tick."""
        self._stop_event.set()

    def _reap_deadlocks(
        self,
        ref_now: datetime,
        reaped_runs: list[str],
        alerts: list[str],
    ) -> None:
        timeout_sec = self._cfg.runner.bare_metal_torchrun.deadlock_hang_timeout_sec
        deadlocked = detect_deadlocked_runs(
            self._db,
            hang_timeout_sec=timeout_sec,
            now=ref_now,
        )
        if not deadlocked:
            return

        with self._db.session() as sess:
            for run_id in deadlocked:
                run = sess.get(Run, run_id)
                if run is None or run.status != RunStatus.RUNNING.value:
                    continue
                if self._kill_local_pids and run.worker_pgid is not None and run.worker_pgid > 0:
                    kill_process_tree(run.worker_pgid, pgid=run.worker_pgid)
                run.status = RunStatus.FAILED.value
                run.exit_classification = ExitClassification.NCCL_DEADLOCK.value
                run.exit_reason = (
                    f"Reaped by ReishiDaemon: stale heartbeat or expired lease (> {timeout_sec}s)."
                )
                run.ended_at = ref_now

                alert = WatchdogAlert(
                    severity="critical",
                    category="deadlock_killed",
                    run_id=run_id,
                    summary=f"Deadlocked run '{run_id}' reaped as nccl_deadlock.",
                    details={"hang_timeout_sec": timeout_sec, "reaped_at": ref_now.isoformat()},
                )
                sess.add(alert)
                sess.flush()
                reaped_runs.append(run_id)
                alerts.append(alert.alert_id)

    def _run_artifact_gc(
        self,
        ref_now: datetime,
        current_free_disk_gb: float | None,
        gc_deleted: list[str],
        alerts: list[str],
    ) -> int:
        freed = 0
        min_free = self._cfg.artifact_store.min_free_disk_gb
        headroom_report = self._artifact_store.enforce_disk_headroom(
            min_free,
            current_free_disk_gb=current_free_disk_gb,
        )
        if headroom_report.deleted_keys:
            gc_deleted.extend(headroom_report.deleted_keys)
            freed += headroom_report.reclaimed_bytes
            with self._db.session() as sess:
                alert = WatchdogAlert(
                    severity="warning",
                    category="disk_pressure",
                    run_id=None,
                    summary=(
                        f"Deleted {len(headroom_report.deleted_keys)} ephemeral artifact(s) "
                        f"to satisfy {min_free:.2f} GB disk headroom."
                    ),
                    details={
                        "deleted_keys": headroom_report.deleted_keys,
                        "reclaimed_bytes": headroom_report.reclaimed_bytes,
                        "free_disk_gb_after": headroom_report.free_disk_gb_after,
                    },
                )
                sess.add(alert)
                sess.flush()
                alerts.append(alert.alert_id)

        refuted_run_ids: set[str] = set()
        with self._db.session() as sess:
            rows = sess.execute(
                sa.select(Run.run_id)
                .join(Experiment, Run.experiment_id == Experiment.experiment_id)
                .where(
                    sa.or_(
                        Run.status == RunStatus.PRUNED.value,
                        Experiment.verdict == Verdict.REFUTED.value,
                    )
                )
            ).scalars()
            refuted_run_ids.update(str(rid) for rid in rows)

        if refuted_run_ids:
            refuted_report = self._artifact_store.gc_refuted_run_checkpoints(
                refuted_run_ids,
                older_than_hours=float(
                    self._cfg.artifact_store.gc_refuted_run_checkpoints_after_hours
                ),
                now=ref_now,
            )
            gc_deleted.extend(refuted_report.deleted_keys)
            freed += refuted_report.reclaimed_bytes

        return freed

    def _prune_losing_runs(
        self,
        ref_now: datetime,
        pruned_runs: list[str],
    ) -> None:
        self._telemetry_reader.refresh()
        with self._db.session() as sess:
            running_rows = sess.execute(
                sa.select(Run, Experiment)
                .join(Experiment, Run.experiment_id == Experiment.experiment_id)
                .where(Run.status == RunStatus.RUNNING.value)
            ).all()
            anchors = list(
                sess.execute(
                    sa.select(FrontierAnchor).where(
                        FrontierAnchor.is_active.is_(True),
                        FrontierAnchor.axis_type == "direct_flops",
                    )
                ).scalars()
            )
            active_data: list[tuple[dict[str, Any], FrontierAnchor]] = []
            for run, exp in running_rows:
                anchor = next(
                    (a for a in anchors if a.hardware_sku == run.hardware_sku),
                    anchors[0] if anchors else None,
                )
                if anchor is None:
                    continue
                active_data.append(
                    (
                        {
                            "run_id": run.run_id,
                            "experiment_id": run.experiment_id,
                            "axis": exp.axis,
                            "tier": run.tier,
                            "target_tokens": int(run.target_tokens),
                            "hardware_validity_flag": run.hardware_validity_flag,
                            "worker_pgid": run.worker_pgid,
                        },
                        anchor,
                    )
                )

        for info, anchor in active_data:
            run_id = str(info["run_id"])
            if run_id in self._pruned_run_ids:
                continue
            frontier = _extract_power_law_frontier(anchor.curve_fit_params)
            if frontier is None:
                continue
            stderr_raw = anchor.noise_model_params.get("bpb_stderr")
            if stderr_raw is None:
                stderr_raw = anchor.noise_model_params.get("stderr")
            noise_stderr = float(stderr_raw) if stderr_raw is not None else 0.01
            if noise_stderr <= 0.0:
                noise_stderr = 0.01

            res = self._telemetry_reader.query_metrics_sql(
                "SELECT step, tokens_seen, direct_flops, val_bpb_overall, train_bpb, "
                "frontier_delta_slope, frontier_z_score "
                f"FROM step_metrics WHERE run_id = '{_esc(run_id)}' "
                "ORDER BY step DESC LIMIT 1",
                limit=1,
            )
            if not res.rows:
                continue
            step, tokens_seen, direct_flops, val_bpb, train_bpb, slope, z_score = res.rows[0]
            cand_bpb = val_bpb if val_bpb is not None else train_bpb
            if cand_bpb is None or direct_flops is None or float(direct_flops) <= 0.0:
                continue
            if float(cand_bpb) <= frontier.irreducible_e:
                continue

            target_tokens = int(info["target_tokens"])
            progress_frac = (
                min(1.0, max(0.0, float(tokens_seen) / float(target_tokens)))
                if target_tokens > 0 and tokens_seen is not None
                else 0.0
            )
            try:
                hw_flag = HardwareValidityFlag(str(info["hardware_validity_flag"]))
            except ValueError:
                hw_flag = HardwareValidityFlag.CLEAN
            try:
                axis_enum = ExperimentAxis(str(info["axis"]))
            except ValueError:
                axis_enum = ExperimentAxis.ARCHITECTURE
            try:
                tier_enum = RunTier(str(info["tier"]))
            except ValueError:
                tier_enum = RunTier.T1_PROXY

            decision = evaluate_scaling_decision(
                frontier,
                float(cand_bpb),
                float(direct_flops),
                noise_stderr,
                hardware_validity_flag=hw_flag,
                is_complete=False,
                progress_frac=progress_frac,
                axis=axis_enum,
                tier=tier_enum,
                frontier_delta_slope=float(slope) if slope is not None else 0.0,
                frontier_z_score=float(z_score) if z_score is not None else None,
                cfg=self._cfg,
            )
            if decision.recommendation != "kill":
                continue

            channel = FileSteeringChannel(
                self._control_root,
                run_id,
                signal_name=self._cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
            )
            if any(ack.action == SteerActionKind.PRUNE for ack in channel.read_acks()):
                self._pruned_run_ids.add(run_id)
                continue
            cmd_id = f"daemon_prune_s{int(step)}_{secrets.token_hex(3)}"

            channel.send_command(
                SteerCommand(
                    command_id=cmd_id,
                    run_id=run_id,
                    action=SteerActionKind.PRUNE,
                    payload={
                        "step": int(step),
                        "progress_frac": progress_frac,
                        "reason": decision.rationale,
                        "issued_by": "ReishiDaemon",
                    },
                    issued_at=ref_now,
                ),
            )
            self._pruned_run_ids.add(run_id)
            pruned_runs.append(run_id)

            with self._db.session() as sess:
                sess.add(
                    OperatorJournal(
                        session_id="reishi-daemon",
                        agent_role="orchestrator",
                        action_type="run_steered",
                        summary=f"Issued PRUNE steering command for losing run '{run_id}' at step {step}.",
                        rationale=decision.rationale,
                        related_experiment_ids=[str(info["experiment_id"])],
                        related_run_ids=[run_id],
                    )
                )

    def _check_budget(
        self,
        ref_now: datetime,
        alerts: list[str],
    ) -> dict[str, Any]:
        usage = self._enforcer.check_launch(
            requested_gpu_hours=0.0,
            requested_arms=0,
            now=ref_now,
        )
        snapshot = usage.model_dump(mode="json")
        if not usage.allowed or usage.warnings:
            with self._db.session() as sess:
                severity = "critical" if not usage.allowed else "warning"
                msg = (
                    "; ".join(usage.reasons)
                    if not usage.allowed
                    else "; ".join(usage.warnings)
                )
                alert = WatchdogAlert(
                    severity=severity,
                    category="budget",
                    run_id=None,
                    summary=f"Budget check alert: {msg}",
                    details=snapshot,
                )
                sess.add(alert)
                sess.flush()
                alerts.append(alert.alert_id)
        return snapshot

    def _dispatch_queued_runs(
        self,
        ref_now: datetime,
        dispatched_runs: list[str],
    ) -> None:
        with self._db.session() as sess:
            queued_rows = list(
                sess.execute(
                    sa.select(Run)
                    .where(Run.status == RunStatus.QUEUED.value)
                    .order_by(Run.created_at.asc(), Run.run_id.asc())
                ).scalars()
            )
            candidates = [
                _QueuedRunCandidate(
                    run_id=r.run_id,
                    experiment_id=r.experiment_id,
                    tier=r.tier,
                    execution_lane=r.execution_lane,
                    schedule_phase=r.schedule_phase,
                    node_id=r.node_id,
                    max_gpu_hours_cap=r.max_gpu_hours_cap,
                    preflight_report=dict(r.preflight_report or {}),
                    idempotency_key=r.idempotency_key,
                )
                for r in queued_rows
            ]

        if not candidates:
            return

        pool_router = HeterogeneousPoolRouter(self._cfg, self._db)
        for info in candidates:
            if info.node_id is not None:
                continue

            run_id = info.run_id
            exp_id = info.experiment_id
            preflight = info.preflight_report

            try:
                tier_enum = RunTier(info.tier)
            except ValueError:
                continue

            cap_raw = info.max_gpu_hours_cap
            est_raw = preflight.get("estimated_gpu_hours")
            if cap_raw is not None and cap_raw > 0.0:
                est_hrs = float(cap_raw)
            elif (
                isinstance(est_raw, (int, float))
                and not isinstance(est_raw, bool)
                and est_raw > 0.0
            ):
                est_hrs = float(est_raw)
            else:
                est_hrs = min(1.0, float(self._cfg.budget.max_single_run_gpu_hours))

            budget_res = self._enforcer.check_launch(
                requested_gpu_hours=est_hrs,
                requested_arms=1,
                now=ref_now,
            )
            if not budget_res.allowed:
                continue

            raw_gpu_count = preflight.get("gpu_count")
            spec_gpu_count = (
                int(raw_gpu_count)
                if isinstance(raw_gpu_count, int)
                and not isinstance(raw_gpu_count, bool)
                and raw_gpu_count >= 0
                else 0
            )
            decision = pool_router.select_node(
                tier_enum,
                requested_gpus=max(1, spec_gpu_count),
                estimated_gpu_hours=est_hrs,
                now=ref_now,
            )
            if not decision.assigned or decision.node_id is None:
                continue

            raw_cmd = preflight.get("launch_command")
            launch_cmd: list[str] = []
            if (
                isinstance(raw_cmd, list)
                and raw_cmd
                and all(isinstance(part, str) and bool(part) for part in raw_cmd)
            ):
                launch_cmd = [str(part) for part in raw_cmd]
            is_bare_metal = decision.connector_kind in (
                ConnectorKind.BARE_METAL.value,
                "bare_metal_torchrun",
            )

            if self._runner_adapter is not None and launch_cmd and is_bare_metal:
                raw_wd = preflight.get("working_dir")
                if isinstance(raw_wd, str) and raw_wd.strip():
                    working_dir = Path(raw_wd).expanduser().resolve()
                elif self._base_dir is not None:
                    working_dir = self._base_dir.expanduser().resolve()
                else:
                    working_dir = Path.cwd()

                raw_env = preflight.get("env")
                spec_env = (
                    {str(k): str(v) for k, v in raw_env.items()}
                    if isinstance(raw_env, dict)
                    else {}
                )
                try:
                    lane_enum = ExecutionLane(info.execution_lane)
                except ValueError:
                    lane_enum = ExecutionLane.EXPLORATORY
                try:
                    phase_enum = SchedulePhase(info.schedule_phase)
                except ValueError:
                    phase_enum = SchedulePhase.DECAYED

                spec = RunSpec(
                    run_id=run_id,
                    experiment_id=exp_id,
                    command=launch_cmd,
                    working_dir=working_dir,
                    tier=tier_enum,
                    execution_lane=lane_enum,
                    schedule_phase=phase_enum,
                    gpu_count=spec_gpu_count,
                    max_gpu_hours=est_hrs if est_hrs > 0.0 else None,
                    env=spec_env,
                    idempotency_key=info.idempotency_key,
                )
                handle = self._runner_adapter.submit(spec)
                with self._db.session() as sess:
                    run = sess.get(Run, run_id)
                    if run is None:
                        continue
                    run.status = RunStatus.RUNNING.value
                    run.node_id = decision.node_id
                    run.started_at = ref_now
                    run.heartbeat_at = ref_now
                    run.worker_pgid = handle.pgid
                    run.allocated_gpu_indices = list(handle.allocated_gpu_indices)
                    sess.add(
                        OperatorJournal(
                            session_id="reishi-daemon",
                            agent_role="orchestrator",
                            action_type="run_submitted",
                            summary=(
                                f"Dispatched and launched run '{run_id}' on node "
                                f"'{decision.node_id}' (pid={handle.pid})."
                            ),
                            rationale=decision.reason,
                            related_experiment_ids=[exp_id],
                            related_run_ids=[run_id],
                        )
                    )
                dispatched_runs.append(run_id)
            else:
                with self._db.session() as sess:
                    run = sess.get(Run, run_id)
                    if run is None or run.node_id is not None:
                        continue
                    run.node_id = decision.node_id
                    sess.add(
                        OperatorJournal(
                            session_id="reishi-daemon",
                            agent_role="orchestrator",
                            action_type="run_submitted",
                            summary=(
                                f"Routed queued run '{run_id}' to node '{decision.node_id}' "
                                f"({decision.connector_kind})."
                            ),
                            rationale=decision.reason,
                            related_experiment_ids=[exp_id],
                            related_run_ids=[run_id],
                        )
                    )
                dispatched_runs.append(run_id)

    def _run_autopilot_cycle(self) -> dict[str, Any]:
        self._telemetry_reader.refresh()
        orch = MultiAgentOrchestrator(
            self._cfg,
            self._db,
            self._archive,
            router=self._router,
        )
        result = orch.run_autonomous_cycle(
            self._telemetry_reader,
            session_id="reishi-daemon",
        )
        return result.model_dump(mode="json")

    def _advance_active_sweeps(self, sweeps_advanced: list[str]) -> None:
        coordinator = SweepCoordinator(
            self._cfg,
            self._db,
            archive=self._archive,
            telemetry_reader=self._telemetry_reader,
            control_root=self._control_root,
            state_dir=self._sweep_state_dir,
            base_dir=self._base_dir,
        )
        for sweep in coordinator.list_sweeps(status="active"):
            coordinator.advance_sweep(sweep.sweep_id)
            sweeps_advanced.append(sweep.sweep_id)

    def _maybe_check_transfer_drift(
        self,
        frontier_run_id: str,
        transfer_drift_alerts: list[str],
        alerts: list[str],
    ) -> None:
        with self._db.session() as sess:
            rows = list(
                sess.execute(
                    sa.select(Run)
                    .where(
                        Run.status == RunStatus.COMPLETED.value,
                        Run.final_uncheatable_bpb.is_not(None),
                    )
                    .order_by(Run.ended_at.asc(), Run.created_at.asc())
                ).scalars()
            )

        rlvr_pairs = [
            (float(r.final_uncheatable_bpb), float(r.rlvr_verified_pass_rate))
            for r in rows
            if r.final_uncheatable_bpb is not None and r.rlvr_verified_pass_rate is not None
        ]
        if len(rlvr_pairs) >= 3:
            monitor = TransferDriftMonitor(self._db)
            rep = monitor.evaluate_transfer_drift(
                [p[0] for p in rlvr_pairs],
                [p[1] for p in rlvr_pairs],
                proxy_metric="uncheatable_bpb",
                downstream_suite="exec_code_math_v1",
                lower_proxy_means_higher_downstream=True,
                frontier_run_id=frontier_run_id,
                persist=True,
            )
            if rep.drift_detected and rep.alert_id is not None:
                transfer_drift_alerts.append(rep.alert_id)
                alerts.append(rep.alert_id)

    def _create_promotion_approval_request(
        self,
        *,
        run_id: str,
        experiment_id: str,
        m_flop: float,
        wallclock_gpu_hours: float,
        skeptic_summary: str,
        reason: str,
        ref_now: datetime,
        promotion_requests_created: list[str],
    ) -> None:
        with self._db.session() as sess:
            existing = sess.execute(
                sa.select(ApprovalRequest).where(
                    ApprovalRequest.run_id == run_id,
                    ApprovalRequest.request_kind == "frontier_promotion",
                    ApprovalRequest.status == "pending",
                )
            ).scalars().first()
            if existing is not None:
                return
            req = ApprovalRequest(
                request_kind="frontier_promotion",
                experiment_id=experiment_id,
                run_id=run_id,
                estimated_gpu_hours=wallclock_gpu_hours,
                summary=(
                    f"Frontier promotion request for run '{run_id}' "
                    f"(M_FLOP={m_flop:.3f}x): {reason}"
                ),
                evidence_json={
                    "run_id": run_id,
                    "experiment_id": experiment_id,
                    "m_flop": m_flop,
                    "skeptic_summary": skeptic_summary,
                    "reason": reason,
                    "db_role": self._db.role.value,
                },
                status="pending",
                created_at=ref_now,
                expires_at=ref_now + timedelta(hours=self._cfg.budget.approval_timeout_hours),
            )
            sess.add(req)
            sess.flush()
            promotion_requests_created.append(req.approval_id)

    def _auto_promote_winners(
        self,
        ref_now: datetime,
        promoted_runs: list[str],
        promotion_requests_created: list[str],
        transfer_drift_alerts: list[str],
        alerts: list[str],
    ) -> None:
        with self._db.session() as sess:
            candidate_rows = list(
                sess.execute(
                    sa.select(Run)
                    .where(
                        Run.status == RunStatus.COMPLETED.value,
                        Run.hardware_validity_flag == HardwareValidityFlag.CLEAN.value,
                        Run.is_pareto_frontier.is_(False),
                        Run.m_flop.is_not(None),
                        Run.m_flop > 1.02,
                    )
                    .order_by(Run.created_at.asc(), Run.run_id.asc())
                ).scalars()
            )
            candidates = [
                _PromotionCandidate(
                    run_id=r.run_id,
                    experiment_id=r.experiment_id,
                    hardware_sku=r.hardware_sku,
                    schedule_phase=r.schedule_phase,
                    compared_anchor_id=r.compared_anchor_id,
                    m_flop=float(r.m_flop) if r.m_flop is not None else 0.0,
                    m_wallclock=float(r.m_wallclock) if r.m_wallclock is not None else None,
                    m_dollar=float(r.m_dollar) if r.m_dollar is not None else None,
                    wallclock_gpu_hours=float(r.wallclock_gpu_hours),
                )
                for r in candidate_rows
            ]

        if not candidates:
            return

        orch = MultiAgentOrchestrator(
            self._cfg,
            self._db,
            self._archive,
            router=self._router,
        )
        can_promote_directly = self._db.role in (
            DatabaseRole.ORCHESTRATOR,
            DatabaseRole.HUMAN_ADMIN,
        )
        traj_dir = (
            resolve_path(self._cfg.artifact_store.local_root, self._base_dir).parent
            / "trajectories"
        )
        pipeline = PromotionPipeline(
            self._cfg,
            self._db,
            self._archive,
            trajectory_dir=traj_dir if self._cfg.rsi.export_verified_rl_trajectories else None,
        )

        for info in candidates:
            run_id = info.run_id
            exp_id = info.experiment_id
            m_flop = info.m_flop
            m_wallclock = (
                info.m_wallclock
                if info.m_wallclock is not None and info.m_wallclock > 0.0
                else m_flop
            )
            m_dollar = (
                info.m_dollar if info.m_dollar is not None and info.m_dollar > 0.0 else None
            )

            with self._db.session() as sess:
                latest_review = sess.execute(
                    sa.select(AgentReview)
                    .where(
                        AgentReview.run_id == run_id,
                        AgentReview.experiment_id == exp_id,
                        AgentReview.reviewer_role == "skeptic",
                    )
                    .order_by(AgentReview.created_at.desc())
                ).scalars().first()

            skeptic_verdict: str
            skeptic_summary: str
            if latest_review is None:
                audit = orch.run_adversarial_skeptic_audit(
                    run_id,
                    telemetry_reader=self._telemetry_reader,
                )
                skeptic_verdict = audit.verdict
                skeptic_summary = audit.summary
            else:
                skeptic_verdict = latest_review.verdict
                skeptic_summary = latest_review.summary

            if skeptic_verdict != "approve_promotion":
                continue

            raw_phase = info.schedule_phase
            effective_phase: FrontierSchedulePhase = (
                raw_phase if raw_phase in _ALLOWED_FRONTIER_PHASES else "decayed"  # type: ignore[assignment]
            )
            run_sku = info.hardware_sku

            active_anchor: FrontierAnchor | None = None
            with self._db.session() as sess:
                anchors = list(
                    sess.execute(
                        sa.select(FrontierAnchor)
                        .where(
                            FrontierAnchor.is_active.is_(True),
                            FrontierAnchor.axis_type == "direct_flops",
                        )
                        .order_by(FrontierAnchor.promoted_at.desc())
                    ).scalars()
                )
                valid_anchors = [
                    a for a in anchors if _extract_power_law_frontier(a.curve_fit_params) is not None
                ]
                active_anchor = next(
                    (
                        a
                        for a in valid_anchors
                        if a.hardware_sku == run_sku and a.schedule_phase == effective_phase
                    ),
                    None,
                )
                if active_anchor is None:
                    active_anchor = next(
                        (a for a in valid_anchors if a.hardware_sku == run_sku),
                        valid_anchors[0] if valid_anchors else None,
                    )

            if can_promote_directly and active_anchor is not None:
                parent_anchor_id = (
                    info.compared_anchor_id
                    if info.compared_anchor_id is not None
                    else active_anchor.anchor_id
                )
                outcome = pipeline.promote_candidate(
                    run_id,
                    eval_suite_id=active_anchor.eval_suite_id,
                    axis_type="direct_flops",
                    curve_fit_params=dict(active_anchor.curve_fit_params),
                    interpolated_surface=dict(active_anchor.interpolated_surface or {}),
                    noise_model_params=dict(active_anchor.noise_model_params or {"bpb_stderr": 0.01}),
                    incremental_m_flop=m_flop,
                    incremental_m_wallclock=m_wallclock,
                    incremental_m_dollar=m_dollar,
                    parent_anchor_id=parent_anchor_id,
                    hardware_sku=run_sku,
                    schedule_phase=effective_phase,
                )
                if outcome.promoted:
                    promoted_runs.append(run_id)
                    if outcome.transfer_drift_check_due:
                        self._maybe_check_transfer_drift(
                            run_id,
                            transfer_drift_alerts,
                            alerts,
                        )
                else:
                    self._create_promotion_approval_request(
                        run_id=run_id,
                        experiment_id=exp_id,
                        m_flop=m_flop,
                        wallclock_gpu_hours=info.wallclock_gpu_hours,
                        skeptic_summary=skeptic_summary,
                        reason=outcome.reason,
                        ref_now=ref_now,
                        promotion_requests_created=promotion_requests_created,
                    )
            else:
                reason = (
                    f"Role '{self._db.role.value}' requires orchestrator/human promotion approval."
                    if not can_promote_directly
                    else "No active FrontierAnchor with valid curve_fit_params found for auto-promotion."
                )
                self._create_promotion_approval_request(
                    run_id=run_id,
                    experiment_id=exp_id,
                    m_flop=m_flop,
                    wallclock_gpu_hours=info.wallclock_gpu_hours,
                    skeptic_summary=skeptic_summary,
                    reason=reason,
                    ref_now=ref_now,
                    promotion_requests_created=promotion_requests_created,
                )

    def _sync_literature(self, ref_now: datetime) -> int:
        _ = ref_now
        if not self._cfg.rsi.enable_external_literature_feed:
            return 0
        if not self._literature_queries:
            return 0

        def _fetch_and_ingest(ingester: ExternalLiteratureIngester) -> int:
            items: list[LiteratureItem] = []
            seen_urls: set[str] = set()
            for query in self._literature_queries:
                for item in ingester.fetch_arxiv_feed(query):
                    if item.external_url not in seen_urls:
                        seen_urls.add(item.external_url)
                        items.append(item)
            if not items:
                return 0
            batch = ingester.distill_items(items, use_llm=self._router is not None)
            summary = ingest_literature_batch_to_archive(self._db, self._archive, batch)
            return summary.feed_items_stored

        if self._literature_ingester is not None:
            return _fetch_and_ingest(self._literature_ingester)

        with ExternalLiteratureIngester(router=self._router) as ingester:
            return _fetch_and_ingest(ingester)

    def run_once(
        self,
        *,
        now: datetime | None = None,
        current_free_disk_gb: float | None = None,
    ) -> DaemonTickReport:
        """Execute a single autonomous watchdog, GC, pruning, and budget tick."""
        ref_now = now.astimezone(UTC) if now is not None and now.tzinfo else (
            now.replace(tzinfo=UTC) if now is not None else datetime.now(UTC)
        )
        reaped_runs: list[str] = []
        pruned_runs: list[str] = []
        gc_deleted: list[str] = []
        gc_freed_bytes = 0
        budget_status: dict[str, Any] = {}
        auto_ingested_files = 0
        auto_ingested_runs: list[str] = []
        alerts: list[str] = []
        dispatched_runs: list[str] = []
        autopilot_cycle: dict[str, Any] | None = None
        promoted_runs: list[str] = []
        promotion_requests_created: list[str] = []
        literature_items_ingested = 0
        sweeps_advanced: list[str] = []
        transfer_drift_alerts: list[str] = []
        errors: list[str] = []

        if self._cfg.auto_ingest.enabled:
            has_local_watch = bool(self._cfg.auto_ingest.watch_dirs)
            has_s3_artifacts = (
                self._cfg.profile.mode == StorageMode.REMOTE
                and self._cfg.artifact_store.remote_uri.strip().startswith("s3://")
            )
            if has_local_watch or has_s3_artifacts:
                try:
                    ingester = UniversalAutoIngester(
                        self._cfg,
                        base_dir=self._base_dir,
                        db=self._db,
                    )
                    if has_local_watch:
                        ingest_rep = ingester.scan_configured_watch_dirs(dry_run=False)
                        auto_ingested_files += ingest_rep.files_processed
                        for rid in ingest_rep.affected_run_ids:
                            if rid not in auto_ingested_runs:
                                auto_ingested_runs.append(rid)
                    if has_s3_artifacts:
                        s3_rep = ingester.scan_s3_artifacts(
                            dry_run=False,
                            sync_error_events=True,
                        )
                        auto_ingested_files += s3_rep.files_processed
                        for rid in s3_rep.affected_run_ids:
                            if rid not in auto_ingested_runs:
                                auto_ingested_runs.append(rid)
                    if auto_ingested_files > 0:
                        self._telemetry_reader.refresh()
                except Exception as exc:
                    errors.append(f"auto_ingest: {exc}")

        try:
            self._reap_deadlocks(ref_now, reaped_runs, alerts)
        except Exception as exc:
            errors.append(f"reap_deadlocks: {exc}")

        try:
            gc_freed_bytes = self._run_artifact_gc(
                ref_now, current_free_disk_gb, gc_deleted, alerts
            )
        except Exception as exc:
            errors.append(f"artifact_gc: {exc}")

        try:
            self._prune_losing_runs(ref_now, pruned_runs)
        except Exception as exc:
            errors.append(f"prune_losing_runs: {exc}")

        if self._enable_literature_sync and self._cfg.rsi.enable_external_literature_feed:
            try:
                literature_items_ingested = self._sync_literature(ref_now)
            except Exception as exc:
                errors.append(f"literature_sync: {exc}")

        if self._enable_autopilot:
            try:
                autopilot_cycle = self._run_autopilot_cycle()
            except Exception as exc:
                errors.append(f"autopilot_cycle: {exc}")

        if self._auto_advance_sweeps_enabled:
            try:
                self._advance_active_sweeps(sweeps_advanced)
            except Exception as exc:
                errors.append(f"advance_sweeps: {exc}")

        if self._auto_dispatch_queued_runs_enabled:
            try:
                self._dispatch_queued_runs(ref_now, dispatched_runs)
            except Exception as exc:
                errors.append(f"dispatch_queued_runs: {exc}")

        if self._auto_promote_winners_enabled:
            try:
                self._auto_promote_winners(
                    ref_now,
                    promoted_runs,
                    promotion_requests_created,
                    transfer_drift_alerts,
                    alerts,
                )
            except Exception as exc:
                errors.append(f"auto_promote_winners: {exc}")

        try:
            budget_status = self._check_budget(ref_now, alerts)
        except Exception as exc:
            errors.append(f"budget_check: {exc}")

        return DaemonTickReport(
            tick_at=ref_now,
            reaped_runs=reaped_runs,
            pruned_runs=pruned_runs,
            gc_deleted_artifacts=gc_deleted,
            gc_freed_bytes=gc_freed_bytes,
            budget_status=budget_status,
            auto_ingested_files=auto_ingested_files,
            auto_ingested_runs=auto_ingested_runs,
            watchdog_alerts=alerts,
            dispatched_runs=dispatched_runs,
            autopilot_cycle=autopilot_cycle,
            promoted_runs=promoted_runs,
            promotion_requests_created=promotion_requests_created,
            literature_items_ingested=literature_items_ingested,
            sweeps_advanced=sweeps_advanced,
            transfer_drift_alerts=transfer_drift_alerts,
            errors=errors,
        )

    def run_forever(
        self,
        interval_sec: float = 15.0,
        *,
        max_ticks: int | None = None,
    ) -> list[DaemonTickReport]:
        """Run `run_once()` periodically until `stop()` is called or `max_ticks` is reached."""
        if interval_sec < 0.0:
            raise ValueError("interval_sec must be >= 0.0")
        if max_ticks is not None and max_ticks < 0:
            raise ValueError("max_ticks must be >= 0")

        self._stop_event.clear()
        reports: list[DaemonTickReport] = []
        while not self._stop_event.is_set():
            if max_ticks is not None and len(reports) >= max_ticks:
                break
            reports.append(self.run_once())
            if max_ticks is not None and len(reports) >= max_ticks:
                break
            if self._stop_event.wait(timeout=interval_sec):
                break
        return reports


__all__ = [
    "DaemonTickReport",
    "ReishiDaemon",
]
