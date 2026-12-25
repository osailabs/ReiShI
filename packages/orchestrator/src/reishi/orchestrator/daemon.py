"""Decoupled background orchestration daemon (`ReishiDaemon`) independent of any LLM/MCP client."""

from __future__ import annotations

import math
import secrets
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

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
from reishi.connectors.github_connector import GitHubConnector
from reishi.connectors.literature_feed import ExternalLiteratureIngester, LiteratureItem
from reishi.connectors.model_providers import ModelProviderRouter
from reishi.connectors.webhooks import (
    WebhookEventKind,
    WebhookNotifier,
    WebhookSeverity,
)
from reishi.orchestrator.anti_goodhart import TransferDriftMonitor
from reishi.orchestrator.approvals import ApprovalService
from reishi.orchestrator.bare_metal import BareMetalRunnerAdapter
from reishi.orchestrator.budget_and_reaper import (
    BudgetEnforcer,
    detect_deadlocked_runs,
    kill_process_tree,
)
from reishi.orchestrator.harness_evolution import HarnessEvolutionService
from reishi.orchestrator.integrity import ArchiveIntegrityReport, IntegrityAuditor
from reishi.orchestrator.multi_agent import (
    MultiAgentOrchestrator,
    ingest_literature_batch_to_archive,
)
from reishi.orchestrator.operator_eval import OperatorEvaluationEngine
from reishi.orchestrator.pool_router import HeterogeneousPoolRouter
from reishi.orchestrator.promotion import PromotionPipeline
from reishi.orchestrator.protocol import RunSpec
from reishi.orchestrator.recursion import (
    RecursionCycleOptions,
    RecursiveFeedbackEngine,
    derive_dynamic_literature_queries,
    score_ideas_with_active_harness,
)
from reishi.orchestrator.scoring import evaluate_scaling_decision
from reishi.orchestrator.surrogate import ArchiveSurrogatePrior, compute_thread_saturation
from reishi.orchestrator.sweep_runner import SweepCoordinator
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import ArchiveRepository, FrontierSchedulePhase
from reishi.storage.artifacts import ArtifactStore, create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import ZoneBHarnessStore
from reishi.storage.integrity_logs import read_integrity_events
from reishi.storage.models import (
    AgentReview,
    ApprovalRequest,
    Experiment,
    FrontierAnchor,
    IdeaInbox,
    OperatorJournal,
    OperatorVersion,
    Run,
    WatchdogAlert,
)
from reishi.storage.run_evidence import load_run_evidence
from reishi.storage.telemetry_query import DuckDBTelemetryReader
from reishi.storage.verification import recorded_checks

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
    recursion_cycle: dict[str, Any] | None = None
    promoted_runs: list[str] = Field(default_factory=list)
    promotion_requests_created: list[str] = Field(default_factory=list)
    literature_items_ingested: int = Field(default=0, ge=0)
    sweeps_advanced: list[str] = Field(default_factory=list)
    transfer_drift_alerts: list[str] = Field(default_factory=list)
    integrity_critical_count: int = Field(default=0, ge=0)
    integrity_warning_count: int = Field(default=0, ge=0)
    integrity_blocked_promotions: list[str] = Field(default_factory=list)
    graduation_prs_opened: list[str] = Field(default_factory=list)
    meta_efficiency_snapshots_recorded: int = Field(default=0, ge=0)
    operator_evals_recorded: int = Field(default=0, ge=0)
    ideas_reranked_count: int = Field(default=0, ge=0)
    outcome_calibrations_recorded: int = Field(default=0, ge=0)
    protocol_drift_alerts: list[str] = Field(default_factory=list)
    webhooks_sent: int = Field(default=0, ge=0)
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
        integrity_auditor: IntegrityAuditor | None = None,
        webhook_notifier: WebhookNotifier | None = None,
        github_connector: GitHubConnector | None = None,
        enable_integrity_audit: bool = True,
        enable_meta_scoring: bool = True,
        enable_surrogate_ranking: bool = True,
        enable_outcome_calibration: bool = True,
        enable_recursion: bool = False,
        protocol_campaign_id: str | None = None,
        allow_protocol_change: bool = False,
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
        self._literature_queries_explicit = literature_queries is not None
        self._literature_queries: tuple[str, ...] = (
            tuple(literature_queries)
            if literature_queries is not None
            else _DEFAULT_LITERATURE_QUERIES
        )
        self._literature_ingester = literature_ingester
        self._integrity_auditor = integrity_auditor
        self._webhook_notifier = webhook_notifier
        self._github_connector = github_connector
        self._enable_integrity_audit = enable_integrity_audit
        self._enable_meta_scoring = enable_meta_scoring
        self._enable_surrogate_ranking = enable_surrogate_ranking
        self._enable_outcome_calibration = enable_outcome_calibration
        self._enable_recursion = enable_recursion
        self._protocol_campaign_id = protocol_campaign_id
        self._allow_protocol_change = allow_protocol_change
        self._harness_service: HarnessEvolutionService | None = None
        self._harness_store: ZoneBHarnessStore | None = None
        self._archive = ArchiveRepository(self._db)
        self._stop_event = threading.Event()
        self._pruned_run_ids: set[str] = set()
        self._notified_critical_finding_ids: set[str] = set()
        self._last_meta_snapshot_completed_runs: int = -1
        self._auto_calibrated_finding_ids: set[str] = set()
        self._enforcer = BudgetEnforcer(cfg, self._db)

    def _effective_integrity_base_dir(self) -> Path | None:
        if self._base_dir is not None:
            return self._base_dir
        local_root_path = Path(self._cfg.artifact_store.local_root).expanduser()
        if local_root_path.is_absolute():
            return local_root_path.resolve().parent
        return None

    def _get_integrity_auditor(self) -> IntegrityAuditor:
        if self._integrity_auditor is None:
            self._integrity_auditor = IntegrityAuditor(
                self._db,
                telemetry_reader=self._telemetry_reader,
                cfg=self._cfg,
                base_dir=self._effective_integrity_base_dir(),
                artifact_store=self._artifact_store,
            )
        return self._integrity_auditor

    def _get_webhook_notifier(self) -> WebhookNotifier | None:
        if self._webhook_notifier is not None:
            return self._webhook_notifier
        if self._cfg.notifications.enabled:
            self._webhook_notifier = WebhookNotifier(self._cfg, base_dir=self._base_dir)
            return self._webhook_notifier
        return None

    def _send_webhook(
        self,
        event_kind: WebhookEventKind,
        *,
        title: str,
        message: str,
        severity: WebhookSeverity = "info",
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        notifier = self._get_webhook_notifier()
        if notifier is None:
            return False
        res = notifier.send_event(
            event_kind,
            title=title,
            message=message,
            severity=severity,
            metadata=metadata,
        )
        return res.delivered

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
                if False in recorded_checks(run).values():
                    continue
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
                "SELECT step, tokens_seen, direct_flops, val_bpb_overall, "
                "frontier_delta_slope, frontier_z_score "
                f"FROM step_metrics WHERE run_id = '{_esc(run_id)}' "
                "ORDER BY step DESC LIMIT 1",
                limit=1,
            )
            if not res.rows:
                continue
            step, tokens_seen, direct_flops, cand_bpb, slope, z_score = res.rows[0]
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
            if load_run_evidence(self._telemetry_reader, [run_id])[run_id].has_eval_conflicts:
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
                    changed_paths=preflight.get("changed_paths", preflight.get("matched_paths", [])),
                    idempotency_key=info.idempotency_key,
                )
                gate = self._runner_adapter.run_preflight(spec)
                with self._db.session() as sess:
                    run = sess.get(Run, run_id)
                    if run is None or run.status != RunStatus.QUEUED.value or run.node_id is not None:
                        continue
                    prior_failed = False in recorded_checks(run).values()
                    run.preflight_report = {
                        **run.preflight_report,
                        "dispatch_preflight": gate.model_dump(mode="json"),
                    }
                    if not gate.passed or prior_failed or False in recorded_checks(run).values():
                        run.status = RunStatus.FAILED.value
                        run.ended_at = ref_now
                        run.exit_classification = (
                            gate.exit_classification or ExitClassification.PREFLIGHT_REJECTED
                        ).value
                        run.exit_reason = "Dispatch stopped by failed preflight verification."
                        sess.add(OperatorJournal(
                            session_id="reishi-daemon", agent_role="orchestrator",
                            action_type="handoff_note", summary=f"Preflight rejected run '{run_id}'.",
                            rationale=run.exit_classification, related_experiment_ids=[exp_id],
                            related_run_ids=[run_id],
                        ))
                        continue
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

    def _get_harness_store(self) -> ZoneBHarnessStore:
        if self._harness_store is None:
            self._harness_store = ZoneBHarnessStore(
                self._cfg,
                base_dir=self._effective_integrity_base_dir(),
                artifact_store=self._artifact_store,
            )
        return self._harness_store

    def _run_autopilot_cycle(self) -> dict[str, Any]:
        self._telemetry_reader.refresh()
        orch = MultiAgentOrchestrator(
            self._cfg,
            self._db,
            self._archive,
            router=self._router,
            harness_store=self._get_harness_store(),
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

    def _run_integrity_audit(
        self,
        alerts: list[str],
        webhooks_counter: list[int],
    ) -> ArchiveIntegrityReport | None:
        with self._db.session() as sess:
            has_runs = sess.execute(sa.select(Run.run_id).limit(1)).first() is not None
            has_exps = (
                True
                if has_runs
                else sess.execute(sa.select(Experiment.experiment_id).limit(1)).first() is not None
            )
        if not (has_runs or has_exps):
            return None

        auditor = self._get_integrity_auditor()
        persist_alerts = self._db.role != DatabaseRole.MCP_READONLY
        self._telemetry_reader.refresh()
        report = auditor.audit_archive(
            include_info=False,
            persist_alerts=persist_alerts,
            learn=True,
            event_source="daemon_tick",
        )
        for alert_id in report.persisted_alert_ids:
            if alert_id not in alerts:
                alerts.append(alert_id)

        new_criticals = [
            f
            for f in report.findings
            if f.severity == "critical"
            and f.dismissed_as is None
            and f.finding_id not in self._notified_critical_finding_ids
        ]
        if new_criticals:
            for f in new_criticals:
                self._notified_critical_finding_ids.add(f.finding_id)
            lines = [
                f"- [{f.rule_id}] {f.entity_type} `{f.entity_id}`: {f.title}"
                for f in new_criticals[:8]
            ]
            if len(new_criticals) > 8:
                lines.append(f"...and {len(new_criticals) - 8} more critical finding(s).")
            if self._send_webhook(
                "critical_integrity",
                title=f"{len(new_criticals)} Critical Integrity Violation(s) Detected",
                message="\n".join(lines),
                severity="critical",
                metadata={
                    "critical_count": report.critical_count,
                    "warning_count": report.warning_count,
                    "overall_trust_score": f"{report.overall_trust_score:.1f}",
                    "rule_ids": ", ".join(sorted({f.rule_id for f in new_criticals})[:6]),
                    "entity_ids": ", ".join(f.entity_id for f in new_criticals[:5]),
                },
            ):
                webhooks_counter[0] += 1

        return report

    def _refresh_meta_and_operator_scores(
        self,
        ref_now: datetime,
    ) -> tuple[int, int]:
        if self._db.role not in (DatabaseRole.ORCHESTRATOR, DatabaseRole.HUMAN_ADMIN):
            return 0, 0

        with self._db.session() as sess:
            completed_count = int(
                sess.execute(
                    sa.select(sa.func.count())
                    .select_from(Run)
                    .where(Run.status == RunStatus.COMPLETED.value)
                ).scalar_one()
            )
            if completed_count <= 0 or completed_count == self._last_meta_snapshot_completed_runs:
                return 0, 0
            active_operator_ids = list(
                sess.execute(
                    sa.select(OperatorVersion.operator_version_id)
                    .where(OperatorVersion.status == "active")
                    .order_by(OperatorVersion.created_at.asc())
                ).scalars()
            )

        TransferDriftMonitor(self._db).compute_meta_efficiency_snapshot(
            self._cfg,
            now=ref_now,
            persist=True,
        )
        meta_recorded = 1

        op_evals_recorded = 0
        if active_operator_ids:
            eval_engine = OperatorEvaluationEngine(self._db)
            for op_id in active_operator_ids:
                eval_engine.evaluate_operator_from_archive(op_id, persist=True)
                op_evals_recorded += 1

        self._last_meta_snapshot_completed_runs = completed_count
        return meta_recorded, op_evals_recorded

    def _rank_idea_inbox_with_surrogate(self) -> int:
        if self._db.role == DatabaseRole.MCP_READONLY:
            return 0

        with self._db.session() as sess:
            queued_ids = list(
                sess.execute(
                    sa.select(IdeaInbox.idea_id)
                    .where(IdeaInbox.status == "queued")
                    .order_by(IdeaInbox.priority.desc(), IdeaInbox.created_at.asc())
                ).scalars()
            )
            if not queued_ids:
                return 0
            ref_runs = list(
                sess.execute(
                    sa.select(Run.direct_flops, Run.n_active_params, Run.m_flop).where(
                        Run.status == RunStatus.COMPLETED.value
                    )
                ).all()
            )

        surrogate = ArchiveSurrogatePrior()
        surrogate.fit_from_archive(self._db)
        sat_report = compute_thread_saturation(self._db)

        has_saturation_signal = any(t.saturation_score > 0.0 for t in sat_report.saturated_threads)
        if not surrogate.is_fitted and not has_saturation_signal:
            return 0

        flops_vals = [
            float(r[0]) for r in ref_runs if r[0] is not None and math.isfinite(float(r[0])) and float(r[0]) > 0.0
        ]
        param_vals = [int(r[1]) for r in ref_runs if r[1] is not None and int(r[1]) > 0]
        m_vals = [
            float(r[2]) for r in ref_runs if r[2] is not None and math.isfinite(float(r[2])) and float(r[2]) > 0.0
        ]
        ref_flops = sorted(flops_vals)[len(flops_vals) // 2] if flops_vals else 1.0e16
        ref_params = sorted(param_vals)[len(param_vals) // 2] if param_vals else 100_000_000
        incumbent_best_m = max(m_vals) if m_vals else 1.0

        sat_by_thread_id = {t.thread_id: t for t in sat_report.saturated_threads}
        axis_sat_scores: dict[str, float] = {}
        saturated_axes: set[str] = set()
        for t in sat_report.saturated_threads:
            prev = axis_sat_scores.get(t.axis, 0.0)
            if t.saturation_score > prev:
                axis_sat_scores[t.axis] = t.saturation_score
            if t.should_pivot:
                saturated_axes.add(t.axis)
        pivot_axes = set(sat_report.recommended_pivot_axes)

        updated_count = 0
        with self._db.session() as sess:
            queued_rows = list(
                sess.execute(
                    sa.select(IdeaInbox)
                    .where(IdeaInbox.status == "queued")
                    .order_by(IdeaInbox.priority.desc(), IdeaInbox.created_at.asc())
                ).scalars()
            )
            for idea in queued_rows:
                report_dict = dict(idea.prior_art_report or {})
                raw_base = report_dict.get("surrogate_base_priority")
                if (
                    isinstance(raw_base, (int, float))
                    and not isinstance(raw_base, bool)
                    and math.isfinite(float(raw_base))
                ):
                    base_priority = float(raw_base)
                else:
                    base_priority = float(idea.priority)

                axis = (idea.axis or "architecture").strip() or "architecture"
                raw_thread_id = report_dict.get("thread_id")
                thread_id = (
                    raw_thread_id.strip()
                    if isinstance(raw_thread_id, str) and raw_thread_id.strip()
                    else None
                )

                raw_cfg = report_dict.get("config_features") or report_dict.get(
                    "proposed_config_diff"
                )
                cfg_feats: dict[str, float] = {}
                if isinstance(raw_cfg, dict):
                    for k, v in raw_cfg.items():
                        if (
                            not isinstance(v, bool)
                            and isinstance(v, (int, float))
                            and math.isfinite(float(v))
                        ):
                            cfg_feats[str(k)] = float(v)

                surrogate_delta = 0.0
                pred_m_flop: float | None = None
                pred_ei: float | None = None
                pred_stab: float | None = None
                if surrogate.is_fitted:
                    pred = surrogate.predict(
                        axis=axis,
                        direct_flops=ref_flops,
                        n_active_params=ref_params,
                        config_features=cfg_feats,
                        incumbent_best_m_flop=incumbent_best_m,
                    )
                    pred_m_flop = pred.predicted_m_flop
                    pred_ei = pred.expected_improvement
                    pred_stab = pred.stability_prob
                    if (
                        pred.predicted_m_flop is not None
                        and math.isfinite(pred.predicted_m_flop)
                        and pred.predicted_m_flop > 0.0
                    ):
                        log_m = math.log(pred.predicted_m_flop)
                        ei_val = (
                            float(pred.expected_improvement)
                            if pred.expected_improvement is not None
                            and math.isfinite(pred.expected_improvement)
                            else 0.0
                        )
                        raw_delta = 30.0 * log_m * pred.stability_prob + 20.0 * ei_val
                        surrogate_delta = max(-35.0, min(45.0, raw_delta))

                matched_thread = sat_by_thread_id.get(thread_id) if thread_id else None
                saturation_penalty = 0.0
                is_saturated = False
                sat_score = 0.0
                if matched_thread is not None:
                    sat_score = matched_thread.saturation_score
                    if matched_thread.should_pivot:
                        saturation_penalty = 20.0 + 15.0 * sat_score
                        is_saturated = True
                    elif sat_score > 0.0:
                        saturation_penalty = 10.0 * sat_score
                elif axis in saturated_axes:
                    sat_score = axis_sat_scores.get(axis, 1.0)
                    saturation_penalty = 20.0 + 15.0 * sat_score
                    is_saturated = True
                elif axis in axis_sat_scores and axis_sat_scores[axis] > 0.0:
                    sat_score = axis_sat_scores[axis]
                    saturation_penalty = 10.0 * sat_score

                pivot_bonus = 8.0 if (saturated_axes and axis in pivot_axes) else 0.0
                harness_item = {
                    "axis": axis,
                    "predicted_gain": (
                        math.log(pred_m_flop)
                        if pred_m_flop is not None and math.isfinite(pred_m_flop) and pred_m_flop > 0.0
                        else 0.0
                    ),
                    "novelty_score": 0.85 if str(report_dict.get("classification") or "novel") == "novel" else 0.55,
                    "headroom_score": 0.7 if axis in pivot_axes else 0.5,
                    "risk_penalty": max(
                        0.0,
                        min(1.0, (1.0 - (pred_stab if pred_stab is not None else 0.85)) + 0.3 * sat_score),
                    ),
                }
                h_scores, h_ver_id = score_ideas_with_active_harness(
                    self._get_harness_store(), [harness_item]
                )
                harness_ranker_score = h_scores[0] if h_scores else None
                harness_bonus = (
                    max(-8.0, min(8.0, 8.0 * harness_ranker_score))
                    if harness_ranker_score is not None and h_ver_id != "h0"
                    else 0.0
                )
                raw_score = (
                    base_priority + surrogate_delta + harness_bonus - saturation_penalty + pivot_bonus
                )
                upper_bound = max(100.0, base_priority)
                bounded_score = (
                    max(1.0, min(upper_bound, raw_score))
                    if math.isfinite(raw_score)
                    else max(1.0, min(upper_bound, base_priority))
                )
                new_priority = round(bounded_score)

                ranking_meta: dict[str, Any] = {
                    "score": round(bounded_score, 3),
                    "surrogate_delta": round(surrogate_delta, 3),
                    "harness_version_id": h_ver_id,
                    "harness_ranker_score": (
                        round(harness_ranker_score, 4) if harness_ranker_score is not None else None
                    ),
                    "saturation_penalty": round(saturation_penalty, 3),
                    "pivot_bonus": round(pivot_bonus, 3),
                    "is_saturated": is_saturated,
                    "saturation_score": round(sat_score, 4),
                    "predicted_m_flop": (
                        round(pred_m_flop, 4)
                        if pred_m_flop is not None and math.isfinite(pred_m_flop)
                        else None
                    ),
                    "expected_improvement": (
                        round(pred_ei, 5)
                        if pred_ei is not None and math.isfinite(pred_ei)
                        else None
                    ),
                    "stability_prob": (
                        round(pred_stab, 4)
                        if pred_stab is not None and math.isfinite(pred_stab)
                        else None
                    ),
                }
                changed = new_priority != idea.priority
                if changed or report_dict.get("surrogate_ranking") != ranking_meta:
                    report_dict["surrogate_base_priority"] = round(base_priority)
                    report_dict["surrogate_ranking"] = ranking_meta
                    idea.prior_art_report = report_dict
                if changed:
                    idea.priority = new_priority
                    updated_count += 1

        return updated_count

    def _calibrate_integrity_from_outcomes(
        self,
        integrity_report: ArchiveIntegrityReport | None,
    ) -> int:
        with self._db.session() as sess:
            term_exps = list(
                sess.execute(
                    sa.select(Experiment.experiment_id, Experiment.verdict).where(
                        Experiment.verdict.in_(
                            (Verdict.REFUTED.value, Verdict.INVALID.value)
                        )
                    )
                ).all()
            )
            if not term_exps:
                return 0
            exp_verdict_by_id: dict[str, str] = {
                str(eid): str(verdict) for eid, verdict in term_exps
            }
            run_rows = list(
                sess.execute(
                    sa.select(Run.run_id, Run.experiment_id).where(
                        Run.experiment_id.in_(list(exp_verdict_by_id.keys()))
                    )
                ).all()
            )
            run_verdict_by_id: dict[str, str] = {
                str(rid): exp_verdict_by_id[str(eid)]
                for rid, eid in run_rows
                if str(eid) in exp_verdict_by_id
            }

        auditor = self._get_integrity_auditor()
        learned_model = auditor.get_learned_model()
        already_calibrated: set[str] = (
            {fb.finding_id for fb in learned_model.feedback_history}
            | set(learned_model.dismissed_finding_ids.keys())
            | self._auto_calibrated_finding_ids
        )

        candidates: dict[
            str, tuple[str, Literal["run", "experiment", "archive"], str]
        ] = {}
        if integrity_report is not None:
            for f in integrity_report.findings:
                if f.severity in ("critical", "warning") and f.dismissed_as is None:
                    candidates[f.finding_id] = (f.rule_id, f.entity_type, f.entity_id)

        logged_events = read_integrity_events(
            self._cfg,
            base_dir=self._effective_integrity_base_dir(),
            log_dir=auditor.event_logger.log_dir,
            include_remote=False,
            include_learned_model_backfill=False,
        )
        for ev in logged_events:
            if (
                ev.event_kind == "finding"
                and ev.finding_id
                and ev.severity in ("critical", "warning")
                and ev.dismissed_as is None
            ):
                candidates.setdefault(
                    ev.finding_id,
                    (ev.rule_id, ev.entity_type, ev.entity_id),
                )

        calibrated_count = 0
        for finding_id, (rule_id, entity_type, entity_id) in sorted(candidates.items()):
            if calibrated_count >= 20:
                break
            if finding_id in already_calibrated:
                continue
            verdict_str: str | None = None
            if entity_type == "experiment":
                verdict_str = exp_verdict_by_id.get(entity_id)
            elif entity_type == "run":
                verdict_str = run_verdict_by_id.get(entity_id)
            if verdict_str is None:
                continue

            auditor.record_feedback(
                finding_id=finding_id,
                rule_id=rule_id,
                entity_type=entity_type,
                entity_id=entity_id,
                verdict="confirmed_catch",
                note=f"Auto-calibrated from terminal experiment verdict '{verdict_str}'.",
                recorded_by="outcome_auto_calibrator",
            )
            self._auto_calibrated_finding_ids.add(finding_id)
            already_calibrated.add(finding_id)
            calibrated_count += 1

        return calibrated_count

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
        extra_evidence: dict[str, Any] | None = None,
        webhook_severity: WebhookSeverity = "info",
        webhooks_counter: list[int] | None = None,
    ) -> None:
        approval_id: str | None = None
        evidence: dict[str, Any] = {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "m_flop": m_flop,
            "skeptic_summary": skeptic_summary,
            "reason": reason,
            "db_role": self._db.role.value,
        }
        if extra_evidence:
            evidence.update(extra_evidence)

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
                evidence_json=evidence,
                status="pending",
                created_at=ref_now,
                expires_at=ref_now + timedelta(hours=self._cfg.budget.approval_timeout_hours),
            )
            sess.add(req)
            sess.flush()
            approval_id = req.approval_id
            promotion_requests_created.append(approval_id)

        if approval_id is not None and self._send_webhook(
            "approval_requested",
            title=f"Approval Requested: Frontier Promotion ({run_id})",
            message=(
                f"Frontier promotion for run `{run_id}` (M_FLOP={m_flop:.3f}x) "
                f"requires review: {reason}"
            ),
            severity=webhook_severity,
            metadata={
                "approval_id": approval_id,
                "run_id": run_id,
                "experiment_id": experiment_id,
                "m_flop": f"{m_flop:.3f}x",
                "integrity_blocked": str(bool(evidence.get("integrity_blocked"))),
            },
        ) and webhooks_counter is not None:
            webhooks_counter[0] += 1

    def _auto_promote_winners(
        self,
        ref_now: datetime,
        promoted_runs: list[str],
        promotion_requests_created: list[str],
        transfer_drift_alerts: list[str],
        alerts: list[str],
        *,
        integrity_report: ArchiveIntegrityReport | None = None,
        integrity_blocked_promotions: list[str] | None = None,
        graduation_prs_opened: list[str] | None = None,
        webhooks_counter: list[int] | None = None,
        errors: list[str] | None = None,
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

            if self._cfg.rsi.enable_integrity_promotion_gate:
                auditor = self._get_integrity_auditor()
                summary = (
                    integrity_report.run_summaries.get(run_id)
                    if integrity_report is not None
                    else None
                )
                if summary is None:
                    summary = auditor.audit_run(
                        run_id,
                        include_info=False,
                        learn=False,
                        event_source="promotion_gate",
                    )
                if summary.critical_count > 0:
                    if integrity_blocked_promotions is not None:
                        integrity_blocked_promotions.append(run_id)
                    crit_findings = [
                        f.model_dump(mode="json")
                        for f in summary.findings
                        if f.severity == "critical" and f.dismissed_as is None
                    ][:5]
                    rule_summary = (
                        ", ".join(sorted({str(f["rule_id"]) for f in crit_findings}))
                        or "critical_integrity_violation"
                    )
                    self._create_promotion_approval_request(
                        run_id=run_id,
                        experiment_id=exp_id,
                        m_flop=m_flop,
                        wallclock_gpu_hours=info.wallclock_gpu_hours,
                        skeptic_summary=skeptic_summary,
                        reason=(
                            f"Blocked by Integrity Promotion Gate: {summary.critical_count} "
                            f"critical finding(s) ({rule_summary}); "
                            f"trust_score={summary.trust_score:.1f}."
                        ),
                        ref_now=ref_now,
                        promotion_requests_created=promotion_requests_created,
                        extra_evidence={
                            "integrity_blocked": True,
                            "integrity_trust_score": summary.trust_score,
                            "critical_findings": crit_findings,
                        },
                        webhook_severity="warning",
                        webhooks_counter=webhooks_counter,
                    )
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
                    if (
                        self._send_webhook(
                            "frontier_promotion",
                            title=f"Frontier Promoted: {outcome.new_version_tag or run_id}",
                            message=(
                                f"Run `{run_id}` auto-promoted to active frontier "
                                f"({outcome.new_version_tag or outcome.new_anchor_id}) "
                                f"with M_FLOP={m_flop:.3f}x, M_wallclock={m_wallclock:.3f}x."
                            ),
                            severity="success",
                            metadata={
                                "run_id": run_id,
                                "experiment_id": exp_id,
                                "anchor_id": outcome.new_anchor_id or "",
                                "version_tag": outcome.new_version_tag or "",
                                "m_flop": f"{m_flop:.3f}x",
                                "m_wallclock": f"{m_wallclock:.3f}x",
                            },
                        )
                        and webhooks_counter is not None
                    ):
                        webhooks_counter[0] += 1

                    if self._cfg.github.auto_open_graduation_prs:
                        try:
                            notifier = self._get_webhook_notifier()
                            auditor = self._get_integrity_auditor()
                            approval_svc = ApprovalService(
                                self._cfg,
                                self._db,
                                archive=self._archive,
                                telemetry_reader=self._telemetry_reader,
                                integrity_auditor=auditor,
                                webhook_notifier=notifier,
                                github_connector=self._github_connector,
                                base_dir=self._effective_integrity_base_dir(),
                            )
                            pr_outcome = approval_svc.open_graduation_pr_for_run(
                                run_id=run_id,
                                experiment_id_or_code=exp_id,
                                skeptic_summary=skeptic_summary,
                            )
                            if pr_outcome.opened and pr_outcome.pr_url:
                                if graduation_prs_opened is not None:
                                    graduation_prs_opened.append(pr_outcome.pr_url)
                                if (
                                    webhooks_counter is not None
                                    and notifier is not None
                                    and notifier.is_event_enabled("graduation_pr")
                                    and bool(notifier.status().get("configured"))
                                ):
                                    webhooks_counter[0] += 1
                        except Exception as exc:
                            if errors is not None:
                                errors.append(f"graduation_pr({run_id}): {exc}")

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
                        webhooks_counter=webhooks_counter,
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
                    webhooks_counter=webhooks_counter,
                )

    def _sync_literature(self, ref_now: datetime) -> int:
        _ = ref_now
        if not self._cfg.rsi.enable_external_literature_feed:
            return 0
        queries = (
            self._literature_queries
            if self._literature_queries_explicit
            else tuple(derive_dynamic_literature_queries(self._db, self._telemetry_reader))
        )
        if not queries:
            return 0

        def _fetch_and_ingest(ingester: ExternalLiteratureIngester) -> int:
            items: list[LiteratureItem] = []
            seen_urls: set[str] = set()
            for query in queries:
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
        recursion_cycle: dict[str, Any] | None = None
        promoted_runs: list[str] = []
        promotion_requests_created: list[str] = []
        literature_items_ingested = 0
        sweeps_advanced: list[str] = []
        transfer_drift_alerts: list[str] = []
        integrity_report: ArchiveIntegrityReport | None = None
        integrity_critical_count = 0
        integrity_warning_count = 0
        integrity_blocked_promotions: list[str] = []
        graduation_prs_opened: list[str] = []
        meta_efficiency_snapshots_recorded = 0
        operator_evals_recorded = 0
        ideas_reranked_count = 0
        outcome_calibrations_recorded = 0
        protocol_drift_alerts: list[str] = []
        webhooks_counter = [0]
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

        if self._enable_integrity_audit:
            try:
                integrity_report = self._run_integrity_audit(alerts, webhooks_counter)
                if integrity_report is not None:
                    integrity_critical_count = integrity_report.critical_count
                    integrity_warning_count = integrity_report.warning_count
            except Exception as exc:
                errors.append(f"integrity_audit: {exc}")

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

        if self._enable_surrogate_ranking and self._cfg.rsi.enable_surrogate_idea_ranking:
            try:
                ideas_reranked_count = self._rank_idea_inbox_with_surrogate()
            except Exception as exc:
                errors.append(f"surrogate_idea_ranking: {exc}")

        if self._enable_autopilot:
            protocol_ok = True
            if self._protocol_campaign_id:
                try:
                    if self._harness_service is None:
                        self._harness_service = HarnessEvolutionService(
                            self._cfg,
                            self._db,
                            telemetry_reader=self._telemetry_reader,
                            base_dir=self._effective_integrity_base_dir(),
                            artifact_store=self._artifact_store,
                        )
                    pver = self._harness_service.verify_protocol(
                        self._protocol_campaign_id,
                        allow_protocol_change=self._allow_protocol_change,
                    )
                    if pver.exists and not pver.matched:
                        protocol_ok = False
                        protocol_drift_alerts.append(pver.detail)
                        alerts.append(pver.detail)
                except Exception as exc:
                    errors.append(f"protocol_verify: {exc}")
            if protocol_ok:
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
                    integrity_report=integrity_report,
                    integrity_blocked_promotions=integrity_blocked_promotions,
                    graduation_prs_opened=graduation_prs_opened,
                    webhooks_counter=webhooks_counter,
                    errors=errors,
                )
            except Exception as exc:
                errors.append(f"auto_promote_winners: {exc}")

        if self._enable_meta_scoring:
            try:
                (
                    meta_efficiency_snapshots_recorded,
                    operator_evals_recorded,
                ) = self._refresh_meta_and_operator_scores(ref_now)
            except Exception as exc:
                errors.append(f"meta_scoring: {exc}")

        if (
            self._enable_outcome_calibration
            and self._cfg.rsi.enable_outcome_integrity_calibration
        ):
            try:
                outcome_calibrations_recorded = self._calibrate_integrity_from_outcomes(
                    integrity_report
                )
            except Exception as exc:
                errors.append(f"outcome_calibration: {exc}")

        if self._enable_recursion:
            try:
                rec_engine = RecursiveFeedbackEngine(
                    self._cfg,
                    self._db,
                    telemetry_reader=self._telemetry_reader,
                    base_dir=self._effective_integrity_base_dir(),
                    artifact_store=self._artifact_store,
                    harness_store=self._get_harness_store(),
                    integrity_auditor=self._integrity_auditor,
                    router=self._router,
                )
                rec_out = rec_engine.run_cycle(
                    RecursionCycleOptions(
                        trigger="daemon_tick",
                        auto_ingest=False,
                        rerank_inbox=False,
                        sync_literature=False,
                    )
                )
                recursion_cycle = rec_out.model_dump(mode="json")
            except Exception as exc:
                errors.append(f"recursion_cycle: {exc}")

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
            recursion_cycle=recursion_cycle,
            promoted_runs=promoted_runs,
            promotion_requests_created=promotion_requests_created,
            literature_items_ingested=literature_items_ingested,
            sweeps_advanced=sweeps_advanced,
            transfer_drift_alerts=transfer_drift_alerts,
            integrity_critical_count=integrity_critical_count,
            integrity_warning_count=integrity_warning_count,
            integrity_blocked_promotions=integrity_blocked_promotions,
            graduation_prs_opened=graduation_prs_opened,
            meta_efficiency_snapshots_recorded=meta_efficiency_snapshots_recorded,
            operator_evals_recorded=operator_evals_recorded,
            ideas_reranked_count=ideas_reranked_count,
            outcome_calibrations_recorded=outcome_calibrations_recorded,
            protocol_drift_alerts=protocol_drift_alerts,
            webhooks_sent=webhooks_counter[0],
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
