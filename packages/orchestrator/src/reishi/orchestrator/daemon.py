"""Decoupled background orchestration daemon (`ReishiDaemon`) independent of any LLM/MCP client."""

from __future__ import annotations

import secrets
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExitClassification,
    ExperimentAxis,
    HardwareValidityFlag,
    RunStatus,
    RunTier,
    StorageMode,
    Verdict,
)
from reishi.common.flops import PowerLawFrontier
from reishi.common.paths import resolve_path
from reishi.connectors.auto_ingest import UniversalAutoIngester
from reishi.orchestrator.budget_and_reaper import (
    BudgetEnforcer,
    detect_deadlocked_runs,
    kill_process_tree,
)
from reishi.orchestrator.scoring import evaluate_scaling_decision
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.artifacts import ArtifactStore, create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import Experiment, FrontierAnchor, OperatorJournal, Run, WatchdogAlert
from reishi.storage.telemetry_query import DuckDBTelemetryReader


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
