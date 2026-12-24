"""Scoped ephemeral pull-worker relay service for Colab, Kaggle, and local workers."""

from __future__ import annotations

import base64
import binascii
import secrets
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from reishi.api.schemas import (
    RelayCheckpointResponse,
    RelayHandoffResponse,
    RelayJobItem,
    RelayPollResponse,
    RelayRegisterResponse,
    RelayTelemetryResponse,
)
from reishi.common.auth import RELAY_SECRET_KEY
from reishi.common.config import ReishiConfig
from reishi.common.enums import ConnectorKind, ExitClassification, RunStatus
from reishi.connectors.ephemeral_worker import (
    LeaseAuthError,
    WorkerLeaseClaims,
    WorkerLeaseManager,
    WorkerScope,
)
from reishi.storage.artifacts import (
    ArtifactIntegrityError,
    ArtifactStore,
    RetentionPolicy,
    create_artifact_store,
)
from reishi.storage.database import DatabaseManager
from reishi.storage.models import ClusterNode, Experiment, Run
from reishi.storage.parquet_schemas import TELEMETRY_TABLE_SCHEMAS, normalize_rows_to_table
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher


class RelayAuthError(PermissionError):
    """Raised on invalid, expired, missing-scope, or cross-run mismatched worker tokens."""


class RelayQuotaError(ValueError):
    """Raised when a Kaggle worker exceeds its configured weekly GPU/TPU quota."""


class RelayValidationError(ValueError):
    """Raised when a relay payload is malformed or references an unsupported table/connector."""


class RelayNotFoundError(LookupError):
    """Raised when a referenced run does not exist."""


_CONNECTOR_ALIASES: dict[str, ConnectorKind] = {
    "local_box": ConnectorKind.BARE_METAL,
}
_PULL_CONNECTORS: frozenset[ConnectorKind] = frozenset(
    {ConnectorKind.COLAB_PULL, ConnectorKind.KAGGLE_PULL}
)
_DEFAULT_WORKER_SCOPES: tuple[WorkerScope, ...] = (
    WorkerScope.POLL_JOB,
    WorkerScope.FETCH_PATCH,
    WorkerScope.UPLOAD_TELEMETRY,
    WorkerScope.UPLOAD_CHECKPOINT,
    WorkerScope.HEARTBEAT,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _normalize_connector_kind(raw: str) -> ConnectorKind:
    cleaned = raw.strip().lower()
    if cleaned in _CONNECTOR_ALIASES:
        return _CONNECTOR_ALIASES[cleaned]
    try:
        return ConnectorKind(cleaned)
    except ValueError as exc:
        valid = ", ".join(sorted({*(k.value for k in ConnectorKind), *_CONNECTOR_ALIASES}))
        raise RelayValidationError(
            f"Unsupported connector_kind {raw!r}; expected one of: {valid}"
        ) from exc


class EphemeralWorkerRelay:
    """Authenticates and serves pull-workers without exposing master DB or admin secrets."""

    def __init__(
        self,
        db: DatabaseManager,
        cfg: ReishiConfig,
        *,
        artifact_store: ArtifactStore | None = None,
        base_dir: Path | None = None,
        relay_secret: str | None = None,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._base_dir = base_dir
        self._artifact_store: ArtifactStore = (
            artifact_store
            if artifact_store is not None
            else create_artifact_store(cfg, base_dir=base_dir)
        )

        resolved_secret = cfg.resolve_secret(RELAY_SECRET_KEY, base_dir=base_dir) or ""
        effective_secret = (
            relay_secret.strip()
            if relay_secret and relay_secret.strip()
            else (resolved_secret or secrets.token_hex(32))
        )
        relay_cfg = cfg.connectors.ephemeral_relay
        self._lease_manager = WorkerLeaseManager(
            signing_secret=effective_secret,
            default_ttl_sec=relay_cfg.worker_token_ttl_sec,
            preempt_handoff_margin_sec=relay_cfg.preempt_handoff_margin_sec,
        )
        self._telemetry_lock = threading.Lock()
        self._writer = ParquetTelemetryWriter.from_config(cfg, base_dir=base_dir)
        self._flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=base_dir)

    def _default_allowed_tiers(self, kind: ConnectorKind) -> list[str]:
        if kind == ConnectorKind.COLAB_PULL:
            return [t.value for t in self._cfg.connectors.colab.allowed_tiers]
        if kind == ConnectorKind.KAGGLE_PULL:
            return [t.value for t in self._cfg.connectors.kaggle.allowed_tiers]
        configured = [t.value for t in self._cfg.runner.bare_metal_torchrun.allowed_tiers]
        if configured:
            return configured
        return [
            "T0_kernel_bench",
            "T0_probe",
            "opt_lr_sweep",
            "T1_proxy",
            "T2_sweep",
            "T3_validation",
            "wsd_cooldown",
            "midtrain_anneal",
            "posttrain_rlvr",
            "weight_meta_train",
        ]

    def _verify(
        self,
        token: str,
        *,
        required_scope: WorkerScope,
        required_run_id: str | None = None,
    ) -> WorkerLeaseClaims:
        try:
            claims = self._lease_manager.verify_token(
                token,
                required_scope=required_scope,
            )
        except LeaseAuthError as exc:
            raise RelayAuthError(str(exc)) from exc

        if required_run_id is not None and claims.run_id is not None and claims.run_id != required_run_id:
            raise RelayAuthError(
                f"Lease token is bound to run '{claims.run_id}', not '{required_run_id}'"
            )
        return claims

    def _verify_run_ownership(
        self,
        claims: WorkerLeaseClaims,
        run_id: str,
    ) -> str:
        """Return the archived hardware SKU after validating the worker assignment."""
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                raise RelayNotFoundError(f"Run '{run_id}' not found.")
            if claims.run_id is not None:
                if claims.run_id != run_id:
                    raise RelayAuthError(
                        f"Lease token is bound to run '{claims.run_id}', not '{run_id}'"
                    )
                if run.node_id is not None and run.node_id != claims.node_id:
                    raise RelayAuthError(
                        f"Run '{run_id}' is leased to worker '{run.node_id}', not '{claims.node_id}'"
                    )
            elif run.node_id != claims.node_id:
                raise RelayAuthError(
                    f"Run '{run_id}' is not leased to worker '{claims.node_id}'"
                )
            return run.hardware_sku

    def register_worker(
        self,
        *,
        worker_id: str,
        connector_kind: str,
        hardware_sku: str = "ephemeral-gpu",
        total_gpus: int = 1,
        free_gpus: int | None = None,
        allowed_tiers: Sequence[str] | None = None,
        requested_hours: float | None = None,
        weekly_quota_hours: float | None = None,
        weekly_quota_used_hours: float | None = None,
        session_ttl_sec: int | None = None,
    ) -> RelayRegisterResponse:
        """Register/refresh a worker in `reishi.cluster_nodes` and mint a scoped lease token."""
        cleaned_worker = worker_id.strip()
        if not cleaned_worker:
            raise RelayValidationError("worker_id must not be empty")
        if total_gpus < 1:
            raise RelayValidationError("total_gpus must be >= 1")

        kind = _normalize_connector_kind(connector_kind)
        dispatch_mode = "pull_ephemeral" if kind in _PULL_CONNECTORS else "push"
        eff_tiers = (
            list(dict.fromkeys(allowed_tiers))
            if allowed_tiers is not None
            else self._default_allowed_tiers(kind)
        )
        eff_free = total_gpus if free_gpus is None else min(total_gpus, max(0, free_gpus))
        now = _utc_now()
        ttl_sec = (
            session_ttl_sec
            if session_ttl_sec is not None
            else self._lease_manager.default_ttl_sec
        )
        expires_at = now + timedelta(seconds=ttl_sec)

        with self._db.session() as sess:
            node = sess.get(ClusterNode, cleaned_worker)
            eff_quota = weekly_quota_hours
            eff_used = weekly_quota_used_hours
            if node is not None:
                if eff_quota is None:
                    eff_quota = node.weekly_quota_hours
                if eff_used is None:
                    eff_used = node.weekly_quota_used_hours

            if kind == ConnectorKind.KAGGLE_PULL:
                quota_cap = (
                    eff_quota
                    if eff_quota is not None
                    else self._cfg.connectors.kaggle.default_weekly_gpu_quota_hours
                )
                used_hours = eff_used if eff_used is not None else 0.0
                req_hours = requested_hours if requested_hours is not None else (ttl_sec / 3600.0)
                allowed, remaining = self._lease_manager.check_kaggle_quota(
                    quota_cap,
                    used_hours,
                    req_hours,
                )
                if not allowed:
                    raise RelayQuotaError(
                        f"Kaggle weekly quota exceeded for '{cleaned_worker}': "
                        f"requested {req_hours:.2f}h, remaining {remaining:.2f}h "
                        f"of {quota_cap:.2f}h."
                    )
                eff_quota = quota_cap
                eff_used = used_hours
            elif eff_used is None:
                eff_used = 0.0

            if node is None:
                node = ClusterNode(
                    node_id=cleaned_worker,
                    connector_kind=kind.value,
                    dispatch_mode=dispatch_mode,
                    hardware_sku=hardware_sku,
                    allowed_tiers=eff_tiers,
                    total_gpus=total_gpus,
                    free_gpus=eff_free,
                    session_started_at=now,
                    session_expires_at=expires_at,
                    weekly_quota_hours=eff_quota,
                    weekly_quota_used_hours=eff_used,
                    health_status="healthy",
                    last_heartbeat_at=now,
                )
                sess.add(node)
            else:
                node.connector_kind = kind.value
                node.dispatch_mode = dispatch_mode
                node.hardware_sku = hardware_sku
                node.allowed_tiers = eff_tiers
                node.total_gpus = total_gpus
                node.free_gpus = eff_free
                node.session_started_at = now
                node.session_expires_at = expires_at
                node.weekly_quota_hours = eff_quota
                node.weekly_quota_used_hours = eff_used
                node.health_status = "healthy"
                node.last_heartbeat_at = now

            sess.flush()

        token, claims = self._lease_manager.issue_token(
            node_id=cleaned_worker,
            connector_kind=kind,
            scopes=_DEFAULT_WORKER_SCOPES,
            ttl_sec=ttl_sec,
            now=now,
        )
        return RelayRegisterResponse(
            worker_id=cleaned_worker,
            connector_kind=kind.value,
            token=token,
            expires_at=claims.expires_at.isoformat(),
            scopes=[s.value for s in claims.scopes],
        )

    def poll_job(
        self,
        token: str,
        *,
        allowed_tiers: Sequence[str] | None = None,
    ) -> RelayPollResponse:
        """Assign the oldest compatible `queued` run to the authenticated worker."""
        claims = self._verify(token, required_scope=WorkerScope.POLL_JOB)
        now = _utc_now()

        with self._db.session() as sess:
            node = sess.get(ClusterNode, claims.node_id)
            if allowed_tiers is not None:
                tier_filter = [t for t in allowed_tiers if t]
            elif node is not None and node.allowed_tiers:
                tier_filter = list(node.allowed_tiers)
            else:
                tier_filter = self._default_allowed_tiers(claims.connector_kind)

            stmt = sa.select(Run).where(Run.status == RunStatus.QUEUED.value)
            if tier_filter:
                stmt = stmt.where(Run.tier.in_(tier_filter))
            stmt = stmt.order_by(Run.created_at.asc(), Run.run_id.asc()).limit(1)
            run = sess.execute(stmt).scalar_one_or_none()
            if run is None:
                if node is not None:
                    node.last_heartbeat_at = now
                return RelayPollResponse(assigned=False, job=None)

            run.status = RunStatus.RUNNING.value
            run.node_id = claims.node_id
            if run.started_at is None:
                run.started_at = now
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(
                seconds=self._lease_manager.default_ttl_sec
            )

            if node is not None:
                node.last_heartbeat_at = now
                active = list(node.active_run_ids)
                if run.run_id not in active:
                    active.append(run.run_id)
                    node.active_run_ids = active

            experiment = sess.get(Experiment, run.experiment_id)
            config_json = dict(experiment.config_json) if experiment is not None else {}

            job = RelayJobItem(
                run_id=run.run_id,
                experiment_id=run.experiment_id,
                tier=run.tier,
                config_json=config_json,
            )
            sess.flush()

        return RelayPollResponse(assigned=True, job=job)

    def upload_telemetry(
        self,
        token: str,
        run_id: str,
        table_name: str,
        rows: Sequence[dict[str, Any]],
    ) -> RelayTelemetryResponse:
        """Validate scope & run ownership, force `run_id`, and flush rows to Parquet."""
        claims = self._verify(
            token,
            required_scope=WorkerScope.UPLOAD_TELEMETRY,
            required_run_id=run_id,
        )
        hardware_sku = self._verify_run_ownership(claims, run_id)

        if table_name not in TELEMETRY_TABLE_SCHEMAS:
            known = ", ".join(sorted(TELEMETRY_TABLE_SCHEMAS))
            raise RelayValidationError(
                f"Unknown telemetry table '{table_name}'. Known tables: {known}"
            )

        sanitized_rows: list[dict[str, Any]] = []
        timings: list[dict[str, Any]] = []
        for raw_row in rows:
            row_copy = dict(raw_row)
            if table_name == "cluster_goodput_windows":
                row_copy["node_id"] = claims.node_id
            else:
                # Force `run_id` server-side so workers can never spoof another run's telemetry.
                row_copy["run_id"] = run_id
            if table_name == "step_metrics" and "step_time_ms" in row_copy:
                # Notebook bridges send timing alongside loss in one request.
                elapsed = row_copy.pop("step_time_ms")
                rank = row_copy.pop("rank", 0)
                if elapsed is not None:
                    timings.append({
                        "run_id": run_id, "node_id": claims.node_id, "hardware_sku": hardware_sku,
                        "step": row_copy.get("step"), "ts": row_copy.get("ts"), "rank": rank,
                        "step_time_ms": elapsed,
                    })
            sanitized_rows.append(row_copy)

        if sanitized_rows:
            try:
                # Validate both batches before buffering either side of a paired observation.
                if timings:
                    normalize_rows_to_table(table_name, sanitized_rows)
                    normalize_rows_to_table("resource_profiles", timings)
                with self._telemetry_lock:
                    self._writer.write_rows(table_name, sanitized_rows)
                    self._writer.flush_table(table_name)
                    if timings:
                        self._writer.write_rows("resource_profiles", timings)
                        self._writer.flush_table("resource_profiles")
                    report = self._flusher.flush_once()
                    if report.failed_files:
                        raise RuntimeError(
                            f"Failed to flush telemetry segments: {report.failed_files}"
                        )
            except ValueError as exc:
                raise RelayValidationError(str(exc)) from exc

        now = _utc_now()
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is not None:
                run.heartbeat_at = now

        return RelayTelemetryResponse(
            accepted_rows=len(sanitized_rows),
            table_name=table_name,
        )

    def upload_checkpoint(
        self,
        token: str,
        run_id: str,
        step: int,
        payload_base64: str,
        *,
        retention_policy: str = "ephemeral",
    ) -> RelayCheckpointResponse:
        """Decode base64 checkpoint, persist atomically in ArtifactStore, and update `Run`."""
        claims = self._verify(
            token,
            required_scope=WorkerScope.UPLOAD_CHECKPOINT,
            required_run_id=run_id,
        )
        self._verify_run_ownership(claims, run_id)

        if step < 0:
            raise RelayValidationError("step must be non-negative")
        try:
            policy = RetentionPolicy(retention_policy)
        except ValueError as exc:
            valid = ", ".join(p.value for p in RetentionPolicy)
            raise RelayValidationError(
                f"Invalid retention_policy {retention_policy!r}; expected one of: {valid}"
            ) from exc

        try:
            data = base64.b64decode(payload_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise RelayValidationError(f"Invalid base64 checkpoint payload: {exc}") from exc

        artifact_key = f"runs/{run_id}/checkpoints/step_{step:09d}.bin"
        record = self._artifact_store.put_bytes(
            artifact_key,
            data,
            retention_policy=policy,
            run_id=run_id,
            step=step,
            kind="checkpoint",
            metadata={"uploaded_by_node": claims.node_id},
        )
        if not self._artifact_store.verify(record.key, expected_sha256=record.sha256):
            raise ArtifactIntegrityError(
                f"Checkpoint verification failed after upload for '{record.key}'"
            )

        now = _utc_now()
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                raise RelayNotFoundError(f"Run '{run_id}' not found.")
            run.checkpoint_uri = record.uri
            run.checkpoint_sha256 = record.sha256
            run.heartbeat_at = now
            meta = dict(run.preflight_report or {})
            meta["last_step"] = step
            run.preflight_report = meta

        return RelayCheckpointResponse(
            artifact_key=record.key,
            sha256=record.sha256,
            size_bytes=record.size_bytes,
        )

    def handoff_preempted(
        self,
        token: str,
        run_id: str,
        resume_step: int,
        *,
        reason: str = "preempted",
    ) -> RelayHandoffResponse:
        """Mark a run `preempted` with exact `resume_step` for seamless resume on another worker."""
        claims = self._verify(
            token,
            required_scope=WorkerScope.HEARTBEAT,
            required_run_id=run_id,
        )
        self._verify_run_ownership(claims, run_id)

        if resume_step < 0:
            raise RelayValidationError("resume_step must be non-negative")

        now = _utc_now()
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                raise RelayNotFoundError(f"Run '{run_id}' not found.")
            run.status = RunStatus.PREEMPTED.value
            run.exit_classification = ExitClassification.PREEMPTED.value
            run.exit_reason = f"{reason} (resume_step={resume_step})"
            run.heartbeat_at = now
            run.ended_at = now
            meta = dict(run.preflight_report or {})
            meta["resume_step"] = resume_step
            meta["last_step"] = resume_step
            meta["handoff_reason"] = reason
            run.preflight_report = meta

            node = sess.get(ClusterNode, claims.node_id)
            if node is not None:
                node.last_heartbeat_at = now
                if run_id in node.active_run_ids:
                    node.active_run_ids = [rid for rid in node.active_run_ids if rid != run_id]

        return RelayHandoffResponse(
            run_id=run_id,
            status="preempted",
            resume_step=resume_step,
        )

    def issue_run_scoped_token(
        self,
        node_id: str,
        connector_kind: ConnectorKind,
        run_id: str,
        *,
        ttl_sec: int | None = None,
    ) -> tuple[str, WorkerLeaseClaims]:
        """Helper to mint a strictly run-bound lease token for a specific leased run."""
        return self._lease_manager.issue_token(
            node_id=node_id,
            connector_kind=connector_kind,
            scopes=_DEFAULT_WORKER_SCOPES,
            run_id=run_id,
            ttl_sec=ttl_sec,
        )


__all__ = [
    "EphemeralWorkerRelay",
    "RelayAuthError",
    "RelayNotFoundError",
    "RelayQuotaError",
    "RelayValidationError",
]
