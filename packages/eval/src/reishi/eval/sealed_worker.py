"""Isolated `HUMAN_ADMIN`-only worker for `sealed_audit` holdout evaluations and divergence alerts."""

from __future__ import annotations

import math

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict

from reishi.common.flops import nll_to_bpb, nll_to_log_ppl
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.models import SealedDivergenceAlert, SealedEvalResult

VALID_TRIGGER_REASONS: frozenset[str] = frozenset(
    {"scheduled_periodic", "promotion_candidate", "tier3_milestone", "manual"}
)


class SealedAuditOutcome(BaseModel):
    """Result returned after recording a holdout evaluation strictly in `sealed_audit`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    audit_id: str
    run_id: str
    step: int
    sealed_suite_id: str
    dev_bpb: float | None
    sealed_bpb: float
    dev_vs_sealed_gap_bpb: float | None
    alert_triggered: bool
    alert_severity: str | None
    alert_id: str | None


class SealedAuditWorker:
    """Strictly isolated holdout auditor that writes ONLY to `sealed_audit.*` tables.

    Refuses instantiation unless `db.role == DatabaseRole.HUMAN_ADMIN`. Never writes
    sealed holdout scores to Parquet telemetry or `reishi.*` tables.
    """

    def __init__(
        self,
        db: DatabaseManager,
        *,
        warning_gap_bpb: float = 0.02,
        critical_gap_bpb: float = 0.05,
    ) -> None:
        if db.role != DatabaseRole.HUMAN_ADMIN:
            raise RolePermissionError(
                f"SealedAuditWorker requires DatabaseRole.HUMAN_ADMIN, got '{db.role.value}'."
            )
        if warning_gap_bpb <= 0.0 or critical_gap_bpb <= 0.0:
            raise ValueError("warning_gap_bpb and critical_gap_bpb must be positive")
        if warning_gap_bpb > critical_gap_bpb:
            raise ValueError("warning_gap_bpb must not exceed critical_gap_bpb")

        self._db = db
        self.warning_gap_bpb = warning_gap_bpb
        self.critical_gap_bpb = critical_gap_bpb

    def record_sealed_eval(
        self,
        run_id: str,
        step: int,
        sealed_suite_id: str,
        eval_harness_sha: str,
        trigger_reason: str,
        *,
        nll_sum: float,
        byte_count: int,
        token_count: int | None = None,
        dev_bpb: float | None = None,
    ) -> SealedAuditOutcome:
        """Score and persist a holdout evaluation strictly in `sealed_audit.eval_results`.

        Triggers a `SealedDivergenceAlert` when `sealed_bpb - dev_bpb` meets or exceeds
        `warning_gap_bpb` (`warning`) or `critical_gap_bpb` (`critical`).
        """
        if trigger_reason not in VALID_TRIGGER_REASONS:
            known = ", ".join(sorted(VALID_TRIGGER_REASONS))
            raise ValueError(
                f"Invalid trigger_reason {trigger_reason!r}; expected one of: {known}"
            )
        if step < 0:
            raise ValueError("step must be non-negative")
        if not math.isfinite(nll_sum):
            raise ValueError("nll_sum must be finite")
        if dev_bpb is not None and not math.isfinite(dev_bpb):
            raise ValueError("dev_bpb must be finite")

        sealed_bpb = nll_to_bpb(nll_sum, byte_count)
        log_ppl = nll_to_log_ppl(nll_sum, token_count) if token_count is not None else None
        gap = (sealed_bpb - dev_bpb) if dev_bpb is not None else None

        alert_severity: str | None = None
        if gap is not None:
            if gap >= self.critical_gap_bpb:
                alert_severity = "critical"
            elif gap >= self.warning_gap_bpb:
                alert_severity = "warning"

        with self._db.sealed_session() as sess:
            eval_row = SealedEvalResult(
                run_id=run_id,
                step=step,
                sealed_suite_id=sealed_suite_id,
                eval_harness_sha=eval_harness_sha,
                trigger_reason=trigger_reason,
                bpb=sealed_bpb,
                log_ppl=log_ppl,
                dev_vs_sealed_gap_bpb=gap,
            )
            sess.add(eval_row)

            alert_id: str | None = None
            if alert_severity is not None:
                assert dev_bpb is not None and gap is not None
                alert_row = SealedDivergenceAlert(
                    run_id=run_id,
                    sealed_suite_id=sealed_suite_id,
                    dev_bpb=dev_bpb,
                    sealed_bpb=sealed_bpb,
                    gap_delta_bpb=gap,
                    severity=alert_severity,
                )
                sess.add(alert_row)
                sess.flush()
                alert_id = alert_row.alert_id
            else:
                sess.flush()

            audit_id = eval_row.audit_id

        return SealedAuditOutcome(
            audit_id=audit_id,
            run_id=run_id,
            step=step,
            sealed_suite_id=sealed_suite_id,
            dev_bpb=dev_bpb,
            sealed_bpb=sealed_bpb,
            dev_vs_sealed_gap_bpb=gap,
            alert_triggered=alert_severity is not None,
            alert_severity=alert_severity,
            alert_id=alert_id,
        )

    def list_divergence_alerts(
        self,
        *,
        unacknowledged_only: bool = True,
    ) -> list[SealedDivergenceAlert]:
        """List sealed divergence alerts (strictly `HUMAN_ADMIN` only)."""
        stmt = sa.select(SealedDivergenceAlert).order_by(
            SealedDivergenceAlert.created_at.desc()
        )
        if unacknowledged_only:
            stmt = stmt.where(SealedDivergenceAlert.acknowledged.is_(False))
        with self._db.sealed_session() as sess:
            return list(sess.scalars(stmt).all())


__all__ = [
    "VALID_TRIGGER_REASONS",
    "SealedAuditOutcome",
    "SealedAuditWorker",
]
