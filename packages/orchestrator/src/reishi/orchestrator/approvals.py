"""Layer 3 human/operator approval queue & graduation PR service for ReiShI."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.flops import PowerLawFrontier
from reishi.common.paths import resolve_path
from reishi.connectors.github_connector import GitHubConnector, GitHubConnectorError
from reishi.connectors.webhooks import WebhookNotifier
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.promotion import PromotionPipeline
from reishi.storage.archive_repo import ArchiveRepository
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import AgentReview, ApprovalRequest, Experiment, FrontierAnchor, Run
from reishi.storage.telemetry_query import DuckDBTelemetryReader

ApprovalStatus = Literal["pending", "approved", "rejected", "expired"]
ApprovalDecision = Literal["approved", "rejected"]
ApprovalKind = Literal[
    "tier3_run",
    "frontier_promotion",
    "zone_c_override",
    "budget_increase",
]
_ALLOWED_FRONTIER_PHASES: frozenset[str] = frozenset({"decayed", "stable_trunk", "anneal"})


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ApprovalRequestView(_StrictModel):
    """Serialized approval request with linked experiment short code and integrity flag."""

    approval_id: str
    request_kind: str
    experiment_id: str | None = None
    experiment_short_code: str | None = None
    run_id: str | None = None
    estimated_gpu_hours: float | None = None
    summary: str
    evidence_json: dict[str, Any] = Field(default_factory=dict)
    integrity_blocked: bool = False
    status: str
    decided_by: str | None = None
    decision_note: str | None = None
    created_at: str
    expires_at: str | None = None


class GraduationPrOutcome(_StrictModel):
    """Outcome of opening a frontier graduation PR with integrity verification metadata."""

    opened: bool
    repo: str | None = None
    pr_number: int | None = None
    pr_url: str | None = None
    head_branch: str | None = None
    base_branch: str | None = None
    integrity_trust_status: str | None = None
    integrity_trust_score: float | None = None
    error: str | None = None


class ApprovalDecisionOutcome(_StrictModel):
    """Structured result of approving or rejecting a pending ApprovalRequest."""

    approval: ApprovalRequestView
    action_executed: bool = False
    promoted_anchor_id: str | None = None
    promotion_reason: str | None = None
    graduation_pr: GraduationPrOutcome | None = None
    webhook_delivered: bool = False


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _valid_power_law(params: dict[str, Any]) -> bool:
    try:
        e_val = params.get("irreducible_e", params.get("e", params.get("E")))
        a_val = params.get("scale_a", params.get("a", params.get("A")))
        alpha_val = params.get("alpha")
        if e_val is None or a_val is None or alpha_val is None:
            return False
        PowerLawFrontier(
            irreducible_e=float(e_val),
            scale_a=float(a_val),
            alpha=float(alpha_val),
        )
        return True
    except Exception:
        return False


class ApprovalService:
    """Manages `reishi.approval_requests`, post-approval execution, PRs, and webhooks."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        *,
        archive: ArchiveRepository | None = None,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        integrity_auditor: IntegrityAuditor | None = None,
        webhook_notifier: WebhookNotifier | None = None,
        github_connector: GitHubConnector | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._archive = archive or ArchiveRepository(db)
        self._telemetry = telemetry_reader
        self._base_dir = base_dir
        self._integrity = integrity_auditor
        self._webhooks = webhook_notifier
        self._github = github_connector

    def _to_view(
        self,
        row: ApprovalRequest,
        short_code: str | None,
    ) -> ApprovalRequestView:
        ev = dict(row.evidence_json or {})
        return ApprovalRequestView(
            approval_id=row.approval_id,
            request_kind=row.request_kind,
            experiment_id=row.experiment_id,
            experiment_short_code=short_code,
            run_id=row.run_id,
            estimated_gpu_hours=row.estimated_gpu_hours,
            summary=row.summary,
            evidence_json=ev,
            integrity_blocked=bool(ev.get("integrity_blocked")),
            status=row.status,
            decided_by=row.decided_by,
            decision_note=row.decision_note,
            created_at=row.created_at.isoformat(),
            expires_at=row.expires_at.isoformat() if row.expires_at is not None else None,
        )

    def _expire_stale_pending(self, now: datetime) -> int:
        if self._db.role == DatabaseRole.MCP_READONLY:
            return 0
        expired = 0
        with self._db.session() as sess:
            rows = list(
                sess.execute(
                    sa.select(ApprovalRequest).where(
                        ApprovalRequest.status == "pending",
                        ApprovalRequest.expires_at.is_not(None),
                    )
                ).scalars()
            )
            for row in rows:
                if row.expires_at is not None and _ensure_utc(row.expires_at) < now:
                    row.status = "expired"
                    expired += 1
        return expired

    def list_approvals(
        self,
        *,
        status: ApprovalStatus | None = None,
        request_kind: ApprovalKind | None = None,
        limit: int = 50,
    ) -> tuple[int, list[ApprovalRequestView]]:
        """List approval requests (auto-expiring stale pending rows) and return `(pending_count, items)`."""
        self._expire_stale_pending(datetime.now(UTC))
        with self._db.session() as sess:
            pending_count = int(
                sess.execute(
                    sa.select(sa.func.count())
                    .select_from(ApprovalRequest)
                    .where(ApprovalRequest.status == "pending")
                ).scalar_one()
            )
            stmt = sa.select(ApprovalRequest)
            if status is not None:
                stmt = stmt.where(ApprovalRequest.status == status)
            if request_kind is not None:
                stmt = stmt.where(ApprovalRequest.request_kind == request_kind)
            stmt = stmt.order_by(ApprovalRequest.created_at.desc()).limit(max(1, min(limit, 500)))
            rows = list(sess.execute(stmt).scalars())

            exp_ids = {r.experiment_id for r in rows if r.experiment_id}
            exp_codes: dict[str, str] = {}
            if exp_ids:
                exps = sess.execute(
                    sa.select(Experiment.experiment_id, Experiment.short_code).where(
                        Experiment.experiment_id.in_(exp_ids)
                    )
                ).all()
                exp_codes = {str(eid): str(code) for eid, code in exps}

            items = [
                self._to_view(r, exp_codes.get(r.experiment_id) if r.experiment_id else None)
                for r in rows
            ]
        return pending_count, items

    def open_graduation_pr_for_run(
        self,
        *,
        run_id: str,
        experiment_id_or_code: str | None = None,
        head_branch: str | None = None,
        base_branch: str | None = None,
        draft: bool = True,
        skeptic_summary: str | None = None,
    ) -> GraduationPrOutcome:
        """Open a structured GitHub graduation PR with ReiShI integrity verification badge."""
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")

            exp: Experiment | None = None
            if experiment_id_or_code:
                cleaned = experiment_id_or_code.strip()
                try:
                    exp = sess.get(Experiment, str(uuid.UUID(cleaned)))
                except ValueError:
                    exp = sess.execute(
                        sa.select(Experiment).where(Experiment.short_code == cleaned)
                    ).scalars().first()
            if exp is None:
                exp = sess.get(Experiment, run.experiment_id)
            if exp is None:
                raise LookupError(f"Experiment for run '{run_id}' not found.")

            if skeptic_summary is None:
                rev = sess.execute(
                    sa.select(AgentReview)
                    .where(
                        AgentReview.run_id == run_id,
                        AgentReview.reviewer_role == "skeptic",
                    )
                    .order_by(AgentReview.created_at.desc())
                ).scalars().first()
                skeptic_summary = rev.summary if rev is not None else None

            exp_code = exp.short_code
            exp_title = exp.title
            exp_axis = exp.axis
            exp_diag = exp.diagnosis or exp.hypothesis
            m_flop = float(run.m_flop) if run.m_flop is not None else 1.0
            m_wall = float(run.m_wallclock) if run.m_wallclock is not None else m_flop
            bpb = float(run.final_uncheatable_bpb) if run.final_uncheatable_bpb is not None else 0.0

        # Attach deterministic Integrity Auditor badge
        trust_status: str | None = None
        trust_score: float | None = None
        integrity_section = ""
        try:
            auditor = self._integrity or IntegrityAuditor(
                self._db,
                telemetry_reader=self._telemetry,
                cfg=self._cfg,
                base_dir=self._base_dir,
            )
            summary_obj = auditor.audit_run(run_id, include_info=False, learn=False)
            trust_status = summary_obj.trust_status
            trust_score = summary_obj.trust_score
            integrity_section = (
                "\n### ReiShI Deterministic Integrity Verification\n"
                f"- **Trust Status:** `{summary_obj.trust_status}` "
                f"(score `{summary_obj.trust_score:.1f}/100`)\n"
                f"- **Findings:** `{summary_obj.critical_count}` critical · "
                f"`{summary_obj.warning_count}` warning\n"
            )
        except Exception:
            integrity_section = ""

        resolved_head = (head_branch or f"reishi/graduate-{exp_code.lower()}-{run_id[:16]}").strip()
        resolved_base = (base_branch or self._cfg.target_repo.default_branch or "main").strip()
        pr_title = f"[ReiShI Graduation] {exp_code}: {exp_title} (M_FLOP={m_flop:.3f}x)"
        pr_body = (
            GitHubConnector.format_graduation_pr_body(
                experiment_short_code=exp_code,
                run_id=run_id,
                axis=exp_axis,
                m_flop=m_flop,
                m_wallclock=m_wall,
                bpb=bpb,
                summary=exp_diag,
                skeptic_summary=skeptic_summary,
            )
            + integrity_section
        )

        own_gh = self._github is None
        gh = self._github or GitHubConnector.from_config(self._cfg)
        try:
            pr = gh.open_graduation_pr(
                title=pr_title,
                head_branch=resolved_head,
                base_branch=resolved_base,
                body=pr_body,
                draft=draft,
            )
        except (GitHubConnectorError, ValueError) as exc:
            return GraduationPrOutcome(
                opened=False,
                repo=self._cfg.github.target_recipe_repo,
                head_branch=resolved_head,
                base_branch=resolved_base,
                integrity_trust_status=trust_status,
                integrity_trust_score=trust_score,
                error=str(exc),
            )
        finally:
            if own_gh:
                gh.close()

        notifier = self._webhooks
        if notifier is not None:
            notifier.send_event(
                "graduation_pr",
                title=f"Graduation PR #{pr.number} opened ({exp_code})",
                message=f"Opened PR for run `{run_id}` (M_FLOP={m_flop:.3f}x, BPB={bpb:.4f}): {pr.html_url}",
                severity="success",
                metadata={
                    "experiment": exp_code,
                    "run_id": run_id,
                    "pr_url": pr.html_url,
                    "trust_status": trust_status or "unknown",
                    "trust_score": f"{trust_score:.1f}" if trust_score is not None else "n/a",
                },
            )

        return GraduationPrOutcome(
            opened=True,
            repo=pr.repo,
            pr_number=pr.number,
            pr_url=pr.html_url,
            head_branch=pr.head_branch,
            base_branch=pr.base_branch,
            integrity_trust_status=trust_status,
            integrity_trust_score=trust_score,
        )

    def decide_approval(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        *,
        decided_by: str = "human",
        note: str = "",
        execute_action: bool = True,
        open_graduation_pr: bool = False,
        head_branch: str | None = None,
    ) -> ApprovalDecisionOutcome:
        """Approve or reject a pending ApprovalRequest and optionally execute frontier promotion/PR."""
        cleaned_id = approval_id.strip()
        try:
            uuid.UUID(cleaned_id)
        except ValueError as exc:
            raise LookupError(f"Approval request '{approval_id}' not found.") from exc

        with self._db.session() as sess:
            row = sess.get(ApprovalRequest, cleaned_id)
            if row is None:
                raise LookupError(f"Approval request '{approval_id}' not found.")
            if row.status != "pending":
                raise ValueError(
                    f"Approval request '{approval_id}' is already '{row.status}'."
                )

            row.status = decision
            row.decided_by = decided_by.strip() or "human"
            row.decision_note = note.strip() or None
            sess.flush()

            exp_code: str | None = None
            if row.experiment_id:
                exp = sess.get(Experiment, row.experiment_id)
                exp_code = exp.short_code if exp is not None else None

            view = self._to_view(row, exp_code)
            req_kind = row.request_kind
            run_id = row.run_id

        action_executed = False
        promoted_anchor_id: str | None = None
        promotion_reason: str | None = None
        graduation_pr: GraduationPrOutcome | None = None
        webhook_delivered = False

        if decision == "approved" and execute_action and req_kind == "frontier_promotion" and run_id:
            if self._db.role in (DatabaseRole.ORCHESTRATOR, DatabaseRole.HUMAN_ADMIN):
                with self._db.session() as sess:
                    run = sess.get(Run, run_id)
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
                    valid_anchors = [a for a in anchors if _valid_power_law(a.curve_fit_params)]
                    anchor = (
                        next(
                            (
                                a
                                for a in valid_anchors
                                if run is not None and a.hardware_sku == run.hardware_sku
                            ),
                            valid_anchors[0] if valid_anchors else None,
                        )
                    )
                    run_m_flop = float(run.m_flop) if (run is not None and run.m_flop is not None) else 1.05
                    run_m_wall = (
                        float(run.m_wallclock)
                        if (run is not None and run.m_wallclock is not None and run.m_wallclock > 0.0)
                        else run_m_flop
                    )
                    run_m_dollar = (
                        float(run.m_dollar)
                        if (run is not None and run.m_dollar is not None and run.m_dollar > 0.0)
                        else None
                    )
                    run_sku = run.hardware_sku if run is not None else "unknown"
                    raw_phase = run.schedule_phase if run is not None else "decayed"
                    parent_anchor_id = (
                        run.compared_anchor_id
                        if (run is not None and run.compared_anchor_id)
                        else (anchor.anchor_id if anchor is not None else None)
                    )

                if anchor is not None:
                    eff_phase: Literal["decayed", "stable_trunk", "anneal"] = (
                        raw_phase if raw_phase in _ALLOWED_FRONTIER_PHASES else "decayed"  # type: ignore[assignment]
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
                    outcome = pipeline.promote_candidate(
                        run_id,
                        eval_suite_id=anchor.eval_suite_id,
                        axis_type="direct_flops",
                        curve_fit_params=dict(anchor.curve_fit_params),
                        interpolated_surface=dict(anchor.interpolated_surface or {}),
                        noise_model_params=dict(anchor.noise_model_params or {"bpb_stderr": 0.01}),
                        incremental_m_flop=run_m_flop,
                        incremental_m_wallclock=run_m_wall,
                        incremental_m_dollar=run_m_dollar,
                        parent_anchor_id=parent_anchor_id,
                        hardware_sku=run_sku,
                        schedule_phase=eff_phase,
                    )
                    action_executed = outcome.promoted
                    promoted_anchor_id = outcome.new_anchor_id
                    promotion_reason = outcome.reason
                else:
                    promotion_reason = "Approved, but no active FrontierAnchor exists yet to anchor promotion."
            else:
                promotion_reason = (
                    f"Approved by '{decided_by}', pending orchestrator role to finalize frontier anchor."
                )

            if self._webhooks is not None and action_executed:
                res = self._webhooks.send_event(
                    "frontier_promotion",
                    title=f"Frontier Anchor Promoted ({view.experiment_short_code or run_id})",
                    message=(
                        f"Human-approved frontier promotion succeeded for run `{run_id}` "
                        f"(anchor={promoted_anchor_id}). Note: {note or 'Approved'}"
                    ),
                    severity="success",
                    metadata={
                        "approval_id": view.approval_id,
                        "run_id": run_id,
                        "anchor_id": promoted_anchor_id or "",
                        "decided_by": decided_by,
                    },
                )
                webhook_delivered = res.delivered

            if open_graduation_pr or (action_executed and self._cfg.github.auto_open_graduation_prs):
                graduation_pr = self.open_graduation_pr_for_run(
                    run_id=run_id,
                    experiment_id_or_code=view.experiment_id,
                    head_branch=head_branch,
                )

        return ApprovalDecisionOutcome(
            approval=view,
            action_executed=action_executed,
            promoted_anchor_id=promoted_anchor_id,
            promotion_reason=promotion_reason,
            graduation_pr=graduation_pr,
            webhook_delivered=webhook_delivered,
        )


__all__ = [
    "ApprovalDecision",
    "ApprovalDecisionOutcome",
    "ApprovalKind",
    "ApprovalRequestView",
    "ApprovalService",
    "ApprovalStatus",
    "GraduationPrOutcome",
]
