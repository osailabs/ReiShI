"""WSD cooldown branching, Skeptic audit, concurrent rebase (eta_stack), promotion & RL trajectory export."""

from __future__ import annotations

import json
import os
import re
import secrets
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import HardwareValidityFlag, RunStatus, Verdict
from reishi.common.flops import stacking_efficiency
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import (
    ArchiveRepository,
    FrontierAnchorCreate,
    FrontierAxisType,
    FrontierSchedulePhase,
    RunSummaryUpdate,
    WaterfallEntryCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.models import AgentReview, Experiment, Run
from reishi.storage.verification import recorded_checks

_VERSION_TAG_RE = re.compile(r"^frontier-v(\d+)$")
_ALLOWED_FRONTIER_PHASES: frozenset[str] = frozenset({"decayed", "stable_trunk", "anneal"})


class WsdCooldownBranchSpec(BaseModel):
    """Specification for forking a Warmup-Stable-Decay cooldown evaluation branch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parent_run_id: str
    branch_run_id: str
    fork_step: int = Field(ge=0)
    cooldown_tokens: int = Field(gt=0)
    checkpoint_uri: str
    decay_schedule: str = "linear"


class CompositionCheckResult(BaseModel):
    """Result of the concurrent-rebase multiplicative stacking efficiency check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    required: bool
    current_frontier_anchor_id: str | None = None
    expected_product_m_flop: float | None = None
    observed_combined_m_flop: float | None = None
    eta_stack: float | None = None
    passed: bool
    reason: str


class PromotionOutcome(BaseModel):
    """Structured outcome emitted by `PromotionPipeline.promote_candidate`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    promoted: bool
    reason: str
    new_anchor_id: str | None = None
    new_version_tag: str | None = None
    waterfall_generation_seq: int | None = None
    composition_check: CompositionCheckResult | None = None
    transfer_drift_check_due: bool = False
    trajectory_path: str | None = None


class RsiTrajectoryEpisode(BaseModel):
    """Execution-verified RL/SFT trajectory episode exported on promotion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_id: str
    experiment_id: str
    run_id: str
    axis: str
    hypothesis: str
    novelty_status: str
    closest_precedent_ids: list[str]
    minimal_diff_summary: str
    config_json: dict[str, Any]
    verdict: str
    m_flop: float | None = None
    m_wallclock: float | None = None
    diagnosis: str | None = None
    exported_at: datetime


def plan_wsd_cooldown_branch(
    parent_run_id: str,
    fork_step: int,
    checkpoint_uri: str,
    total_trunk_tokens: int,
    cooldown_frac: float = 0.12,
    *,
    decay_schedule: str = "linear",
    branch_run_id: str | None = None,
) -> WsdCooldownBranchSpec:
    """Plan a WSD cooldown branch forking from a stable trunk checkpoint."""
    if not parent_run_id.strip():
        raise ValueError("parent_run_id must be non-empty.")
    if fork_step < 0:
        raise ValueError("fork_step must be >= 0.")
    if not checkpoint_uri.strip():
        raise ValueError("checkpoint_uri must be non-empty.")
    if total_trunk_tokens <= 0:
        raise ValueError("total_trunk_tokens must be > 0.")
    if not (0.0 < cooldown_frac <= 1.0):
        raise ValueError("cooldown_frac must lie in (0, 1].")

    cooldown_tokens = max(1, round(total_trunk_tokens * cooldown_frac))
    resolved_branch_id = (
        branch_run_id.strip()
        if branch_run_id is not None and branch_run_id.strip()
        else f"{parent_run_id}_wsd_s{fork_step}_{secrets.token_hex(3)}"
    )
    return WsdCooldownBranchSpec(
        parent_run_id=parent_run_id,
        branch_run_id=resolved_branch_id,
        fork_step=fork_step,
        cooldown_tokens=cooldown_tokens,
        checkpoint_uri=checkpoint_uri,
        decay_schedule=decay_schedule,
    )


def trigger_wsd_cooldown_via_steering(
    channel: FileSteeringChannel,
    spec: WsdCooldownBranchSpec,
    *,
    target_pid: int | None = None,
) -> Path:
    """Emit a `FORK_WSD_COOLDOWN` command on the run's cross-OS `FileSteeringChannel`."""
    cmd = SteerCommand(
        command_id=f"wsd_{spec.fork_step}_{secrets.token_hex(4)}",
        run_id=channel.run_id,
        action=SteerActionKind.FORK_WSD_COOLDOWN,
        payload=spec.model_dump(mode="json"),
    )
    return channel.send_command(cmd, target_pid=target_pid)


def evaluate_composition_stacking(
    baseline_m_flop: float,
    candidate_m_flop: float,
    observed_combined_m_flop: float,
    *,
    min_eta_stack: float = 0.80,
    required: bool = True,
    current_frontier_anchor_id: str | None = None,
) -> CompositionCheckResult:
    """Verify multiplicative compounding efficiency `eta_stack >= min_eta_stack`."""
    if baseline_m_flop <= 0.0 or candidate_m_flop <= 0.0 or observed_combined_m_flop <= 0.0:
        raise ValueError("All multipliers must be strictly positive.")
    if not (0.0 < min_eta_stack <= 2.0):
        raise ValueError("min_eta_stack must lie in (0, 2].")

    expected = baseline_m_flop * candidate_m_flop
    eta = stacking_efficiency(observed_combined_m_flop, [baseline_m_flop, candidate_m_flop])
    passed = eta >= min_eta_stack
    if passed:
        reason = (
            f"Composition check passed: eta_stack={eta:.3f} >= {min_eta_stack:.2f} "
            f"(observed={observed_combined_m_flop:.3f}x vs expected={expected:.3f}x)."
        )
    else:
        reason = (
            f"Destructive interference detected: eta_stack={eta:.3f} < {min_eta_stack:.2f} "
            f"(observed={observed_combined_m_flop:.3f}x vs expected={expected:.3f}x)."
        )
    return CompositionCheckResult(
        required=required,
        current_frontier_anchor_id=current_frontier_anchor_id,
        expected_product_m_flop=expected,
        observed_combined_m_flop=observed_combined_m_flop,
        eta_stack=eta,
        passed=passed,
        reason=reason,
    )


def export_verified_rl_trajectory(
    archive: ArchiveRepository,
    run_id: str,
    output_jsonl_path: Path,
) -> RsiTrajectoryEpisode:
    """Read a verified run + experiment from the archive and append a JSONL RL episode."""
    run = archive.get_run(run_id)
    if run is None:
        raise LookupError(f"Run '{run_id}' not found.")
    experiment = archive.get_experiment(run.experiment_id)
    if experiment is None:
        raise LookupError(f"Experiment '{run.experiment_id}' not found for run '{run_id}'.")

    episode = RsiTrajectoryEpisode(
        episode_id=str(uuid.uuid4()),
        experiment_id=experiment.experiment_id,
        run_id=run.run_id,
        axis=experiment.axis,
        hypothesis=experiment.hypothesis,
        novelty_status=experiment.novelty_status,
        closest_precedent_ids=list(experiment.closest_precedent_ids),
        minimal_diff_summary=experiment.minimal_diff_summary,
        config_json=dict(experiment.config_json),
        verdict=experiment.verdict,
        m_flop=run.m_flop,
        m_wallclock=run.m_wallclock,
        diagnosis=experiment.diagnosis,
        exported_at=datetime.now(UTC),
    )

    line = json.dumps(episode.model_dump(mode="json"), separators=(",", ":"), allow_nan=False) + "\n"
    dest = output_jsonl_path.expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    return episode


class PromotionPipeline:
    """Governance-enforced frontier promotion pipeline with Skeptic audit and rebase checks."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        archive: ArchiveRepository,
        *,
        trajectory_dir: Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._archive = archive
        self._trajectory_dir = trajectory_dir

    def _next_version_tag(self, waterfall_len: int, existing_tag: str | None) -> str:
        best_num = waterfall_len
        if existing_tag:
            match = _VERSION_TAG_RE.match(existing_tag)
            if match is not None:
                best_num = max(best_num, int(match.group(1)))
        return f"frontier-v{best_num + 1:03d}"

    def promote_candidate(
        self,
        run_id: str,
        *,
        eval_suite_id: str,
        axis_type: FrontierAxisType = "direct_flops",
        curve_fit_params: dict[str, Any],
        interpolated_surface: dict[str, Any],
        noise_model_params: dict[str, Any],
        incremental_m_flop: float,
        incremental_m_wallclock: float,
        incremental_m_dollar: float | None = None,
        parent_anchor_id: str | None = None,
        observed_combined_m_flop: float | None = None,
        frontier_incremental_m_flop: float | None = None,
        min_eta_stack: float = 0.80,
        hardware_sku: str | None = None,
        schedule_phase: FrontierSchedulePhase | None = None,
        label: str | None = None,
        diagnosis: str | None = None,
    ) -> PromotionOutcome:
        # 1. Enforce role isolation: only ORCHESTRATOR or HUMAN_ADMIN may promote frontier anchors.
        if self._db.role not in (DatabaseRole.ORCHESTRATOR, DatabaseRole.HUMAN_ADMIN):
            raise RolePermissionError(
                f"Role '{self._db.role.value}' is not permitted to promote frontier anchors."
            )

        # 2. Load Run + Experiment and validate promotion eligibility.
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                return PromotionOutcome(
                    promoted=False,
                    reason=f"Run '{run_id}' not found.",
                )
            experiment = sess.get(Experiment, run.experiment_id)
            if experiment is None:
                return PromotionOutcome(
                    promoted=False,
                    reason=f"Experiment '{run.experiment_id}' not found for run '{run_id}'.",
                )

            if run.status != RunStatus.COMPLETED.value:
                return PromotionOutcome(
                    promoted=False,
                    reason=f"Run '{run_id}' status is '{run.status}', expected 'completed'.",
                )
            if run.hardware_validity_flag != HardwareValidityFlag.CLEAN.value:
                return PromotionOutcome(
                    promoted=False,
                    reason=(
                        f"Run '{run_id}' has invalid hardware_validity_flag "
                        f"'{run.hardware_validity_flag}'; rebenchmark on clean hardware."
                    ),
                )
            failed = sorted(name for name, ok in recorded_checks(run).items() if not ok)
            if failed:
                return PromotionOutcome(
                    promoted=False,
                    reason=f"Run '{run_id}' has failed preflight checks ({', '.join(failed)}).",
                )
            if incremental_m_flop <= 1.0:
                return PromotionOutcome(
                    promoted=False,
                    reason=(
                        f"Candidate incremental_m_flop ({incremental_m_flop:.3f}) must be > 1.0."
                    ),
                )

            run_hw_sku = run.hardware_sku
            run_fp_hash = run.fingerprint_hash
            run_sched = run.schedule_phase
            exp_id = experiment.experiment_id
            exp_axis = experiment.axis
            exp_title = experiment.title

            # 3. Adversarial Skeptic Audit check.
            if self._cfg.rsi.enable_adversarial_skeptic:
                latest_review = sess.execute(
                    sa.select(AgentReview)
                    .where(
                        AgentReview.run_id == run_id,
                        AgentReview.experiment_id == exp_id,
                        AgentReview.reviewer_role == "skeptic",
                    )
                    .order_by(AgentReview.created_at.desc())
                ).scalars().first()
                if latest_review is None:
                    return PromotionOutcome(
                        promoted=False,
                        reason=(
                            f"Adversarial Skeptic review is required for run '{run_id}' "
                            "before frontier promotion, but none was found."
                        ),
                    )
                if latest_review.verdict != "approve_promotion":
                    return PromotionOutcome(
                        promoted=False,
                        reason=(
                            f"Adversarial Skeptic review blocked promotion for run '{run_id}' "
                            f"(verdict='{latest_review.verdict}': {latest_review.summary})."
                        ),
                    )

        effective_sku = hardware_sku if hardware_sku is not None else run_hw_sku
        effective_phase: FrontierSchedulePhase
        if schedule_phase is not None:
            effective_phase = schedule_phase
        elif run_sched in _ALLOWED_FRONTIER_PHASES:
            effective_phase = run_sched  # type: ignore[assignment]
        else:
            effective_phase = "decayed"

        # 4. Concurrent-rebase check against current active FrontierAnchor.
        active_anchor = self._archive.get_active_frontier_anchor(
            eval_suite_id,
            axis_type=axis_type,
            schedule_phase=effective_phase,
            hardware_sku=effective_sku,
        )
        waterfall = self._archive.get_multiplier_waterfall()
        latest_wf = waterfall[-1] if waterfall else None

        composition_check: CompositionCheckResult | None = None
        if active_anchor is not None and parent_anchor_id != active_anchor.anchor_id:
            if observed_combined_m_flop is None:
                comp_fail = CompositionCheckResult(
                    required=True,
                    current_frontier_anchor_id=active_anchor.anchor_id,
                    expected_product_m_flop=None,
                    observed_combined_m_flop=None,
                    eta_stack=None,
                    passed=False,
                    reason=(
                        f"Frontier advanced from '{parent_anchor_id}' to "
                        f"'{active_anchor.anchor_id}' while run '{run_id}' was in flight; "
                        "observed_combined_m_flop is required for concurrent-rebase composition check."
                    ),
                )
                return PromotionOutcome(
                    promoted=False,
                    reason=comp_fail.reason,
                    composition_check=comp_fail,
                )

            base_m = (
                frontier_incremental_m_flop
                if frontier_incremental_m_flop is not None
                else (float(latest_wf.incremental_m_flop) if latest_wf is not None else 1.0)
            )
            composition_check = evaluate_composition_stacking(
                base_m,
                incremental_m_flop,
                observed_combined_m_flop,
                min_eta_stack=min_eta_stack,
                required=True,
                current_frontier_anchor_id=active_anchor.anchor_id,
            )
            if not composition_check.passed:
                return PromotionOutcome(
                    promoted=False,
                    reason=composition_check.reason,
                    composition_check=composition_check,
                )

        # 5. Compute sequential version tag & compounded multipliers and persist atomically.
        new_version_tag = self._next_version_tag(
            len(waterfall), active_anchor.version_tag if active_anchor is not None else None
        )
        prev_cum_flop = float(latest_wf.cumulative_m_flop) if latest_wf is not None else 1.0
        prev_cum_wall = float(latest_wf.cumulative_m_wallclock) if latest_wf is not None else 1.0
        prev_cum_dollar = (
            float(latest_wf.cumulative_m_dollar)
            if latest_wf is not None and latest_wf.cumulative_m_dollar is not None
            else 1.0
        )

        cum_flop = prev_cum_flop * incremental_m_flop
        cum_wall = prev_cum_wall * incremental_m_wallclock
        cum_dollar = (
            prev_cum_dollar * incremental_m_dollar
            if incremental_m_dollar is not None
            else None
        )

        contributing = list(active_anchor.contributing_run_ids) if active_anchor is not None else []
        if run_id not in contributing:
            contributing.append(run_id)

        new_anchor = self._archive.promote_frontier_anchor(
            FrontierAnchorCreate(
                version_tag=new_version_tag,
                fingerprint_hash=run_fp_hash,
                hardware_sku=effective_sku,
                eval_suite_id=eval_suite_id,
                axis_type=axis_type,
                schedule_phase=effective_phase,
                promoted_from_run_id=run_id,
                contributing_run_ids=contributing,
                curve_fit_params=curve_fit_params,
                interpolated_surface=interpolated_surface,
                noise_model_params=noise_model_params,
            )
        )
        wf_entry = self._archive.append_waterfall_entry(
            WaterfallEntryCreate(
                promoted_run_id=run_id,
                experiment_id=exp_id,
                axis=exp_axis,
                label=label or exp_title,
                incremental_m_flop=incremental_m_flop,
                incremental_m_wallclock=incremental_m_wallclock,
                incremental_m_dollar=incremental_m_dollar,
                cumulative_m_flop=cum_flop,
                cumulative_m_wallclock=cum_wall,
                cumulative_m_dollar=cum_dollar,
                stacking_efficiency=(
                    composition_check.eta_stack if composition_check is not None else None
                ),
            )
        )
        self._archive.update_run(
            run_id,
            RunSummaryUpdate(
                m_flop=incremental_m_flop,
                m_wallclock=incremental_m_wallclock,
                m_dollar=incremental_m_dollar,
                is_pareto_frontier=True,
                artifact_retention_policy="frontier_permanent",
            ),
        )
        self._archive.record_verdict(
            exp_id,
            Verdict.CONFIRMED,
            diagnosis=diagnosis
            or f"Promoted to {new_version_tag} (M_FLOP={incremental_m_flop:.3f}x).",
        )

        # 6. Anti-Goodhart transfer drift cadence.
        every_n = self._cfg.rsi.transfer_drift_check_every_n_promotions
        transfer_drift_check_due = wf_entry.generation_seq % every_n == 0

        # 7. Verifiable RSI RL trajectory export.
        trajectory_path_str: str | None = None
        if self._cfg.rsi.export_verified_rl_trajectories and self._trajectory_dir is not None:
            traj_file = self._trajectory_dir / "trajectories.jsonl"
            export_verified_rl_trajectory(self._archive, run_id, traj_file)
            trajectory_path_str = traj_file.resolve().as_posix()

        return PromotionOutcome(
            promoted=True,
            reason=f"Promoted run '{run_id}' as {new_version_tag}.",
            new_anchor_id=new_anchor.anchor_id,
            new_version_tag=new_version_tag,
            waterfall_generation_seq=wf_entry.generation_seq,
            composition_check=composition_check,
            transfer_drift_check_due=transfer_drift_check_due,
            trajectory_path=trajectory_path_str,
        )


__all__ = [
    "CompositionCheckResult",
    "PromotionOutcome",
    "PromotionPipeline",
    "RsiTrajectoryEpisode",
    "WsdCooldownBranchSpec",
    "evaluate_composition_stacking",
    "export_verified_rl_trajectory",
    "plan_wsd_cooldown_branch",
    "trigger_wsd_cooldown_via_steering",
]
