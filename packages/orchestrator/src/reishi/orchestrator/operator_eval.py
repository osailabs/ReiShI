"""Second-order RSI loop: Operator versioning, archive evaluation, and offline replay."""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.enums import Verdict
from reishi.storage.database import DatabaseManager
from reishi.storage.models import Experiment, OperatorEval, OperatorVersion, Run

OperatorEvalMode = Literal["live_window", "offline_archive_replay", "shadow_live"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _to_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _slugify(label: str) -> str:
    slug = _SLUG_RE.sub("-", label.strip().lower()).strip("-")
    return slug[:40] if slug else "operator"


def _compute_shannon_entropy_bits(counts: Sequence[int]) -> float:
    """Compute exact Shannon entropy $H = -\\sum p_i \\log_2(p_i)$ in float64."""
    positive = np.asarray([c for c in counts if c > 0], dtype=np.float64)
    if positive.size == 0:
        return 0.0
    total = float(np.sum(positive))
    if total <= 0.0:
        return 0.0
    probs = positive / total
    entropy = float(-np.sum(probs * np.log2(probs)))
    return 0.0 if entropy == 0.0 else entropy


class OperatorVersionCreate(BaseModel):
    """Input payload for registering a versioned research operator in `reishi.operator_versions`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(min_length=1)
    model_provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    code_git_sha: str = Field(min_length=1)
    is_self_bootstrapped: bool = False
    parent_operator_id: str | None = None


class OperatorMetricsReport(BaseModel):
    """Archive-derived quality and second-order efficiency metrics for an operator version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operator_version_id: str
    total_experiments: int = Field(ge=0)
    frontier_hit_rate: float = Field(ge=0.0, le=1.0)
    prediction_mae: float | None = None
    diagnosis_to_fix_rate: float | None = None
    research_roi_log_m_per_gpu_hr: float
    exploration_diversity_bits: float = Field(ge=0.0)


class ArchiveDecisionPoint(BaseModel):
    """Frozen historical decision snapshot used for deterministic offline archive replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: str = Field(min_length=1)
    context_summary: dict[str, Any] = Field(default_factory=dict)
    candidate_actions: list[str] = Field(min_length=1)
    ground_truth_best_action: str = Field(min_length=1)
    action_rewards: dict[str, float] = Field(default_factory=dict)


class ReplayEvaluationResult(BaseModel):
    """Comparative evaluation verdict gating promotion of $O_{n+1}$ over incumbent $O_n$."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_operator_id: str
    incumbent_operator_id: str
    n_points: int = Field(ge=0)
    candidate_mean_reward: float
    incumbent_mean_reward: float
    candidate_accuracy: float = Field(ge=0.0, le=1.0)
    incumbent_accuracy: float = Field(ge=0.0, le=1.0)
    reward_delta: float
    paired_se: float = Field(default=0.0, ge=0.0)
    z_score: float = 0.0
    clears_one_se: bool = False
    shadow_mean_reward: float | None = None
    shadow_delta: float | None = None
    promote_operator: bool
    reason: str


class OperatorEvaluationEngine:
    """Evaluates operating research agents ($O_n \\to O_{n+1}$) against the Research Archive."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def register_operator_version(self, data: OperatorVersionCreate) -> OperatorVersion:
        """Persist a new `OperatorVersion` record in `reishi.operator_versions`."""
        op_id = f"{_slugify(data.label)}-{uuid.uuid4().hex[:8]}"
        role_config: dict[str, Any] = {
            "label": data.label,
            "model_provider": data.model_provider,
            "model_name": data.model_name,
            "prompt_hash": data.prompt_hash,
            "code_git_sha": data.code_git_sha,
            "is_self_bootstrapped": data.is_self_bootstrapped,
            "parent_operator_id": data.parent_operator_id,
        }
        with self._db.session() as sess:
            record = OperatorVersion(
                operator_version_id=op_id,
                base_model_name=data.model_name,
                role_config_json=role_config,
                status="shadow",
            )
            sess.add(record)
            sess.flush()
            sess.refresh(record)
            return record

    def evaluate_operator_from_archive(
        self,
        operator_version_id: str,
        *,
        eval_mode: OperatorEvalMode = "live_window",
        created_by_filter: str | None = None,
        api_cost_usd: float = 0.0,
        persist: bool = True,
    ) -> OperatorMetricsReport:
        """Compute exact archive-backed operator quality metrics and optionally persist `OperatorEval`."""
        _ = eval_mode  # Accepted for caller intent; reishi.operator_evals has no eval_mode column.
        now = datetime.now(UTC)

        with self._db.session() as sess:
            exp_stmt = sa.select(Experiment)
            if created_by_filter is not None:
                exp_stmt = exp_stmt.where(Experiment.created_by == created_by_filter)
            else:
                exp_stmt = exp_stmt.where(Experiment.operator_version_id == operator_version_id)
            experiments = list(sess.execute(exp_stmt).scalars())

            total_experiments = len(experiments)
            if total_experiments == 0:
                report = OperatorMetricsReport(
                    operator_version_id=operator_version_id,
                    total_experiments=0,
                    frontier_hit_rate=0.0,
                    prediction_mae=None,
                    diagnosis_to_fix_rate=None,
                    research_roi_log_m_per_gpu_hr=0.0,
                    exploration_diversity_bits=0.0,
                )
                if persist:
                    sess.add(
                        OperatorEval(
                            operator_version_id=operator_version_id,
                            window_start=now,
                            window_end=now,
                            experiments_proposed=0,
                            frontier_hit_rate=0.0,
                            prediction_mae_m_flop=None,
                            diagnosis_fix_rate=None,
                            idea_diversity_entropy=0.0,
                            research_roi_log_m_per_gpu_hr=0.0,
                            api_cost_usd=max(0.0, float(api_cost_usd)),
                            evaluated_at=now,
                        )
                    )
                    sess.flush()
                return report

            exp_ids = [exp.experiment_id for exp in experiments]
            runs = list(
                sess.execute(sa.select(Run).where(Run.experiment_id.in_(exp_ids))).scalars()
            )
            runs_by_exp: dict[str, list[Run]] = {eid: [] for eid in exp_ids}
            for run in runs:
                runs_by_exp[run.experiment_id].append(run)

            frontier_hits = 0
            abs_errors: list[float] = []
            total_log_m_gain = 0.0
            total_gpu_hours = 0.0
            axis_counts: Counter[str] = Counter()
            refuted_ids: list[str] = []

            for exp in experiments:
                axis_counts[exp.axis] += 1
                if exp.verdict == Verdict.REFUTED.value:
                    refuted_ids.append(exp.experiment_id)

                exp_runs = runs_by_exp[exp.experiment_id]
                is_hit = False
                best_m_flop: float | None = None
                for run in exp_runs:
                    total_gpu_hours += max(0.0, float(run.wallclock_gpu_hours))
                    m_flop = _to_finite_float(run.m_flop)
                    m_wall = _to_finite_float(run.m_wallclock)
                    if (m_flop is not None and m_flop > 1.0) or (
                        m_wall is not None and m_wall > 1.0
                    ):
                        is_hit = True
                    if m_flop is not None and (best_m_flop is None or m_flop > best_m_flop):
                        best_m_flop = m_flop

                if is_hit:
                    frontier_hits += 1

                if best_m_flop is not None and best_m_flop > 0.0:
                    total_log_m_gain += max(0.0, math.log(best_m_flop))

                pred_raw = (
                    exp.quantitative_prediction.get("m_flop")
                    if isinstance(exp.quantitative_prediction, dict)
                    else None
                )
                pred_m_flop = _to_finite_float(pred_raw)
                if pred_m_flop is not None and best_m_flop is not None:
                    abs_errors.append(abs(pred_m_flop - best_m_flop))

            frontier_hit_rate = float(np.float64(frontier_hits) / np.float64(total_experiments))
            prediction_mae: float | None = (
                float(np.mean(np.asarray(abs_errors, dtype=np.float64)))
                if abs_errors
                else None
            )

            diagnosis_to_fix_rate: float | None = None
            if refuted_ids:
                confirmed_children = list(
                    sess.execute(
                        sa.select(Experiment.parent_experiment_id).where(
                            Experiment.parent_experiment_id.in_(refuted_ids),
                            Experiment.verdict == Verdict.CONFIRMED.value,
                        )
                    ).scalars()
                )
                fixed_parent_ids = {
                    pid for pid in confirmed_children if pid is not None
                }
                diagnosis_to_fix_rate = float(
                    np.float64(len(fixed_parent_ids)) / np.float64(len(refuted_ids))
                )

            roi = (
                float(np.float64(total_log_m_gain) / np.float64(total_gpu_hours))
                if total_gpu_hours > 0.0
                else 0.0
            )
            diversity_bits = _compute_shannon_entropy_bits(list(axis_counts.values()))

            report = OperatorMetricsReport(
                operator_version_id=operator_version_id,
                total_experiments=total_experiments,
                frontier_hit_rate=frontier_hit_rate,
                prediction_mae=prediction_mae,
                diagnosis_to_fix_rate=diagnosis_to_fix_rate,
                research_roi_log_m_per_gpu_hr=roi,
                exploration_diversity_bits=diversity_bits,
            )

            if persist:
                timestamps = [_ensure_utc(exp.created_at) for exp in experiments]
                sess.add(
                    OperatorEval(
                        operator_version_id=operator_version_id,
                        window_start=min(timestamps),
                        window_end=max(timestamps),
                        experiments_proposed=total_experiments,
                        frontier_hit_rate=frontier_hit_rate,
                        prediction_mae_m_flop=prediction_mae,
                        diagnosis_fix_rate=diagnosis_to_fix_rate,
                        idea_diversity_entropy=diversity_bits,
                        research_roi_log_m_per_gpu_hr=roi,
                        api_cost_usd=max(0.0, float(api_cost_usd)),
                        evaluated_at=now,
                    )
                )
                sess.flush()

            return report

    def run_offline_archive_replay(
        self,
        decision_points: Sequence[ArchiveDecisionPoint],
        *,
        candidate_policy: Callable[[ArchiveDecisionPoint], str],
        incumbent_policy: Callable[[ArchiveDecisionPoint], str],
        candidate_operator_id: str,
        incumbent_operator_id: str,
        min_reward_gain: float = 0.0,
        require_one_se: bool = False,
        shadow_policy: Callable[[ArchiveDecisionPoint], str] | None = None,
        persist: bool = True,
    ) -> ReplayEvaluationResult:
        """Deterministically replay frozen decision points to gate $O_{n+1}$ vs incumbent $O_n$."""
        n_points = len(decision_points)
        if n_points == 0:
            return ReplayEvaluationResult(
                candidate_operator_id=candidate_operator_id,
                incumbent_operator_id=incumbent_operator_id,
                n_points=0,
                candidate_mean_reward=0.0,
                incumbent_mean_reward=0.0,
                candidate_accuracy=0.0,
                incumbent_accuracy=0.0,
                reward_delta=0.0,
                paired_se=0.0,
                z_score=0.0,
                clears_one_se=False,
                promote_operator=False,
                reason="No archive decision points supplied for offline replay.",
            )

        cand_rewards = np.empty(n_points, dtype=np.float64)
        inc_rewards = np.empty(n_points, dtype=np.float64)
        best_rewards = np.empty(n_points, dtype=np.float64)
        cand_hits = np.empty(n_points, dtype=np.float64)
        inc_hits = np.empty(n_points, dtype=np.float64)
        shadow_rewards = np.empty(n_points, dtype=np.float64) if shadow_policy is not None else None

        for idx, dp in enumerate(decision_points):
            cand_action = candidate_policy(dp)
            inc_action = incumbent_policy(dp)

            cand_rewards[idx] = float(dp.action_rewards.get(cand_action, 0.0))
            inc_rewards[idx] = float(dp.action_rewards.get(inc_action, 0.0))
            if shadow_policy is not None and shadow_rewards is not None:
                shadow_action = shadow_policy(dp)
                shadow_rewards[idx] = float(dp.action_rewards.get(shadow_action, 0.0))
            best_rewards[idx] = (
                float(dp.action_rewards[dp.ground_truth_best_action])
                if dp.ground_truth_best_action in dp.action_rewards
                else (max(dp.action_rewards.values()) if dp.action_rewards else 0.0)
            )
            cand_hits[idx] = 1.0 if cand_action == dp.ground_truth_best_action else 0.0
            inc_hits[idx] = 1.0 if inc_action == dp.ground_truth_best_action else 0.0

        cand_mean_reward = float(np.mean(cand_rewards))
        inc_mean_reward = float(np.mean(inc_rewards))
        cand_acc = float(np.mean(cand_hits))
        inc_acc = float(np.mean(inc_hits))
        reward_delta = float(cand_mean_reward - inc_mean_reward)
        mean_regret = float(np.mean(np.abs(best_rewards - cand_rewards)))

        diffs = cand_rewards - inc_rewards
        paired_se = (
            float(np.std(diffs, ddof=1) / math.sqrt(float(n_points)))
            if n_points >= 2
            else 0.0
        )
        if paired_se > 1e-12:
            z_score = max(-999.0, min(999.0, float(reward_delta / paired_se)))
            clears_one_se = reward_delta > paired_se
        else:
            z_score = 999.0 if reward_delta > 1e-12 else (-999.0 if reward_delta < -1e-12 else 0.0)
            clears_one_se = reward_delta > 1e-12

        shadow_mean_reward: float | None = None
        shadow_delta: float | None = None
        if shadow_rewards is not None:
            shadow_mean_reward = float(np.mean(shadow_rewards))
            shadow_delta = float(cand_mean_reward - shadow_mean_reward)

        promote = (
            (reward_delta > min_reward_gain)
            and (cand_acc >= inc_acc)
            and (clears_one_se if require_one_se else True)
        )
        if promote:
            reason = (
                f"Promote {candidate_operator_id} over {incumbent_operator_id}: "
                f"reward_delta={reward_delta:+.4f} > {min_reward_gain:.4f} "
                f"(SE={paired_se:.4f}, z={z_score:.2f}) and "
                f"accuracy={cand_acc:.3f} >= {inc_acc:.3f} across {n_points} points."
            )
        else:
            failures: list[str] = []
            if reward_delta <= min_reward_gain:
                failures.append(
                    f"reward_delta={reward_delta:+.4f} <= {min_reward_gain:.4f}"
                )
            if cand_acc < inc_acc:
                failures.append(f"accuracy={cand_acc:.3f} < {inc_acc:.3f}")
            if require_one_se and not clears_one_se:
                failures.append(
                    f"reward_delta={reward_delta:+.4f} did not exceed 1 SE ({paired_se:.4f})"
                )
            reason = (
                f"Reject {candidate_operator_id} against {incumbent_operator_id}: "
                + "; ".join(failures)
                + f" across {n_points} points."
            )

        if persist:
            now = datetime.now(UTC)
            with self._db.session() as sess:
                sess.add(
                    OperatorEval(
                        operator_version_id=candidate_operator_id,
                        window_start=now,
                        window_end=now,
                        experiments_proposed=n_points,
                        frontier_hit_rate=cand_acc,
                        prediction_mae_m_flop=mean_regret,
                        diagnosis_fix_rate=None,
                        idea_diversity_entropy=None,
                        research_roi_log_m_per_gpu_hr=cand_mean_reward,
                        api_cost_usd=0.0,
                        evaluated_at=now,
                    )
                )
                cand_version = sess.get(OperatorVersion, candidate_operator_id)
                if cand_version is not None:
                    cand_version.shadow_replay_score = cand_mean_reward
                sess.flush()

        return ReplayEvaluationResult(
            candidate_operator_id=candidate_operator_id,
            incumbent_operator_id=incumbent_operator_id,
            n_points=n_points,
            candidate_mean_reward=cand_mean_reward,
            incumbent_mean_reward=inc_mean_reward,
            candidate_accuracy=cand_acc,
            incumbent_accuracy=inc_acc,
            reward_delta=reward_delta,
            paired_se=paired_se,
            z_score=z_score,
            clears_one_se=clears_one_se,
            shadow_mean_reward=shadow_mean_reward,
            shadow_delta=shadow_delta,
            promote_operator=promote,
            reason=reason,
        )


__all__ = [
    "ArchiveDecisionPoint",
    "OperatorEvalMode",
    "OperatorEvaluationEngine",
    "OperatorMetricsReport",
    "OperatorVersionCreate",
    "ReplayEvaluationResult",
]
