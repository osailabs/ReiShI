"""Zone B evolvable research tooling archive-replay verification gate."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from reishi.common.config import ReishiConfig
from reishi.common.enums import CodeZone
from reishi.common.paths import classify_code_zone


class ZoneBReplayReport(BaseModel):
    """Result of gating a Zone B tooling change on held-out archive replay scores."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    changed_paths: list[str]
    baseline_metric: float
    candidate_metric: float
    improvement: float
    min_improvement: float
    reason: str


def _safe_mean_f64(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Replay scores must all be finite real numbers.")
    return float(np.mean(arr))


def evaluate_zone_b_replay(
    changed_paths: Sequence[str],
    cfg: ReishiConfig,
    *,
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    higher_is_better: bool = True,
    min_improvement: float = 0.0,
) -> ZoneBReplayReport:
    """Gate Zone B tooling self-improvement on Three-Zone isolation and held-out replay gain."""
    paths_list = list(changed_paths)
    zone, matched = classify_code_zone(
        paths_list,
        cfg.runner.zone_c_immutable_paths,
        cfg.runner.zone_b_replay_paths,
    )

    baseline_metric = _safe_mean_f64(baseline_scores)
    candidate_metric = _safe_mean_f64(candidate_scores)

    if zone == CodeZone.ZONE_C_BLOCKED:
        blocked_str = ", ".join(matched)
        return ZoneBReplayReport(
            passed=False,
            changed_paths=paths_list,
            baseline_metric=baseline_metric,
            candidate_metric=candidate_metric,
            improvement=0.0,
            min_improvement=min_improvement,
            reason=(
                f"Blocked: diff touches immutable Zone C protected paths ({blocked_str})."
            ),
        )

    if not baseline_scores or not candidate_scores:
        return ZoneBReplayReport(
            passed=False,
            changed_paths=paths_list,
            baseline_metric=baseline_metric,
            candidate_metric=candidate_metric,
            improvement=0.0,
            min_improvement=min_improvement,
            reason="Both baseline_scores and candidate_scores must be non-empty.",
        )

    improvement = (
        float(candidate_metric - baseline_metric)
        if higher_is_better
        else float(baseline_metric - candidate_metric)
    )

    passed = improvement >= min_improvement if min_improvement > 0.0 else improvement > 0.0
    if passed:
        reason = (
            f"Zone B replay passed ({zone.value}): improvement={improvement:+.6f} "
            f"(baseline={baseline_metric:.6f}, candidate={candidate_metric:.6f}, "
            f"min_improvement={min_improvement:.6f})."
        )
    else:
        reason = (
            f"Zone B replay rejected ({zone.value}): improvement={improvement:+.6f} "
            f"did not clear min_improvement={min_improvement:.6f} "
            f"(baseline={baseline_metric:.6f}, candidate={candidate_metric:.6f})."
        )

    return ZoneBReplayReport(
        passed=passed,
        changed_paths=paths_list,
        baseline_metric=baseline_metric,
        candidate_metric=candidate_metric,
        improvement=improvement,
        min_improvement=min_improvement,
        reason=reason,
    )


__all__ = [
    "ZoneBReplayReport",
    "evaluate_zone_b_replay",
]
