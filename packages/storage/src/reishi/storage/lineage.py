"""Layer 1 canonical run training-origin & continued-pretraining (CPT) FLOPs accounting classifier.

Prevents continued-pretraining / checkpoint-resumed runs whose upstream pretraining compute
is omitted (or only stored in `all_in_flops`) from polluting from-scratch BPB-vs-FLOPs
Pareto frontiers with artificially tiny stage-only `direct_flops`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.storage.models import Experiment, Run

RunTrainingOrigin = Literal[
    "from_scratch",
    "continued_pretrain_accounted",
    "continued_pretrain_unaccounted",
]
CptFrontierPolicy = Literal["accounted_only", "from_scratch_only", "cpt_only", "all"]

_CPT_TIERS: frozenset[str] = frozenset(
    {
        "wsd_cooldown",
        "midtrain_anneal",
        "posttrain_rlvr",
    }
)

_INIT_CKPT_KEYS: tuple[str, ...] = (
    "init_ckpt",
    "init_checkpoint",
    "init_from",
    "resume_from",
    "parent_checkpoint",
    "from_checkpoint",
    "checkpoint_path",
    "base_checkpoint",
    "base_ckpt",
    "base_model",
)

# Matches explicit continued-pretraining / post-training tokens in run_id
_RUN_ID_CPT_RE = re.compile(
    r"(?:^|[-_])(?:cpt\d*[a-z]*|continued[-_]?pretrain|resume|finetune|finetuned|sft|anneal|cooldown)(?:$|[-_])",
    re.IGNORECASE,
)

# Matches multi-stage developmental / grown rung run_ids when combined with elevated all_in/direct ratio
_RUN_ID_MULTISTAGE_RE = re.compile(
    r"(?:^|[-_])(?:rung[1-9]\w*|r[1-9]|stage[-_]?[2-9]\w*|pm\d+ep)(?:$|[-_])",
    re.IGNORECASE,
)


def _opt_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def _extract_init_ckpt(mapping: Mapping[str, Any] | None) -> str | None:
    if not mapping:
        return None
    for key in _INIT_CKPT_KEYS:
        raw = mapping.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def normalize_base_checkpoint_id(raw_ref: str | None) -> str | None:
    """Normalize a checkpoint path / HF repo ref into a canonical base-checkpoint group identifier."""
    if not raw_ref or not raw_ref.strip():
        return None
    cleaned = raw_ref.strip().replace("\\", "/")
    # Strip git/HF revision suffixes like `OSAILABS/Inkling-2-3.6B-Base@dd755c...`
    if "@" in cleaned:
        cleaned = cleaned.split("@", 1)[0].strip()
    cleaned = cleaned.rstrip("/")
    if not cleaned:
        return None
    # Strip trailing generic checkpoint filename/subfolders so sibling checkpoints group together
    parts = [p for p in cleaned.split("/") if p]
    while len(parts) > 1 and parts[-1].lower() in {
        "ckpt_latest",
        "latest",
        "final",
        "checkpoint",
        "checkpoints",
        "weights",
        "model.safetensors",
        "model.pt",
        "pytorch_model.bin",
    }:
        parts.pop()
    if not parts:
        return None
    return parts[-1]


class RunLineageAssessment(BaseModel):
    """Deterministic lineage and cumulative-compute accounting assessment for a Run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    origin: RunTrainingOrigin
    is_continued_pretrain: bool
    upstream_flops_accounted: bool
    stage_direct_flops: float
    reported_all_in_flops: float
    parent_cumulative_flops: float = 0.0
    effective_cumulative_flops: float
    parent_checkpoint_run_id: str | None = None
    init_checkpoint_ref: str | None = None
    base_checkpoint_id: str | None = None
    reasons: list[str] = Field(default_factory=list)
    eligible_for_from_scratch_frontier: bool
    eligible_for_cumulative_frontier: bool


def assess_run_lineage(
    run: Run,
    exp: Experiment | None = None,
    runs_by_id: Mapping[str, Run] | None = None,
) -> RunLineageAssessment:
    """Classify a run as from-scratch, accounted CPT, or unaccounted CPT."""
    stage_direct = float(run.direct_flops) if math.isfinite(float(run.direct_flops)) else 0.0
    reported_all_in = float(run.all_in_flops) if math.isfinite(float(run.all_in_flops)) else 0.0
    preflight = dict(run.preflight_report or {})
    exp_cfg = dict(exp.config_json or {}) if exp is not None else {}

    reasons: list[str] = []
    is_cpt = False

    # 1. Explicit parent checkpoint link
    parent_id = run.parent_checkpoint_run_id
    parent_run = runs_by_id.get(parent_id) if (parent_id and runs_by_id) else None
    if parent_id:
        is_cpt = True
        reasons.append(f"parent_checkpoint_run_id={parent_id}")

    # 2. Explicit continuation / cooldown / post-training tier
    if run.tier in _CPT_TIERS:
        is_cpt = True
        reasons.append(f"tier={run.tier}")

    # 3. Explicit flags or checkpoint-init keys in preflight_report / config_json
    if preflight.get("is_continued_pretrain") is True:
        is_cpt = True
        reasons.append("preflight_report.is_continued_pretrain=True")
    if preflight.get("upstream_flops_unknown") is True:
        is_cpt = True
        reasons.append("preflight_report.upstream_flops_unknown=True")

    explicit_upstream = _opt_pos_float(preflight.get("upstream_flops")) or _opt_pos_float(
        exp_cfg.get("upstream_flops")
    )
    if explicit_upstream is not None:
        is_cpt = True
        reasons.append(f"upstream_flops={explicit_upstream:.3e}")

    init_ckpt = _extract_init_ckpt(preflight) or _extract_init_ckpt(exp_cfg)
    if init_ckpt is not None:
        is_cpt = True
        reasons.append(f"init_ckpt={init_ckpt[:64]}")

    # 4. Unambiguous run_id CPT naming
    if _RUN_ID_CPT_RE.search(run.run_id):
        is_cpt = True
        reasons.append(f"run_id matches continued-pretrain token ('{run.run_id}')")

    # 5. Multi-stage cumulative FLOPs ratio (`all_in_flops >> direct_flops`)
    ratio = (reported_all_in / stage_direct) if stage_direct > 0.0 else 1.0
    if stage_direct > 0.0 and ratio >= 1.40:
        is_cpt = True
        reasons.append(
            f"all_in_flops ({reported_all_in:.3e}) is {ratio:.2f}x stage direct_flops ({stage_direct:.3e})"
        )
    elif stage_direct > 0.0 and ratio >= 1.25 and _RUN_ID_MULTISTAGE_RE.search(run.run_id):
        is_cpt = True
        reasons.append(
            f"multi-stage run_id '{run.run_id}' with all_in/direct={ratio:.2f}x"
        )

    if not is_cpt:
        effective = max(stage_direct, 0.0)
        return RunLineageAssessment(
            run_id=run.run_id,
            origin="from_scratch",
            is_continued_pretrain=False,
            upstream_flops_accounted=True,
            stage_direct_flops=stage_direct,
            reported_all_in_flops=reported_all_in,
            parent_cumulative_flops=0.0,
            effective_cumulative_flops=effective,
            parent_checkpoint_run_id=parent_id,
            init_checkpoint_ref=init_ckpt,
            reasons=reasons,
            eligible_for_from_scratch_frontier=True,
            eligible_for_cumulative_frontier=True,
        )

    # Determine upstream cumulative FLOPs and whether they are properly accounted for
    parent_cum = 0.0
    if parent_run is not None:
        p_all = float(parent_run.all_in_flops) if math.isfinite(float(parent_run.all_in_flops)) else 0.0
        p_dir = float(parent_run.direct_flops) if math.isfinite(float(parent_run.direct_flops)) else 0.0
        parent_cum = max(p_all, p_dir, 0.0)

    upstream_unknown = preflight.get("upstream_flops_unknown") is True
    accounted = False
    if upstream_unknown:
        accounted = False
    elif parent_cum > 0.0:
        accounted = reported_all_in >= (parent_cum + stage_direct * 0.90)
    elif explicit_upstream is not None:
        accounted = reported_all_in >= (explicit_upstream + stage_direct * 0.90)
    elif stage_direct > 0.0 and reported_all_in >= stage_direct * 1.25:
        accounted = True
    else:
        accounted = False

    effective_cum = max(
        reported_all_in,
        (parent_cum + stage_direct) if parent_cum > 0.0 else 0.0,
        (explicit_upstream + stage_direct) if explicit_upstream is not None else 0.0,
        stage_direct,
        0.0,
    )
    origin: RunTrainingOrigin = (
        "continued_pretrain_accounted" if accounted else "continued_pretrain_unaccounted"
    )
    base_checkpoint_id = normalize_base_checkpoint_id(init_ckpt) or normalize_base_checkpoint_id(
        parent_id
    )
    return RunLineageAssessment(
        run_id=run.run_id,
        origin=origin,
        is_continued_pretrain=True,
        upstream_flops_accounted=accounted,
        stage_direct_flops=stage_direct,
        reported_all_in_flops=reported_all_in,
        parent_cumulative_flops=parent_cum,
        effective_cumulative_flops=effective_cum,
        parent_checkpoint_run_id=parent_id,
        init_checkpoint_ref=init_ckpt,
        base_checkpoint_id=base_checkpoint_id,
        reasons=reasons,
        eligible_for_from_scratch_frontier=False,
        eligible_for_cumulative_frontier=accounted,
    )


def should_include_run_on_frontier(
    assessment: RunLineageAssessment,
    policy: CptFrontierPolicy = "accounted_only",
) -> bool:
    """Return whether a run should appear on a BPB-vs-FLOPs frontier under `policy`."""
    if policy == "all":
        return True
    if policy == "from_scratch_only":
        return assessment.eligible_for_from_scratch_frontier
    if policy == "cpt_only":
        return assessment.is_continued_pretrain
    return assessment.eligible_for_cumulative_frontier


def resolve_frontier_point_x(
    *,
    x_axis: Literal["direct_flops", "all_in_flops", "wallclock"],
    direct_flops: float,
    all_in_flops: float,
    wallclock_gpu_hours: float,
    assessment: RunLineageAssessment | None,
    cpt_policy: CptFrontierPolicy = "accounted_only",
) -> float:
    """Resolve honest X-axis coordinates so continued-pretrain runs use cumulative FLOPs on mixed frontiers."""
    if x_axis == "wallclock":
        return wallclock_gpu_hours
    if assessment is None or not assessment.is_continued_pretrain:
        return all_in_flops if x_axis == "all_in_flops" else direct_flops

    # In dedicated CPT-only mode, `direct_flops` plots stage-level CPT compute so resumed checkpoints
    # can be compared head-to-head by stage FLOPs, while `all_in_flops` plots full cumulative compute.
    if cpt_policy == "cpt_only" and x_axis == "direct_flops":
        return direct_flops

    # For continued pretraining runs on any mixed FLOPs axis, never plot stage-only direct_flops
    # below cumulative all_in_flops or parent_cumulative_flops + stage direct_flops.
    min_cum = max(
        all_in_flops,
        direct_flops,
        (assessment.parent_cumulative_flops + direct_flops)
        if assessment.parent_cumulative_flops > 0.0
        else 0.0,
    )
    if x_axis == "all_in_flops":
        return min_cum
    if assessment.upstream_flops_accounted:
        return min_cum
    return direct_flops


__all__ = [
    "CptFrontierPolicy",
    "RunLineageAssessment",
    "RunTrainingOrigin",
    "assess_run_lineage",
    "normalize_base_checkpoint_id",
    "resolve_frontier_point_x",
    "should_include_run_on_frontier",
]
