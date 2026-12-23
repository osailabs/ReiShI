"""Two-lane execution planning, baseline fairness audit, and mid-train/RLVR lifecycle planning."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import ExecutionLane, RunTier, SchedulePhase
from reishi.common.flops import compute_all_in_flops
from reishi.corpus import FlywheelGuard

VerifierLiteral = Literal[
    "organic", "execution_verified", "formal_proof", "heuristic", "unverified"
]
CapabilityStage = Literal["midtrain_anneal", "posttrain_rlvr"]

_PROMOTION_TIERS: frozenset[RunTier] = frozenset(
    {
        RunTier.T2_SWEEP,
        RunTier.T3_VALIDATION,
        RunTier.COMPOSITION,
        RunTier.MIDTRAIN_ANNEAL,
        RunTier.POSTTRAIN_RLVR,
    }
)


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BaselineFairnessAudit(_StrictFrozenModel):
    """Verification that a candidate comparison matches the archived baseline protocol."""

    passed: bool
    matched_lr_tuning: bool
    matched_token_horizon: bool
    matched_schedule_phase: bool
    compute_optimality_ratio_d_over_n: float = Field(gt=0.0)
    warnings: list[str]
    blocking_issues: list[str]


class LaneExecutionPlan(_StrictFrozenModel):
    """Execution rigor plan distinguishing fast exploratory runs from promotion runs."""

    lane: ExecutionLane
    tier: RunTier
    preflight_timeout_sec: int = Field(gt=0)
    require_skeptic_audit: bool
    require_multi_length_audit: bool
    require_confirmation_seed: bool
    fairness_audit: BaselineFairnessAudit | None


class CapabilityStagePlan(_StrictFrozenModel):
    """Lifecycle plan for `midtrain_anneal` or `posttrain_rlvr` with flywheel and FLOP accounting."""

    stage: CapabilityStage
    base_run_id: str
    target_tokens: int = Field(gt=0)
    target_context_len: int = Field(gt=0)
    upstream_prep_flops: float = Field(ge=0.0)
    amortized_all_in_flops: float = Field(ge=0.0)
    flywheel_passed: bool
    flywheel_reasons: list[str]


def _phase_str(phase: SchedulePhase | str) -> str:
    return phase.value if isinstance(phase, SchedulePhase) else str(phase)


def audit_baseline_fairness(
    *,
    candidate_tokens: int,
    reference_tokens: int,
    candidate_n_active: int,
    candidate_schedule_phase: SchedulePhase | str,
    reference_schedule_phase: SchedulePhase | str,
    lr_tuned: bool,
    token_tolerance_frac: float = 0.10,
) -> BaselineFairnessAudit:
    """Verify matched LR tuning, token horizon, schedule phase, and D/N compute optimality."""
    if candidate_tokens <= 0:
        raise ValueError(f"candidate_tokens must be > 0, got {candidate_tokens}")
    if reference_tokens <= 0:
        raise ValueError(f"reference_tokens must be > 0, got {reference_tokens}")
    if candidate_n_active <= 0:
        raise ValueError(f"candidate_n_active must be > 0, got {candidate_n_active}")
    if token_tolerance_frac < 0.0:
        raise ValueError(f"token_tolerance_frac must be >= 0, got {token_tolerance_frac}")

    warnings: list[str] = []
    blocking_issues: list[str] = []

    matched_lr = bool(lr_tuned)
    if not matched_lr:
        blocking_issues.append(
            "Candidate learning rate was not tuned to match baseline comparison protocol."
        )

    rel_token_diff = abs(candidate_tokens - reference_tokens) / float(reference_tokens)
    matched_tokens = rel_token_diff <= token_tolerance_frac
    if not matched_tokens:
        blocking_issues.append(
            f"Token horizon mismatch: candidate={candidate_tokens} vs reference={reference_tokens} "
            f"(rel_diff={rel_token_diff:.3f} > tolerance={token_tolerance_frac:.3f})."
        )

    cand_phase = _phase_str(candidate_schedule_phase)
    ref_phase = _phase_str(reference_schedule_phase)
    matched_phase = cand_phase == ref_phase
    if not matched_phase:
        blocking_issues.append(
            f"Schedule phase mismatch: candidate='{cand_phase}' vs reference='{ref_phase}'."
        )

    d_over_n = float(candidate_tokens) / float(candidate_n_active)
    if d_over_n < 5.0:
        warnings.append(
            f"Low compute-optimality ratio D/N={d_over_n:.2f} (< 5.0; under-trained vs Chinchilla ~20)."
        )
    elif d_over_n > 200.0:
        warnings.append(
            f"High compute-optimality ratio D/N={d_over_n:.2f} (> 200.0; heavily over-trained regime)."
        )

    return BaselineFairnessAudit(
        passed=len(blocking_issues) == 0,
        matched_lr_tuning=matched_lr,
        matched_token_horizon=matched_tokens,
        matched_schedule_phase=matched_phase,
        compute_optimality_ratio_d_over_n=d_over_n,
        warnings=warnings,
        blocking_issues=blocking_issues,
    )


def plan_execution_lane(
    tier: RunTier,
    *,
    in_ambiguity_band: bool = False,
    is_attention_or_arch_change: bool = False,
    fairness_audit: BaselineFairnessAudit | None = None,
    cfg: ReishiConfig | None = None,
) -> LaneExecutionPlan:
    """Assign a run tier to fast `exploratory` or strict `promotion` lane governance."""
    lane = ExecutionLane.PROMOTION if tier in _PROMOTION_TIERS else ExecutionLane.EXPLORATORY

    base_timeout = cfg.runner.bare_metal_torchrun.preflight_timeout_sec if cfg is not None else 60
    if lane == ExecutionLane.EXPLORATORY:
        preflight_timeout_sec = min(base_timeout, 60)
    else:
        preflight_timeout_sec = max(base_timeout, 120)

    skeptic_enabled = cfg.rsi.enable_adversarial_skeptic if cfg is not None else True
    require_skeptic_audit = lane == ExecutionLane.PROMOTION and skeptic_enabled
    require_multi_length_audit = bool(is_attention_or_arch_change)
    require_confirmation_seed = bool(in_ambiguity_band)

    return LaneExecutionPlan(
        lane=lane,
        tier=tier,
        preflight_timeout_sec=preflight_timeout_sec,
        require_skeptic_audit=require_skeptic_audit,
        require_multi_length_audit=require_multi_length_audit,
        require_confirmation_seed=require_confirmation_seed,
        fairness_audit=fairness_audit,
    )


def plan_capability_lifecycle_stage(
    stage: CapabilityStage,
    *,
    base_run_id: str,
    direct_flops: float,
    upstream_prep_flops: float,
    target_tokens: int,
    target_context_len: int,
    synthetic_samples: Sequence[str] | None = None,
    recursion_depth: int = 0,
    verifier_type: VerifierLiteral = "execution_verified",
    real_token_frac: float = 1.0,
    corpus_total_tokens: int | None = None,
    run_specific_overhead_flops: float = 0.0,
    cfg: ReishiConfig | None = None,
) -> CapabilityStagePlan:
    """Plan a `midtrain_anneal` or `posttrain_rlvr` stage with All-In FLOPs and flywheel audit."""
    if not base_run_id:
        raise ValueError("base_run_id must be non-empty.")
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be > 0, got {target_tokens}")
    if target_context_len <= 0:
        raise ValueError(f"target_context_len must be > 0, got {target_context_len}")
    if recursion_depth < 0:
        raise ValueError(f"recursion_depth must be >= 0, got {recursion_depth}")
    if not (0.0 <= real_token_frac <= 1.0):
        raise ValueError(f"real_token_frac must be in [0, 1], got {real_token_frac}")

    effective_corpus_tokens = corpus_total_tokens if corpus_total_tokens is not None else target_tokens
    amortized_all_in = compute_all_in_flops(
        direct_flops=direct_flops,
        tokens_seen=target_tokens,
        upstream_corpus_prep_flops=upstream_prep_flops,
        corpus_total_tokens=effective_corpus_tokens,
        run_specific_overhead_flops=run_specific_overhead_flops,
    )

    guard = FlywheelGuard.from_config(cfg) if cfg is not None else FlywheelGuard()
    if synthetic_samples is not None:
        audit = guard.audit(
            synthetic_samples,
            recursion_depth=recursion_depth,
            verifier_type=verifier_type,
            real_token_frac=real_token_frac,
        )
        flywheel_passed = audit.passed
        flywheel_reasons = list(audit.violations)
    else:
        reasons: list[str] = []
        if recursion_depth > 0 and real_token_frac < guard.min_real_token_frac:
            reasons.append(
                f"real_token_frac ({real_token_frac:.3f}) is below minimum floor "
                f"({guard.min_real_token_frac:.3f}) for recursion_depth={recursion_depth}."
            )
        if recursion_depth >= 2 and verifier_type == "unverified":
            reasons.append(
                f"Unverified multi-generation recursion forbidden "
                f"(recursion_depth={recursion_depth}, verifier_type='unverified')."
            )
        flywheel_passed = len(reasons) == 0
        flywheel_reasons = reasons

    return CapabilityStagePlan(
        stage=stage,
        base_run_id=base_run_id,
        target_tokens=target_tokens,
        target_context_len=target_context_len,
        upstream_prep_flops=upstream_prep_flops,
        amortized_all_in_flops=amortized_all_in,
        flywheel_passed=flywheel_passed,
        flywheel_reasons=flywheel_reasons,
    )
