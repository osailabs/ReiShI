"""Layer 3 Core Orchestrator for ReiShI."""

from reishi.orchestrator.bare_metal import BareMetalRunnerAdapter
from reishi.orchestrator.budget_and_reaper import (
    BudgetCheckResult,
    BudgetEnforcer,
    detect_deadlocked_runs,
    kill_process_tree,
)
from reishi.orchestrator.preflight import (
    check_determinism,
    check_finite_gradients,
    check_future_token_causality,
    check_mup_width_invariance,
    check_three_zone_governance,
    run_preflight_gate,
)
from reishi.orchestrator.protocol import (
    ClusterCapacity,
    PreflightCheckResult,
    PreflightReport,
    ReapReport,
    RunHandle,
    RunnerAdapter,
    RunSpec,
    RunStatusSnapshot,
    SteerAction,
    SteerResult,
)
from reishi.orchestrator.scoring import (
    MultiplierCI,
    ScalingDecision,
    ScalingRecommendation,
    evaluate_scaling_decision,
    fit_power_law_frontier,
)

__all__ = [
    "BareMetalRunnerAdapter",
    "BudgetCheckResult",
    "BudgetEnforcer",
    "ClusterCapacity",
    "MultiplierCI",
    "PreflightCheckResult",
    "PreflightReport",
    "ReapReport",
    "RunHandle",
    "RunSpec",
    "RunStatusSnapshot",
    "RunnerAdapter",
    "ScalingDecision",
    "ScalingRecommendation",
    "SteerAction",
    "SteerResult",
    "check_determinism",
    "check_finite_gradients",
    "check_future_token_causality",
    "check_mup_width_invariance",
    "check_three_zone_governance",
    "detect_deadlocked_runs",
    "evaluate_scaling_decision",
    "fit_power_law_frontier",
    "kill_process_tree",
    "run_preflight_gate",
]
