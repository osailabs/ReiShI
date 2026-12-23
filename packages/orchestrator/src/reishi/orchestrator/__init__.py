"""Layer 3 Core Orchestrator for ReiShI."""

from reishi.orchestrator.bare_metal import BareMetalRunnerAdapter
from reishi.orchestrator.budget_and_reaper import (
    BudgetCheckResult,
    BudgetEnforcer,
    detect_deadlocked_runs,
    kill_process_tree,
)
from reishi.orchestrator.daemon import DaemonTickReport, ReishiDaemon
from reishi.orchestrator.headroom import (
    ArenaHeadroom,
    HeadroomReport,
    compute_headroom_attribution,
)
from reishi.orchestrator.kernel_bench import (
    KernelBackend,
    KernelBenchResult,
    run_kernel_benchmark,
)
from reishi.orchestrator.preflight import (
    check_determinism,
    check_finite_gradients,
    check_future_token_causality,
    check_mup_width_invariance,
    check_three_zone_governance,
    run_preflight_gate,
)
from reishi.orchestrator.promotion import (
    CompositionCheckResult,
    PromotionOutcome,
    PromotionPipeline,
    RsiTrajectoryEpisode,
    WsdCooldownBranchSpec,
    evaluate_composition_stacking,
    export_verified_rl_trajectory,
    plan_wsd_cooldown_branch,
    trigger_wsd_cooldown_via_steering,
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
    "ArenaHeadroom",
    "BareMetalRunnerAdapter",
    "BudgetCheckResult",
    "BudgetEnforcer",
    "ClusterCapacity",
    "CompositionCheckResult",
    "DaemonTickReport",
    "HeadroomReport",
    "KernelBackend",
    "KernelBenchResult",
    "MultiplierCI",
    "PreflightCheckResult",
    "PreflightReport",
    "PromotionOutcome",
    "PromotionPipeline",
    "ReapReport",
    "ReishiDaemon",
    "RsiTrajectoryEpisode",
    "RunHandle",
    "RunSpec",
    "RunStatusSnapshot",
    "RunnerAdapter",
    "ScalingDecision",
    "ScalingRecommendation",
    "SteerAction",
    "SteerResult",
    "WsdCooldownBranchSpec",
    "check_determinism",
    "check_finite_gradients",
    "check_future_token_causality",
    "check_mup_width_invariance",
    "check_three_zone_governance",
    "compute_headroom_attribution",
    "detect_deadlocked_runs",
    "evaluate_composition_stacking",
    "evaluate_scaling_decision",
    "export_verified_rl_trajectory",
    "fit_power_law_frontier",
    "kill_process_tree",
    "plan_wsd_cooldown_branch",
    "run_kernel_benchmark",
    "run_preflight_gate",
    "trigger_wsd_cooldown_via_steering",
]
