"""Delegated inner-loop BO/ASHA sweeps (`opt_lr_sweep`) and parallel portfolio coordination."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from reishi.common.config import ReishiConfig
from reishi.orchestrator.surrogate import ArchiveSurrogatePrior

ArmStatus = Literal["pending", "running", "promoted", "pruned", "completed"]
AshaDecision = Literal["promote", "prune", "complete", "wait"]


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SearchDimension(_StrictFrozenModel):
    """Single bounded search dimension for inner-loop hyperparameter sweeps."""

    name: str = Field(min_length=1)
    low: float
    high: float
    log_scale: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> SearchDimension:
        if not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError(f"Dimension '{self.name}' bounds must be finite.")
        if self.high < self.low:
            raise ValueError(
                f"Dimension '{self.name}' high ({self.high}) must be >= low ({self.low})."
            )
        if self.log_scale and self.low <= 0.0:
            raise ValueError(
                f"Dimension '{self.name}' with log_scale=True requires low > 0, got {self.low}."
            )
        return self


class SweepArmState(_StrictFrozenModel):
    """Tracked runtime state of one arm inside an ASHA / Hyperband sweep."""

    arm_id: str = Field(min_length=1)
    config: dict[str, float]
    rung_index: int = Field(default=0, ge=0)
    resource_spent: float = Field(default=0.0, ge=0.0)
    latest_loss: float | None = None
    status: ArmStatus = "pending"


class OptLrSweepReport(_StrictFrozenModel):
    """Summary of an `opt_lr_sweep` inner-loop tuning run."""

    optimizer_name: str
    best_lr: float
    best_loss: float
    lr_basin_width_log10: float = Field(ge=0.0)
    evaluated_arms: int = Field(ge=0)
    pruned_arms: int = Field(ge=0)
    optimal_config: dict[str, float]
    mup_width_checked: bool


class PortfolioPlan(_StrictFrozenModel):
    """Budget-capped parallel multi-armed experiment portfolio plan."""

    portfolio_id: str
    arms: list[dict[str, Any]]
    max_parallel_arms: int = Field(ge=1)
    budget_cap_gpu_hours: float = Field(gt=0.0)
    reduction_factor: int = Field(ge=2)
    rung_tokens: list[int]


class BatchIntegrationPlan(_StrictFrozenModel):
    """Plan for composing multiple winning runs and testing multiplicative stacking."""

    candidate_run_ids: list[str]
    axes: list[str]
    orthogonal: bool
    expected_product_m_flop: float = Field(gt=0.0)
    rationale: str


def _geometric_rungs(min_val: float, max_val: float, reduction_factor: int) -> list[float]:
    rungs: list[float] = []
    cur = min_val
    while cur < max_val:
        rungs.append(cur)
        nxt = cur * float(reduction_factor)
        if nxt <= cur:
            break
        cur = nxt
    if not rungs or rungs[-1] < max_val:
        rungs.append(max_val)
    return rungs


class AsyncSuccessiveHalvingScheduler:
    """Asynchronous Successive Halving (ASHA) top-`1/eta` rung promotion scheduler."""

    def __init__(
        self,
        min_resource: float,
        max_resource: float,
        reduction_factor: int = 3,
    ) -> None:
        if min_resource <= 0.0 or not math.isfinite(min_resource):
            raise ValueError(f"min_resource must be finite and > 0, got {min_resource}")
        if max_resource < min_resource or not math.isfinite(max_resource):
            raise ValueError(
                f"max_resource ({max_resource}) must be finite and >= min_resource ({min_resource})"
            )
        if reduction_factor < 2:
            raise ValueError(f"reduction_factor must be >= 2, got {reduction_factor}")

        self.min_resource = float(min_resource)
        self.max_resource = float(max_resource)
        self.reduction_factor = int(reduction_factor)
        self.rungs: list[float] = _geometric_rungs(
            self.min_resource, self.max_resource, self.reduction_factor
        )
        # rung_index -> {arm_id: loss}
        self._rung_losses: dict[int, dict[str, float]] = {
            idx: {} for idx in range(len(self.rungs))
        }
        # arm_id -> (latest_resource, latest_loss)
        self._latest: dict[str, tuple[float, float]] = {}

    def record_observation(self, arm_id: str, resource: float, loss: float) -> None:
        """Record a `(resource, loss)` observation for `arm_id`."""
        if not arm_id:
            raise ValueError("arm_id must be non-empty.")
        if resource < 0.0 or not math.isfinite(resource):
            raise ValueError(f"resource must be finite and >= 0, got {resource}")
        if not math.isfinite(loss):
            raise ValueError(f"loss must be finite, got {loss}")

        self._latest[arm_id] = (float(resource), float(loss))
        for idx, rung_req in enumerate(self.rungs):
            if resource >= rung_req:
                self._rung_losses[idx][arm_id] = float(loss)

    def decide_arm(self, arm_id: str) -> AshaDecision:
        """Return `'promote'`, `'prune'`, `'complete'`, or `'wait'` for `arm_id`."""
        obs = self._latest.get(arm_id)
        if obs is None:
            return "wait"

        resource, _ = obs
        if resource >= self.rungs[-1]:
            return "complete"

        highest_rung = -1
        for idx, rung_req in enumerate(self.rungs):
            if resource >= rung_req:
                highest_rung = idx

        if highest_rung < 0:
            return "wait"

        rung_table = self._rung_losses[highest_rung]
        if len(rung_table) < self.reduction_factor:
            return "wait"

        # Lower loss is better; deterministic tie-break on arm_id.
        ranked = sorted(rung_table.items(), key=lambda item: (item[1], item[0]))
        k_promote = max(1, len(ranked) // self.reduction_factor)
        promoted_ids = {aid for aid, _ in ranked[:k_promote]}
        return "promote" if arm_id in promoted_ids else "prune"


def compute_lr_basin_width_log10(
    lr_loss_pairs: Sequence[tuple[float, float]],
    *,
    tolerance_rel: float = 0.02,
) -> float:
    """Compute exact `log10(lr_max) - log10(lr_min)` across LRs within `(1 + tol) * min_loss`."""
    if tolerance_rel < 0.0 or not math.isfinite(tolerance_rel):
        raise ValueError(f"tolerance_rel must be finite and >= 0, got {tolerance_rel}")

    valid = [
        (float(lr), float(loss))
        for lr, loss in lr_loss_pairs
        if lr > 0.0 and math.isfinite(lr) and math.isfinite(loss)
    ]
    if not valid:
        return 0.0

    min_loss = min(loss for _, loss in valid)
    threshold = (
        min_loss * (1.0 + tolerance_rel)
        if min_loss >= 0.0
        else min_loss + abs(min_loss) * tolerance_rel
    )
    good_lrs = [lr for lr, loss in valid if loss <= threshold]
    if len(good_lrs) < 2:
        return 0.0
    return max(0.0, float(math.log10(max(good_lrs)) - math.log10(min(good_lrs))))


class OptLrSweepController:
    """Stratified Latin-Hypercube / surrogate-EI inner-loop hyperparameter sweep controller."""

    def __init__(
        self,
        dimensions: Sequence[SearchDimension],
        *,
        seed: int = 42,
        reduction_factor: int = 3,
    ) -> None:
        if not dimensions:
            raise ValueError("dimensions must contain at least one SearchDimension.")
        if reduction_factor < 2:
            raise ValueError(f"reduction_factor must be >= 2, got {reduction_factor}")

        self.dimensions: list[SearchDimension] = list(dimensions)
        self.seed = int(seed)
        self.reduction_factor = int(reduction_factor)
        self._rng = np.random.default_rng(self.seed)

    def _sample_lhs(self, count: int) -> list[dict[str, float]]:
        n_dims = len(self.dimensions)
        unit_samples = np.empty((count, n_dims), dtype=np.float64)
        for j in range(n_dims):
            strata = (np.arange(count, dtype=np.float64) + self._rng.random(count)) / float(count)
            self._rng.shuffle(strata)
            unit_samples[:, j] = strata

        configs: list[dict[str, float]] = []
        for i in range(count):
            cfg: dict[str, float] = {}
            for j, dim in enumerate(self.dimensions):
                u = float(unit_samples[i, j])
                if dim.low == dim.high:
                    cfg[dim.name] = float(dim.low)
                elif dim.log_scale:
                    log_lo = math.log10(dim.low)
                    log_hi = math.log10(dim.high)
                    cfg[dim.name] = float(10.0 ** (log_lo + u * (log_hi - log_lo)))
                else:
                    cfg[dim.name] = float(dim.low + u * (dim.high - dim.low))
            configs.append(cfg)
        return configs

    def suggest_configs(
        self,
        n: int,
        *,
        surrogate: ArchiveSurrogatePrior | None = None,
        axis: str = "optimizer_schedule",
        direct_flops: float = 1e18,
        n_active_params: int = 100_000_000,
        incumbent_best_m_flop: float = 1.0,
    ) -> list[dict[str, float]]:
        """Suggest `n` stratified LHS configs, ranked by surrogate EI when fitted."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        if surrogate is not None and surrogate.is_fitted:
            pool_size = max(n * 8, 32)
            pool = self._sample_lhs(pool_size)
            scored: list[tuple[float, int, dict[str, float]]] = []
            for idx, cfg in enumerate(pool):
                pred = surrogate.predict(
                    axis=axis,
                    direct_flops=direct_flops,
                    n_active_params=n_active_params,
                    config_features=cfg,
                    incumbent_best_m_flop=incumbent_best_m_flop,
                )
                ei = pred.expected_improvement if pred.expected_improvement is not None else 0.0
                scored.append((ei, idx, cfg))
            scored.sort(key=lambda item: (-item[0], item[1]))
            return [item[2] for item in scored[:n]]

        return self._sample_lhs(n)

    @staticmethod
    def compute_lr_basin_width_log10(
        lr_loss_pairs: Sequence[tuple[float, float]],
        *,
        tolerance_rel: float = 0.02,
    ) -> float:
        """Compute exact `log10(lr_max) - log10(lr_min)` over near-optimal learning rates."""
        return compute_lr_basin_width_log10(lr_loss_pairs, tolerance_rel=tolerance_rel)

    def summarize_sweep(
        self,
        *,
        optimizer_name: str,
        arm_states: Sequence[SweepArmState],
        lr_key: str = "lr",
        tolerance_rel: float = 0.02,
        mup_width_checked: bool = False,
    ) -> OptLrSweepReport:
        """Summarize evaluated sweep arms into an `OptLrSweepReport`."""
        evaluated = [
            arm
            for arm in arm_states
            if arm.latest_loss is not None and math.isfinite(arm.latest_loss)
        ]
        if not evaluated:
            raise ValueError("Cannot summarize sweep with zero evaluated arms.")

        best_arm = min(
            evaluated,
            key=lambda a: (float(a.latest_loss) if a.latest_loss is not None else float("inf"), a.arm_id),
        )
        lr_pairs = [
            (float(arm.config[lr_key]), float(arm.latest_loss))
            for arm in evaluated
            if lr_key in arm.config and arm.latest_loss is not None
        ]
        basin_width = compute_lr_basin_width_log10(lr_pairs, tolerance_rel=tolerance_rel)
        pruned_count = sum(1 for arm in arm_states if arm.status == "pruned")
        best_lr = float(best_arm.config.get(lr_key, 0.0))

        return OptLrSweepReport(
            optimizer_name=optimizer_name,
            best_lr=best_lr,
            best_loss=float(best_arm.latest_loss) if best_arm.latest_loss is not None else math.inf,
            lr_basin_width_log10=basin_width,
            evaluated_arms=len(evaluated),
            pruned_arms=pruned_count,
            optimal_config=dict(best_arm.config),
            mup_width_checked=mup_width_checked,
        )


class PortfolioCoordinator:
    """Budget-capped parallel portfolio planner and orthogonal batch integrator."""

    def __init__(self, cfg: ReishiConfig) -> None:
        self._cfg = cfg

    def plan_portfolio(
        self,
        candidates: Sequence[dict[str, Any]],
        *,
        min_tokens: int,
        max_tokens: int,
        reduction_factor: int = 3,
        portfolio_id: str | None = None,
    ) -> PortfolioPlan:
        """Cap candidate arms to `max_parallel_arms` and `max_sweep_gpu_hours`."""
        if min_tokens <= 0:
            raise ValueError(f"min_tokens must be > 0, got {min_tokens}")
        if max_tokens < min_tokens:
            raise ValueError(
                f"max_tokens ({max_tokens}) must be >= min_tokens ({min_tokens})"
            )
        if reduction_factor < 2:
            raise ValueError(f"reduction_factor must be >= 2, got {reduction_factor}")

        max_parallel = self._cfg.budget.max_parallel_arms
        budget_cap = self._cfg.budget.max_sweep_gpu_hours

        selected: list[dict[str, Any]] = []
        spent = 0.0
        for cand in candidates:
            if len(selected) >= max_parallel:
                break
            est_raw = cand.get("estimated_gpu_hours")
            est_hours = float(est_raw) if isinstance(est_raw, (int, float)) and not isinstance(est_raw, bool) else 0.0
            if est_hours < 0.0:
                raise ValueError(f"estimated_gpu_hours must be >= 0, got {est_hours}")
            if est_hours > 0.0 and spent + est_hours > budget_cap:
                continue
            selected.append(dict(cand))
            spent += est_hours

        float_rungs = _geometric_rungs(float(min_tokens), float(max_tokens), reduction_factor)
        rung_tokens = sorted({round(r) for r in float_rungs})
        if rung_tokens[-1] != max_tokens:
            rung_tokens[-1] = max_tokens

        return PortfolioPlan(
            portfolio_id=portfolio_id or f"portfolio-{uuid.uuid4().hex[:8]}",
            arms=selected,
            max_parallel_arms=max_parallel,
            budget_cap_gpu_hours=budget_cap,
            reduction_factor=reduction_factor,
            rung_tokens=rung_tokens,
        )

    def plan_orthogonal_batch_integration(
        self,
        winning_runs: Sequence[tuple[str, str, float]],
    ) -> BatchIntegrationPlan:
        """Check whether winning runs span distinct axes and compute expected product `M_FLOP`."""
        if not winning_runs:
            return BatchIntegrationPlan(
                candidate_run_ids=[],
                axes=[],
                orthogonal=True,
                expected_product_m_flop=1.0,
                rationale="No winning runs provided; expected combined multiplier is 1.0x.",
            )

        run_ids: list[str] = []
        axes: list[str] = []
        product = 1.0
        for run_id, axis, m_flop in winning_runs:
            if m_flop <= 0.0 or not math.isfinite(m_flop):
                raise ValueError(f"m_flop for run '{run_id}' must be finite and > 0, got {m_flop}")
            run_ids.append(run_id)
            axes.append(axis)
            product *= float(m_flop)

        seen: set[str] = set()
        duplicates: list[str] = []
        for ax in axes:
            if ax in seen and ax not in duplicates:
                duplicates.append(ax)
            seen.add(ax)

        orthogonal = len(duplicates) == 0
        if orthogonal:
            rationale = (
                f"All {len(winning_runs)} winners span distinct axes ({', '.join(axes)}); "
                f"eligible for orthogonal batch integration targeting {product:.3f}x M_FLOP."
            )
        else:
            rationale = (
                f"Overlapping axes detected ({', '.join(sorted(duplicates))}); "
                f"interactions may be sub-multiplicative relative to naive product {product:.3f}x."
            )

        return BatchIntegrationPlan(
            candidate_run_ids=run_ids,
            axes=axes,
            orthogonal=orthogonal,
            expected_product_m_flop=product,
            rationale=rationale,
        )
