"""Anti-Goodhart transfer-drift monitor, capability regression matrix, and meta-efficiency telemetry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import sqlalchemy as sa
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.storage.database import DatabaseManager
from reishi.storage.models import (
    EvalSuite,
    FrontierAnchor,
    MetaEfficiencySnapshot,
    MultiplierWaterfall,
    Run,
    TransferDriftCheck,
    WatchdogAlert,
)

_FLOAT_TOL = 1e-12


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute 1-based fractional ranks using average rank for ties."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + (j - 1)) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_pearson_correlation(
    xs: Sequence[float],
    ys: Sequence[float],
) -> float | None:
    """Compute exact Pearson correlation in float64; returns `None` on `< 3` points or zero variance."""
    if len(xs) != len(ys):
        raise ValueError(
            f"Sequence lengths must match for Pearson correlation ({len(xs)} != {len(ys)})."
        )
    if len(xs) < 3:
        return None

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None

    dx = x - np.mean(x)
    dy = y - np.mean(y)
    ss_x = float(np.sum(dx * dx))
    ss_y = float(np.sum(dy * dy))
    if ss_x <= 0.0 or ss_y <= 0.0:
        return None

    denom = math.sqrt(ss_x * ss_y)
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    r = float(np.sum(dx * dy) / denom)
    return float(np.clip(r, -1.0, 1.0))


def compute_spearman_correlation(
    xs: Sequence[float],
    ys: Sequence[float],
) -> float | None:
    """Compute exact Spearman rank correlation (average-rank ties) in float64."""
    if len(xs) != len(ys):
        raise ValueError(
            f"Sequence lengths must match for Spearman correlation ({len(xs)} != {len(ys)})."
        )
    if len(xs) < 3:
        return None

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None

    rx = _average_ranks(x)
    ry = _average_ranks(y)
    return compute_pearson_correlation(rx.tolist(), ry.tolist())


class TransferDriftReport(BaseModel):
    """Result of checking correlation between a proxy metric and downstream capabilities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proxy_metric: str
    downstream_suite: str
    n_points: int = Field(ge=0)
    spearman_r: float | None = None
    pearson_r: float | None = None
    drift_detected: bool
    alert_id: str | None = None
    reason: str


class DomainRegressionCheck(BaseModel):
    """Single-domain non-regression audit entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain: str
    baseline_score: float
    candidate_score: float
    delta: float
    max_allowed_regression: float
    passed: bool


class CapabilityRegressionMatrixReport(BaseModel):
    """Multi-domain capability regression gate preventing single-domain cannibalization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    checks: list[DomainRegressionCheck]
    regressed_domains: list[str]


class MetaEfficiencyReport(BaseModel):
    """Rolling RSI compounding-rate and research overhead telemetry snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_days: int = Field(gt=0)
    rsi_log_m_flop_per_week: float
    rsi_log_m_wallclock_per_week: float
    rsi_log_m_dollar_per_1k_usd: float | None = None
    research_overhead_ratio: float = Field(ge=0.0, le=1.0)
    total_gpu_hours: float = Field(ge=0.0)
    frontier_gpu_hours: float = Field(ge=0.0)
    operator_api_cost_usd: float = Field(ge=0.0)
    operator_cost_per_unit_log_m: float | None = None


class TransferDriftMonitor:
    """Monitors proxy-to-capability transfer drift, domain regressions, and RSI meta-efficiency."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def evaluate_transfer_drift(
        self,
        proxy_values: Sequence[float],
        downstream_values: Sequence[float],
        *,
        proxy_metric: str = "uncheatable_bpb",
        downstream_suite: str = "exec_code_math_v1",
        lower_proxy_means_higher_downstream: bool = True,
        min_abs_spearman: float = 0.60,
        frontier_run_id: str | None = None,
        proxy_suite_id: str | None = None,
        regression_matrix: Mapping[str, Any] | None = None,
        persist: bool = True,
    ) -> TransferDriftReport:
        """Check whether proxy gains still track downstream capability gains."""
        if len(proxy_values) != len(downstream_values):
            raise ValueError(
                f"proxy_values and downstream_values must have equal length "
                f"({len(proxy_values)} != {len(downstream_values)})."
            )
        if not (0.0 <= min_abs_spearman <= 1.0):
            raise ValueError("min_abs_spearman must lie in [0.0, 1.0].")

        n_points = len(proxy_values)
        spearman_r = compute_spearman_correlation(proxy_values, downstream_values)
        pearson_r = compute_pearson_correlation(proxy_values, downstream_values)

        if spearman_r is None:
            drift_detected = False
            reason = (
                f"Insufficient data or zero variance for transfer-drift check "
                f"(n_points={n_points}, proxy={proxy_metric}, downstream={downstream_suite})."
            )
        elif lower_proxy_means_higher_downstream:
            drift_detected = spearman_r > -min_abs_spearman
            if drift_detected:
                reason = (
                    f"Goodhart transfer drift detected for {proxy_metric} vs {downstream_suite}: "
                    f"spearman_r={spearman_r:.4f} > {-min_abs_spearman:.2f} "
                    "(expected strong negative correlation)."
                )
            else:
                reason = (
                    f"Transfer correlation healthy for {proxy_metric} vs {downstream_suite}: "
                    f"spearman_r={spearman_r:.4f} <= {-min_abs_spearman:.2f}."
                )
        else:
            drift_detected = spearman_r < min_abs_spearman
            if drift_detected:
                reason = (
                    f"Goodhart transfer drift detected for {proxy_metric} vs {downstream_suite}: "
                    f"spearman_r={spearman_r:.4f} < {min_abs_spearman:.2f} "
                    "(expected strong positive correlation)."
                )
            else:
                reason = (
                    f"Transfer correlation healthy for {proxy_metric} vs {downstream_suite}: "
                    f"spearman_r={spearman_r:.4f} >= {min_abs_spearman:.2f}."
                )

        alert_id: str | None = None
        if persist:
            now = datetime.now(UTC)
            with self._db.session() as sess:
                resolved_run_id = frontier_run_id
                if resolved_run_id is None:
                    anchor = sess.execute(
                        sa.select(FrontierAnchor)
                        .where(FrontierAnchor.is_active.is_(True))
                        .order_by(FrontierAnchor.promoted_at.desc())
                    ).scalars().first()
                    if anchor is not None:
                        resolved_run_id = anchor.promoted_from_run_id
                    else:
                        latest_run = sess.execute(
                            sa.select(Run).order_by(Run.created_at.desc())
                        ).scalars().first()
                        resolved_run_id = latest_run.run_id if latest_run is not None else None

                if drift_detected:
                    alert = WatchdogAlert(
                        severity="critical",
                        category="transfer_drift",
                        run_id=resolved_run_id,
                        summary=reason,
                        details={
                            "proxy_metric": proxy_metric,
                            "downstream_suite": downstream_suite,
                            "n_points": n_points,
                            "spearman_r": spearman_r,
                            "pearson_r": pearson_r,
                            "lower_proxy_means_higher_downstream": (
                                lower_proxy_means_higher_downstream
                            ),
                            "min_abs_spearman": min_abs_spearman,
                        },
                        created_at=now,
                    )
                    sess.add(alert)
                    sess.flush()
                    alert_id = alert.alert_id

                # Resolve FK-backed eval suites for TransferDriftCheck.
                resolved_proxy_suite_id = proxy_suite_id
                if resolved_proxy_suite_id is None:
                    proxy_suite = sess.get(EvalSuite, proxy_metric)
                    if proxy_suite is None:
                        proxy_suite = sess.execute(
                            sa.select(EvalSuite).order_by(EvalSuite.created_at.asc())
                        ).scalars().first()
                    resolved_proxy_suite_id = (
                        proxy_suite.eval_suite_id if proxy_suite is not None else None
                    )

                downstream_row = sess.get(EvalSuite, downstream_suite)
                if downstream_row is None:
                    downstream_row = sess.execute(
                        sa.select(EvalSuite).order_by(EvalSuite.created_at.asc())
                    ).scalars().first()
                resolved_downstream_suite_id = (
                    downstream_row.eval_suite_id if downstream_row is not None else None
                )

                if (
                    resolved_run_id is not None
                    and resolved_proxy_suite_id is not None
                    and resolved_downstream_suite_id is not None
                ):
                    matrix_payload: dict[str, Any] = {
                        "proxy_metric": proxy_metric,
                        "downstream_suite": downstream_suite,
                        "n_points": n_points,
                        "spearman_r": spearman_r,
                        "spearman_undefined": spearman_r is None,
                        "pearson_r": pearson_r,
                        "lower_proxy_means_higher_downstream": (
                            lower_proxy_means_higher_downstream
                        ),
                        "min_abs_spearman": min_abs_spearman,
                        "reason": reason,
                    }
                    if regression_matrix is not None:
                        matrix_payload["domains"] = dict(regression_matrix)

                    sess.add(
                        TransferDriftCheck(
                            frontier_run_id=resolved_run_id,
                            proxy_suite_id=resolved_proxy_suite_id,
                            downstream_suite_id=resolved_downstream_suite_id,
                            spearman_corr_window=0.0 if spearman_r is None else spearman_r,
                            regression_matrix_json=matrix_payload,
                            drift_detected=drift_detected,
                            checked_at=now,
                        )
                    )
                sess.flush()

        return TransferDriftReport(
            proxy_metric=proxy_metric,
            downstream_suite=downstream_suite,
            n_points=n_points,
            spearman_r=spearman_r,
            pearson_r=pearson_r,
            drift_detected=drift_detected,
            alert_id=alert_id,
            reason=reason,
        )

    def check_capability_regression_matrix(
        self,
        baseline_scores: Mapping[str, float],
        candidate_scores: Mapping[str, float],
        *,
        max_regression_by_domain: Mapping[str, float] | None = None,
        default_max_regression: float = 0.01,
        higher_is_better: bool = True,
    ) -> CapabilityRegressionMatrixReport:
        """Enforce non-regression floors across every evaluated capability domain."""
        if default_max_regression < 0.0:
            raise ValueError("default_max_regression must be non-negative.")

        overrides = max_regression_by_domain or {}
        checks: list[DomainRegressionCheck] = []
        regressed_domains: list[str] = []

        for domain in sorted(baseline_scores):
            if domain not in candidate_scores:
                raise ValueError(f"Candidate scores missing baseline domain '{domain}'.")
            base_val = float(baseline_scores[domain])
            cand_val = float(candidate_scores[domain])
            if not (math.isfinite(base_val) and math.isfinite(cand_val)):
                raise ValueError(f"Scores for domain '{domain}' must be finite.")
            max_reg = float(overrides.get(domain, default_max_regression))
            if max_reg < 0.0:
                raise ValueError(f"max_allowed_regression for '{domain}' must be non-negative.")

            delta = cand_val - base_val
            if higher_is_better:
                passed = delta >= -(max_reg + _FLOAT_TOL)
            else:
                passed = delta <= (max_reg + _FLOAT_TOL)

            if not passed:
                regressed_domains.append(domain)

            checks.append(
                DomainRegressionCheck(
                    domain=domain,
                    baseline_score=base_val,
                    candidate_score=cand_val,
                    delta=delta,
                    max_allowed_regression=max_reg,
                    passed=passed,
                )
            )

        return CapabilityRegressionMatrixReport(
            passed=len(regressed_domains) == 0,
            checks=checks,
            regressed_domains=regressed_domains,
        )

    def compute_meta_efficiency_snapshot(
        self,
        cfg: ReishiConfig,
        *,
        window_days: int = 7,
        operator_api_cost_usd: float = 0.0,
        now: datetime | None = None,
        persist: bool = True,
    ) -> MetaEfficiencyReport:
        """Compute rolling RSI compounding rate, overhead ratio, and operator inference ROI."""
        if window_days <= 0:
            raise ValueError("window_days must be > 0.")
        if operator_api_cost_usd < 0.0:
            raise ValueError("operator_api_cost_usd must be non-negative.")

        ref_now = _ensure_utc(now) if now is not None else datetime.now(UTC)
        window_start = ref_now - timedelta(days=window_days)
        default_gpu_rate = float(cfg.runner.bare_metal_torchrun.gpu_cost_per_hour_usd)

        with self._db.session() as sess:
            all_wf = list(sess.execute(sa.select(MultiplierWaterfall)).scalars())
            wf_rows = [
                row
                for row in all_wf
                if window_start <= _ensure_utc(row.promoted_at) <= ref_now
            ]
            promoted_run_ids = {row.promoted_run_id for row in wf_rows}

            all_runs = list(sess.execute(sa.select(Run)).scalars())
            window_runs: list[Run] = []
            for run in all_runs:
                ref_ts = run.ended_at or run.started_at or run.created_at
                ref_ts_utc = _ensure_utc(ref_ts)
                if window_start <= ref_ts_utc <= ref_now:
                    window_runs.append(run)

            total_log_m_flop = sum(
                math.log(float(row.incremental_m_flop))
                for row in wf_rows
                if row.incremental_m_flop is not None and row.incremental_m_flop > 0.0
            )
            total_log_m_wallclock = sum(
                math.log(float(row.incremental_m_wallclock))
                for row in wf_rows
                if row.incremental_m_wallclock is not None and row.incremental_m_wallclock > 0.0
            )

            weeks = float(window_days) / 7.0
            rsi_log_m_flop_per_week = float(total_log_m_flop / weeks)
            rsi_log_m_wallclock_per_week = float(total_log_m_wallclock / weeks)

            total_gpu_hours = 0.0
            frontier_gpu_hours = 0.0
            total_gpu_cost_usd = 0.0
            for run in window_runs:
                hrs = max(0.0, float(run.wallclock_gpu_hours))
                total_gpu_hours += hrs
                if run.is_pareto_frontier or run.run_id in promoted_run_ids:
                    frontier_gpu_hours += hrs
                if run.estimated_cost_usd is not None:
                    total_gpu_cost_usd += max(0.0, float(run.estimated_cost_usd))
                else:
                    total_gpu_cost_usd += hrs * default_gpu_rate

            overhead_ratio = (
                float((total_gpu_hours - frontier_gpu_hours) / total_gpu_hours)
                if total_gpu_hours > 0.0
                else 0.0
            )
            overhead_ratio = max(0.0, min(1.0, overhead_ratio))

            total_spend_usd = total_gpu_cost_usd + float(operator_api_cost_usd)
            rsi_log_m_dollar_per_1k_usd: float | None = (
                float(total_log_m_flop / (total_spend_usd / 1000.0))
                if total_spend_usd > 0.0
                else None
            )
            operator_cost_per_unit_log_m: float | None = (
                float(operator_api_cost_usd / total_log_m_flop)
                if total_log_m_flop > 0.0
                else None
            )

            if persist:
                sess.add(
                    MetaEfficiencySnapshot(
                        window_start=window_start,
                        window_end=ref_now,
                        rsi_log_m_flop_per_week=rsi_log_m_flop_per_week,
                        rsi_log_m_wallclock_per_week=rsi_log_m_wallclock_per_week,
                        rsi_log_m_per_1k_usd=rsi_log_m_dollar_per_1k_usd,
                        research_overhead_ratio=overhead_ratio,
                        total_gpu_cost_usd=total_gpu_cost_usd,
                        operator_api_cost_usd=float(operator_api_cost_usd),
                        generated_at=ref_now,
                    )
                )
                sess.flush()

        return MetaEfficiencyReport(
            window_days=window_days,
            rsi_log_m_flop_per_week=rsi_log_m_flop_per_week,
            rsi_log_m_wallclock_per_week=rsi_log_m_wallclock_per_week,
            rsi_log_m_dollar_per_1k_usd=rsi_log_m_dollar_per_1k_usd,
            research_overhead_ratio=overhead_ratio,
            total_gpu_hours=total_gpu_hours,
            frontier_gpu_hours=frontier_gpu_hours,
            operator_api_cost_usd=float(operator_api_cost_usd),
            operator_cost_per_unit_log_m=operator_cost_per_unit_log_m,
        )


__all__ = [
    "CapabilityRegressionMatrixReport",
    "DomainRegressionCheck",
    "MetaEfficiencyReport",
    "TransferDriftMonitor",
    "TransferDriftReport",
    "compute_pearson_correlation",
    "compute_spearman_correlation",
]
