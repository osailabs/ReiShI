"""Archive-wide Bayesian Ridge surrogate meta-model and thread saturation detector."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import sqlalchemy as sa
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.enums import ExitClassification, ExperimentAxis, RunStatus
from reishi.storage.database import DatabaseManager
from reishi.storage.models import Experiment, ResearchThread, Run

_LOG10_CONFIG_KEYS: frozenset[str] = frozenset(
    {"lr", "learning_rate", "max_lr", "min_lr", "peak_lr", "base_lr"}
)
_UNSTABLE_EXIT_CLASSES: frozenset[str] = frozenset(
    {
        ExitClassification.NAN_DIVERGENCE.value,
        ExitClassification.PRECISION_COLLAPSE.value,
        ExitClassification.OOM.value,
        ExitClassification.KERNEL_NUMERICAL_MISMATCH.value,
    }
)
_MIN_NOISE_VAR = 1e-8
_MAX_PRED_VAR = 25.0
_MAX_LOG_M = 20.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SurrogateTrainingRecord(_StrictFrozenModel):
    """Historical run observation used to fit `ArchiveSurrogatePrior`."""

    experiment_id: str
    run_id: str
    axis: str
    hardware_sku: str
    direct_flops: float = Field(ge=0.0)
    n_active_params: int = Field(gt=0)
    config_features: dict[str, float] = Field(default_factory=dict)
    observed_m_flop: float | None = None
    observed_bpb: float | None = None
    observed_mfu: float | None = None
    stable: bool = True


class SurrogatePrediction(_StrictFrozenModel):
    """Posterior predictive estimate and Gaussian Expected Improvement for a candidate."""

    predicted_m_flop: float | None
    m_flop_std: float | None
    predicted_mfu: float | None
    stability_prob: float = Field(ge=0.0, le=1.0)
    expected_improvement: float | None
    is_fitted: bool
    n_training_runs: int = Field(ge=0)


class ThreadSaturationStatus(_StrictFrozenModel):
    """Diminishing-returns diagnostic for a single `research_thread`."""

    thread_id: str
    title: str
    axis: str
    total_runs: int = Field(ge=0)
    total_gpu_hours: float = Field(ge=0.0)
    marginal_log_m_per_gpu_hr: float | None
    consecutive_zero_gain_runs: int = Field(ge=0)
    saturation_score: float = Field(ge=0.0, le=1.0)
    should_pivot: bool
    reason: str


class ExplorationExploitationReport(_StrictFrozenModel):
    """Portfolio-level axis entropy and saturated-thread pivot recommendations."""

    as_of: datetime
    axis_counts: dict[str, int]
    axis_entropy_bits: float = Field(ge=0.0)
    exploration_ratio: float = Field(ge=0.0, le=1.0)
    saturated_threads: list[ThreadSaturationStatus]
    recommended_pivot_axes: list[str]


def _extract_numeric_config(config_json: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite scalar numeric entries (excluding bools) from an experiment config."""
    out: dict[str, float] = {}
    for key in sorted(config_json.keys()):
        val = config_json[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        fval = float(val)
        if math.isfinite(fval):
            out[str(key)] = fval
    return out


def _transform_config_value(key: str, value: float) -> float:
    if key in _LOG10_CONFIG_KEYS and value > 0.0:
        return math.log10(value)
    return value


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z * _INV_SQRT_2))


def _normal_pdf(z: float) -> float:
    if abs(z) > 38.0:
        return 0.0
    return _INV_SQRT_2PI * math.exp(-0.5 * z * z)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        ex = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + ex)
    ex = math.exp(max(x, -60.0))
    return ex / (1.0 + ex)


class ArchiveSurrogatePrior:
    """Closed-form Bayesian Ridge surrogate over historical archive runs."""

    def __init__(self, ridge_alpha: float = 1.0, min_runs_to_fit: int = 3) -> None:
        if ridge_alpha <= 0.0 or not math.isfinite(ridge_alpha):
            raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha}")
        if min_runs_to_fit < 1:
            raise ValueError(f"min_runs_to_fit must be >= 1, got {min_runs_to_fit}")

        self.ridge_alpha = float(ridge_alpha)
        self.min_runs_to_fit = int(min_runs_to_fit)

        self._is_fitted: bool = False
        self._n_training_runs: int = 0
        self._n_stable_runs: int = 0
        self._config_keys: tuple[str, ...] = ()
        self._axis_values: tuple[str, ...] = ()
        self._cont_means: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._cont_stds: NDArray[np.float64] = np.empty(0, dtype=np.float64)

        # Log-M_FLOP Bayesian Ridge parameters
        self._m_weights: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._m_cov_inv: NDArray[np.float64] = np.empty((0, 0), dtype=np.float64)
        self._m_noise_var: float = 1.0

        # Optional MFU Bayesian Ridge parameters
        self._mfu_weights: NDArray[np.float64] | None = None

        # Optional L2-regularized logistic stability model
        self._stab_weights: NDArray[np.float64] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def n_training_runs(self) -> int:
        return self._n_training_runs

    def _encode_raw_continuous(
        self,
        *,
        direct_flops: float,
        n_active_params: int,
        config_features: Mapping[str, float],
        fill_means: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        n_cont = 2 + len(self._config_keys)
        row = np.empty(n_cont, dtype=np.float64)
        row[0] = math.log10(max(direct_flops, 1.0))
        row[1] = math.log10(max(float(n_active_params), 1.0))
        for i, key in enumerate(self._config_keys):
            raw = config_features.get(key)
            if raw is not None and math.isfinite(raw):
                row[2 + i] = _transform_config_value(key, float(raw))
            elif fill_means is not None:
                row[2 + i] = float(fill_means[2 + i])
            else:
                row[2 + i] = math.nan
        return row

    def _encode_design_row(
        self,
        *,
        axis: str,
        direct_flops: float,
        n_active_params: int,
        config_features: Mapping[str, float],
    ) -> NDArray[np.float64]:
        raw_cont = self._encode_raw_continuous(
            direct_flops=direct_flops,
            n_active_params=n_active_params,
            config_features=config_features,
            fill_means=self._cont_means,
        )
        norm_cont = (raw_cont - self._cont_means) / self._cont_stds
        axis_oh = np.zeros(len(self._axis_values), dtype=np.float64)
        for idx, ax in enumerate(self._axis_values):
            if ax == axis:
                axis_oh[idx] = 1.0
                break
        return np.concatenate(([1.0], norm_cont, axis_oh))

    def _build_design_matrix(
        self,
        records: Sequence[SurrogateTrainingRecord],
    ) -> NDArray[np.float64]:
        rows = [
            self._encode_design_row(
                axis=rec.axis,
                direct_flops=rec.direct_flops,
                n_active_params=rec.n_active_params,
                config_features=rec.config_features,
            )
            for rec in records
        ]
        return np.vstack(rows)

    def _fit_ridge(
        self,
        x_mat: NDArray[np.float64],
        y_vec: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        n_samples, n_features = x_mat.shape
        penalty = np.full(n_features, self.ridge_alpha, dtype=np.float64)
        penalty[0] = 1e-10  # Keep intercept practically unpenalized
        precision = x_mat.T @ x_mat + np.diag(penalty)
        cov_inv = np.linalg.inv(precision)
        weights = cov_inv @ (x_mat.T @ y_vec)

        residuals = y_vec - x_mat @ weights
        rss = float(np.dot(residuals, residuals))
        # Effective degrees of freedom: tr(X (X^T X + Lambda)^(-1) X^T)
        eff_dof = float(np.sum(x_mat * (x_mat @ cov_inv)))
        denom = max(float(n_samples) - eff_dof, 1.0)
        noise_var = max(rss / denom, _MIN_NOISE_VAR)
        return weights, cov_inv, noise_var

    def _fit_logistic_stability(
        self,
        x_mat: NDArray[np.float64],
        labels: NDArray[np.float64],
    ) -> NDArray[np.float64] | None:
        if len(labels) < self.min_runs_to_fit:
            return None
        if np.all(labels == labels[0]):
            return None

        n_features = x_mat.shape[1]
        penalty = np.full(n_features, self.ridge_alpha, dtype=np.float64)
        penalty[0] = 1e-6
        reg_mat = np.diag(penalty)

        w = np.zeros(n_features, dtype=np.float64)
        for _ in range(25):
            logits = np.clip(x_mat @ w, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = x_mat.T @ (probs - labels) + penalty * w
            diag_w = np.clip(probs * (1.0 - probs), 1e-6, 0.25)
            hess = (x_mat.T * diag_w) @ x_mat + reg_mat
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            w = w - step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        return w

    def _fallback_stability_prob(self) -> float:
        return (float(self._n_stable_runs) + 1.0) / (float(self._n_training_runs) + 2.0)

    def fit(self, records: Sequence[SurrogateTrainingRecord]) -> ArchiveSurrogatePrior:
        """Fit the Bayesian Ridge surrogate and stability estimator from records."""
        self._n_training_runs = len(records)
        self._n_stable_runs = sum(1 for r in records if r.stable)
        self._mfu_weights = None
        self._stab_weights = None

        valid_m = [
            r
            for r in records
            if r.observed_m_flop is not None
            and math.isfinite(r.observed_m_flop)
            and r.observed_m_flop > 0.0
            and r.direct_flops > 0.0
            and r.n_active_params > 0
        ]
        if len(valid_m) < self.min_runs_to_fit:
            self._is_fitted = False
            return self

        key_set: set[str] = set()
        axis_set: set[str] = set()
        for rec in records:
            axis_set.add(rec.axis)
            for k, v in rec.config_features.items():
                if math.isfinite(v):
                    key_set.add(k)

        self._config_keys = tuple(sorted(key_set))
        self._axis_values = tuple(sorted(axis_set))

        raw_cont_mat = np.vstack(
            [
                self._encode_raw_continuous(
                    direct_flops=r.direct_flops,
                    n_active_params=r.n_active_params,
                    config_features=r.config_features,
                    fill_means=None,
                )
                for r in valid_m
            ]
        )
        means = np.zeros(raw_cont_mat.shape[1], dtype=np.float64)
        stds = np.ones(raw_cont_mat.shape[1], dtype=np.float64)
        for col_idx in range(raw_cont_mat.shape[1]):
            col = raw_cont_mat[:, col_idx]
            finite_vals = col[np.isfinite(col)]
            if finite_vals.size > 0:
                means[col_idx] = float(np.mean(finite_vals))
                col_std = float(np.std(finite_vals))
                stds[col_idx] = col_std if col_std >= 1e-12 else 1.0

        self._cont_means = means
        self._cont_stds = stds

        x_m = self._build_design_matrix(valid_m)
        y_log_m = np.array(
            [math.log(float(r.observed_m_flop)) for r in valid_m if r.observed_m_flop is not None],
            dtype=np.float64,
        )
        self._m_weights, self._m_cov_inv, self._m_noise_var = self._fit_ridge(x_m, y_log_m)
        self._is_fitted = True

        # Optional MFU fit
        valid_mfu = [
            r
            for r in records
            if r.observed_mfu is not None
            and math.isfinite(r.observed_mfu)
            and r.direct_flops > 0.0
            and r.n_active_params > 0
        ]
        if len(valid_mfu) >= self.min_runs_to_fit:
            x_mfu = self._build_design_matrix(valid_mfu)
            y_mfu = np.array(
                [float(r.observed_mfu) for r in valid_mfu if r.observed_mfu is not None],
                dtype=np.float64,
            )
            mfu_w, _, _ = self._fit_ridge(x_mfu, y_mfu)
            self._mfu_weights = mfu_w

        # Optional logistic stability fit
        valid_stab = [r for r in records if r.direct_flops > 0.0 and r.n_active_params > 0]
        if valid_stab:
            x_stab = self._build_design_matrix(valid_stab)
            y_stab = np.array([1.0 if r.stable else 0.0 for r in valid_stab], dtype=np.float64)
            self._stab_weights = self._fit_logistic_stability(x_stab, y_stab)

        return self

    def fit_from_archive(self, db: DatabaseManager) -> ArchiveSurrogatePrior:
        """Load historical runs and experiments from `db` and fit the surrogate."""
        terminal_statuses = (
            RunStatus.COMPLETED.value,
            RunStatus.PRUNED.value,
            RunStatus.FAILED.value,
        )
        stmt = (
            sa.select(Run, Experiment)
            .join(Experiment, Run.experiment_id == Experiment.experiment_id)
            .where(Run.status.in_(terminal_statuses))
        )
        records: list[SurrogateTrainingRecord] = []
        with db.session() as session:
            for run, exp in session.execute(stmt).all():
                cfg_feats = _extract_numeric_config(exp.config_json or {})
                is_unstable = (
                    run.exit_classification in _UNSTABLE_EXIT_CLASSES
                    if run.exit_classification is not None
                    else False
                )
                records.append(
                    SurrogateTrainingRecord(
                        experiment_id=exp.experiment_id,
                        run_id=run.run_id,
                        axis=exp.axis,
                        hardware_sku=run.hardware_sku,
                        direct_flops=float(run.direct_flops),
                        n_active_params=int(run.n_active_params),
                        config_features=cfg_feats,
                        observed_m_flop=float(run.m_flop) if run.m_flop is not None else None,
                        observed_bpb=(
                            float(run.final_uncheatable_bpb)
                            if run.final_uncheatable_bpb is not None
                            else None
                        ),
                        observed_mfu=float(run.mean_mfu) if run.mean_mfu is not None else None,
                        stable=not is_unstable,
                    )
                )
        return self.fit(records)

    def predict(
        self,
        axis: str,
        direct_flops: float,
        n_active_params: int,
        config_features: Mapping[str, float],
        *,
        incumbent_best_m_flop: float = 1.0,
    ) -> SurrogatePrediction:
        """Predict `M_FLOP` (with posterior std), `MFU`, stability probability, and EI."""
        if not self._is_fitted:
            return SurrogatePrediction(
                predicted_m_flop=None,
                m_flop_std=None,
                predicted_mfu=None,
                stability_prob=self._fallback_stability_prob(),
                expected_improvement=None,
                is_fitted=False,
                n_training_runs=self._n_training_runs,
            )

        x_vec = self._encode_design_row(
            axis=axis,
            direct_flops=direct_flops,
            n_active_params=n_active_params,
            config_features=config_features,
        )
        mu_log = float(np.clip(np.dot(x_vec, self._m_weights), -_MAX_LOG_M, _MAX_LOG_M))
        quad = max(float(x_vec @ (self._m_cov_inv @ x_vec)), 0.0)
        var_log = float(np.clip(self._m_noise_var * (1.0 + quad), _MIN_NOISE_VAR, _MAX_PRED_VAR))
        std_log = math.sqrt(var_log)

        pred_m = math.exp(mu_log)
        # Exact log-normal standard deviation in M_FLOP space
        std_m = pred_m * math.sqrt(max(math.expm1(var_log), _MIN_NOISE_VAR))

        tau = math.log(max(incumbent_best_m_flop, 1e-12))
        z = (mu_log - tau) / std_log
        ei_log = max(0.0, (mu_log - tau) * _normal_cdf(z) + std_log * _normal_pdf(z))

        pred_mfu: float | None = None
        if self._mfu_weights is not None:
            raw_mfu = float(np.dot(x_vec, self._mfu_weights))
            pred_mfu = float(np.clip(raw_mfu, 0.0, 1.0))

        if self._stab_weights is not None:
            stab_prob = _sigmoid(float(np.dot(x_vec, self._stab_weights)))
        else:
            stab_prob = self._fallback_stability_prob()

        return SurrogatePrediction(
            predicted_m_flop=pred_m,
            m_flop_std=std_m,
            predicted_mfu=pred_mfu,
            stability_prob=min(max(stab_prob, 0.0), 1.0),
            expected_improvement=ei_log,
            is_fitted=True,
            n_training_runs=self._n_training_runs,
        )


def compute_thread_saturation(
    db: DatabaseManager,
    *,
    zero_gain_threshold: float = 1.02,
    streak_limit: int = 3,
) -> ExplorationExploitationReport:
    """Detect saturated research threads and measure axis exploration entropy."""
    if zero_gain_threshold <= 0.0:
        raise ValueError(f"zero_gain_threshold must be > 0, got {zero_gain_threshold}")
    if streak_limit < 1:
        raise ValueError(f"streak_limit must be >= 1, got {streak_limit}")

    with db.session() as session:
        threads = list(session.execute(sa.select(ResearchThread)).scalars())
        experiments = list(session.execute(sa.select(Experiment)).scalars())
        runs = list(session.execute(sa.select(Run)).scalars())

    exp_by_thread: dict[str, list[Experiment]] = {}
    axis_counter: Counter[str] = Counter()
    for exp in experiments:
        axis_counter[exp.axis] += 1
        if exp.thread_id is not None:
            exp_by_thread.setdefault(exp.thread_id, []).append(exp)

    runs_by_exp: dict[str, list[Run]] = {}
    for run in runs:
        runs_by_exp.setdefault(run.experiment_id, []).append(run)

    saturated_statuses: list[ThreadSaturationStatus] = []
    saturated_axes: set[str] = set()

    for thread in threads:
        thread_exps = exp_by_thread.get(thread.thread_id, [])
        thread_runs: list[Run] = []
        for exp in thread_exps:
            thread_runs.extend(runs_by_exp.get(exp.experiment_id, []))

        thread_runs.sort(
            key=lambda r: (
                (r.ended_at or r.created_at).astimezone(UTC)
                if (r.ended_at or r.created_at).tzinfo is not None
                else (r.ended_at or r.created_at).replace(tzinfo=UTC),
                r.run_id,
            )
        )

        total_runs = len(thread_runs)
        run_gpu_hours = sum(max(float(r.wallclock_gpu_hours), 0.0) for r in thread_runs)
        total_gpu_hours = run_gpu_hours if run_gpu_hours > 0.0 else max(float(thread.gpu_hours_spent), 0.0)

        scored_runs = [
            r
            for r in thread_runs
            if r.m_flop is not None and math.isfinite(r.m_flop) and r.m_flop > 0.0
        ]

        # Trailing consecutive zero-gain streak
        streak = 0
        for r in reversed(scored_runs):
            if r.m_flop is not None and r.m_flop < zero_gain_threshold:
                streak += 1
            else:
                break

        marginal_log_m_per_hr: float | None = None
        if scored_runs:
            window = scored_runs[-streak_limit:]
            window_gain = sum(
                max(0.0, math.log(float(r.m_flop)))
                for r in window
                if r.m_flop is not None
            )
            window_hours = sum(max(float(r.wallclock_gpu_hours), 0.0) for r in window)
            if window_hours > 0.0:
                marginal_log_m_per_hr = window_gain / window_hours
            elif total_gpu_hours > 0.0:
                marginal_log_m_per_hr = window_gain / total_gpu_hours

        if total_runs == 0:
            sat_score = 0.0
            should_pivot = False
            reason = "No runs recorded yet on this thread."
        else:
            streak_component = min(1.0, float(streak) / float(streak_limit))
            if marginal_log_m_per_hr is not None:
                gain_component = 1.0 / (1.0 + max(marginal_log_m_per_hr, 0.0) * 10.0)
            else:
                gain_component = 0.0
            sat_score = min(1.0, max(0.0, 0.65 * streak_component + 0.35 * gain_component))
            should_pivot = streak >= streak_limit or (
                sat_score >= 0.80 and total_runs >= streak_limit
            )
            if should_pivot:
                gain_txt = (
                    f"{marginal_log_m_per_hr:.4f}"
                    if marginal_log_m_per_hr is not None
                    else "n/a"
                )
                reason = (
                    f"Thread saturated: {streak} consecutive runs below "
                    f"{zero_gain_threshold:.2f}x M_FLOP (marginal log-M/GPU-hr={gain_txt})."
                )
                saturated_axes.add(thread.axis)
            else:
                reason = (
                    f"Thread active: streak={streak}/{streak_limit}, "
                    f"saturation_score={sat_score:.2f}."
                )

        saturated_statuses.append(
            ThreadSaturationStatus(
                thread_id=thread.thread_id,
                title=thread.title,
                axis=thread.axis,
                total_runs=total_runs,
                total_gpu_hours=total_gpu_hours,
                marginal_log_m_per_gpu_hr=marginal_log_m_per_hr,
                consecutive_zero_gain_runs=streak,
                saturation_score=sat_score,
                should_pivot=should_pivot,
                reason=reason,
            )
        )

    # Fall back to thread axes if no experiments exist yet
    if not axis_counter and threads:
        for thread in threads:
            axis_counter[thread.axis] += 1

    axis_counts = dict(sorted(axis_counter.items()))
    total_count = sum(axis_counts.values())
    if total_count > 0:
        entropy_bits = -sum(
            (c / total_count) * math.log2(c / total_count)
            for c in axis_counts.values()
            if c > 0
        )
        entropy_bits = max(0.0, entropy_bits)
    else:
        entropy_bits = 0.0

    n_axes = len(axis_counts)
    exploration_ratio = (
        min(1.0, max(0.0, entropy_bits / math.log2(n_axes))) if n_axes >= 2 else 0.0
    )

    candidate_axes = [
        ax.value for ax in ExperimentAxis if ax.value not in saturated_axes
    ]
    candidate_axes.sort(key=lambda ax: (axis_counts.get(ax, 0), ax))
    recommended_pivot_axes = candidate_axes[:3]

    return ExplorationExploitationReport(
        as_of=datetime.now(UTC),
        axis_counts=axis_counts,
        axis_entropy_bits=entropy_bits,
        exploration_ratio=exploration_ratio,
        saturated_threads=saturated_statuses,
        recommended_pivot_axes=recommended_pivot_axes,
    )
