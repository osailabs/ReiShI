"""Tokenizer-invariant BPB, Monorepo Log-PPL, low-variance proxies, and archive noise model."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.flops import bayesian_shrunk_variance, nll_to_bpb, nll_to_log_ppl


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvalMetricSummary(_StrictModel):
    """Exact corpus-level BPB & log-PPL summary with deterministic bootstrap CI for BPB."""

    bpb: float
    log_ppl: float
    nll_sum: float
    byte_count: int = Field(gt=0)
    token_count: int = Field(gt=0)
    n_samples: int = Field(ge=1)
    ci_low: float
    ci_high: float


class CapabilityThresholdSpec(_StrictModel):
    """Calibrated capability threshold evaluated against Monorepo Eval metrics."""

    label: str
    metric_name: Literal["log_ppl", "bpb"]
    threshold_value: float


class CapabilityThresholdLike(Protocol):
    """Structural protocol satisfied by both `CapabilityThresholdSpec` and ORM rows."""

    @property
    def label(self) -> str: ...

    @property
    def metric_name(self) -> str: ...

    @property
    def threshold_value(self) -> float: ...


class MonorepoEvalSummary(_StrictModel):
    """Paired Monorepo Pretrain vs. Monorepo Eval summary and crossed capability thresholds."""

    pretrain_log_ppl: float
    pretrain_bpb: float
    eval_log_ppl: float
    eval_bpb: float
    generalization_gap_log_ppl: float
    generalization_gap_bpb: float
    context_mode: str = "file"
    crossed_thresholds: list[str] = Field(default_factory=list)


class NoiseEstimate(_StrictModel):
    """Empirical residual noise estimate with optional Bayesian shrinkage for cold start."""

    stderr: float = Field(ge=0.0)
    variance: float = Field(ge=0.0)
    n_historical_runs: int = Field(ge=0)
    used_prior_shrinkage: bool


def compute_bpb_and_log_ppl(
    sample_nlls: Sequence[float],
    sample_bytes: Sequence[int],
    sample_tokens: Sequence[int],
    *,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> EvalMetricSummary:
    """Compute exact corpus-level BPB and log-PPL with document-resampling bootstrap CI.

    Corpus-level aggregation sums numerator and denominator before dividing so longer
    documents are weighted identically to evaluation over the concatenated byte/token stream.
    """
    n_samples = len(sample_nlls)
    if n_samples == 0:
        raise ValueError("sample_nlls must not be empty")
    if len(sample_bytes) != n_samples or len(sample_tokens) != n_samples:
        raise ValueError("sample_nlls, sample_bytes, and sample_tokens must have equal length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")

    nlls = np.asarray(sample_nlls, dtype=np.float64)
    n_bytes = np.asarray(sample_bytes, dtype=np.float64)
    n_tokens = np.asarray(sample_tokens, dtype=np.float64)

    if not np.all(np.isfinite(nlls)) or np.any(nlls < 0.0):
        raise ValueError("sample_nlls must contain finite non-negative numbers")
    if not np.all(np.isfinite(n_bytes)) or np.any(n_bytes < 0.0):
        raise ValueError("sample_bytes must contain finite non-negative integers")
    if not np.all(np.isfinite(n_tokens)) or np.any(n_tokens < 0.0):
        raise ValueError("sample_tokens must contain finite non-negative integers")

    nll_sum = float(np.sum(nlls))
    byte_count = int(sum(int(b) for b in sample_bytes))
    token_count = int(sum(int(t) for t in sample_tokens))

    bpb = nll_to_bpb(nll_sum, byte_count)
    log_ppl = nll_to_log_ppl(nll_sum, token_count)

    if n_samples == 1:
        return EvalMetricSummary(
            bpb=bpb,
            log_ppl=log_ppl,
            nll_sum=nll_sum,
            byte_count=byte_count,
            token_count=token_count,
            n_samples=n_samples,
            ci_low=bpb,
            ci_high=bpb,
        )

    ln2 = math.log(2.0)
    rng = np.random.default_rng(seed)
    chunk_size = 250
    boot_chunks: list[np.ndarray] = []
    remaining = n_bootstrap
    while remaining > 0:
        cur = min(remaining, chunk_size)
        idx = rng.integers(0, n_samples, size=(cur, n_samples))
        boot_nll = nlls[idx].sum(axis=1)
        boot_bytes = n_bytes[idx].sum(axis=1)
        valid = boot_bytes > 0.0
        if np.any(valid):
            boot_chunks.append(boot_nll[valid] / (boot_bytes[valid] * ln2))
        remaining -= cur

    if not boot_chunks:
        ci_low = bpb
        ci_high = bpb
    else:
        boot_bpb = np.concatenate(boot_chunks)
        q_low, q_high = np.quantile(boot_bpb, [alpha / 2.0, 1.0 - alpha / 2.0])
        ci_low = float(min(float(q_low), bpb))
        ci_high = float(max(float(q_high), bpb))

    return EvalMetricSummary(
        bpb=bpb,
        log_ppl=log_ppl,
        nll_sum=nll_sum,
        byte_count=byte_count,
        token_count=token_count,
        n_samples=n_samples,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def evaluate_monorepo_pair(
    pretrain_summary: EvalMetricSummary,
    eval_summary: EvalMetricSummary,
    *,
    context_mode: str = "file",
    capability_thresholds: Sequence[CapabilityThresholdLike] | None = None,
) -> MonorepoEvalSummary:
    """Compare paired Monorepo Pretrain vs. Eval summaries and detect crossed thresholds.

    A threshold is considered crossed when the eval metric is less than or equal to
    `threshold_value` (since lower BPB and log-PPL indicate stronger capability).
    """
    crossed: list[str] = []
    if capability_thresholds is not None:
        for threshold in capability_thresholds:
            metric = threshold.metric_name
            if metric == "log_ppl":
                if eval_summary.log_ppl <= threshold.threshold_value:
                    crossed.append(threshold.label)
            elif metric == "bpb":
                if eval_summary.bpb <= threshold.threshold_value:
                    crossed.append(threshold.label)
            else:
                raise ValueError(
                    f"Unsupported capability threshold metric_name: {metric!r} "
                    "(expected 'log_ppl' or 'bpb')"
                )

    return MonorepoEvalSummary(
        pretrain_log_ppl=pretrain_summary.log_ppl,
        pretrain_bpb=pretrain_summary.bpb,
        eval_log_ppl=eval_summary.log_ppl,
        eval_bpb=eval_summary.bpb,
        generalization_gap_log_ppl=eval_summary.log_ppl - pretrain_summary.log_ppl,
        generalization_gap_bpb=eval_summary.bpb - pretrain_summary.bpb,
        context_mode=context_mode,
        crossed_thresholds=crossed,
    )


def compute_brier_score(
    probs: Sequence[float] | Sequence[Sequence[float]],
    labels: Sequence[int] | Sequence[float] | Sequence[Sequence[float]],
) -> float:
    """Compute mean Brier score for binary (1D probs) or multi-class (2D probs) predictions."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    if p.size == 0 or y.size == 0:
        raise ValueError("probs and labels must not be empty")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("probs must contain finite values within [0.0, 1.0]")

    if p.ndim == 1:
        if y.ndim != 1 or y.shape[0] != p.shape[0]:
            raise ValueError("For binary probs (1D), labels must be 1D with the same length")
        if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("Binary labels must be finite values within [0.0, 1.0]")
        return float(np.mean((p - y) ** 2))

    if p.ndim == 2:
        n_items, n_classes = p.shape
        if y.ndim == 1:
            if y.shape[0] != n_items:
                raise ValueError("labels length must match number of rows in probs")
            int_labels = np.asarray(labels, dtype=np.int64)
            if not np.array_equal(int_labels.astype(np.float64), y):
                raise ValueError("1D multi-class labels must be integer class indices")
            if np.any(int_labels < 0) or np.any(int_labels >= n_classes):
                raise ValueError("Multi-class label index out of bounds")
            one_hot = np.zeros_like(p)
            one_hot[np.arange(n_items), int_labels] = 1.0
            return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
        if y.ndim == 2:
            if y.shape != p.shape:
                raise ValueError("2D one-hot labels must have the same shape as probs")
            if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
                raise ValueError("One-hot labels must be finite values within [0.0, 1.0]")
            return float(np.mean(np.sum((p - y) ** 2, axis=1)))
        raise ValueError("labels must be 1D class indices or 2D one-hot vectors")

    raise ValueError("probs must be a 1D (binary) or 2D (multi-class) array")


def compute_normalized_answer_prob(
    choice_logprobs: Sequence[Sequence[float]],
    correct_indices: Sequence[int],
) -> float:
    """Compute mean softmax-normalized probability assigned to the correct choice."""
    if not choice_logprobs:
        raise ValueError("choice_logprobs must not be empty")
    if len(choice_logprobs) != len(correct_indices):
        raise ValueError("choice_logprobs and correct_indices must have equal length")

    correct_probs: list[float] = []
    for item_idx, (lps, correct_idx) in enumerate(
        zip(choice_logprobs, correct_indices, strict=True)
    ):
        arr = np.asarray(lps, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"choice_logprobs[{item_idx}] must be a non-empty 1D sequence")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"choice_logprobs[{item_idx}] contains non-finite values")
        if correct_idx < 0 or correct_idx >= arr.size:
            raise ValueError(
                f"correct_indices[{item_idx}]={correct_idx} out of range for {arr.size} choices"
            )
        max_lp = float(np.max(arr))
        shifted = arr - max_lp
        log_z = max_lp + float(np.log(np.sum(np.exp(shifted))))
        correct_probs.append(math.exp(float(arr[correct_idx]) - log_z))

    return float(sum(correct_probs) / len(correct_probs))


def compute_continuous_pass_at_k(sample_pass_probs: Sequence[float], k: int) -> float:
    """Exact continuous pass@k estimator from per-sample pass probabilities.

    - If `n == k`: computes exact `1 - prod_i (1 - p_i)`.
    - If `n == 1`: computes exact `1 - (1 - p_0)^k`.
    - If `n > k`: computes the exact expectation over uniformly random subsets of size `k`
      via normalized elementary symmetric polynomials (zero overflow, reduces to Chen et al.
      `pass_at_k_unbiased` when probabilities are binary `{0, 1}`).
    - If `1 < n < k`: computes the geometric-mean scaling `1 - (prod_i (1 - p_i))^(k / n)`,
      which equals `1 - (1 - p)^k` when all probabilities are equal.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    n = len(sample_pass_probs)
    if n == 0:
        raise ValueError("sample_pass_probs must not be empty")

    probs = np.asarray(sample_pass_probs, dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("sample_pass_probs must contain finite values within [0.0, 1.0]")

    if np.any(probs == 1.0) and k >= n:
        return 1.0

    q = 1.0 - probs

    if n == 1:
        return float(1.0 - math.pow(float(q[0]), float(k)))

    if n == k:
        if np.any(q == 0.0):
            return 1.0
        log_fail = float(np.sum(np.log1p(-probs)))
        return float(1.0 - math.exp(log_fail))

    if n < k:
        if np.any(q == 0.0):
            return 1.0
        log_fail = (float(k) / float(n)) * float(np.sum(np.log1p(-probs)))
        return float(1.0 - math.exp(log_fail))

    # n > k: normalized elementary symmetric mean dp[j] = e_j(q_1..q_i) / C(i, j)
    dp = np.zeros(k + 1, dtype=np.float64)
    dp[0] = 1.0
    for i in range(1, n + 1):
        qi = float(q[i - 1])
        upper = min(i, k)
        fi = float(i)
        for j in range(upper, 0, -1):
            fj = float(j)
            dp[j] = ((fi - fj) / fi) * dp[j] + (fj / fi) * qi * dp[j - 1]
    return float(min(max(1.0 - float(dp[k]), 0.0), 1.0))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased discrete pass@k estimator from Chen et al. (2021)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if c < 0 or c > n:
        raise ValueError("c must satisfy 0 <= c <= n")
    if k < 1 or k > n:
        raise ValueError("k must satisfy 1 <= k <= n")
    if n - c < k:
        return 1.0
    denom = np.arange(n - c + 1, n + 1, dtype=np.float64)
    return float(1.0 - np.prod(1.0 - float(k) / denom))


class ArchiveNoiseModel:
    """Heteroscedastic empirical noise model pooled by `(eval_suite_id, domain, scale_bucket)`.

    When fewer than `min_runs_no_shrinkage` (default 10) historical residual deltas exist
    in a bucket, variance is shrunk toward `prior_var` via
    `reishi.common.flops.bayesian_shrunk_variance`.
    """

    def __init__(
        self,
        *,
        prior_var: float = 1e-4,
        prior_dof: float = 5.0,
        min_runs_no_shrinkage: int = 10,
    ) -> None:
        if prior_var <= 0.0:
            raise ValueError("prior_var must be positive")
        if prior_dof <= 0.0:
            raise ValueError("prior_dof must be positive")
        if min_runs_no_shrinkage < 2:
            raise ValueError("min_runs_no_shrinkage must be >= 2")

        self.prior_var = prior_var
        self.prior_dof = prior_dof
        self.min_runs_no_shrinkage = min_runs_no_shrinkage
        self._residuals: dict[tuple[str, str, str], list[float]] = defaultdict(list)

    def add_observation(
        self,
        eval_suite_id: str,
        domain: str,
        scale_bucket: str,
        residual_delta: float,
    ) -> None:
        """Record a single historical residual delta for a bucket."""
        if not math.isfinite(residual_delta):
            raise ValueError("residual_delta must be finite")
        self._residuals[(eval_suite_id, domain, scale_bucket)].append(float(residual_delta))

    def record_residuals(
        self,
        eval_suite_id: str,
        domain: str,
        scale_bucket: str,
        residual_deltas: Sequence[float],
    ) -> None:
        """Record multiple historical residual deltas for a bucket."""
        for delta in residual_deltas:
            self.add_observation(eval_suite_id, domain, scale_bucket, delta)

    def estimate(
        self,
        eval_suite_id: str,
        domain: str,
        scale_bucket: str,
    ) -> NoiseEstimate:
        """Return predictive residual variance and stderr for one evaluation bucket."""
        deltas = self._residuals.get((eval_suite_id, domain, scale_bucket), [])
        n = len(deltas)
        if n <= 1:
            return NoiseEstimate(
                stderr=math.sqrt(self.prior_var),
                variance=self.prior_var,
                n_historical_runs=n,
                used_prior_shrinkage=True,
            )

        arr = np.asarray(deltas, dtype=np.float64)
        sample_var = float(np.var(arr, ddof=1))

        if n < self.min_runs_no_shrinkage:
            var = bayesian_shrunk_variance(
                sample_var=sample_var,
                n_runs=n,
                prior_var=self.prior_var,
                prior_dof=self.prior_dof,
            )
            used_shrinkage = True
        else:
            var = sample_var
            used_shrinkage = False

        return NoiseEstimate(
            stderr=math.sqrt(var),
            variance=var,
            n_historical_runs=n,
            used_prior_shrinkage=used_shrinkage,
        )


__all__ = [
    "ArchiveNoiseModel",
    "CapabilityThresholdLike",
    "CapabilityThresholdSpec",
    "EvalMetricSummary",
    "MonorepoEvalSummary",
    "NoiseEstimate",
    "compute_bpb_and_log_ppl",
    "compute_brier_score",
    "compute_continuous_pass_at_k",
    "compute_normalized_answer_prob",
    "evaluate_monorepo_pair",
    "pass_at_k_unbiased",
]
