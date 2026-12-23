"""Decomposed NLL / information-theoretic metrics and rolling loss-spike detector.

Implements loss/NLL columns of `step_metrics` and `loss_anomalies` from
`schemas/analytics/001_telemetry_tables.sql`.
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from reishi.common.flops import nll_to_bpb

DEFAULT_POS_BUCKETS: tuple[tuple[int, int, str], ...] = (
    (0, 128, "0-128"),
    (128, 1024, "128-1k"),
    (1024, 8192, "1k-8k"),
    (8192, 32768, "8k-32k"),
)


class DecomposedNLLMetrics(BaseModel):
    """Information-theoretic decomposition of cross-entropy loss over a batch."""

    model_config = ConfigDict(extra="forbid")

    train_loss: float
    train_bpb: float
    loss_p50: float
    loss_p90: float
    loss_p99: float
    pred_entropy: float
    calibration_gap: float
    decision_tok_nll: float | None = None
    boilerplate_tok_nll: float | None = None
    icl_context_slope: float | None = None
    top1_acc: float
    top5_acc: float
    true_tok_mrr: float
    logit_z_loss: float
    excess_rho_loss: float | None = None
    loss_by_pos_bucket: dict[str, float]
    token_count: int
    byte_count: int

    def to_step_metrics_fields(self) -> dict[str, Any]:
        """Return fields aligned with `step_metrics` columns."""
        return {
            "train_loss": self.train_loss,
            "train_bpb": self.train_bpb,
            "loss_p50": self.loss_p50,
            "loss_p90": self.loss_p90,
            "loss_p99": self.loss_p99,
            "pred_entropy": self.pred_entropy,
            "calibration_gap": self.calibration_gap,
            "decision_tok_nll": self.decision_tok_nll,
            "boilerplate_tok_nll": self.boilerplate_tok_nll,
            "icl_context_slope": self.icl_context_slope,
            "top1_acc": self.top1_acc,
            "top5_acc": self.top5_acc,
            "true_tok_mrr": self.true_tok_mrr,
            "logit_z_loss": self.logit_z_loss,
            "excess_rho_loss": self.excess_rho_loss,
            "loss_by_pos_bucket": json.dumps(self.loss_by_pos_bucket),
        }


class LossAnomalyEvent(BaseModel):
    """Telemetry row matching `loss_anomalies` columns 1-to-1."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step: int
    ts: datetime
    anomaly_type: str
    delta_loss: float | None = None
    recovery_steps: int | None = None
    suspected_cause: str | None = "unknown"
    first_bad_tensor: str | None = None
    batch_hash: str | None = None
    offending_doc_ids: list[str] | None = None
    forensics_uri: str | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a Parquet/DuckDB-ready dict matching `loss_anomalies`."""
        row = self.model_dump()
        if row["offending_doc_ids"] is not None:
            row["offending_doc_ids"] = json.dumps(row["offending_doc_ids"])
        return row


def _expected_topk_acc(gt: NDArray[np.int64], eq: NDArray[np.int64], k: int) -> float:
    """Unbiased expected top-k accuracy under exact ties (uniform random tie-breaking)."""
    gt_f = gt.astype(np.float64)
    eq_f = eq.astype(np.float64)
    hits = np.where(
        gt >= k,
        0.0,
        np.where(gt + eq <= k, 1.0, (float(k) - gt_f) / eq_f),
    )
    return float(np.mean(hits))


def _expected_mrr(gt: NDArray[np.int64], eq: NDArray[np.int64]) -> float:
    """Unbiased expected reciprocal rank under exact ties (uniform random tie-breaking)."""
    rr = np.empty(gt.shape, dtype=np.float64)
    untied = eq == 1
    if np.any(untied):
        rr[untied] = 1.0 / (gt[untied].astype(np.float64) + 1.0)
    for idx in np.flatnonzero(~untied):
        g = int(gt[idx])
        e = int(eq[idx])
        rr[idx] = sum(1.0 / float(r) for r in range(g + 1, g + e + 1)) / float(e)
    return float(np.mean(rr))


def compute_decomposed_nll(
    logits: NDArray[Any],
    target_ids: NDArray[Any],
    *,
    byte_count: int,
    ref_nll_per_token: NDArray[Any] | None = None,
    decision_entropy_threshold: float = 1.5,
    pos_buckets: Sequence[tuple[int, int, str]] = DEFAULT_POS_BUCKETS,
) -> DecomposedNLLMetrics:
    """Compute exact decomposed NLL, entropy, calibration, ranking, and ICL metrics.

    Accepts `logits` of shape `(T, V)` or `(B, T, V)` and `target_ids` of shape `(T,)` or `(B, T)`.
    """
    if byte_count <= 0:
        raise ValueError("byte_count must be positive")

    raw_logits = np.asarray(logits, dtype=np.float64)
    raw_targets = np.asarray(target_ids, dtype=np.int64)

    if raw_logits.ndim == 2:
        if raw_targets.ndim != 1 or raw_targets.shape[0] != raw_logits.shape[0]:
            raise ValueError(
                f"For 2D logits {raw_logits.shape}, expected 1D target_ids ({raw_logits.shape[0]},), got {raw_targets.shape}"
            )
        logits_btv = raw_logits[None, :, :]
        targets_bt = raw_targets[None, :]
    elif raw_logits.ndim == 3:
        if raw_targets.ndim != 2 or raw_targets.shape != raw_logits.shape[:2]:
            raise ValueError(
                f"For 3D logits {raw_logits.shape}, expected target_ids {raw_logits.shape[:2]}, got {raw_targets.shape}"
            )
        logits_btv = raw_logits
        targets_bt = raw_targets
    else:
        raise ValueError(f"logits must be 2D (T, V) or 3D (B, T, V), got ndim={raw_logits.ndim}")

    bsz, seq_len, vocab = logits_btv.shape
    if bsz == 0 or seq_len == 0 or vocab == 0:
        raise ValueError("logits must be non-empty along all dimensions")
    if np.any(targets_bt < 0) or np.any(targets_bt >= vocab):
        raise ValueError(f"target_ids must lie in [0, {vocab - 1}]")

    # Numerically stable log-softmax
    max_logits = np.max(logits_btv, axis=-1, keepdims=True)
    shifted = logits_btv - max_logits
    lse_shifted = np.log(np.sum(np.exp(shifted), axis=-1))
    lse = lse_shifted + max_logits[..., 0]
    log_probs = shifted - lse_shifted[..., None]
    probs = np.exp(log_probs)

    b_idx = np.arange(bsz)[:, None]
    t_idx = np.arange(seq_len)[None, :]
    nll = np.maximum(-log_probs[b_idx, t_idx, targets_bt], 0.0)
    nll_flat = nll.ravel()

    train_loss = float(np.mean(nll_flat))
    train_bpb = nll_to_bpb(float(np.sum(nll_flat)), byte_count)
    p50, p90, p99 = np.percentile(nll_flat, [50.0, 90.0, 99.0])

    with np.errstate(divide="ignore", invalid="ignore"):
        ent_terms = np.where(probs > 0.0, probs * log_probs, 0.0)
    entropy = np.maximum(-np.sum(ent_terms, axis=-1), 0.0)
    pred_entropy = float(np.mean(entropy))
    calibration_gap = float(pred_entropy - train_loss)

    dec_mask = entropy >= decision_entropy_threshold
    boil_mask = ~dec_mask
    decision_tok_nll = float(np.mean(nll[dec_mask])) if np.any(dec_mask) else None
    boilerplate_tok_nll = float(np.mean(nll[boil_mask])) if np.any(boil_mask) else None

    pos_nll = np.mean(nll, axis=0)
    icl_context_slope: float | None = None
    if seq_len >= 2:
        x_pos = np.log(np.arange(seq_len, dtype=np.float64) + 1.0)
        x_centered = x_pos - float(np.mean(x_pos))
        denom = float(np.sum(x_centered * x_centered))
        if denom > 0.0:
            y_centered = pos_nll - float(np.mean(pos_nll))
            icl_context_slope = float(np.sum(x_centered * y_centered) / denom)

    loss_by_pos_bucket: dict[str, float] = {}
    for start, end, label in pos_buckets:
        lo = max(0, start)
        hi = min(seq_len, end)
        if lo < hi:
            loss_by_pos_bucket[label] = float(np.mean(pos_nll[lo:hi]))

    logits_flat = logits_btv.reshape(-1, vocab)
    targets_flat = targets_bt.reshape(-1)
    rows = np.arange(targets_flat.size)
    true_logits = logits_flat[rows, targets_flat]
    gt = np.sum(logits_flat > true_logits[:, None], axis=-1)
    eq = np.sum(logits_flat == true_logits[:, None], axis=-1)
    top1_acc = _expected_topk_acc(gt, eq, k=1)
    top5_acc = _expected_topk_acc(gt, eq, k=5)
    true_tok_mrr = _expected_mrr(gt, eq)

    logit_z_loss = float(np.mean(lse * lse))

    excess_rho_loss: float | None = None
    if ref_nll_per_token is not None:
        ref = np.asarray(ref_nll_per_token, dtype=np.float64).ravel()
        if ref.size != nll_flat.size:
            raise ValueError(
                f"ref_nll_per_token has {ref.size} elements, expected {nll_flat.size}"
            )
        excess_rho_loss = float(np.mean(nll_flat - ref))

    return DecomposedNLLMetrics(
        train_loss=train_loss,
        train_bpb=train_bpb,
        loss_p50=float(p50),
        loss_p90=float(p90),
        loss_p99=float(p99),
        pred_entropy=pred_entropy,
        calibration_gap=calibration_gap,
        decision_tok_nll=decision_tok_nll,
        boilerplate_tok_nll=boilerplate_tok_nll,
        icl_context_slope=icl_context_slope,
        top1_acc=top1_acc,
        top5_acc=top5_acc,
        true_tok_mrr=true_tok_mrr,
        logit_z_loss=logit_z_loss,
        excess_rho_loss=excess_rho_loss,
        loss_by_pos_bucket=loss_by_pos_bucket,
        token_count=int(nll_flat.size),
        byte_count=byte_count,
    )


class LossSpikeDetector:
    """Rolling z-score loss spike and NaN/Inf detector with baseline protection and recovery tracking."""

    def __init__(
        self,
        window_size: int = 50,
        z_threshold: float = 3.5,
        min_warmup_steps: int = 10,
        *,
        run_id: str = "default",
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        if z_threshold <= 0.0:
            raise ValueError("z_threshold must be > 0")
        if min_warmup_steps < 2:
            raise ValueError("min_warmup_steps must be >= 2")
        if min_warmup_steps > window_size:
            raise ValueError("min_warmup_steps must be <= window_size")

        self.window_size = window_size
        self.z_threshold = z_threshold
        self.min_warmup_steps = min_warmup_steps
        self.run_id = run_id

        self._window: deque[float] = deque(maxlen=window_size)
        self._active_spikes: list[LossAnomalyEvent] = []
        self.anomalies: list[LossAnomalyEvent] = []

    @property
    def baseline_mean(self) -> float | None:
        if not self._window:
            return None
        return float(sum(self._window) / len(self._window))

    @property
    def baseline_std(self) -> float | None:
        if len(self._window) < 2:
            return None
        mean = sum(self._window) / len(self._window)
        var = sum((v - mean) ** 2 for v in self._window) / len(self._window)
        return float(math.sqrt(var))

    def update(
        self,
        step: int,
        loss: float,
        *,
        ts: datetime | None = None,
        run_id: str | None = None,
        batch_hash: str | None = None,
        suspected_cause: str = "unknown",
        first_bad_tensor: str | None = None,
        offending_doc_ids: list[str] | None = None,
        forensics_uri: str | None = None,
    ) -> LossAnomalyEvent | None:
        """Process one step's loss and emit a `LossAnomalyEvent` if anomalous."""
        event_ts = ts if ts is not None else datetime.now(UTC)
        rid = run_id if run_id is not None else self.run_id

        if not math.isfinite(loss):
            event = LossAnomalyEvent(
                run_id=rid,
                step=step,
                ts=event_ts,
                anomaly_type="nan_inf",
                delta_loss=None,
                recovery_steps=None,
                suspected_cause=suspected_cause,
                first_bad_tensor=first_bad_tensor,
                batch_hash=batch_hash,
                offending_doc_ids=offending_doc_ids,
                forensics_uri=forensics_uri,
            )
            self.anomalies.append(event)
            return event

        loss_f = float(loss)
        if len(self._window) < self.min_warmup_steps:
            self._window.append(loss_f)
            return None

        mean = sum(self._window) / len(self._window)
        var = sum((v - mean) ** 2 for v in self._window) / len(self._window)
        std = math.sqrt(var)
        eff_std = max(std, abs(mean) * 1e-6, 1e-9)

        delta = loss_f - mean
        z_score = delta / eff_std

        if z_score > self.z_threshold:
            event = LossAnomalyEvent(
                run_id=rid,
                step=step,
                ts=event_ts,
                anomaly_type="loss_spike",
                delta_loss=float(delta),
                recovery_steps=None,
                suspected_cause=suspected_cause,
                first_bad_tensor=first_bad_tensor,
                batch_hash=batch_hash,
                offending_doc_ids=offending_doc_ids,
                forensics_uri=forensics_uri,
            )
            # Exclude spike values so they cannot corrupt the rolling baseline.
            self._active_spikes.append(event)
            self.anomalies.append(event)
            return event

        # Normal step: resolve any open spikes waiting to return to baseline.
        if self._active_spikes:
            for spike in self._active_spikes:
                spike.recovery_steps = max(0, step - spike.step)
            self._active_spikes.clear()

        self._window.append(loss_f)
        return None
