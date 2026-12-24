"""Layer 3 Adaptive Integrity Learning Engine for ReiShI.

Grows organically with your research archive using purely deterministic statistical learning
and online Bayesian calibration (zero heavy ML dependencies, zero LLM calls):

1. Empirical Project Baselines (re-fit from verified clean runs):
   - Tokenizer bytes-per-token distribution (`train_loss / (train_bpb * ln2)`)
   - Per-hardware-SKU throughput & MFU envelopes (`mfu`, `gpu_hours_per_1e18_flops`)
   - Per-axis log-multiplier (`M_FLOP`) gain distributions (flags >3.5 sigma extraordinary claims)
   - Synthetic / linearly interpolated loss-curve detector (near-zero 2nd difference curvature)
2. Auto-Mined Incident Memory:
   - Reads `reishi.incidents` (`symptom_metrics_json`) and flags runs matching previously
     discovered engineering failure signatures.
3. Supervised Human Feedback Loop (persisted locally + mirrored to S3 ArtifactStore):
   - `confirmed_catch` (TP), `false_positive` (FP), `acknowledged`
   - Beta-Binomial Bayesian rule precision `(2 + TP) / (3 + TP + FP)` weighting trust penalties
   - Adaptive threshold relaxation on repeated false positives (bounded; never disables hard physics)
   - Custom project-specific invariant rules (`teach_rule`)
4. Operator / Agent Reliability Ledger:
   - Tracks claim-integrity score and catch rates grouped by `created_by` / `source_origin`.
"""

from __future__ import annotations

import contextlib
import json
import math
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy, create_artifact_store

FeedbackVerdict = Literal["confirmed_catch", "false_positive", "acknowledged"]
CustomRuleOperator = Literal["lt", "lte", "gt", "gte", "eq", "ne", "contains", "not_contains"]
CustomRuleTarget = Literal["run", "experiment"]

INTEGRITY_MODEL_ARTIFACT_KEY = "integrity/learned_model.json"
INTEGRITY_MODEL_SCHEMA_VERSION = "reishi.integrity_learner.v1"

# Hard physical/mathematical laws whose thresholds cannot be relaxed by FP feedback
HARD_PHYSICS_RULES: frozenset[str] = frozenset(
    {
        "PHYS_ALL_IN_LT_DIRECT_FLOPS",
        "PHYS_BPB_OUT_OF_RANGE",
        "PHYS_MFU_IMPOSSIBLE",
        "FABRICATION_DUPLICATE_LOSS_CURVE",
        "TELEM_ZERO_VARIANCE_OR_FROZEN_LOSS",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DistributionProfile(_StrictModel):
    """Empirical robust statistical distribution learned from verified project history."""

    n_samples: int = Field(ge=0)
    mean: float
    std: float = Field(ge=0.0)
    median: float
    mad: float = Field(ge=0.0)
    p05: float
    p95: float
    min_val: float
    max_val: float


class RuleCalibration(_StrictModel):
    """Per-rule online Beta-Binomial precision calibration learned from feedback."""

    rule_id: str
    true_positives: int = Field(default=0, ge=0)
    false_positives: int = Field(default=0, ge=0)
    acknowledged: int = Field(default=0, ge=0)
    precision: float = Field(default=0.75, ge=0.0, le=1.0)
    threshold_scale: float = Field(default=1.0, ge=1.0, le=3.0)
    last_updated_at: str | None = None


class CustomIntegrityRule(_StrictModel):
    """User- or operator-taught domain-specific project invariant."""

    rule_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    target: CustomRuleTarget = "run"
    field_name: str = Field(min_length=1)
    operator: CustomRuleOperator
    threshold_value: float | str | bool
    severity: Literal["critical", "warning", "info"] = "warning"
    when_axis: str | None = None
    when_verdict: str | None = None
    when_tier: str | None = None
    rationale: str = ""
    enabled: bool = True
    created_by: str = "human"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class FeedbackRecord(_StrictModel):
    """Immutable audit log entry for human/outcome feedback on an integrity finding."""

    feedback_id: str
    finding_id: str
    rule_id: str
    entity_type: Literal["run", "experiment", "archive"]
    entity_id: str
    verdict: FeedbackVerdict
    note: str = ""
    recorded_by: str = "human"
    recorded_at: str


class LearnedProjectModel(_StrictModel):
    """Persisted state of ReiShI's self-growing integrity learning engine."""

    schema_version: str = INTEGRITY_MODEL_SCHEMA_VERSION
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_scans_learned: int = Field(default=0, ge=0)
    verified_runs_fitted: int = Field(default=0, ge=0)
    # Empirical distributions learned from verified project runs
    bytes_per_token_profile: DistributionProfile | None = None
    flops_ratio_by_axis: dict[str, DistributionProfile] = Field(default_factory=dict)
    log_m_flop_by_axis: dict[str, DistributionProfile] = Field(default_factory=dict)
    mfu_by_sku: dict[str, DistributionProfile] = Field(default_factory=dict)
    gpu_hr_per_e18_flops_by_sku: dict[str, DistributionProfile] = Field(default_factory=dict)
    # Supervised online calibration from user / outcome feedback
    rule_calibrations: dict[str, RuleCalibration] = Field(default_factory=dict)
    dismissed_finding_ids: dict[str, FeedbackVerdict] = Field(default_factory=dict)
    feedback_history: list[FeedbackRecord] = Field(default_factory=list)
    # User-taught project invariants
    custom_rules: list[CustomIntegrityRule] = Field(default_factory=list)


class OperatorReliabilityItem(_StrictModel):
    """Deterministic trustworthiness profile for an agent/human author or source origin."""

    actor: str
    experiments_count: int = Field(ge=0)
    runs_count: int = Field(ge=0)
    verified_entities: int = Field(ge=0)
    flagged_entities: int = Field(ge=0)
    suspect_entities: int = Field(ge=0)
    critical_findings: int = Field(ge=0)
    warning_findings: int = Field(ge=0)
    mean_trust_score: float = Field(ge=0.0, le=100.0)


def fit_distribution(values: Sequence[float], *, min_samples: int = 4) -> DistributionProfile | None:
    """Fit a robust empirical profile (mean, std, median, MAD, percentiles) in float64."""
    clean = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if len(clean) < min_samples:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return DistributionProfile(
        n_samples=len(clean),
        mean=round(float(np.mean(arr)), 6),
        std=round(float(np.std(arr, ddof=1)) if len(clean) > 1 else 0.0, 6),
        median=round(med, 6),
        mad=round(mad, 6),
        p05=round(float(np.percentile(arr, 5)), 6),
        p95=round(float(np.percentile(arr, 95)), 6),
        min_val=round(float(np.min(arr)), 6),
        max_val=round(float(np.max(arr)), 6),
    )


def robust_z_score(value: float, profile: DistributionProfile) -> float:
    """Compute a robust z-score using MAD-scaled sigma (falling back to std)."""
    robust_sigma = 1.4826 * profile.mad
    scale = max(robust_sigma, profile.std, 1e-6)
    return (value - profile.median) / scale


def compute_bayesian_precision(tp: int, fp: int) -> float:
    """Beta(2.25, 0.75) smoothed precision so new rules start at 0.75 and adapt smoothly."""
    return round((2.25 + max(0, tp)) / (3.0 + max(0, tp) + max(0, fp)), 4)


def detect_synthetic_linear_curve(losses: Sequence[float]) -> tuple[bool, float]:
    """Detect artificially interpolated/synthetic linear loss curves via 2nd-difference R^2.

    Real SGD/AdamW/Muon training curves over >=12 steps exhibit stochastic curvature/noise.
    Returns `(is_synthetic_linear, r_squared_linear)`.
    """
    if len(losses) < 12:
        return False, 0.0
    y = np.asarray(losses, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        return False, 0.0
    total_span = float(np.max(y) - np.min(y))
    if total_span < 1e-6:
        # Flatline handled by TELEM_ZERO_VARIANCE_OR_FROZEN_LOSS
        return False, 0.0

    x = np.arange(len(y), dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0.0:
        return False, 0.0
    r2 = 1.0 - (ss_res / ss_tot)
    # Require BOTH near-exact linear fit (R^2 >= 0.99999) AND virtually zero step-to-step delta jitter
    diffs = np.diff(y)
    mean_abs_diff = float(np.mean(np.abs(diffs)))
    diff_cv = float(np.std(diffs) / max(mean_abs_diff, 1e-12))
    is_synth = r2 >= 0.99999 and diff_cv < 1e-4
    return is_synth, round(r2, 7)


def evaluate_custom_rule_predicate(
    actual: Any,
    operator: CustomRuleOperator,
    threshold: float | str | bool,
) -> bool:
    """Return True if the custom invariant PASSES, False if it is VIOLATED."""
    if actual is None:
        return False
    if operator in ("contains", "not_contains"):
        needle = str(threshold).lower()
        hay = str(actual).lower()
        return (needle in hay) if operator == "contains" else (needle not in hay)
    if operator in ("eq", "ne"):
        if isinstance(threshold, bool):
            eq = bool(actual) is threshold
        elif isinstance(threshold, (int, float)) and not isinstance(actual, bool):
            try:
                eq = abs(float(actual) - float(threshold)) <= 1e-9
            except (TypeError, ValueError):
                eq = str(actual) == str(threshold)
        else:
            eq = str(actual).strip().lower() == str(threshold).strip().lower()
        return eq if operator == "eq" else (not eq)

    # Numeric ordering checks
    if isinstance(actual, bool) or isinstance(threshold, bool):
        return False
    try:
        a_num = float(actual)
        t_num = float(threshold)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(a_num) and math.isfinite(t_num)):
        return False
    if operator == "lt":
        return a_num < t_num
    if operator == "lte":
        return a_num <= t_num
    if operator == "gt":
        return a_num > t_num
    if operator == "gte":
        return a_num >= t_num
    return False


class AdaptiveIntegrityStore:
    """Loads, updates, and persists `LearnedProjectModel` locally + optional S3/RustFS mirror."""

    def __init__(
        self,
        cfg: ReishiConfig | None = None,
        *,
        base_dir: Path | None = None,
        state_path: Path | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        if state_path is not None:
            self._state_path = state_path
        elif cfg is not None:
            self._state_path = resolve_path("./data/integrity/learned_model.json", base_dir)
        else:
            root = base_dir if base_dir is not None else Path.cwd()
            self._state_path = (root / "data" / "integrity" / "learned_model.json").resolve()

        self._artifact_store = artifact_store
        if (
            self._artifact_store is None
            and cfg is not None
            and cfg.profile.mode == StorageMode.REMOTE
        ):
            with contextlib.suppress(Exception):
                self._artifact_store = create_artifact_store(cfg, base_dir=base_dir)

    @property
    def state_path(self) -> Path:
        return self._state_path

    def load(self) -> LearnedProjectModel:
        """Load the learned model from local JSON, falling back to remote S3 mirror if present."""
        if self._state_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                return LearnedProjectModel.model_validate_json(
                    self._state_path.read_text(encoding="utf-8")
                )

        if self._artifact_store is not None:
            with contextlib.suppress(Exception):
                raw = self._artifact_store.get_bytes(INTEGRITY_MODEL_ARTIFACT_KEY)
                model = LearnedProjectModel.model_validate_json(raw.decode("utf-8"))
                self._write_local(model)
                return model

        return LearnedProjectModel()

    def _write_local(self, model: LearnedProjectModel) -> None:
        payload = json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        atomic_write_text(self._state_path, payload)

    def save(self, model: LearnedProjectModel) -> LearnedProjectModel:
        """Atomically persist the learned model locally and mirror to remote S3 when configured."""
        stamped = model.model_copy(update={"updated_at": datetime.now(UTC).isoformat()})
        self._write_local(stamped)
        if self._artifact_store is not None:
            with contextlib.suppress(Exception):
                payload = json.dumps(stamped.model_dump(mode="json"), indent=2, sort_keys=True).encode("utf-8")
                self._artifact_store.put_bytes(
                    INTEGRITY_MODEL_ARTIFACT_KEY,
                    payload,
                    retention_policy=RetentionPolicy.MILESTONE,
                    kind="integrity_learned_model",
                    metadata={"schema_version": INTEGRITY_MODEL_SCHEMA_VERSION},
                )
        return stamped

    def record_feedback(
        self,
        *,
        finding_id: str,
        rule_id: str,
        entity_type: Literal["run", "experiment", "archive"],
        entity_id: str,
        verdict: FeedbackVerdict,
        note: str = "",
        recorded_by: str = "human",
    ) -> tuple[LearnedProjectModel, FeedbackRecord]:
        """Update Bayesian rule precision, threshold scale, and entity suppression from feedback."""
        model = self.load()
        now_iso = datetime.now(UTC).isoformat()
        rec = FeedbackRecord(
            feedback_id=f"fb_{uuid.uuid4().hex[:12]}",
            finding_id=finding_id.strip(),
            rule_id=rule_id.strip(),
            entity_type=entity_type,
            entity_id=entity_id.strip(),
            verdict=verdict,
            note=note.strip(),
            recorded_by=recorded_by.strip() or "human",
            recorded_at=now_iso,
        )

        calibrations = dict(model.rule_calibrations)
        prev = calibrations.get(rec.rule_id, RuleCalibration(rule_id=rec.rule_id))
        tp = prev.true_positives + (1 if verdict == "confirmed_catch" else 0)
        fp = prev.false_positives + (1 if verdict == "false_positive" else 0)
        ack = prev.acknowledged + (1 if verdict == "acknowledged" else 0)
        precision = compute_bayesian_precision(tp, fp)

        # Adaptively relax soft/learned rule margins on false positives; tighten slightly on confirmed catches
        scale = prev.threshold_scale
        if rec.rule_id not in HARD_PHYSICS_RULES:
            if verdict == "false_positive":
                scale = min(3.0, round(scale * 1.15, 3))
            elif verdict == "confirmed_catch":
                scale = max(1.0, round(scale * 0.95, 3))

        calibrations[rec.rule_id] = RuleCalibration(
            rule_id=rec.rule_id,
            true_positives=tp,
            false_positives=fp,
            acknowledged=ack,
            precision=precision,
            threshold_scale=scale,
            last_updated_at=now_iso,
        )

        dismissed = dict(model.dismissed_finding_ids)
        if verdict in ("false_positive", "acknowledged"):
            dismissed[rec.finding_id] = verdict
        elif verdict == "confirmed_catch":
            # Re-enable if previously dismissed
            dismissed.pop(rec.finding_id, None)

        history = [*model.feedback_history[-499:], rec]
        updated = model.model_copy(
            update={
                "rule_calibrations": calibrations,
                "dismissed_finding_ids": dismissed,
                "feedback_history": history,
            }
        )
        return self.save(updated), rec

    def upsert_custom_rule(self, rule: CustomIntegrityRule) -> LearnedProjectModel:
        """Teach (add or update) a project-specific deterministic invariant rule."""
        model = self.load()
        rules = [r for r in model.custom_rules if r.rule_id != rule.rule_id]
        rules.append(rule)
        updated = model.model_copy(update={"custom_rules": rules})
        return self.save(updated)

    def delete_custom_rule(self, rule_id: str) -> tuple[LearnedProjectModel, bool]:
        """Delete a custom project invariant rule by rule_id."""
        model = self.load()
        remaining = [r for r in model.custom_rules if r.rule_id != rule_id]
        existed = len(remaining) != len(model.custom_rules)
        if not existed:
            return model, False
        updated = model.model_copy(update={"custom_rules": remaining})
        return self.save(updated), True


__all__ = [
    "HARD_PHYSICS_RULES",
    "INTEGRITY_MODEL_ARTIFACT_KEY",
    "INTEGRITY_MODEL_SCHEMA_VERSION",
    "AdaptiveIntegrityStore",
    "CustomIntegrityRule",
    "CustomRuleOperator",
    "CustomRuleTarget",
    "DistributionProfile",
    "FeedbackRecord",
    "FeedbackVerdict",
    "LearnedProjectModel",
    "OperatorReliabilityItem",
    "RuleCalibration",
    "compute_bayesian_precision",
    "detect_synthetic_linear_curve",
    "evaluate_custom_rule_predicate",
    "fit_distribution",
    "robust_z_score",
]
