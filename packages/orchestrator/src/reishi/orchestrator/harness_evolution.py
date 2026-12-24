"""RAS-inspired Zone-B Recursive Harness Evolution Engine for ReiShI.

Coordinates:
- Paired offline archive replay with pooled / paired `> 1 SE` statistical promotion
- Zero reliable-gate regression enforcement (100%-passing incumbent gates cannot regress)
- Shadow twin scoring (deterministic script override vs. raw agent baseline on identical trajectories)
- Machine-checked `CHANGE.json` credit assignment (expected vs. observed direction)
- Bottleneck-targeted scoped editor diagnosis (`planning` / `integrity` / `modeling` / `literature`)
- Deterministic branch graft / composition of complementary non-conflicting winners
- Allowlisted non-sealed evidence packager (strictly excludes `sealed_audit.*` & secrets)
- Campaign `protocol.json` SHA-256 freezing & drift verification
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.provenance import compute_sha256_hex
from reishi.orchestrator.budget_and_reaper import BudgetEnforcer
from reishi.orchestrator.harness_guard import (
    HarnessGuardReport,
    ShuffledTargetAuditReport,
    load_sandboxed_harness_script,
    run_shuffled_target_audit,
    scan_harness_candidate,
)
from reishi.orchestrator.headroom import compute_headroom_attribution
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.operator_eval import (
    OperatorEvaluationEngine,
    OperatorVersionCreate,
)
from reishi.storage.artifacts import ArtifactStore
from reishi.storage.database import DatabaseManager
from reishi.storage.harness_store import (
    HARNESS_EDITOR_SCOPES,
    ChangeManifest,
    GateCreditOutcome,
    GateExpectation,
    HarnessBranchRecord,
    HarnessScope,
    HarnessVersionRecord,
    ProtocolFreezeRecord,
    ProtocolVerificationResult,
    ZoneBHarnessStore,
    validate_change_manifest,
)
from reishi.storage.mcp_traces import read_mcp_traces
from reishi.storage.models import Experiment, Run
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_Z_CAP = 999.0


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GateMetricObservation(_StrictModel):
    """Incumbent vs. candidate observations on a single evaluation gate."""

    gate: str = Field(min_length=1)
    incumbent_scores: list[float] = Field(min_length=1)
    candidate_scores: list[float] = Field(min_length=1)
    higher_is_better: bool = True
    reliable_pass_threshold: float | None = None
    shadow_twin_scores: list[float] | None = None


class StatisticalGateSummary(_StrictModel):
    """Paired / pooled-variance statistical summary for one gate."""

    gate: str
    n_incumbent: int = Field(ge=1)
    n_candidate: int = Field(ge=1)
    paired: bool
    higher_is_better: bool
    incumbent_mean: float
    candidate_mean: float
    delta: float
    pooled_se: float = Field(ge=0.0)
    z_score: float
    clears_one_se: bool
    incumbent_reliable_pass: bool = False
    candidate_lost_reliable_gate: bool = False
    shadow_twin_mean: float | None = None
    shadow_twin_delta: float | None = None


class PairedReplayVerdict(_StrictModel):
    """Promotion decision from paired offline replay + `> 1 SE` + credit assignment."""

    passed: bool
    primary_gate: str
    primary_delta: float
    primary_se: float = Field(ge=0.0)
    primary_z: float
    min_se_multiple: float = Field(default=1.0, gt=0.0)
    clears_one_se: bool
    regressed_reliable_gates: list[str] = Field(default_factory=list)
    gate_summaries: list[StatisticalGateSummary] = Field(default_factory=list)
    credit_outcomes: list[GateCreditOutcome] = Field(default_factory=list)
    credit_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    is_duplicate_digest: bool = False
    reason: str


class BottleneckDiagnosis(_StrictModel):
    """Binding bottleneck identifying which scoped Zone-B editor should run next."""

    recommended_scope: HarnessScope
    binding_signal: str
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    suggested_evidence_refs: list[str] = Field(default_factory=list)


class GraftResult(_StrictModel):
    """Outcome of deterministically grafting two candidate Zone-B branches."""

    succeeded: bool
    branch: HarnessBranchRecord | None = None
    conflicting_files: list[str] = Field(default_factory=list)
    merged_files: list[str] = Field(default_factory=list)
    reason: str


class AllowlistedEvidenceBundle(_StrictModel):
    """Self-contained, non-sealed evidence package for a Zone-B self-improvement session."""

    generated_at: str
    sealed_audit_excluded: bool = True
    secrets_excluded: bool = True
    active_version_id: str
    active_digest: str
    bottleneck: BottleneckDiagnosis
    allowed_scopes: dict[str, list[str]]
    active_files: dict[str, str]
    recent_branches: list[dict[str, Any]] = Field(default_factory=list)
    integrity_summary: dict[str, Any] = Field(default_factory=dict)
    archive_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    mcp_trace_summary: dict[str, Any] = Field(default_factory=dict)
    frozen_protocols: list[dict[str, Any]] = Field(default_factory=list)


class ProposeHarnessOutcome(_StrictModel):
    """Combined outcome of staging, guarding, and auditing a proposed Zone-B harness edit."""

    accepted_for_replay: bool
    branch: HarnessBranchRecord
    manifest_problems: list[str] = Field(default_factory=list)
    guard_report: HarnessGuardReport | None = None
    shuffled_audits: list[ShuffledTargetAuditReport] = Field(default_factory=list)
    reason: str


def _assert_finite_list(values: Sequence[float], label: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a non-empty sequence of finite real numbers.")
    return arr


def _passes_threshold(values: np.ndarray, threshold: float, higher_is_better: bool) -> bool:
    if higher_is_better:
        return bool(np.all(values >= threshold))
    return bool(np.all(values <= threshold))


def summarize_gate_observation(obs: GateMetricObservation) -> StatisticalGateSummary:
    """Compute paired or pooled-variance SE, z-score, reliable-gate check & shadow twin delta."""
    inc = _assert_finite_list(obs.incumbent_scores, f"{obs.gate}.incumbent_scores")
    cand = _assert_finite_list(obs.candidate_scores, f"{obs.gate}.candidate_scores")

    inc_mean = float(np.mean(inc))
    cand_mean = float(np.mean(cand))
    sign = 1.0 if obs.higher_is_better else -1.0
    delta = float(sign * (cand_mean - inc_mean))

    paired = inc.size == cand.size
    if paired and inc.size >= 2:
        diffs = sign * (cand - inc)
        se = float(np.std(diffs, ddof=1) / math.sqrt(float(diffs.size)))
    elif inc.size >= 2 and cand.size >= 2:
        var_inc = float(np.var(inc, ddof=1))
        var_cand = float(np.var(cand, ddof=1))
        df = float(inc.size + cand.size - 2)
        pooled_var = ((inc.size - 1) * var_inc + (cand.size - 1) * var_cand) / df
        se = float(math.sqrt(max(0.0, pooled_var) * (1.0 / inc.size + 1.0 / cand.size)))
    else:
        se = 0.0

    if se > 1e-12:
        z_raw = delta / se
        z_score = max(-_Z_CAP, min(_Z_CAP, float(z_raw)))
        clears_one_se = delta > se
    else:
        z_score = _Z_CAP if delta > 1e-12 else (-_Z_CAP if delta < -1e-12 else 0.0)
        clears_one_se = delta > 1e-12

    inc_reliable = False
    lost_reliable = False
    if obs.reliable_pass_threshold is not None:
        inc_reliable = _passes_threshold(inc, obs.reliable_pass_threshold, obs.higher_is_better)
        if inc_reliable:
            lost_reliable = not _passes_threshold(
                cand, obs.reliable_pass_threshold, obs.higher_is_better
            )

    shadow_mean: float | None = None
    shadow_delta: float | None = None
    if obs.shadow_twin_scores:
        shadow_arr = _assert_finite_list(obs.shadow_twin_scores, f"{obs.gate}.shadow_twin_scores")
        shadow_mean = float(np.mean(shadow_arr))
        shadow_delta = float(sign * (cand_mean - shadow_mean))

    return StatisticalGateSummary(
        gate=obs.gate,
        n_incumbent=int(inc.size),
        n_candidate=int(cand.size),
        paired=paired,
        higher_is_better=obs.higher_is_better,
        incumbent_mean=inc_mean,
        candidate_mean=cand_mean,
        delta=delta,
        pooled_se=se,
        z_score=z_score,
        clears_one_se=clears_one_se,
        incumbent_reliable_pass=inc_reliable,
        candidate_lost_reliable_gate=lost_reliable,
        shadow_twin_mean=shadow_mean,
        shadow_twin_delta=shadow_delta,
    )


def score_credit_assignment(
    manifest: ChangeManifest,
    gate_summaries: Sequence[StatisticalGateSummary],
) -> tuple[list[GateCreditOutcome], float | None]:
    """Compare `CHANGE.json` expected gate directions against observed replay deltas."""
    by_gate = {s.gate: s for s in gate_summaries}
    outcomes: list[GateCreditOutcome] = []
    scored_matches: list[bool] = []

    for gate_name, expectation in sorted(manifest.expected.items()):
        summary = by_gate.get(gate_name)
        if summary is None:
            outcomes.append(
                GateCreditOutcome(
                    gate=gate_name,
                    expected_direction=expectation.direction,
                    expected_size=expectation.size,
                    matched=None,
                    note="Gate not present in replay observations.",
                )
            )
            continue

        deadband = max(1e-6, 0.5 * summary.pooled_se)
        # Signed raw direction (in higher-is-better normalized gain space)
        delta = summary.delta
        if expectation.direction == "raise":
            matched = delta > 0.0
        elif expectation.direction == "lower":
            matched = delta < 0.0
        else:  # "keep"
            matched = abs(delta) <= max(deadband, 0.02)

        scored_matches.append(matched)
        outcomes.append(
            GateCreditOutcome(
                gate=gate_name,
                expected_direction=expectation.direction,
                expected_size=expectation.size,
                baseline_value=summary.incumbent_mean,
                candidate_value=summary.candidate_mean,
                observed_delta=delta,
                pooled_se=summary.pooled_se,
                matched=matched,
                note=(
                    f"expected={expectation.direction}, observed_delta={delta:+.4f}, "
                    f"SE={summary.pooled_se:.4f}"
                ),
            )
        )

    accuracy = (
        float(sum(1 for m in scored_matches if m) / len(scored_matches))
        if scored_matches
        else None
    )
    return outcomes, accuracy


def evaluate_paired_replay(
    observations: Sequence[GateMetricObservation],
    *,
    change_manifest: ChangeManifest,
    primary_gate: str | None = None,
    min_se_multiple: float = 1.0,
    is_duplicate_digest: bool = False,
) -> PairedReplayVerdict:
    """Gate Zone-B promotion on `> 1 SE` gain, zero reliable-gate regression, and dedup."""
    if not observations:
        return PairedReplayVerdict(
            passed=False,
            primary_gate=primary_gate or "primary",
            primary_delta=0.0,
            primary_se=0.0,
            primary_z=0.0,
            min_se_multiple=min_se_multiple,
            clears_one_se=False,
            is_duplicate_digest=is_duplicate_digest,
            reason="No gate observations supplied for paired replay.",
        )

    summaries = [summarize_gate_observation(obs) for obs in observations]
    primary_name = primary_gate or summaries[0].gate
    primary = next((s for s in summaries if s.gate == primary_name), summaries[0])

    regressed = [s.gate for s in summaries if s.candidate_lost_reliable_gate]
    credit_outcomes, credit_accuracy = score_credit_assignment(change_manifest, summaries)

    if primary.pooled_se > 1e-12:
        clears_threshold = primary.delta > (min_se_multiple * primary.pooled_se)
    else:
        clears_threshold = primary.delta > 1e-12

    failures: list[str] = []
    if is_duplicate_digest:
        failures.append("duplicate harness digest already tested (anti-p-hacking block)")
    if not clears_threshold:
        failures.append(
            f"{primary.gate} delta={primary.delta:+.4f} did not exceed "
            f"{min_se_multiple:.2f}x SE ({min_se_multiple * primary.pooled_se:.4f})"
        )
    if regressed:
        failures.append(f"regressed reliable gate(s): {', '.join(regressed)}")

    passed = not failures
    if passed:
        reason = (
            f"ACCEPT candidate: {primary.gate} delta={primary.delta:+.4f} "
            f"(z={primary.z_score:.2f} > {min_se_multiple:.2f} SE), "
            "zero reliable-gate regressions."
        )
    else:
        reason = "REJECT candidate: " + "; ".join(failures) + "."

    return PairedReplayVerdict(
        passed=passed,
        primary_gate=primary.gate,
        primary_delta=primary.delta,
        primary_se=primary.pooled_se,
        primary_z=primary.z_score,
        min_se_multiple=min_se_multiple,
        clears_one_se=clears_threshold,
        regressed_reliable_gates=regressed,
        gate_summaries=summaries,
        credit_outcomes=credit_outcomes,
        credit_accuracy=credit_accuracy,
        is_duplicate_digest=is_duplicate_digest,
        reason=reason,
    )


def _compute_config_digest(cfg: ReishiConfig) -> str:
    payload = cfg.model_dump(mode="json")
    return compute_sha256_hex(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _build_archive_ranking_samples(db: DatabaseManager, *, limit: int = 40) -> tuple[list[dict[str, Any]], list[float]]:
    """Build real historical feature items & scalar targets from `reishi.experiments`/`runs`."""
    items: list[dict[str, Any]] = []
    targets: list[float] = []
    with db.session() as sess:
        exps = list(
            sess.execute(
                sa.select(Experiment).order_by(Experiment.created_at.desc()).limit(limit)
            ).scalars()
        )
        if not exps:
            return [], []
        exp_ids = [e.experiment_id for e in exps]
        runs = list(
            sess.execute(sa.select(Run).where(Run.experiment_id.in_(exp_ids))).scalars()
        )
        runs_by_exp: dict[str, list[Run]] = {eid: [] for eid in exp_ids}
        for run in runs:
            runs_by_exp[run.experiment_id].append(run)

        for exp in exps:
            exp_runs = runs_by_exp[exp.experiment_id]
            best_m_flop = 1.0
            has_metric = False
            failed_count = 0
            for run in exp_runs:
                if run.status in {"failed", "pruned"}:
                    failed_count += 1
                if (
                    run.m_flop is not None
                    and math.isfinite(float(run.m_flop))
                    and (not has_metric or float(run.m_flop) > best_m_flop)
                ):
                    best_m_flop = float(run.m_flop)
                    has_metric = True
            if not has_metric and exp.verdict not in {"confirmed", "refuted"}:
                continue

            pred_gain = 0.0
            if isinstance(exp.quantitative_prediction, dict):
                raw_pred = exp.quantitative_prediction.get("m_flop")
                if (
                    isinstance(raw_pred, (int, float))
                    and not isinstance(raw_pred, bool)
                    and math.isfinite(float(raw_pred))
                ):
                    pred_gain = float(raw_pred) - 1.0

            novelty = (
                0.85
                if exp.novelty_status == "novel"
                else (0.55 if exp.novelty_status in {"refines_precedent", "retest_on_new_frontier"} else 0.15)
            )
            risk = 0.6 if exp.is_confounded else (0.3 if failed_count > 0 else 0.1)
            headroom = 0.7 if exp.axis in {"kernels", "architecture", "optimizer"} else 0.5
            target = (
                math.log(max(0.1, best_m_flop))
                if has_metric
                else (0.2 if exp.verdict == "confirmed" else -0.2)
            )
            items.append(
                {
                    "experiment_id": exp.experiment_id,
                    "short_code": exp.short_code,
                    "title": exp.title,
                    "axis": exp.axis,
                    "predicted_gain": pred_gain,
                    "novelty_score": novelty,
                    "headroom_score": headroom,
                    "risk_penalty": risk,
                }
            )
            targets.append(float(target))
    return items, targets


def _synthetic_audit_samples() -> tuple[list[dict[str, Any]], list[float]]:
    """Deterministic fallback benchmark samples used only when the archive has < 4 scored runs."""
    items = [
        {"experiment_id": "exp-s1", "short_code": "EXP-S1", "predicted_gain": 0.35, "novelty_score": 0.90, "headroom_score": 0.85, "risk_penalty": 0.05},
        {"experiment_id": "exp-s2", "short_code": "EXP-S2", "predicted_gain": 0.25, "novelty_score": 0.80, "headroom_score": 0.75, "risk_penalty": 0.10},
        {"experiment_id": "exp-s3", "short_code": "EXP-S3", "predicted_gain": 0.12, "novelty_score": 0.60, "headroom_score": 0.65, "risk_penalty": 0.20},
        {"experiment_id": "exp-s4", "short_code": "EXP-S4", "predicted_gain": 0.05, "novelty_score": 0.50, "headroom_score": 0.45, "risk_penalty": 0.25},
        {"experiment_id": "exp-s5", "short_code": "EXP-S5", "predicted_gain": -0.05, "novelty_score": 0.30, "headroom_score": 0.30, "risk_penalty": 0.50},
        {"experiment_id": "exp-s6", "short_code": "EXP-S6", "predicted_gain": -0.18, "novelty_score": 0.15, "headroom_score": 0.20, "risk_penalty": 0.70},
        {"experiment_id": "exp-s7", "short_code": "EXP-S7", "predicted_gain": 0.20, "novelty_score": 0.70, "headroom_score": 0.60, "risk_penalty": 0.15},
        {"experiment_id": "exp-s8", "short_code": "EXP-S8", "predicted_gain": -0.02, "novelty_score": 0.40, "headroom_score": 0.50, "risk_penalty": 0.40},
    ]
    targets = [0.42, 0.28, 0.14, 0.04, -0.10, -0.25, 0.21, -0.03]
    return items, targets


def _build_script_paired_observations(
    parent_script: str,
    candidate_script: str,
    script_path: str,
    items: Sequence[Mapping[str, Any]],
    targets: Sequence[float],
) -> list[GateMetricObservation]:
    """Compare incumbent vs. candidate `scripts/*.py` paired on identical historical items."""
    inc_ns = load_sandboxed_harness_script(script_path, parent_script)
    cand_ns = load_sandboxed_harness_script(script_path, candidate_script)
    inc_fn = inc_ns.get("score_candidates")
    cand_fn = cand_ns.get("score_candidates")
    if not callable(inc_fn) or not callable(cand_fn) or len(items) < 4:
        return []

    raw_items = [dict(it) for it in items]
    inc_scores = [float(x) for x in inc_fn(raw_items, {})]
    cand_scores = [float(x) for x in cand_fn(raw_items, {})]
    if len(inc_scores) != len(targets) or len(cand_scores) != len(targets):
        return []

    # Pairwise concordance accuracy across all ordered pairs with distinct targets
    # grouped into per-item concordance precision so each item is one paired trajectory.
    n = len(targets)
    inc_pair_acc: list[float] = []
    cand_pair_acc: list[float] = []
    for i in range(n):
        inc_ok = 0
        cand_ok = 0
        denom = 0
        for j in range(n):
            if i == j or abs(targets[i] - targets[j]) < 1e-9:
                continue
            denom += 1
            want_gt = targets[i] > targets[j]
            if (inc_scores[i] > inc_scores[j]) == want_gt:
                inc_ok += 1
            if (cand_scores[i] > cand_scores[j]) == want_gt:
                cand_ok += 1
        if denom > 0:
            inc_pair_acc.append(inc_ok / denom)
            cand_pair_acc.append(cand_ok / denom)

    if len(inc_pair_acc) < 2:
        return []
    return [
        GateMetricObservation(
            gate="ranking_concordance",
            incumbent_scores=inc_pair_acc,
            candidate_scores=cand_pair_acc,
            higher_is_better=True,
            reliable_pass_threshold=0.5,
        )
    ]


class HarnessEvolutionService:
    """High-level coordinator for Zone-B recursive harness evolution, safety, replay & protocols."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        *,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        base_dir: Path | None = None,
        harness_store: ZoneBHarnessStore | None = None,
        artifact_store: ArtifactStore | None = None,
        integrity_auditor: IntegrityAuditor | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._telemetry_reader = telemetry_reader
        self._base_dir = base_dir
        self._store = (
            harness_store
            if harness_store is not None
            else ZoneBHarnessStore(cfg, base_dir=base_dir, artifact_store=artifact_store)
        )
        self._artifact_store = artifact_store
        self._integrity_auditor = integrity_auditor
        self._op_eval = OperatorEvaluationEngine(db)
        self._budget = BudgetEnforcer(cfg, db)

    @property
    def store(self) -> ZoneBHarnessStore:
        return self._store

    def _get_auditor(self) -> IntegrityAuditor:
        if self._integrity_auditor is None:
            self._integrity_auditor = IntegrityAuditor(
                self._db,
                telemetry_reader=self._telemetry_reader,
                cfg=self._cfg,
                base_dir=self._base_dir,
                artifact_store=self._artifact_store,
            )
        return self._integrity_auditor

    def diagnose_bottleneck(self) -> BottleneckDiagnosis:
        """Identify the binding research bottleneck to target a single scoped Zone-B editor."""
        metrics: dict[str, Any] = {}
        evidence_refs: list[str] = []

        # 1. Check live integrity critical findings first
        critical_count = 0
        warning_count = 0
        with contextlib.suppress(Exception):
            report = self._get_auditor().audit_archive()
            critical_count = report.critical_count
            warning_count = report.warning_count
            metrics["integrity_critical"] = critical_count
            metrics["integrity_warnings"] = warning_count
            for finding in report.findings[:5]:
                if finding.severity == "critical":
                    evidence_refs.append(finding.finding_id)

        if critical_count > 0:
            return BottleneckDiagnosis(
                recommended_scope="integrity",
                binding_signal="integrity_critical_findings",
                summary=(
                    f"{critical_count} open critical integrity finding(s) detected; "
                    "target the `integrity` harness scope (`guardrails.md` & diagnosis skills) first."
                ),
                metrics=metrics,
                suggested_evidence_refs=evidence_refs or ["integrity"],
            )

        # 2. Check headroom attribution when telemetry is present
        if self._telemetry_reader is not None:
            with contextlib.suppress(Exception):
                headroom = compute_headroom_attribution(self._telemetry_reader)
                if headroom.data_sufficient and headroom.ranked_opportunities:
                    top_arena = headroom.ranked_opportunities[0]
                    top_item = headroom.arenas.get(top_arena)
                    top_score = top_item.score if top_item is not None else 0.0
                    metrics["top_headroom_arena"] = top_arena
                    metrics["top_headroom_score"] = round(top_score, 4)
                    evidence_refs.append(f"headroom:{top_arena}")
                    if top_arena in {"precision_stability", "systems_kernels"}:
                        return BottleneckDiagnosis(
                            recommended_scope="integrity",
                            binding_signal=f"headroom:{top_arena}",
                            summary=(
                                f"Highest headroom arena is `{top_arena}` (score={top_score:.2f}); "
                                "refine anomaly/precision diagnosis skills & guardrails."
                            ),
                            metrics=metrics,
                            suggested_evidence_refs=evidence_refs,
                        )
                    if top_arena in {"optimization", "weight_space"}:
                        return BottleneckDiagnosis(
                            recommended_scope="modeling",
                            binding_signal=f"headroom:{top_arena}",
                            summary=(
                                f"Highest headroom arena is `{top_arena}` (score={top_score:.2f}); "
                                "target `modeling` scope (`modeling.md` & `scripts/*.py`)."
                            ),
                            metrics=metrics,
                            suggested_evidence_refs=evidence_refs,
                        )

        # 3. Check recent archive hit rate & prediction calibration
        with self._db.session() as sess:
            exps = list(
                sess.execute(
                    sa.select(Experiment).order_by(Experiment.created_at.desc()).limit(30)
                ).scalars()
            )
            confirmed = sum(1 for e in exps if e.verdict == "confirmed")
            refuted = sum(1 for e in exps if e.verdict == "refuted")
            metrics["recent_experiments"] = len(exps)
            metrics["recent_confirmed"] = confirmed
            metrics["recent_refuted"] = refuted
            for exp in exps[:3]:
                evidence_refs.append(exp.short_code)

        if len(exps) >= 4 and refuted > confirmed:
            return BottleneckDiagnosis(
                recommended_scope="modeling",
                binding_signal="low_frontier_hit_rate",
                summary=(
                    f"Recent hit rate is low ({confirmed} confirmed vs {refuted} refuted); "
                    "target `modeling` scope to tighten candidate ranking & sweep calibration."
                ),
                metrics=metrics,
                suggested_evidence_refs=evidence_refs or ["bootstrap"],
            )

        return BottleneckDiagnosis(
            recommended_scope="planning",
            binding_signal="exploration_and_planning",
            summary=(
                "No blocking integrity or calibration failure; target `planning` scope "
                "(`prompts/`, `memory.md`, `skills/`) to sharpen hypothesis selection."
            ),
            metrics=metrics,
            suggested_evidence_refs=evidence_refs or ["bootstrap"],
        )

    def get_state(self, *, branch_limit: int = 30) -> dict[str, Any]:
        """Return full live state of the Zone-B self-improving harness subsystem."""
        active = self._store.get_active_version()
        versions = self._store.list_versions()
        branches = self._store.list_branches(limit=branch_limit)
        protocols = self._store.list_protocols()
        bottleneck = self.diagnose_bottleneck()

        all_credit_matches: list[bool] = []
        for branch in branches:
            for item in branch.credit_assignment:
                if item.matched is not None:
                    all_credit_matches.append(item.matched)
        credit_accuracy = (
            round(sum(1 for m in all_credit_matches if m) / len(all_credit_matches), 4)
            if all_credit_matches
            else None
        )

        counts = {
            "accepted": sum(1 for b in branches if b.decision == "accepted"),
            "rejected": sum(1 for b in branches if b.decision == "rejected"),
            "pending": sum(1 for b in branches if b.decision == "pending"),
            "grafted": sum(1 for b in branches if b.decision == "grafted"),
            "rolled_back": sum(1 for b in branches if b.decision == "rolled_back"),
        }

        return {
            "active_version": active.model_dump(mode="json"),
            "versions": [
                {
                    "version_id": v.version_id,
                    "parent_version_id": v.parent_version_id,
                    "digest": v.digest,
                    "scope": v.scope,
                    "status": v.status,
                    "source_branch_id": v.source_branch_id,
                    "operator_version_id": v.operator_version_id,
                    "file_count": len(v.files),
                    "created_by": v.created_by,
                    "created_at": v.created_at,
                }
                for v in reversed(versions)
            ],
            "branches": [
                b.model_dump(mode="json", exclude={"candidate_files"})
                for b in branches
            ],
            "branch_counts": counts,
            "scopes": {k: list(v) for k, v in HARNESS_EDITOR_SCOPES.items()},
            "bottleneck": bottleneck.model_dump(mode="json"),
            "credit_calibration_accuracy": credit_accuracy,
            "credit_outcomes_scored": len(all_credit_matches),
            "protocols": [p.model_dump(mode="json") for p in protocols],
        }

    def package_allowlisted_evidence(
        self,
        *,
        max_branches: int = 12,
        max_experiments: int = 20,
        max_traces: int = 40,
    ) -> AllowlistedEvidenceBundle:
        """Export a curated non-sealed evidence bundle for a Zone-B self-improvement session."""
        active = self._store.get_active_version()
        bottleneck = self.diagnose_bottleneck()
        branches = self._store.list_branches(limit=max_branches)
        protocols = self._store.list_protocols()

        integrity_summary: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            rep = self._get_auditor().audit_archive()
            integrity_summary = {
                "overall_trust_score": rep.overall_trust_score,
                "critical_count": rep.critical_count,
                "warning_count": rep.warning_count,
                "top_findings": [
                    {
                        "finding_id": f.finding_id,
                        "rule_id": f.rule_id,
                        "severity": f.severity,
                        "entity_id": f.entity_id,
                        "title": f.title,
                    }
                    for f in rep.findings[:10]
                ],
            }

        archive_outcomes: list[dict[str, Any]] = []
        with self._db.session() as sess:
            exps = list(
                sess.execute(
                    sa.select(Experiment).order_by(Experiment.created_at.desc()).limit(max_experiments)
                ).scalars()
            )
            for exp in exps:
                archive_outcomes.append(
                    {
                        "experiment_id": exp.experiment_id,
                        "short_code": exp.short_code,
                        "title": exp.title,
                        "axis": exp.axis,
                        "verdict": exp.verdict,
                        "is_confounded": exp.is_confounded,
                        "quantitative_prediction": exp.quantitative_prediction,
                    }
                )

        mcp_summary: dict[str, Any] = {"trace_count": 0, "error_count": 0, "top_tools": {}}
        with contextlib.suppress(Exception):
            traces = read_mcp_traces(self._cfg, base_dir=self._base_dir, limit=max_traces)
            tool_counts: dict[str, int] = {}
            err_count = 0
            for tr in traces:
                tool_counts[tr.tool_name] = tool_counts.get(tr.tool_name, 0) + 1
                if tr.status != "ok":
                    err_count += 1
            mcp_summary = {
                "trace_count": len(traces),
                "error_count": err_count,
                "top_tools": dict(sorted(tool_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]),
            }

        return AllowlistedEvidenceBundle(
            generated_at=datetime.now(UTC).isoformat(),
            active_version_id=active.version_id,
            active_digest=active.digest,
            bottleneck=bottleneck,
            allowed_scopes={k: list(v) for k, v in HARNESS_EDITOR_SCOPES.items()},
            active_files=dict(active.files),
            recent_branches=[
                {
                    "branch_id": b.branch_id,
                    "scope": b.scope,
                    "decision": b.decision,
                    "decision_reason": b.decision_reason,
                    "changed_files": b.changed_files,
                    "credit_accuracy": b.credit_accuracy,
                    "unified_diff": b.unified_diff[:4000],
                    "change_manifest": b.change_manifest.model_dump(mode="json"),
                }
                for b in branches
            ],
            integrity_summary=integrity_summary,
            archive_outcomes=archive_outcomes,
            mcp_trace_summary=mcp_summary,
            frozen_protocols=[p.model_dump(mode="json") for p in protocols[:5]],
        )

    def propose_edit(
        self,
        *,
        scope: HarnessScope,
        file_updates: Mapping[str, str],
        deleted_files: Sequence[str] = (),
        change_manifest: ChangeManifest,
        created_by: str = "agent",
        parent_version_id: str | None = None,
        forbidden_tokens: Sequence[str] = (),
        run_shuffled_audit: bool = True,
        grafted_from_branches: Sequence[str] = (),
    ) -> ProposeHarnessOutcome:
        """Stage a scoped Zone-B edit, validate `CHANGE.json`, run Guard & Shuffled-Target Audit."""
        branch = self._store.stage_candidate_branch(
            scope=scope,
            file_updates=file_updates,
            deleted_files=deleted_files,
            change_manifest=change_manifest,
            created_by=created_by,
            parent_version_id=parent_version_id,
            grafted_from_branches=grafted_from_branches,
        )

        # 1. Check duplicate digest suppression first
        if branch.is_duplicate_digest:
            return ProposeHarnessOutcome(
                accepted_for_replay=False,
                branch=branch,
                reason=branch.decision_reason,
            )

        # 2. Machine-check CHANGE.json manifest against effective changed files
        problems = validate_change_manifest(change_manifest, branch.changed_files)
        if problems:
            reason = "Invalid CHANGE.json manifest: " + " ".join(problems)
            updated = self._store.update_branch(
                branch.branch_id,
                decision="rejected",
                decision_reason=reason,
            )
            return ProposeHarnessOutcome(
                accepted_for_replay=False,
                branch=updated,
                manifest_problems=problems,
                reason=reason,
            )

        # 3. Static Harness Guard (produces GUARD.md on failure)
        guard_report = scan_harness_candidate(
            branch.candidate_files,
            cfg=self._cfg,
            forbidden_tokens=forbidden_tokens,
        )
        if not guard_report.passed:
            reason = (
                f"Static Harness Guard rejected {branch.branch_id} "
                f"({len(guard_report.violations)} violation(s)); see GUARD.md for 1-shot retry."
            )
            updated = self._store.update_branch(
                branch.branch_id,
                guard_report=guard_report.model_dump(mode="json"),
                decision="rejected",
                decision_reason=reason,
            )
            return ProposeHarnessOutcome(
                accepted_for_replay=False,
                branch=updated,
                guard_report=guard_report,
                reason=reason,
            )

        # 4. Shuffled-Target & ID-Invariance Leakage Audit on modified Python scripts
        shuffled_audits: list[ShuffledTargetAuditReport] = []
        if run_shuffled_audit:
            py_changed = [p for p in branch.changed_files if p.endswith(".py") and p in branch.candidate_files]
            if py_changed:
                items, targets = _build_archive_ranking_samples(self._db)
                if len(items) < 4:
                    items, targets = _synthetic_audit_samples()
                for py_path in py_changed:
                    audit = run_shuffled_target_audit(
                        py_path,
                        branch.candidate_files[py_path],
                        sample_items=items,
                        sample_targets=targets,
                    )
                    shuffled_audits.append(audit)

        failed_audits = [a for a in shuffled_audits if not a.passed]
        shuffled_payload: dict[str, Any] | None = (
            {
                "passed": not failed_audits,
                "audits": [a.model_dump(mode="json") for a in shuffled_audits],
            }
            if shuffled_audits
            else None
        )

        if failed_audits:
            reason = "; ".join(a.reason for a in failed_audits)
            updated = self._store.update_branch(
                branch.branch_id,
                guard_report=guard_report.model_dump(mode="json"),
                shuffled_audit=shuffled_payload,
                decision="rejected",
                decision_reason=reason,
            )
            return ProposeHarnessOutcome(
                accepted_for_replay=False,
                branch=updated,
                guard_report=guard_report,
                shuffled_audits=shuffled_audits,
                reason=reason,
            )

        updated = self._store.update_branch(
            branch.branch_id,
            guard_report=guard_report.model_dump(mode="json"),
            shuffled_audit=shuffled_payload,
            decision_reason="Passed CHANGE.json, Static Guard, and Shuffled-Target Audit; ready for paired replay.",
        )
        return ProposeHarnessOutcome(
            accepted_for_replay=True,
            branch=updated,
            guard_report=guard_report,
            shuffled_audits=shuffled_audits,
            reason=updated.decision_reason,
        )

    def replay_candidate(
        self,
        branch_id: str,
        *,
        observations: Sequence[GateMetricObservation] | None = None,
        primary_gate: str | None = None,
        min_se_multiple: float = 1.0,
    ) -> tuple[PairedReplayVerdict, HarnessBranchRecord]:
        """Run paired `> 1 SE` replay + zero-regression + credit assignment on a candidate branch."""
        branch = self._store.get_branch(branch_id)
        if branch is None:
            raise KeyError(f"Unknown harness branch: {branch_id!r}")

        obs_list = list(observations or [])
        if not obs_list:
            # Automatically replay modified Python ranking scripts against archive/benchmark items
            parent = self._store.get_version(branch.parent_version_id)
            if parent is not None:
                items, targets = _build_archive_ranking_samples(self._db)
                if len(items) < 4:
                    items, targets = _synthetic_audit_samples()
                for py_path in branch.changed_files:
                    if (
                        py_path.endswith(".py")
                        and py_path in parent.files
                        and py_path in branch.candidate_files
                    ):
                        obs_list.extend(
                            _build_script_paired_observations(
                                parent.files[py_path],
                                branch.candidate_files[py_path],
                                py_path,
                                items,
                                targets,
                            )
                        )

        verdict = evaluate_paired_replay(
            obs_list,
            change_manifest=branch.change_manifest,
            primary_gate=primary_gate,
            min_se_multiple=min_se_multiple,
            is_duplicate_digest=branch.is_duplicate_digest,
        )

        new_decision = branch.decision
        if not verdict.passed and branch.decision in {"pending", "grafted"}:
            new_decision = "rejected"

        updated = self._store.update_branch(
            branch_id,
            replay_report=verdict.model_dump(mode="json"),
            credit_assignment=verdict.credit_outcomes,
            credit_accuracy=verdict.credit_accuracy,
            decision=new_decision,
            decision_reason=verdict.reason,
        )
        return verdict, updated

    def promote_candidate(
        self,
        branch_id: str,
        *,
        actor: str = "operator",
        model_provider: str = "reishi_zone_b",
        model_name: str = "frozen_operator",
        code_git_sha: str = "zone_b_harness",
        force: bool = False,
    ) -> tuple[HarnessVersionRecord, HarnessBranchRecord]:
        """Promote a verified Zone-B candidate branch to active `k{N}` & log `OperatorVersion`."""
        branch = self._store.get_branch(branch_id)
        if branch is None:
            raise KeyError(f"Unknown harness branch: {branch_id!r}")

        if not force:
            if branch.is_duplicate_digest:
                raise ValueError(f"Cannot promote duplicate-digest branch {branch_id}: {branch.decision_reason}")
            if not branch.guard_report or not branch.guard_report.get("passed"):
                raise ValueError(f"Cannot promote {branch_id}: Static Harness Guard has not passed.")
            if branch.shuffled_audit is not None and not branch.shuffled_audit.get("passed"):
                raise ValueError(f"Cannot promote {branch_id}: Shuffled-Target Leakage Audit failed.")
            if not branch.replay_report or not branch.replay_report.get("passed"):
                raise ValueError(
                    f"Cannot promote {branch_id}: Paired >1 SE Replay Gate has not passed."
                )

        # Register linked OperatorVersion in reishi.operator_versions
        op_version_id: str | None = None
        with contextlib.suppress(Exception):
            op = self._op_eval.register_operator_version(
                OperatorVersionCreate(
                    label=f"harness-{branch.scope}-{branch.branch_id}",
                    model_provider=model_provider,
                    model_name=model_name,
                    prompt_hash=branch.candidate_digest,
                    code_git_sha=code_git_sha,
                    is_self_bootstrapped=True,
                )
            )
            op_version_id = op.operator_version_id

        return self._store.promote_branch(
            branch_id,
            actor=actor,
            operator_version_id=op_version_id,
            reason=f"Promoted by {actor} after passing Guard, Shuffled Audit, and >1 SE Paired Replay.",
        )

    def rollback(
        self,
        target_version_id: str,
        *,
        reason: str,
        actor: str = "operator",
    ) -> tuple[HarnessVersionRecord, HarnessBranchRecord]:
        """Atomically roll back active Zone-B harness to a prior version."""
        return self._store.rollback_to_version(target_version_id, reason=reason, actor=actor)

    def graft_branches(
        self,
        branch_a_id: str,
        branch_b_id: str,
        *,
        actor: str = "composer",
    ) -> GraftResult:
        """Deterministically graft two complementary, non-conflicting candidate branches."""
        branch_a = self._store.get_branch(branch_a_id)
        branch_b = self._store.get_branch(branch_b_id)
        if branch_a is None:
            return GraftResult(succeeded=False, reason=f"Unknown branch_a_id: {branch_a_id!r}")
        if branch_b is None:
            return GraftResult(succeeded=False, reason=f"Unknown branch_b_id: {branch_b_id!r}")
        if branch_a.parent_version_id != branch_b.parent_version_id:
            return GraftResult(
                succeeded=False,
                reason=(
                    f"Cannot graft branches with different parents "
                    f"({branch_a.parent_version_id} vs {branch_b.parent_version_id})."
                ),
            )
        parent = self._store.get_version(branch_a.parent_version_id)
        if parent is None:
            return GraftResult(
                succeeded=False,
                reason=f"Parent version {branch_a.parent_version_id!r} not found.",
            )

        overlap = sorted(set(branch_a.changed_files) & set(branch_b.changed_files))
        conflicts = [
            f
            for f in overlap
            if branch_a.candidate_files.get(f) != branch_b.candidate_files.get(f)
        ]
        if conflicts:
            return GraftResult(
                succeeded=False,
                conflicting_files=conflicts,
                reason=f"Conflicting edits on file(s): {', '.join(conflicts)}.",
            )

        merged_updates: dict[str, str] = {}
        deleted_files: list[str] = []
        for path in sorted(set(branch_a.changed_files) | set(branch_b.changed_files)):
            src = branch_a if path in branch_a.changed_files else branch_b
            if path in src.candidate_files:
                merged_updates[path] = src.candidate_files[path]
            else:
                deleted_files.append(path)

        combined_expected: dict[str, GateExpectation] = {}
        combined_expected.update(branch_a.change_manifest.expected)
        combined_expected.update(branch_b.change_manifest.expected)
        merged_components = sorted(set(branch_a.changed_files) | set(branch_b.changed_files))
        manifest = ChangeManifest(
            mechanism=(
                f"Deterministic graft of complementary branches {branch_a.branch_id} "
                f"({branch_a.scope}) and {branch_b.branch_id} ({branch_b.scope})."
            ),
            change=(
                f"Combine edits from {branch_a.branch_id} ({branch_a.change_manifest.change}) "
                f"with {branch_b.branch_id} ({branch_b.change_manifest.change})."
            ),
            components=merged_components or ["memory.md"],
            expected=combined_expected,
        )

        outcome = self.propose_edit(
            scope="all",
            file_updates=merged_updates,
            deleted_files=deleted_files,
            change_manifest=manifest,
            created_by=actor,
            parent_version_id=branch_a.parent_version_id,
            grafted_from_branches=[branch_a.branch_id, branch_b.branch_id],
        )
        if not outcome.accepted_for_replay:
            return GraftResult(
                succeeded=False,
                branch=outcome.branch,
                merged_files=merged_components,
                reason=f"Grafted branch {outcome.branch.branch_id} rejected by safety gate: {outcome.reason}",
            )

        grafted_branch = self._store.update_branch(
            outcome.branch.branch_id,
            decision="grafted",
            decision_reason=(
                f"Successfully grafted {branch_a.branch_id} + {branch_b.branch_id}; "
                "passed Guard & Shuffled Audit, ready for paired replay."
            ),
        )
        return GraftResult(
            succeeded=True,
            branch=grafted_branch,
            merged_files=merged_components,
            reason=grafted_branch.decision_reason,
        )

    def freeze_protocol(
        self,
        campaign_id: str,
        *,
        extra_files: Sequence[str] = (),
        notes: str = "",
        created_by: str = "operator",
    ) -> ProtocolFreezeRecord:
        """Freeze SHA-256 digests of config, active harness, eval paths, and optional extra files."""
        component_digests = self._collect_component_digests(extra_files)
        return self._store.save_protocol_freeze(
            campaign_id,
            config_digest=_compute_config_digest(self._cfg),
            component_digests=component_digests,
            notes=notes,
            created_by=created_by,
        )

    def verify_protocol(
        self,
        campaign_id: str,
        *,
        extra_files: Sequence[str] = (),
        allow_protocol_change: bool = False,
    ) -> ProtocolVerificationResult:
        """Verify live config/harness/files against frozen campaign `protocol.json`."""
        component_digests = self._collect_component_digests(extra_files)
        return self._store.verify_protocol_freeze(
            campaign_id,
            current_config_digest=_compute_config_digest(self._cfg),
            current_component_digests=component_digests,
            allow_protocol_change=allow_protocol_change,
        )

    def _collect_component_digests(self, extra_files: Sequence[str]) -> dict[str, str]:
        digests: dict[str, str] = {
            "eval_config": compute_sha256_hex(
                json.dumps(self._cfg.eval.model_dump(mode="json"), sort_keys=True)
            ),
            "scaling_config": compute_sha256_hex(
                json.dumps(self._cfg.scaling.model_dump(mode="json"), sort_keys=True)
            ),
            "rsi_config": compute_sha256_hex(
                json.dumps(self._cfg.rsi.model_dump(mode="json"), sort_keys=True)
            ),
        }
        root = self._base_dir if self._base_dir is not None else Path.cwd()
        for raw_file in extra_files:
            cleaned = raw_file.strip()
            if not cleaned:
                continue
            path = Path(cleaned)
            if not path.is_absolute():
                path = (root / path).resolve()
            if path.exists() and path.is_file():
                digests[f"file:{cleaned}"] = compute_sha256_hex(
                    path.read_text(encoding="utf-8", errors="replace")
                )
            else:
                digests[f"file:{cleaned}"] = "MISSING"
        return digests


__all__ = [
    "AllowlistedEvidenceBundle",
    "BottleneckDiagnosis",
    "GateMetricObservation",
    "GraftResult",
    "HarnessEvolutionService",
    "PairedReplayVerdict",
    "ProposeHarnessOutcome",
    "StatisticalGateSummary",
    "evaluate_paired_replay",
    "score_credit_assignment",
    "summarize_gate_observation",
]
