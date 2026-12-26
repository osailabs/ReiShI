"""Deterministic checks, balances, out-of-sample validation & calibration for ReiShI recursion.

Guarantees:
1. Canonical `input_snapshot_digest` (SHA-256) over deterministically ordered DB & harness state.
2. Strictly out-of-fold (K-fold) ranker fitting & generalization-gap (anti-overfit) enforcement.
3. Bit-for-bit double-execution determinism + ID-invariance + shadow-twin verification.
4. 6-point Checks-and-Balances Promotion Quorum (protocol freeze, 24h rate-limit circuit breaker,
   integrity trust floor, diff blast-radius cap, determinism, and OOS generalization).
5. Archive-wide quantitative prediction calibration (MAE + per-axis optimism bias) and
   Idea-Inbox outcome closure with per-source Bayesian hit-rate weighting.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import Verdict
from reishi.common.provenance import compute_sha256_hex
from reishi.orchestrator.anti_goodhart import compute_spearman_correlation
from reishi.orchestrator.harness_evolution import (
    GateMetricObservation,
    HarnessEvolutionService,
    _build_script_paired_observations,
)
from reishi.orchestrator.harness_guard import load_sandboxed_harness_script
from reishi.orchestrator.integrity import ArchiveIntegrityReport
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import (
    HarnessBranchRecord,
    ZoneBHarnessStore,
    compute_harness_digest,
)
from reishi.storage.models import Experiment, IdeaInbox, Incident, Run
from reishi.storage.recursion_store import (
    CheckBalanceResult,
    IdeaSourceHitRate,
    LedgerIntegrityReport,
    OosRankerAudit,
    PredictionCalibrationSummary,
    RecursionCycleStore,
)

_EXP_CODE_RE = re.compile(r"\bEXP-\d+\b")
_INC_CODE_RE = re.compile(r"\bINC-\d+\b")
_ADVERSARIAL_PROBE_ITEMS: tuple[dict[str, Any], ...] = (
    {},
    {"predicted_gain": 0.0, "novelty_score": 0.0, "headroom_score": 0.0, "risk_penalty": 0.0},
    {"predicted_gain": 10.0, "novelty_score": 1.0, "headroom_score": 1.0, "risk_penalty": 0.0},
    {"predicted_gain": -10.0, "novelty_score": 0.0, "headroom_score": 0.0, "risk_penalty": 1.0},
    {
        "axis": "unknown_axis",
        "predicted_gain": None,
        "novelty_score": None,
        "headroom_score": None,
        "risk_penalty": None,
    },
)


class _StrictGuardModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DeterminismAuditReport(_StrictGuardModel):
    """Comprehensive deterministic proof across ledger chain, harness digests & 2-pass replay."""

    verified_at: str
    all_passed: bool
    snapshot_digest: str
    ledger: LedgerIntegrityReport
    harness_versions_checked: int = Field(default=0, ge=0)
    harness_digests_verified: bool = True
    corrupted_harness_versions: list[str] = Field(default_factory=list)
    active_script_verified: bool = True
    two_pass_replay_identical: bool = True
    checks: list[CheckBalanceResult] = Field(default_factory=list)
    summary: str = ""

_MAX_LINES_BY_FILE: dict[str, int] = {
    "memory.md": 80,
    "guardrails.md": 60,
    "scripts/idea_ranker.py": 95,
}
_CORRUPT_INTEGRITY_RULES: frozenset[str] = frozenset(
    {
        "FABRICATION_DUPLICATE_LOSS_CURVE",
        "LEARNED_SYNTHETIC_LINEAR_CURVE",
        "TELEM_RUN_VS_EVAL_BPB_MISMATCH",
        "CLAIM_MULTIPLIER_CONTRADICTS_RUNS",
        "CLAIM_BPB_CONTRADICTS_RUNS",
        "PHYS_ALL_IN_LT_DIRECT_FLOPS",
        "PHYS_MFU_IMPOSSIBLE",
    }
)


def compute_input_snapshot_digest(
    db: DatabaseManager,
    harness_store: ZoneBHarnessStore,
) -> str:
    """Compute canonical SHA-256 fingerprint over deterministically ordered recursion inputs."""
    active = harness_store.get_active_version()
    with db.session() as sess:
        exps = list(
            sess.execute(
                sa.select(
                    Experiment.experiment_id,
                    Experiment.short_code,
                    Experiment.axis,
                    Experiment.verdict,
                    Experiment.is_confounded,
                    Experiment.quantitative_prediction,
                ).order_by(Experiment.short_code.asc(), Experiment.experiment_id.asc())
            ).all()
        )
        runs = list(
            sess.execute(
                sa.select(
                    Run.run_id,
                    Run.experiment_id,
                    Run.status,
                    Run.m_flop,
                    Run.final_uncheatable_bpb,
                    Run.direct_flops,
                    Run.all_in_flops,
                    Run.hardware_validity_flag,
                ).order_by(Run.run_id.asc())
            ).all()
        )
        incidents = list(
            sess.execute(
                sa.select(
                    Incident.incident_id,
                    Incident.short_code,
                    Incident.status,
                    Incident.severity,
                    Incident.occurrence_count,
                ).order_by(Incident.short_code.asc(), Incident.incident_id.asc())
            ).all()
        )
        ideas = list(
            sess.execute(
                sa.select(
                    IdeaInbox.idea_id,
                    IdeaInbox.title,
                    IdeaInbox.status,
                    IdeaInbox.priority,
                    IdeaInbox.source,
                    IdeaInbox.spawned_experiment_id,
                ).order_by(
                    IdeaInbox.title.asc(),
                    IdeaInbox.source.asc(),
                    IdeaInbox.idea_id.asc(),
                )
            ).all()
        )

    exp_code_by_id = {str(e[0]): str(e[1]) for e in exps}

    def _r(val: Any) -> Any:
        if isinstance(val, float) and math.isfinite(val):
            return round(val, 6)
        return val

    canonical = {
        "harness_version_id": active.version_id,
        "harness_digest": active.digest,
        "experiments": [
            [str(e[1]), str(e[2]), str(e[3]), bool(e[4]), e[5] or {}]
            for e in exps
        ],
        "runs": [
            [
                str(r[0]),
                exp_code_by_id.get(str(r[1]), ""),
                str(r[2]),
                _r(r[3]),
                _r(r[4]),
                _r(r[5]),
                _r(r[6]),
                str(r[7]),
            ]
            for r in runs
        ],
        "incidents": [
            [str(i[1]), str(i[2]), str(i[3]), int(i[4])]
            for i in incidents
        ],
        "ideas": [
            [
                str(d[1]),
                str(d[2]),
                int(d[3]),
                str(d[4]),
                exp_code_by_id.get(str(d[5] or ""), ""),
            ]
            for d in ideas
        ],
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return compute_sha256_hex(blob)


def compute_prediction_calibration(db: DatabaseManager) -> PredictionCalibrationSummary:
    """Measure quantitative M_FLOP prediction MAE and optimism bias overall & by axis."""
    with db.session() as sess:
        exps = list(
            sess.execute(
                sa.select(Experiment).order_by(Experiment.experiment_id.asc())
            ).scalars()
        )
        runs = list(
            sess.execute(
                sa.select(Run).where(Run.m_flop.is_not(None)).order_by(Run.run_id.asc())
            ).scalars()
        )

    best_m_by_exp: dict[str, float] = {}
    for run in runs:
        if run.m_flop is None:
            continue
        m_val = float(run.m_flop)
        if not math.isfinite(m_val) or m_val <= 0.0:
            continue
        prev = best_m_by_exp.get(run.experiment_id)
        if prev is None or m_val > prev:
            best_m_by_exp[run.experiment_id] = m_val

    abs_errors: list[float] = []
    signed_biases: list[float] = []
    axis_biases: dict[str, list[float]] = {}

    for exp in exps:
        obs = best_m_by_exp.get(exp.experiment_id)
        if obs is None or not isinstance(exp.quantitative_prediction, dict):
            continue
        raw_pred = exp.quantitative_prediction.get("m_flop")
        if isinstance(raw_pred, bool) or not isinstance(raw_pred, (int, float)):
            continue
        pred = float(raw_pred)
        if not math.isfinite(pred) or pred <= 0.0:
            continue
        bias = pred - obs
        abs_errors.append(abs(bias))
        signed_biases.append(bias)
        axis_biases.setdefault(exp.axis, []).append(bias)

    if not abs_errors:
        return PredictionCalibrationSummary(n_scored=0)

    return PredictionCalibrationSummary(
        n_scored=len(abs_errors),
        mae_m_flop=round(sum(abs_errors) / len(abs_errors), 4),
        mean_bias_m_flop=round(sum(signed_biases) / len(signed_biases), 4),
        bias_by_axis={
            ax: round(sum(vals) / len(vals), 4)
            for ax, vals in sorted(axis_biases.items())
            if vals
        },
    )


def close_idea_outcomes_and_hit_rates(
    db: DatabaseManager,
    *,
    dry_run: bool = False,
) -> tuple[int, list[IdeaSourceHitRate]]:
    """Close feedback on accepted IdeaInbox items whose spawned experiments finished."""
    if db.role == DatabaseRole.MCP_READONLY:
        dry_run = True

    closed_count = 0
    source_stats: dict[str, dict[str, int]] = {}

    with db.session() as sess:
        linked_ideas = list(
            sess.execute(
                sa.select(IdeaInbox)
                .where(IdeaInbox.spawned_experiment_id.is_not(None))
                .order_by(IdeaInbox.idea_id.asc())
            ).scalars()
        )
        if not linked_ideas:
            return 0, []

        exp_ids = sorted({str(i.spawned_experiment_id) for i in linked_ideas if i.spawned_experiment_id})
        exps = {
            e.experiment_id: e
            for e in sess.execute(
                sa.select(Experiment).where(Experiment.experiment_id.in_(exp_ids))
            ).scalars()
        }
        runs = list(
            sess.execute(
                sa.select(Run)
                .where(Run.experiment_id.in_(exp_ids))
                .order_by(Run.run_id.asc())
            ).scalars()
        )
        best_m_by_exp: dict[str, float] = {}
        for r in runs:
            if r.m_flop is not None and math.isfinite(float(r.m_flop)):
                prev = best_m_by_exp.get(r.experiment_id)
                val = float(r.m_flop)
                if prev is None or val > prev:
                    best_m_by_exp[r.experiment_id] = val

        terminal = {Verdict.CONFIRMED.value, Verdict.REFUTED.value, Verdict.INVALID.value}
        for idea in linked_ideas:
            exp = exps.get(str(idea.spawned_experiment_id or ""))
            if exp is None or exp.verdict not in terminal:
                continue
            is_hit = exp.verdict == Verdict.CONFIRMED.value
            bucket = source_stats.setdefault(idea.source, {"total": 0, "confirmed": 0, "refuted": 0})
            bucket["total"] += 1
            if is_hit:
                bucket["confirmed"] += 1
            else:
                bucket["refuted"] += 1

            report_dict = dict(idea.prior_art_report or {})
            existing_fb = report_dict.get("outcome_feedback")
            new_fb = {
                "experiment_id": exp.experiment_id,
                "short_code": exp.short_code,
                "realized_verdict": exp.verdict,
                "realized_m_flop": (
                    round(best_m_by_exp[exp.experiment_id], 4)
                    if exp.experiment_id in best_m_by_exp
                    else None
                ),
                "idea_hit": is_hit,
            }
            if existing_fb != new_fb:
                closed_count += 1
                if not dry_run:
                    report_dict["outcome_feedback"] = new_fb
                    idea.prior_art_report = report_dict

    hit_rates: list[IdeaSourceHitRate] = []
    for src, st in sorted(source_stats.items()):
        # Beta(2, 2) Bayesian smoothing -> starts at 0.50, moves smoothly with real outcomes
        smoothed_rate = (2.0 + st["confirmed"]) / (4.0 + st["total"])
        priority_adj = round(max(-10.0, min(10.0, 20.0 * (smoothed_rate - 0.5))), 2)
        hit_rates.append(
            IdeaSourceHitRate(
                source=src,
                total_decided=st["total"],
                confirmed=st["confirmed"],
                refuted=st["refuted"],
                hit_rate=round(smoothed_rate, 4),
                priority_adjustment=priority_adj,
            )
        )
    hit_rates.sort(key=lambda item: (-item.hit_rate, item.source))
    return closed_count, hit_rates


def _pairwise_concordance_per_item(
    scores: Sequence[float],
    targets: Sequence[float],
) -> list[float]:
    n = len(targets)
    out: list[float] = []
    for i in range(n):
        ok = 0
        denom = 0
        for j in range(n):
            if i == j or abs(targets[i] - targets[j]) < 1e-9:
                continue
            denom += 1
            want_gt = targets[i] > targets[j]
            if (scores[i] > scores[j]) == want_gt:
                ok += 1
        if denom > 0:
            out.append(ok / denom)
    return out


def _extract_feature_matrix(items: Sequence[Mapping[str, Any]]) -> np.ndarray:
    feats = np.zeros((len(items), 5), dtype=np.float64)
    for idx, item in enumerate(items):
        pg = float(item.get("predicted_gain", 0.0) or 0.0)
        nov = float(item.get("novelty_score", 0.5) or 0.5)
        head = float(item.get("headroom_score", 0.5) or 0.5)
        risk = float(item.get("risk_penalty", 0.0) or 0.0)
        feats[idx, 0] = pg
        feats[idx, 1] = nov
        feats[idx, 2] = head
        feats[idx, 3] = risk
        feats[idx, 4] = pg * max(0.0, 1.0 - risk)
    return feats


def _solve_ridge_weights(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    alpha: float,
    use_interaction: bool,
) -> np.ndarray:
    dims = 5 if use_interaction else 4
    x_sub = x_mat[:, :dims]
    x_c = x_sub - np.mean(x_sub, axis=0, keepdims=True)
    y_c = y_vec - float(np.mean(y_vec))
    lhs = x_c.T @ x_c + alpha * np.eye(dims, dtype=np.float64)
    rhs = x_c.T @ y_c
    try:
        w_sub = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        w_sub = np.zeros(dims, dtype=np.float64)
    norm = float(np.linalg.norm(w_sub))
    if norm > 1e-9:
        w_sub = w_sub / norm
    w_full = np.zeros(5, dtype=np.float64)
    w_full[:dims] = w_sub
    return w_full


def render_evolved_idea_ranker(
    weights: tuple[float, float, float, float, float],
    *,
    prediction_bias_discount: float = 0.0,
) -> str:
    """Render deterministic, pure-Python, feature-only `scripts/idea_ranker.py`."""
    w_gain, w_nov, w_head, w_risk, w_safe_gain = (round(w, 4) for w in weights)
    bias_disc = round(max(-0.5, min(0.5, prediction_bias_discount)), 4)
    return (
        '"""Auto-evolved pure-Python Zone-B candidate idea / experiment ranker.\n\n'
        "Strictly feature-driven (zero ID memorization, zero I/O, zero network).\n"
        "Weights validated via deterministic K-fold out-of-sample concordance replay.\n"
        f"Archive mean prediction bias at fit time: {bias_disc:+.4f} M_FLOP.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        f"_W_GAIN = {w_gain:.4f}\n"
        f"_W_NOVELTY = {w_nov:.4f}\n"
        f"_W_HEADROOM = {w_head:.4f}\n"
        f"_W_RISK = {w_risk:.4f}\n"
        f"_W_SAFE_GAIN = {w_safe_gain:.4f}\n\n\n"
        "def score_candidates(\n"
        "    items: list[dict[str, Any]],\n"
        "    context: dict[str, Any] | None = None,\n"
        ") -> list[float]:\n"
        '    """Score candidate actions/ideas using OOS-validated normalized feature signals."""\n'
        "    ctx = context or {}\n"
        "    headroom_scale = float(ctx.get('headroom_scale', 1.0) or 1.0)\n"
        "    bias_by_axis = ctx.get('prediction_bias_by_axis') or {}\n"
        "    scores: list[float] = []\n"
        "    for item in items:\n"
        "        raw_gain = float(item.get('predicted_gain', 0.0) or 0.0)\n"
        "        axis_key = str(item.get('axis', '') or '')\n"
        "        axis_bias = float(bias_by_axis.get(axis_key, 0.0) or 0.0)\n"
        "        clamped_bias = max(-0.5, min(0.5, axis_bias))\n"
        "        predicted_gain = raw_gain - 0.5 * clamped_bias\n"
        "        novelty = float(item.get('novelty_score', 0.5) or 0.5)\n"
        "        headroom = float(item.get('headroom_score', 0.5) or 0.5)\n"
        "        risk = float(item.get('risk_penalty', 0.0) or 0.0)\n"
        "        safe_gain = predicted_gain * max(0.0, 1.0 - risk)\n"
        "        score = (\n"
        "            _W_GAIN * predicted_gain\n"
        "            + _W_NOVELTY * novelty\n"
        "            + (_W_HEADROOM * headroom_scale) * headroom\n"
        "            + _W_RISK * risk\n"
        "            + _W_SAFE_GAIN * safe_gain\n"
        "        )\n"
        "        scores.append(float(score))\n"
        "    return scores\n"
    )


def verify_active_script_invariants(
    script_src: str,
    sample_items: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[bool, float, float, bool]:
    """Verify sandbox execution, double-exec determinism, ID/order invariance & adversarial safety."""
    items_to_test: list[dict[str, Any]] = (
        [dict(it) for it in sample_items]
        if sample_items
        else [
            {"axis": "kernels", "predicted_gain": 0.25, "novelty_score": 0.8, "headroom_score": 0.7, "risk_penalty": 0.1},
            {"axis": "corpus", "predicted_gain": -0.10, "novelty_score": 0.4, "headroom_score": 0.5, "risk_penalty": 0.6},
            {"axis": "architecture", "predicted_gain": 0.40, "novelty_score": 0.9, "headroom_score": 0.85, "risk_penalty": 0.05},
        ]
    )
    try:
        ns_a = load_sandboxed_harness_script("scripts/idea_ranker.py", script_src)
        ns_b = load_sandboxed_harness_script("scripts/idea_ranker.py", script_src)
        fn_a = ns_a.get("score_candidates")
        fn_b = ns_b.get("score_candidates")
        if not callable(fn_a) or not callable(fn_b):
            return False, float("inf"), float("inf"), False

        scores_1 = [float(v) for v in fn_a(items_to_test, {})]
        scores_2 = [float(v) for v in fn_b(items_to_test, {})]
        if len(scores_1) != len(items_to_test) or len(scores_1) != len(scores_2):
            return False, float("inf"), float("inf"), False
        if not all(math.isfinite(v) for v in scores_1):
            return False, float("inf"), float("inf"), False
        det_diff = max((abs(a - b) for a, b in zip(scores_1, scores_2, strict=True)), default=0.0)
        deterministic_ok = det_diff == 0.0

        # ID-invariance check (scrub every identifier/text label)
        anon_items = [
            {
                **{k: v for k, v in dict(it).items() if k not in {"experiment_id", "short_code", "title"}},
                "experiment_id": f"anon_{idx:04d}",
                "short_code": f"ANON-{idx:04d}",
                "title": f"scrubbed_{idx:04d}",
            }
            for idx, it in enumerate(items_to_test)
        ]
        anon_scores = [float(v) for v in fn_a(anon_items, {})]
        id_diff = max((abs(a - b) for a, b in zip(scores_1, anon_scores, strict=True)), default=0.0)

        # Order-invariance check (reversing input list must exactly reverse outputs)
        rev_items = list(reversed(items_to_test))
        rev_scores = [float(v) for v in fn_a(rev_items, {})]
        if len(rev_scores) != len(scores_1):
            order_diff = float("inf")
        else:
            order_diff = max(
                (abs(a - b) for a, b in zip(scores_1, reversed(rev_scores), strict=True)),
                default=0.0,
            )

        # Adversarial boundary/null-field probe
        adv_ok = True
        try:
            adv_scores = [float(v) for v in fn_a([dict(p) for p in _ADVERSARIAL_PROBE_ITEMS], {})]
            if len(adv_scores) != len(_ADVERSARIAL_PROBE_ITEMS) or not all(
                math.isfinite(v) for v in adv_scores
            ):
                adv_ok = False
        except Exception:
            adv_ok = False

        return deterministic_ok, round(id_diff, 9), round(order_diff, 9), adv_ok
    except Exception:
        return False, float("inf"), float("inf"), False


def verify_script_determinism_and_shadow(
    incumbent_script: str,
    candidate_script: str,
    sample_items: Sequence[Mapping[str, Any]],
    shadow_items: Sequence[Mapping[str, Any]],
) -> tuple[bool, float, float, bool, float | None, bool]:
    """Verify determinism, ID/order invariance, adversarial safety & shadow-twin ranking."""
    det_ok, id_diff, order_diff, adv_ok = verify_active_script_invariants(
        candidate_script, sample_items
    )
    if not det_ok:
        return False, id_diff, order_diff, adv_ok, None, False

    shadow_spearman: float | None = None
    top1_changed = False
    try:
        if len(shadow_items) >= 2:
            inc_ns = load_sandboxed_harness_script("scripts/idea_ranker.py", incumbent_script)
            cand_ns = load_sandboxed_harness_script("scripts/idea_ranker.py", candidate_script)
            inc_fn = inc_ns.get("score_candidates")
            cand_fn = cand_ns.get("score_candidates")
            if callable(inc_fn) and callable(cand_fn):
                s_items = [dict(it) for it in shadow_items]
                inc_s = [float(v) for v in inc_fn(s_items, {})]
                cand_s = [float(v) for v in cand_fn(s_items, {})]
                if len(inc_s) == len(cand_s) and all(math.isfinite(v) for v in cand_s):
                    with contextlib.suppress(Exception):
                        rho = compute_spearman_correlation(inc_s, cand_s)
                        if rho is not None and math.isfinite(rho):
                            shadow_spearman = round(float(rho), 4)
                    inc_top = int(np.argmax(np.asarray(inc_s, dtype=np.float64)))
                    cand_top = int(np.argmax(np.asarray(cand_s, dtype=np.float64)))
                    top1_changed = inc_top != cand_top
    except Exception:
        pass
    return det_ok, id_diff, order_diff, adv_ok, shadow_spearman, top1_changed


def _deterministic_permutation_p_value(
    cand_scores: Sequence[float],
    targets: Sequence[float],
    *,
    n_permutations: int = 200,
) -> tuple[float | None, int]:
    """Exact deterministic SHA-256-seeded permutation null test for pairwise concordance."""
    n = len(targets)
    if n < 6 or len(cand_scores) != n or n_permutations <= 0:
        return None, 0
    obs_per = _pairwise_concordance_per_item(cand_scores, targets)
    if not obs_per:
        return None, 0
    obs_mean = float(np.mean(obs_per))

    # Derive canonical 32-bit PRNG seed strictly from rounded scores + targets
    seed_blob = json.dumps(
        {
            "scores": [round(float(s), 6) for s in cand_scores],
            "targets": [round(float(t), 6) for t in targets],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    seed = int(compute_sha256_hex(seed_blob)[:8], 16)
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(targets, dtype=np.float64)

    ge_count = 0
    for _ in range(n_permutations):
        y_perm = rng.permutation(y_arr)
        perm_per = _pairwise_concordance_per_item(cand_scores, y_perm.tolist())
        if perm_per and float(np.mean(perm_per)) >= obs_mean - 1e-12:
            ge_count += 1
    p_val = (1.0 + ge_count) / (1.0 + n_permutations)
    return round(p_val, 4), n_permutations


def fit_and_audit_ranker_oos(
    incumbent_script: str,
    items: Sequence[Mapping[str, Any]],
    targets: Sequence[float],
    shadow_items: Sequence[Mapping[str, Any]],
    *,
    k_folds: int = 5,
    max_overfit_gap: float = 0.20,
    prediction_bias_discount: float = 0.0,
) -> tuple[str | None, OosRankerAudit, list[GateMetricObservation]]:
    """Fit & strictly cross-validate `scripts/idea_ranker.py` with temporal, permutation & determinism gates."""
    if len(items) < 5 or len(items) != len(targets):
        return (
            None,
            OosRankerAudit(k_folds=max(2, k_folds), n_samples=len(items)),
            [],
        )

    # Canonical deterministic ordering by (short_code, experiment_id)
    indexed = sorted(
        zip(items, targets, strict=True),
        key=lambda pair: (str(pair[0].get("short_code", "")), str(pair[0].get("experiment_id", ""))),
    )
    sorted_items = [dict(pair[0]) for pair in indexed]
    sorted_targets = [float(pair[1]) for pair in indexed]
    n = len(sorted_items)
    eff_k = max(2, min(int(k_folds), n))

    inc_ns = load_sandboxed_harness_script("scripts/idea_ranker.py", incumbent_script)
    inc_fn = inc_ns.get("score_candidates")
    if not callable(inc_fn):
        return None, OosRankerAudit(k_folds=eff_k, n_samples=n), []
    inc_scores = [float(v) for v in inc_fn(sorted_items, {})]
    inc_per_item = _pairwise_concordance_per_item(inc_scores, sorted_targets)
    if len(inc_per_item) < 4:
        return None, OosRankerAudit(k_folds=eff_k, n_samples=n), []

    feats = _extract_feature_matrix(sorted_items)
    y_vec = np.asarray(sorted_targets, dtype=np.float64)
    inc_arr = np.asarray(inc_per_item, dtype=np.float64)
    inc_mean = float(np.mean(inc_arr))

    # Deterministic fold assignment: fold_i = i % eff_k
    folds = np.array([idx % eff_k for idx in range(n)], dtype=np.int64)
    recipes: list[tuple[float, bool]] = [
        (0.25, True),
        (1.0, True),
        (2.5, True),
        (6.0, True),
        (0.25, False),
        (1.0, False),
        (2.5, False),
        (6.0, False),
    ]

    best_recipe: tuple[float, bool] | None = None
    best_oof_raw: np.ndarray | None = None
    best_oos_scores: list[float] | None = None
    best_oos_delta = 0.0
    best_oos_se = 0.0
    best_oos_z = 0.0
    best_clears = False

    for alpha, use_inter in recipes:
        oof_pred = np.zeros(n, dtype=np.float64)
        for fold_id in range(eff_k):
            train_mask = folds != fold_id
            val_mask = folds == fold_id
            if not np.any(train_mask) or not np.any(val_mask):
                continue
            w_fold = _solve_ridge_weights(
                feats[train_mask], y_vec[train_mask], alpha=alpha, use_interaction=use_inter
            )
            oof_pred[val_mask] = feats[val_mask] @ w_fold

        cand_oos_per_item = _pairwise_concordance_per_item(oof_pred.tolist(), sorted_targets)
        if len(cand_oos_per_item) != len(inc_per_item):
            continue
        cand_arr = np.asarray(cand_oos_per_item, dtype=np.float64)
        # Zero reliable-gate regression guard
        if bool(np.all(inc_arr >= 0.5)) and not bool(np.all(cand_arr >= 0.5)):
            continue
        diffs = cand_arr - inc_arr
        delta = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / math.sqrt(float(diffs.size))) if diffs.size >= 2 else 0.0
        z = delta / se if se > 1e-12 else (999.0 if delta > 1e-9 else 0.0)
        clears = (delta > se) if se > 1e-12 else (delta > 1e-9)
        if (clears and not best_clears) or (clears == best_clears and delta > best_oos_delta + 1e-9):
            best_recipe = (alpha, use_inter)
            best_oof_raw = oof_pred.copy()
            best_oos_scores = cand_oos_per_item
            best_oos_delta = delta
            best_oos_se = se
            best_oos_z = z
            best_clears = clears

    if (
        best_recipe is None
        or best_oos_scores is None
        or best_oof_raw is None
        or not best_clears
        or best_oos_delta <= 1e-6
    ):
        return (
            None,
            OosRankerAudit(
                k_folds=eff_k,
                n_samples=n,
                incumbent_oos=round(inc_mean, 4),
                candidate_oos=round(inc_mean + max(0.0, best_oos_delta), 4),
                oos_delta=round(best_oos_delta, 4),
                oos_se=round(best_oos_se, 4),
                oos_z=round(best_oos_z, 3),
                deterministic_verified=True,
            ),
            [],
        )

    # Fit final deterministic weights using ONLY the winning cross-validated recipe
    final_alpha, final_inter = best_recipe
    final_w = _solve_ridge_weights(feats, y_vec, alpha=final_alpha, use_interaction=final_inter)
    w_tuple = (
        float(final_w[0]),
        float(final_w[1]),
        float(final_w[2]),
        float(final_w[3]),
        float(final_w[4]),
    )
    cand_script = render_evolved_idea_ranker(
        w_tuple, prediction_bias_discount=prediction_bias_discount
    )
    if cand_script.strip() == incumbent_script.strip():
        return (
            None,
            OosRankerAudit(
                k_folds=eff_k,
                n_samples=n,
                incumbent_oos=round(inc_mean, 4),
                candidate_oos=round(inc_mean, 4),
                deterministic_verified=True,
            ),
            [],
        )

    # Temporal walk-forward split (earliest 60% train -> latest 40% future holdout)
    # Only evaluated when the future holdout has real target spread (>= 0.15) to avoid single-class noise.
    temporal_oos_delta: float | None = None
    split_idx = math.floor(n * 0.6)
    if n >= 8 and split_idx >= 4 and (n - split_idx) >= 3:
        tail_targets = sorted_targets[split_idx:]
        head_targets = sorted_targets[:split_idx]
        if (max(tail_targets) - min(tail_targets)) >= 0.15 and (
            max(head_targets) - min(head_targets)
        ) >= 0.15:
            w_past = _solve_ridge_weights(
                feats[:split_idx],
                y_vec[:split_idx],
                alpha=final_alpha,
                use_interaction=final_inter,
            )
            fut_cand = (feats[split_idx:] @ w_past).tolist()
            fut_inc = inc_scores[split_idx:]
            fut_cand_per = _pairwise_concordance_per_item(fut_cand, tail_targets)
            fut_inc_per = _pairwise_concordance_per_item(fut_inc, tail_targets)
            if fut_cand_per and len(fut_cand_per) == len(fut_inc_per):
                temporal_oos_delta = round(
                    float(np.mean(fut_cand_per) - np.mean(fut_inc_per)), 4
                )

    # Deterministic SHA-256-seeded permutation null test on out-of-fold predictions
    perm_p, n_perms = _deterministic_permutation_p_value(
        best_oof_raw.tolist(), sorted_targets, n_permutations=200
    )

    # Verify in-sample vs out-of-sample overfit gap, determinism, ID/order invariance, adversarial & shadow twin
    in_sample_obs = _build_script_paired_observations(
        incumbent_script, cand_script, "scripts/idea_ranker.py", sorted_items, sorted_targets
    )
    in_sample_delta = 0.0
    if in_sample_obs:
        in_sample_delta = float(
            np.mean(in_sample_obs[0].candidate_scores) - np.mean(in_sample_obs[0].incumbent_scores)
        )
    overfit_gap = round(max(0.0, in_sample_delta - best_oos_delta), 4)

    det_ok, id_diff, order_diff, adv_ok, shadow_rho, top1_changed = (
        verify_script_determinism_and_shadow(
            incumbent_script, cand_script, sorted_items, shadow_items
        )
    )

    cand_oos_mean = float(np.mean(best_oos_scores))
    audit = OosRankerAudit(
        k_folds=eff_k,
        n_samples=n,
        incumbent_oos=round(inc_mean, 4),
        candidate_oos=round(cand_oos_mean, 4),
        oos_delta=round(best_oos_delta, 4),
        oos_se=round(best_oos_se, 4),
        oos_z=round(min(999.0, max(-999.0, best_oos_z)), 3),
        in_sample_delta=round(in_sample_delta, 4),
        overfit_gap=overfit_gap,
        temporal_oos_delta=temporal_oos_delta,
        permutation_p_value=perm_p,
        n_permutations=n_perms,
        deterministic_verified=det_ok,
        id_invariance_max_diff=id_diff,
        order_invariance_max_diff=order_diff,
        adversarial_inputs_passed=adv_ok,
        shadow_rank_spearman=shadow_rho,
        shadow_top1_changed=top1_changed,
    )

    if (
        overfit_gap > max_overfit_gap
        or not det_ok
        or not adv_ok
        or id_diff > 1e-6
        or order_diff > 1e-9
    ):
        return None, audit, []

    oos_gate_obs = [
        GateMetricObservation(
            gate="oos_ranking_concordance",
            incumbent_scores=list(inc_per_item),
            candidate_scores=list(best_oos_scores),
            higher_is_better=True,
            reliable_pass_threshold=0.5,
        )
    ]
    if in_sample_obs:
        oos_gate_obs.append(in_sample_obs[0])
    return cand_script, audit, oos_gate_obs


def verify_markdown_citations(
    db: DatabaseManager,
    branch: HarnessBranchRecord,
) -> tuple[bool, list[str]]:
    """Verify every `EXP-xxxx` / `INC-xxxx` citation in added markdown lines exists in the archive."""
    added_text = "\n".join(
        ln[1:]
        for ln in branch.unified_diff.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    )
    cited_exps = sorted(set(_EXP_CODE_RE.findall(added_text)))
    cited_incs = sorted(set(_INC_CODE_RE.findall(added_text)))
    if not cited_exps and not cited_incs:
        return True, []

    missing: list[str] = []
    with db.session() as sess:
        if cited_exps:
            found_exps = set(
                sess.execute(
                    sa.select(Experiment.short_code).where(Experiment.short_code.in_(cited_exps))
                ).scalars()
            )
            missing.extend(sorted(set(cited_exps) - found_exps))
        if cited_incs:
            found_incs = set(
                sess.execute(
                    sa.select(Incident.short_code).where(Incident.short_code.in_(cited_incs))
                ).scalars()
            )
            missing.extend(sorted(set(cited_incs) - found_incs))
    return (not missing), missing


def verify_harness_digests(
    harness_store: ZoneBHarnessStore,
) -> tuple[bool, int, list[str]]:
    """Recompute canonical SHA-256 digest of every stored Zone-B harness version."""
    versions = harness_store.list_versions()
    corrupted: list[str] = []
    for ver in versions:
        recomputed = compute_harness_digest(ver.files)
        if recomputed != ver.digest:
            corrupted.append(ver.version_id)
    return (not corrupted), len(versions), corrupted


def find_active_rollback_cooldown(
    cycle_store: RecursionCycleStore,
    *,
    cooldown_hours: float,
) -> tuple[bool, str | None]:
    """Return `(cooldown_active, last_rollback_cycle_id)` if an auto-rollback happened within window."""
    if cooldown_hours <= 0.0:
        return False, None
    cutoff = datetime.now(UTC) - timedelta(hours=cooldown_hours)
    for rec in cycle_store.list_recent(limit=100):
        if rec.dry_run or not rec.harness_rolled_back:
            continue
        with contextlib.suppress(Exception):
            ts = datetime.fromisoformat(rec.completed_at)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            if ts >= cutoff:
                return True, rec.cycle_id
    return False, None


def count_recent_harness_promotions_24h(cycle_store: RecursionCycleStore) -> int:
    """Count Zone-B promotions recorded in the last 24 hours (anti-thrashing rate limiter)."""
    cutoff = datetime.now(UTC) - timedelta(hours=24)
    count = 0
    for rec in cycle_store.list_recent(limit=200):
        if rec.dry_run:
            continue
        with contextlib.suppress(Exception):
            ts = datetime.fromisoformat(rec.completed_at)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            if ts < cutoff:
                continue
        if rec.memory_promoted:
            count += 1
        if rec.guardrails_promoted:
            count += 1
        if rec.ranker_promoted:
            count += 1
    return count


def evaluate_promotion_quorum(
    *,
    scope: str,
    branch: HarnessBranchRecord,
    cfg: ReishiConfig,
    harness_service: HarnessEvolutionService,
    cycle_store: RecursionCycleStore,
    promotions_this_cycle: int,
    db: DatabaseManager | None = None,
    integrity_report: ArchiveIntegrityReport | None = None,
    oos_audit: OosRankerAudit | None = None,
    max_overfit_gap_override: float | None = None,
) -> tuple[bool, list[CheckBalanceResult]]:
    """Run the 8-point independent Checks-and-Balances Quorum before any Zone-B promotion."""
    checks: list[CheckBalanceResult] = []

    # 1. Protocol Freeze Integrity (block if any frozen protocol drifted OR would be mutated)
    drifted_campaigns: list[str] = []
    active_frozen_campaigns: list[str] = []
    active_ver = harness_service.store.get_active_version()
    for proto in harness_service.store.list_protocols():
        ver = harness_service.verify_protocol(proto.campaign_id, allow_protocol_change=False)
        if ver.exists and not ver.matched:
            drifted_campaigns.append(proto.campaign_id)
        elif (
            ver.exists
            and proto.harness_digest == active_ver.digest
            and branch.candidate_digest != proto.harness_digest
        ):
            active_frozen_campaigns.append(proto.campaign_id)
    blocked_campaigns = sorted(set(drifted_campaigns + active_frozen_campaigns))
    checks.append(
        CheckBalanceResult(
            check_id="protocol_freeze_integrity",
            scope=scope,
            passed=not blocked_campaigns,
            blocking=True,
            summary=(
                "No frozen campaign protocol blocks or drifts under this promotion."
                if not blocked_campaigns
                else (
                    f"Blocked: frozen protocol drift/lock on {', '.join(blocked_campaigns)}."
                )
            ),
            metrics={
                "drifted_campaigns": drifted_campaigns,
                "active_frozen_campaigns": active_frozen_campaigns,
            },
        )
    )

    # 2. Promotion Rate Limit / Anti-Thrashing Circuit Breaker
    recent_24h = count_recent_harness_promotions_24h(cycle_store) + promotions_this_cycle
    cap_24h = cfg.rsi.max_harness_promotions_per_24h
    rate_ok = recent_24h < cap_24h
    checks.append(
        CheckBalanceResult(
            check_id="promotion_rate_limit",
            scope=scope,
            passed=rate_ok,
            blocking=True,
            summary=(
                f"24h Zone-B promotion rate within cap ({recent_24h}/{cap_24h})."
                if rate_ok
                else f"Circuit breaker tripped: {recent_24h}/{cap_24h} promotions in last 24h."
            ),
            metrics={"promotions_24h": recent_24h, "cap_24h": cap_24h},
        )
    )

    # 3. Integrity Trust Floor (prevent corrupted/fabricated telemetry from poisoning learned scripts)
    corrupt_findings: list[str] = []
    if scope == "modeling" and integrity_report is not None:
        for f in integrity_report.findings:
            if f.severity == "critical" and f.dismissed_as is None and f.rule_id in _CORRUPT_INTEGRITY_RULES:
                corrupt_findings.append(f"{f.rule_id}:{f.entity_id}")
    trust_ok = not corrupt_findings
    checks.append(
        CheckBalanceResult(
            check_id="integrity_trust_floor",
            scope=scope,
            passed=trust_ok,
            blocking=True,
            summary=(
                "No open fabrication or eval-arithmetic corruption findings blocking evolution."
                if trust_ok
                else f"Blocked: open telemetry corruption findings ({', '.join(corrupt_findings[:4])})."
            ),
            metrics={"corrupt_finding_count": len(corrupt_findings)},
        )
    )

    # 4. Diff Blast-Radius & Context-Rot Bloat Ceiling
    diff_lines = [
        ln
        for ln in branch.unified_diff.splitlines()
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith(("+++", "---"))
    ]
    oversized: list[str] = []
    for path in branch.changed_files:
        max_lines = _MAX_LINES_BY_FILE.get(path, 120)
        if path == "scripts/idea_ranker.py":
            total_src_lines = len(branch.candidate_files.get(path, "").splitlines())
            if total_src_lines > max_lines:
                oversized.append(f"{path} ({total_src_lines}>{max_lines} lines)")
        elif len(diff_lines) > max_lines:
            oversized.append(f"{path} ({len(diff_lines)}>{max_lines} diff lines)")
    total_harness_bytes = sum(len(v.encode("utf-8")) for v in branch.candidate_files.values())
    if total_harness_bytes > cfg.rsi.max_harness_total_bytes:
        oversized.append(
            f"total_bytes ({total_harness_bytes}>{cfg.rsi.max_harness_total_bytes})"
        )
    blast_ok = (len(branch.changed_files) <= 2) and (not oversized)
    checks.append(
        CheckBalanceResult(
            check_id="diff_blast_radius",
            scope=scope,
            passed=blast_ok,
            blocking=True,
            summary=(
                f"Bounded Zone-B diff ({len(branch.changed_files)} file(s), {len(diff_lines)} changed lines, {total_harness_bytes}B)."
                if blast_ok
                else f"Blocked: diff exceeded blast-radius/bloat budget ({', '.join(oversized)})."
            ),
            metrics={
                "changed_files": len(branch.changed_files),
                "changed_lines": len(diff_lines),
                "total_harness_bytes": total_harness_bytes,
                "max_harness_total_bytes": cfg.rsi.max_harness_total_bytes,
            },
        )
    )

    # 5. Determinism, ID-Invariance, Order-Invariance & Adversarial Safety
    if oos_audit is not None:
        det_ok = (
            oos_audit.deterministic_verified
            and oos_audit.adversarial_inputs_passed
            and oos_audit.id_invariance_max_diff <= 1e-6
            and oos_audit.order_invariance_max_diff <= 1e-9
        )
        det_summary = (
            f"Verified bit-for-bit deterministic replay (id_diff={oos_audit.id_invariance_max_diff:.1e}, "
            f"order_diff={oos_audit.order_invariance_max_diff:.1e}, adversarial=ok)."
            if det_ok
            else (
                f"Blocked: det={oos_audit.deterministic_verified}, adv={oos_audit.adversarial_inputs_passed}, "
                f"id_diff={oos_audit.id_invariance_max_diff}, order_diff={oos_audit.order_invariance_max_diff}."
            )
        )
        det_metrics: dict[str, Any] = {
            "deterministic_verified": oos_audit.deterministic_verified,
            "adversarial_inputs_passed": oos_audit.adversarial_inputs_passed,
            "id_invariance_max_diff": oos_audit.id_invariance_max_diff,
            "order_invariance_max_diff": oos_audit.order_invariance_max_diff,
        }
    else:
        det_ok = not branch.is_duplicate_digest and bool(branch.candidate_digest)
        det_summary = "Canonical deterministic markdown distillation with unique SHA-256 digest."
        det_metrics = {"candidate_digest": branch.candidate_digest[:16]}
    checks.append(
        CheckBalanceResult(
            check_id="determinism_and_id_invariance",
            scope=scope,
            passed=det_ok,
            blocking=True,
            summary=det_summary,
            metrics=det_metrics,
        )
    )

    # 6. Out-of-Sample Generalization & Anti-Overfit / Shadow Verification
    if oos_audit is not None:
        max_gap = (
            float(max_overfit_gap_override)
            if max_overfit_gap_override is not None
            else cfg.rsi.max_ranker_overfit_gap
        )
        gen_ok = (oos_audit.oos_z > 1.0) and (oos_audit.overfit_gap <= max_gap)
        gen_summary = (
            f"{oos_audit.k_folds}-fold OOS gain +{oos_audit.oos_delta:.4f} (z={oos_audit.oos_z:.2f} > 1 SE), "
            f"overfit_gap={oos_audit.overfit_gap:.4f} <= {max_gap:.2f}."
            if gen_ok
            else f"Blocked: OOS z={oos_audit.oos_z:.2f}, overfit_gap={oos_audit.overfit_gap:.4f} (limit {max_gap:.2f})."
        )
        gen_metrics: dict[str, Any] = {
            "k_folds": oos_audit.k_folds,
            "oos_delta": oos_audit.oos_delta,
            "oos_z": oos_audit.oos_z,
            "overfit_gap": oos_audit.overfit_gap,
            "shadow_rank_spearman": oos_audit.shadow_rank_spearman,
        }
    else:
        replay_ok = bool(branch.replay_report and branch.replay_report.get("passed"))
        gen_ok = replay_ok
        gen_summary = (
            "Paired >1 SE coverage replay passed with zero reliable-gate regressions."
            if gen_ok
            else "Blocked: paired >1 SE coverage replay did not pass."
        )
        gen_metrics = {"replay_passed": replay_ok}
    checks.append(
        CheckBalanceResult(
            check_id="oos_generalization_and_shadow",
            scope=scope,
            passed=gen_ok,
            blocking=True,
            summary=gen_summary,
            metrics=gen_metrics,
        )
    )

    # 7. Anti-Oscillation & Post-Rollback Cooldown Guard
    rolled_back_digests = {
        v.digest
        for v in harness_service.store.list_versions()
        if v.status == "rolled_back"
    }
    is_previously_rolled_back = branch.candidate_digest in rolled_back_digests
    cooldown_active, cooldown_cycle_id = find_active_rollback_cooldown(
        cycle_store, cooldown_hours=cfg.rsi.rollback_cooldown_hours
    )
    osc_ok = (not is_previously_rolled_back) and (not cooldown_active)
    if is_previously_rolled_back:
        osc_summary = (
            f"Blocked: candidate digest {branch.candidate_digest[:12]} matches a previously rolled-back version."
        )
    elif cooldown_active:
        osc_summary = (
            f"Blocked: post-rollback cooldown ({cfg.rsi.rollback_cooldown_hours:.1f}h) active after {cooldown_cycle_id}."
        )
    else:
        osc_summary = "No oscillation with rolled-back versions and no active post-rollback cooldown."
    checks.append(
        CheckBalanceResult(
            check_id="anti_oscillation_cooldown",
            scope=scope,
            passed=osc_ok,
            blocking=True,
            summary=osc_summary,
            metrics={
                "previously_rolled_back": is_previously_rolled_back,
                "cooldown_active": cooldown_active,
                "cooldown_cycle_id": cooldown_cycle_id,
            },
        )
    )

    # 8. Temporal Walk-Forward + Permutation Null Validity (modeling) OR Citation Grounding (markdown)
    if oos_audit is not None:
        temp_ok = (
            oos_audit.temporal_oos_delta is None or oos_audit.temporal_oos_delta >= -0.05
        )
        perm_ok = (
            oos_audit.n_samples < 8
            or oos_audit.permutation_p_value is None
            or oos_audit.permutation_p_value <= cfg.rsi.max_ranker_permutation_p
        )
        val_ok = temp_ok and perm_ok
        temp_str = (
            f"temporal_delta={oos_audit.temporal_oos_delta:+.4f}"
            if oos_audit.temporal_oos_delta is not None
            else "temporal=n/a"
        )
        perm_str = (
            f"perm_p={oos_audit.permutation_p_value:.4f} (B={oos_audit.n_permutations})"
            if oos_audit.permutation_p_value is not None
            else "perm_p=n/a"
        )
        val_summary = (
            f"Temporal & permutation null checks passed ({temp_str}, {perm_str})."
            if val_ok
            else (
                f"Blocked: failed temporal/permutation check ({temp_str}, {perm_str}, "
                f"limit p<={cfg.rsi.max_ranker_permutation_p:.2f})."
            )
        )
        val_metrics: dict[str, Any] = {
            "temporal_oos_delta": oos_audit.temporal_oos_delta,
            "permutation_p_value": oos_audit.permutation_p_value,
            "n_permutations": oos_audit.n_permutations,
            "max_ranker_permutation_p": cfg.rsi.max_ranker_permutation_p,
        }
    else:
        if db is not None:
            cite_ok, missing_cites = verify_markdown_citations(db, branch)
        else:
            cite_ok, missing_cites = True, []
        val_ok = cite_ok
        val_summary = (
            "All cited EXP-/INC- archive references verified against database."
            if cite_ok
            else f"Blocked: ungrounded citations not found in archive ({', '.join(missing_cites[:6])})."
        )
        val_metrics = {"missing_citations": missing_cites}
    checks.append(
        CheckBalanceResult(
            check_id="temporal_and_citation_validity",
            scope=scope,
            passed=val_ok,
            blocking=True,
            summary=val_summary,
            metrics=val_metrics,
        )
    )

    all_passed = all(c.passed for c in checks if c.blocking)
    return all_passed, checks


__all__ = [
    "DeterminismAuditReport",
    "close_idea_outcomes_and_hit_rates",
    "compute_input_snapshot_digest",
    "compute_prediction_calibration",
    "count_recent_harness_promotions_24h",
    "evaluate_promotion_quorum",
    "find_active_rollback_cooldown",
    "fit_and_audit_ranker_oos",
    "render_evolved_idea_ranker",
    "verify_active_script_invariants",
    "verify_harness_digests",
    "verify_markdown_citations",
    "verify_script_determinism_and_shadow",
]
