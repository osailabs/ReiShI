"""Closed-loop Recursive Feedback & Self-Evolution Engine (`RecursiveFeedbackEngine`).

Closes all core research feedback loops autonomously and deterministically (with optional
LLM provider enhancement when configured):

1. Live Zone-B Harness Execution & Context Injection:
   - Executes the active Zone-B `scripts/idea_ranker.py` inside live idea ranking
   - Exposes active Zone-B `prompts/`, `memory.md`, and `guardrails.md` to agents & MCP
2. Post-Run Closure & CPT Compute Multiplier Discovery:
   - Backfills adversarial Skeptic audits on completed runs missing an `AgentReview`
   - Computes intra-checkpoint Stage-FLOPs iso-loss compute multipliers (`CptLineageGain`)
     for continued-pretrain siblings sharing a canonical `base_checkpoint_id`
3. Outcome-to-Hypothesis Feedback Synthesis:
   - Spawns prior-art-gated follow-up ideas from CPT & from-scratch winners (horizon
     extension / ablation), failed runs & recurring incidents (mitigation), and saturated
     threads (axis pivots)
   - Derives adaptive literature queries targeted at live bottlenecks & active winners
4. Cross-Session Memory & Guardrail Distillation:
   - Distills verified wins, CPT multipliers, refutations, and resolved/recurring incidents
     into Zone-B `memory.md` and `guardrails.md` through the full Guard + `>1 SE` paired
     evidence-coverage replay gate
5. Automated Zone-B `scripts/idea_ranker.py` Self-Evolution:
   - Fits regularized feature-only weights on real historical archive outcomes, verifies
     zero ID-memorization via Static Guard + Shuffled-Target Audit + paired `>1 SE`
     concordance replay, and auto-promotes `h0 -> k1 -> k2...`
6. Bidirectional Integrity Calibration, Incident Rule Mining & Rollback Watchdog:
   - Auto-calibrates integrity rules from terminal outcomes (never relaxes hard physics)
   - Mines recurring resolved incidents with valid Run metrics into `CustomIntegrityRule`s
   - Watches post-promotion Zone-B credit accuracy and auto-rolls back regressed versions
"""

from __future__ import annotations

import contextlib
import math
import re
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    HardwareValidityFlag,
    RunStatus,
    StorageMode,
    Verdict,
)
from reishi.connectors.auto_ingest import UniversalAutoIngester
from reishi.connectors.literature_feed import ExternalLiteratureIngester, LiteratureItem
from reishi.connectors.model_providers import ModelProviderRouter
from reishi.orchestrator.harness_evolution import (
    GateMetricObservation,
    HarnessEvolutionService,
    _build_archive_ranking_samples,
)
from reishi.orchestrator.harness_guard import load_sandboxed_harness_script
from reishi.orchestrator.headroom import compute_headroom_attribution
from reishi.orchestrator.integrity import ArchiveIntegrityReport, IntegrityAuditor
from reishi.orchestrator.integrity_learner import (
    HARD_PHYSICS_RULES,
    CustomIntegrityRule,
    CustomRuleOperator,
)
from reishi.orchestrator.multi_agent import (
    MultiAgentOrchestrator,
    ingest_literature_batch_to_archive,
)
from reishi.orchestrator.recursion_guards import (
    DeterminismAuditReport,
    close_idea_outcomes_and_hit_rates,
    compute_input_snapshot_digest,
    compute_prediction_calibration,
    count_recent_harness_promotions_24h,
    evaluate_promotion_quorum,
    find_active_rollback_cooldown,
    fit_and_audit_ranker_oos,
    verify_active_script_invariants,
    verify_harness_digests,
)
from reishi.orchestrator.surrogate import ArchiveSurrogatePrior, compute_thread_saturation
from reishi.storage.archive_repo import (
    ArchiveRepository,
    IdeaCreate,
    JournalEntryCreate,
    PriorArtQuery,
)
from reishi.storage.artifacts import ArtifactStore, create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import (
    ChangeManifest,
    GateExpectation,
    ZoneBHarnessStore,
    compute_harness_digest,
)
from reishi.storage.lineage import assess_run_lineage
from reishi.storage.models import (
    AgentReview,
    Experiment,
    IdeaInbox,
    Incident,
    Run,
)
from reishi.storage.recursion_store import (
    CheckBalanceResult,
    CptLineageGain,
    IdeaSourceHitRate,
    LedgerIntegrityReport,
    OosRankerAudit,
    PredictionCalibrationSummary,
    RecursionCycleRecord,
    RecursionCycleStore,
    RecursionPromotionMode,
    RecursionStageOutcome,
    RecursionTrigger,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_DISTILLED_START = "<!-- reishi:auto-distilled:start -->"
_DISTILLED_END = "<!-- reishi:auto-distilled:end -->"
_GUARDRAILS_START = "<!-- reishi:auto-guardrails:start -->"
_GUARDRAILS_END = "<!-- reishi:auto-guardrails:end -->"
_VALID_RUN_RULE_FIELDS: frozenset[str] = frozenset(
    {
        "final_uncheatable_bpb",
        "final_monorepo_eval_log_ppl",
        "final_monorepo_pretrain_log_ppl",
        "m_flop",
        "m_wallclock",
        "m_dollar",
        "wallclock_gpu_hours",
        "direct_flops",
        "all_in_flops",
        "realized_tokens",
        "target_tokens",
        "hardware_validity_flag",
    }
)
_INVERSE_SYMPTOM_OP: dict[str, CustomRuleOperator] = {
    "gt": "lte",
    "gte": "lt",
    "lt": "gte",
    "lte": "gt",
    "eq": "ne",
}
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "run",
        "exp",
        "test",
        "base",
        "fast",
        "wave",
        "wave2",
        "10m",
        "50m",
        "100m",
        "model",
        "train",
        "pretrain",
        "experiment",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecursionCycleOptions(_StrictModel):
    """Granular flags controlling a single closed-loop recursion cycle."""

    trigger: RecursionTrigger = "manual_api"
    dry_run: bool = False
    promotion_mode: RecursionPromotionMode | None = None
    skip_if_unchanged: bool = False
    auto_ingest: bool = True
    close_runs: bool = True
    synthesize_ideas: bool = True
    distill_memory: bool = True
    distill_guardrails: bool = True
    evolve_ranker: bool = True
    calibrate_integrity: bool = True
    rerank_inbox: bool = True
    sync_literature: bool = False
    rollback_watchdog: bool = True
    max_skeptic_backfill: int | None = Field(default=None, ge=1, le=100)
    max_ideas_to_spawn: int | None = Field(default=None, ge=0, le=50)
    k_folds: int = Field(default=5, ge=2, le=10)
    max_overfit_gap: float | None = Field(default=None, ge=0.0, le=1.0)


class ActiveHarnessGuidance(_StrictModel):
    """Compact active Zone-B harness snapshot injected into agents & MCP context."""

    version_id: str
    digest: str
    scope: str
    system_prompt_excerpt: str = ""
    distilled_memory: list[str] = Field(default_factory=list)
    guardrails: list[str] = Field(default_factory=list)
    has_idea_ranker: bool = False


class RecursionSchedulerStatus(_StrictModel):
    """Live state of the optional in-process background recursion loop."""

    running: bool = False
    interval_sec: float = Field(default=300.0, ge=5.0)
    cycles_completed: int = Field(default=0, ge=0)
    last_started_at: str | None = None
    last_completed_at: str | None = None
    last_cycle_id: str | None = None
    last_error: str | None = None
    options: RecursionCycleOptions = Field(default_factory=RecursionCycleOptions)


class RecursionStatusSnapshot(_StrictModel):
    """Decision-ready status across all closed feedback loops, determinism & governance."""

    as_of: str
    input_snapshot_digest: str = ""
    active_harness: ActiveHarnessGuidance
    bottleneck: dict[str, Any]
    scheduler: RecursionSchedulerStatus
    pending_signals: dict[str, Any]
    governance: dict[str, Any] = Field(default_factory=dict)
    prediction_calibration: PredictionCalibrationSummary | None = None
    idea_source_hit_rates: list[IdeaSourceHitRate] = Field(default_factory=list)
    cpt_lineage_gains: list[CptLineageGain] = Field(default_factory=list)
    dynamic_literature_queries: list[str] = Field(default_factory=list)
    recent_cycles: list[RecursionCycleRecord] = Field(default_factory=list)


def _extract_bullets(markdown: str, *, max_items: int = 8) -> list[str]:
    bullets: list[str] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if line.startswith(("- ", "* ")):
            text = line[2:].strip()
            if text:
                bullets.append(text[:240])
        elif re.match(r"^\d+\.\s+", line):
            text = re.sub(r"^\d+\.\s+", "", line).strip()
            if text:
                bullets.append(text[:240])
        if len(bullets) >= max_items:
            break
    return bullets


def load_active_harness_guidance(
    harness_store: ZoneBHarnessStore,
    *,
    max_memory_bullets: int = 10,
    max_guardrail_bullets: int = 8,
) -> ActiveHarnessGuidance:
    """Read the active Zone-B harness version into a compact, agent-ready guidance object."""
    active = harness_store.get_active_version()
    sys_prompt = active.files.get("prompts/system_prompt.md", "").strip()
    memory_md = active.files.get("memory.md", "")
    guardrails_md = active.files.get("guardrails.md", "")
    return ActiveHarnessGuidance(
        version_id=active.version_id,
        digest=active.digest,
        scope=active.scope,
        system_prompt_excerpt=sys_prompt[:1200],
        distilled_memory=_extract_bullets(memory_md, max_items=max_memory_bullets),
        guardrails=_extract_bullets(guardrails_md, max_items=max_guardrail_bullets),
        has_idea_ranker="scripts/idea_ranker.py" in active.files,
    )


def score_ideas_with_active_harness(
    harness_store: ZoneBHarnessStore,
    items: Sequence[Mapping[str, Any]],
    context: Mapping[str, Any] | None = None,
) -> tuple[list[float] | None, str]:
    """Execute the active Zone-B `scripts/idea_ranker.py` inside the AST-checked sandbox."""
    active = harness_store.get_active_version()
    script_src = active.files.get("scripts/idea_ranker.py")
    if not script_src or not items:
        return None, active.version_id
    try:
        ns = load_sandboxed_harness_script("scripts/idea_ranker.py", script_src)
        score_fn = ns.get("score_candidates")
        if not callable(score_fn):
            return None, active.version_id
        raw_scores = score_fn([dict(item) for item in items], dict(context or {}))
        if not isinstance(raw_scores, (list, tuple)) or len(raw_scores) != len(items):
            return None, active.version_id
        parsed = [float(v) for v in raw_scores]
        if not all(math.isfinite(v) for v in parsed):
            return None, active.version_id
        return parsed, active.version_id
    except Exception:
        return None, active.version_id


def _interpolate_cross_x(points: Sequence[tuple[float, float]], target_bpb: float) -> float | None:
    """Log-linear interpolation of Stage FLOPs X where a sorted `(x, bpb)` curve crosses `target_bpb`."""
    valid = sorted(
        [(x, y) for x, y in points if math.isfinite(x) and x > 0.0 and math.isfinite(y) and y > 0.0],
        key=lambda item: item[0],
    )
    if not valid:
        return None
    for idx, (x1, y1) in enumerate(valid):
        if abs(target_bpb - y1) <= 1e-12:
            return x1
        if idx == len(valid) - 1:
            break
        x2, y2 = valid[idx + 1]
        lo = min(y1, y2)
        hi = max(y1, y2)
        if lo < target_bpb < hi and abs(y2 - y1) > 1e-12:
            t = (target_bpb - y1) / (y2 - y1)
            log_x = math.log10(x1) + t * (math.log10(x2) - math.log10(x1))
            return float(10.0**log_x)
    return None


def detect_cpt_checkpoint_gains(
    db: DatabaseManager,
    telemetry_reader: DuckDBTelemetryReader,
) -> list[CptLineageGain]:
    """Compute Stage-FLOPs iso-loss compute multipliers across CPT runs sharing a base checkpoint."""
    with db.session() as sess:
        runs = list(sess.execute(sa.select(Run)).scalars())
        exps = list(sess.execute(sa.select(Experiment)).scalars())
    if not runs:
        return []

    runs_by_id = {r.run_id: r for r in runs}
    exps_by_id = {e.experiment_id: e for e in exps}
    lineage_by_run = {
        r.run_id: assess_run_lineage(r, exps_by_id.get(r.experiment_id), runs_by_id)
        for r in runs
    }

    cpt_runs = {
        rid: lin
        for rid, lin in lineage_by_run.items()
        if lin.is_continued_pretrain and lin.base_checkpoint_id
    }
    if not cpt_runs:
        return []

    q = telemetry_reader.query_metrics_sql(
        "SELECT run_id, eval_suite_id, domain, step, direct_flops, bpb "
        "FROM v_frontier_bpb_vs_flops "
        "WHERE bpb IS NOT NULL AND (domain = 'overall' OR domain IS NULL OR domain = '') "
        "ORDER BY run_id ASC, step ASC",
        limit=10_000,
        max_bytes=2 * 1024 * 1024,
    )
    if not q.rows:
        return []

    # Group by (base_checkpoint_id, eval_suite_id) -> run_id -> points / step0
    grouped_pts: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = {}
    step0_by_key: dict[tuple[str, str], float] = {}
    for row in q.rows:
        rid = str(row[0] or "")
        suite_id = str(row[1] or "")
        step = int(row[3] or 0)
        direct_flops = float(row[4]) if row[4] is not None else 0.0
        bpb = float(row[5]) if row[5] is not None else float("nan")
        if rid not in cpt_runs or not suite_id or not math.isfinite(bpb) or bpb <= 0.0:
            continue
        ckpt_id = cpt_runs[rid].base_checkpoint_id
        if not ckpt_id:
            continue
        key = (ckpt_id, suite_id)
        if step == 0 or direct_flops <= 0.0:
            step0_by_key.setdefault(key, bpb)
            continue
        grouped_pts.setdefault(key, {}).setdefault(rid, []).append((direct_flops, bpb))

    gains: list[CptLineageGain] = []
    for (ckpt_id, suite_id), per_run in sorted(grouped_pts.items()):
        if len(per_run) < 2:
            continue

        # Sort runs chronologically so the earliest run on this checkpoint serves as baseline
        def _sort_key(item: tuple[str, list[tuple[float, float]]]) -> tuple[str, str]:
            r_obj = runs_by_id.get(item[0])
            ts = (
                r_obj.started_at.isoformat()
                if r_obj is not None and r_obj.started_at is not None
                else (
                    r_obj.created_at.isoformat()
                    if r_obj is not None and r_obj.created_at is not None
                    else ""
                )
            )
            return (ts, item[0])

        ordered = sorted(per_run.items(), key=_sort_key)
        # Winner = lowest achieved BPB; baseline = earliest non-winner run
        best_by_run = {
            rid: min(pts, key=lambda p: p[1]) for rid, pts in ordered if pts
        }
        if len(best_by_run) < 2:
            continue
        winning_rid = min(best_by_run.keys(), key=lambda r: (best_by_run[r][1], best_by_run[r][0]))
        baseline_candidates = [rid for rid, _ in ordered if rid != winning_rid]
        if not baseline_candidates:
            continue
        baseline_rid = baseline_candidates[0]

        _win_best_x, win_best_bpb = best_by_run[winning_rid]
        _base_best_x, base_best_bpb = best_by_run[baseline_rid]

        # Canonical iso-loss target: baseline's best BPB when winner crosses it or already beats it
        # at its earliest evaluated stage checkpoint (conservative upper bound on winner Stage FLOPs).
        win_pts = sorted(per_run[winning_rid], key=lambda p: p[0])
        win_max_bpb = max(p[1] for p in win_pts)
        win_x: float | None
        if win_best_bpb <= base_best_bpb <= win_max_bpb:
            target_bpb = base_best_bpb
            win_x = _interpolate_cross_x(win_pts, target_bpb)
        elif win_max_bpb < base_best_bpb:
            # Winner already beat baseline's best BPB on its very first positive-FLOP eval step.
            # Using the earliest eval step's Stage FLOPs gives a conservative lower bound on M_FLOP.
            target_bpb = base_best_bpb
            win_x = win_pts[0][0]
        else:
            overlap_lo = max(win_best_bpb, base_best_bpb)
            overlap_hi = min(win_max_bpb, max(p[1] for p in per_run[baseline_rid]))
            if overlap_lo > overlap_hi:
                continue
            target_bpb = overlap_lo
            win_x = _interpolate_cross_x(win_pts, target_bpb)

        base_x = _interpolate_cross_x(per_run[baseline_rid], target_bpb)
        if win_x is None or base_x is None or win_x <= 0.0 or base_x <= 0.0:
            continue

        stage_m = base_x / win_x
        if not math.isfinite(stage_m) or stage_m <= 0.0:
            continue

        step0_bpb = step0_by_key.get((ckpt_id, suite_id))
        delta_step0 = round(win_best_bpb - step0_bpb, 6) if step0_bpb is not None else None
        gains.append(
            CptLineageGain(
                base_checkpoint_id=ckpt_id,
                eval_suite_id=suite_id,
                baseline_run_id=baseline_rid,
                winning_run_id=winning_rid,
                stage_m_flop=round(stage_m, 4),
                best_bpb=round(win_best_bpb, 6),
                baseline_best_bpb=round(base_best_bpb, 6),
                step0_bpb=round(step0_bpb, 6) if step0_bpb is not None else None,
                delta_from_step0_bpb=delta_step0,
                winning_stage_flops_at_target=win_x,
                baseline_stage_flops_at_target=base_x,
                run_count=len(per_run),
            )
        )

    gains.sort(key=lambda g: g.stage_m_flop, reverse=True)
    return gains


def derive_dynamic_literature_queries(
    db: DatabaseManager,
    telemetry_reader: DuckDBTelemetryReader | None = None,
    *,
    max_queries: int = 3,
) -> list[str]:
    """Derive targeted arXiv search queries from live bottlenecks, saturation & recent wins."""
    queries: list[str] = []

    if telemetry_reader is not None:
        with contextlib.suppress(Exception):
            headroom = compute_headroom_attribution(telemetry_reader)
            if headroom.data_sufficient and headroom.ranked_opportunities:
                top_arena = headroom.ranked_opportunities[0]
                arena_terms = {
                    "systems_kernels": "(flash attention OR triton kernel OR fp8 gemm)",
                    "precision_stability": "(fp8 pretraining OR quantization stability OR z-loss)",
                    "optimization": "(muon optimizer OR weight decay OR learning rate schedule)",
                    "weight_space": "(weight averaging OR SWA OR spectral norm pretraining)",
                    "data": "(data mixing laws OR curriculum pretraining OR synthetic data)",
                    "architecture_attention": "(sparse attention OR grouped query OR transformer scaling)",
                }
                term = arena_terms.get(top_arena)
                if term:
                    queries.append(f"cat:cs.LG AND {term}")

    with contextlib.suppress(Exception):
        sat = compute_thread_saturation(db)
        if sat.recommended_pivot_axes:
            pivot = sat.recommended_pivot_axes[0]
            pivot_map = {
                "optimizer_schedule": "(muon OR shampoo OR soap optimizer LLM pretraining)",
                "architecture": "(transformer architecture compute multiplier scaling laws)",
                "corpus": "(pretraining data mixture optimization scaling)",
                "precision_stability": "(fp8 OR mxfp8 OR fp4 pretraining stability)",
                "kernels": "(gpu kernel fusion LLM training throughput)",
                "weight_space": "(model merging OR weight averaging pretraining)",
            }
            if pivot in pivot_map:
                queries.append(f"cat:cs.LG AND {pivot_map[pivot]}")

    with db.session() as sess:
        recent_exps = list(
            sess.execute(
                sa.select(Experiment).order_by(Experiment.created_at.desc()).limit(10)
            ).scalars()
        )
    canonical_hint_map: tuple[tuple[str, str], ...] = (
        ("normuon", "muon"),
        ("muon", "muon"),
        ("swa", "weight averaging"),
        ("cwd", "cautious weight decay"),
        ("prun", "pruning"),
        ("fp8", "fp8"),
        ("wsd", "warmup stable decay"),
        ("rope", "rotary position embedding"),
        ("mla", "latent attention"),
        ("moe", "mixture of experts"),
        ("mtp", "multi token prediction"),
        ("soap", "soap optimizer"),
        ("distill", "distillation"),
        ("quant", "quantization"),
        ("flash", "flash attention"),
        ("engram", "memory augmented transformer"),
        ("iclm", "in-context language modeling"),
    )
    keywords: list[str] = []
    seen_kw: set[str] = set()
    for exp in recent_exps:
        text_low = f"{exp.title} {exp.minimal_diff_summary}".lower()
        for hint, canonical_term in canonical_hint_map:
            if hint in text_low and canonical_term not in seen_kw:
                seen_kw.add(canonical_term)
                keywords.append(
                    f'"{canonical_term}"' if " " in canonical_term else canonical_term
                )
            if len(keywords) >= 4:
                break
        if len(keywords) >= 4:
            break

    if keywords:
        joined = " OR ".join(keywords[:3])
        queries.append(f"cat:cs.LG AND ({joined}) AND pretraining")

    if not queries:
        queries.append("cat:cs.LG AND (pretraining OR optimizer OR scaling laws)")

    deduped: list[str] = []
    for q in queries:
        if q not in deduped:
            deduped.append(q)
        if len(deduped) >= max_queries:
            break
    return deduped


def _replace_delimited_block(
    existing_md: str,
    start_marker: str,
    end_marker: str,
    heading: str,
    new_bullets: Sequence[str],
) -> str:
    block_lines = [
        start_marker,
        heading,
        *[f"- {b}" for b in new_bullets],
        end_marker,
    ]
    block = "\n".join(block_lines)
    if start_marker in existing_md and end_marker in existing_md:
        pattern = re.compile(re.escape(start_marker) + r"[\s\S]*?" + re.escape(end_marker))
        return pattern.sub(block, existing_md, count=1).rstrip() + "\n"
    base = existing_md.rstrip()
    return f"{base}\n\n{block}\n"


def _replace_distilled_block(existing_md: str, new_bullets: Sequence[str]) -> str:
    return _replace_delimited_block(
        existing_md,
        _DISTILLED_START,
        _DISTILLED_END,
        "## Auto-Distilled Empirical Lessons (Closed-Loop Feedback)",
        new_bullets,
    )


def _replace_guardrails_block(existing_md: str, new_bullets: Sequence[str]) -> str:
    return _replace_delimited_block(
        existing_md,
        _GUARDRAILS_START,
        _GUARDRAILS_END,
        "## Auto-Hardened Integrity & Incident Guardrails (Closed-Loop Feedback)",
        new_bullets,
    )


class RecursiveFeedbackEngine:
    """Executes closed-loop self-improvement, feedback distillation, and automation cycles."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        *,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        base_dir: Path | None = None,
        artifact_store: ArtifactStore | None = None,
        harness_store: ZoneBHarnessStore | None = None,
        cycle_store: RecursionCycleStore | None = None,
        integrity_auditor: IntegrityAuditor | None = None,
        router: ModelProviderRouter | None = None,
        literature_ingester: ExternalLiteratureIngester | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._base_dir = base_dir
        self._telemetry = (
            telemetry_reader
            if telemetry_reader is not None
            else DuckDBTelemetryReader.from_config(cfg, base_dir=base_dir)
        )
        self._artifact_store = (
            artifact_store
            if artifact_store is not None
            else create_artifact_store(cfg, base_dir=base_dir)
        )
        self._harness_store = (
            harness_store
            if harness_store is not None
            else ZoneBHarnessStore(cfg, base_dir=base_dir, artifact_store=self._artifact_store)
        )
        self._cycle_store = (
            cycle_store
            if cycle_store is not None
            else RecursionCycleStore(cfg, base_dir=base_dir, artifact_store=self._artifact_store)
        )
        self._integrity_auditor = integrity_auditor
        self._router = router
        self._literature_ingester = literature_ingester
        self._archive = ArchiveRepository(db)
        self._harness_service = HarnessEvolutionService(
            cfg,
            db,
            telemetry_reader=self._telemetry,
            base_dir=base_dir,
            harness_store=self._harness_store,
            artifact_store=self._artifact_store,
            integrity_auditor=integrity_auditor,
        )

    @property
    def cycle_store(self) -> RecursionCycleStore:
        return self._cycle_store

    @property
    def harness_store(self) -> ZoneBHarnessStore:
        return self._harness_store

    def _get_auditor(self) -> IntegrityAuditor:
        if self._integrity_auditor is None:
            self._integrity_auditor = IntegrityAuditor(
                self._db,
                telemetry_reader=self._telemetry,
                cfg=self._cfg,
                base_dir=self._base_dir,
                artifact_store=self._artifact_store,
            )
        return self._integrity_auditor

    def get_status(
        self,
        *,
        scheduler_status: RecursionSchedulerStatus | None = None,
        cycle_limit: int = 20,
    ) -> RecursionStatusSnapshot:
        """Compute live status across all closed feedback loops & governance checks (zero fake metrics)."""
        self._telemetry.refresh()
        active_guidance = load_active_harness_guidance(self._harness_store)
        bottleneck = self._harness_service.diagnose_bottleneck()
        cpt_gains = detect_cpt_checkpoint_gains(self._db, self._telemetry)
        dyn_queries = derive_dynamic_literature_queries(self._db, self._telemetry)
        snapshot_digest = compute_input_snapshot_digest(self._db, self._harness_store)
        pred_cal = compute_prediction_calibration(self._db)
        _, hit_rates = close_idea_outcomes_and_hit_rates(self._db, dry_run=True)

        with self._db.session() as sess:
            completed_run_ids = set(
                sess.execute(
                    sa.select(Run.run_id).where(Run.status == RunStatus.COMPLETED.value)
                ).scalars()
            )
            reviewed_run_ids = set(
                sess.execute(
                    sa.select(AgentReview.run_id).where(AgentReview.reviewer_role == "skeptic")
                ).scalars()
            )
            unaudited_completed = len(completed_run_ids - reviewed_run_ids)
            queued_ideas_count = int(
                sess.execute(
                    sa.select(sa.func.count())
                    .select_from(IdeaInbox)
                    .where(IdeaInbox.status == "queued")
                ).scalar_one()
            )
            open_incidents_count = int(
                sess.execute(
                    sa.select(sa.func.count())
                    .select_from(Incident)
                    .where(Incident.status.in_(("open", "investigating")))
                ).scalar_one()
            )
            decided_experiments = int(
                sess.execute(
                    sa.select(sa.func.count())
                    .select_from(Experiment)
                    .where(
                        Experiment.verdict.in_(
                            (Verdict.CONFIRMED.value, Verdict.REFUTED.value, Verdict.INVALID.value)
                        )
                    )
                ).scalar_one()
            )

        items, _ = _build_archive_ranking_samples(self._db)
        auditor = self._get_auditor()
        learned = auditor.get_learned_model()
        recent_cycles = self._cycle_store.list_recent(limit=cycle_limit)
        branches = self._harness_store.list_branches(limit=100)
        versions = self._harness_store.list_versions()
        protocols = self._harness_store.list_protocols()
        promos_24h = count_recent_harness_promotions_24h(self._cycle_store)
        ledger_integrity: LedgerIntegrityReport = self._cycle_store.verify_chain()
        cooldown_active, cooldown_cycle_id = find_active_rollback_cooldown(
            self._cycle_store, cooldown_hours=self._cfg.rsi.rollback_cooldown_hours
        )
        digests_ok, _ver_count, corrupted_vers = verify_harness_digests(self._harness_store)

        return RecursionStatusSnapshot(
            as_of=datetime.now(UTC).isoformat(),
            input_snapshot_digest=snapshot_digest,
            active_harness=active_guidance,
            bottleneck=bottleneck.model_dump(mode="json"),
            scheduler=scheduler_status or RecursionSchedulerStatus(
                interval_sec=self._cfg.rsi.auto_recursion_interval_sec
            ),
            pending_signals={
                "unaudited_completed_runs": unaudited_completed,
                "queued_ideas": queued_ideas_count,
                "open_incidents": open_incidents_count,
                "decided_experiments": decided_experiments,
                "ranker_training_samples": len(items),
                "cpt_lineage_pairs": len(cpt_gains),
                "distilled_memory_bullets": len(active_guidance.distilled_memory),
                "guardrail_bullets": len(active_guidance.guardrails),
                "harness_versions_count": len(versions),
                "harness_branches_count": len(branches),
                "integrity_feedback_count": len(learned.feedback_history),
                "custom_integrity_rules": len(learned.custom_rules),
            },
            governance={
                "default_promotion_mode": self._cfg.rsi.recursion_promotion_mode,
                "promotions_last_24h": promos_24h,
                "max_promotions_per_24h": self._cfg.rsi.max_harness_promotions_per_24h,
                "max_ranker_overfit_gap": self._cfg.rsi.max_ranker_overfit_gap,
                "max_ranker_permutation_p": self._cfg.rsi.max_ranker_permutation_p,
                "rollback_cooldown_hours": self._cfg.rsi.rollback_cooldown_hours,
                "rollback_cooldown_active": cooldown_active,
                "rollback_cooldown_cycle_id": cooldown_cycle_id,
                "max_harness_total_bytes": self._cfg.rsi.max_harness_total_bytes,
                "harness_digests_verified": digests_ok,
                "corrupted_harness_versions": corrupted_vers,
                "frozen_protocol_count": len(protocols),
                "frozen_campaigns": sorted(p.campaign_id for p in protocols),
                "ledger_integrity": ledger_integrity.model_dump(mode="json"),
            },
            prediction_calibration=pred_cal,
            idea_source_hit_rates=hit_rates,
            cpt_lineage_gains=cpt_gains,
            dynamic_literature_queries=dyn_queries,
            recent_cycles=recent_cycles,
        )

    def _stage_auto_ingest(self, dry_run: bool) -> tuple[int, RecursionStageOutcome]:
        if not self._cfg.auto_ingest.enabled:
            return 0, RecursionStageOutcome(
                stage="auto_ingest", status="skipped", summary="auto_ingest disabled in config."
            )
        has_local = bool(self._cfg.auto_ingest.watch_dirs)
        has_s3 = (
            self._cfg.profile.mode == StorageMode.REMOTE
            and self._cfg.artifact_store.remote_uri.strip().startswith("s3://")
        )
        if not (has_local or has_s3):
            return 0, RecursionStageOutcome(
                stage="auto_ingest",
                status="skipped",
                summary="No watch_dirs or S3 artifact store configured.",
            )
        ingester = UniversalAutoIngester(self._cfg, base_dir=self._base_dir, db=self._db)
        total_files = 0
        affected_runs: list[str] = []
        if has_local:
            rep = ingester.scan_configured_watch_dirs(dry_run=dry_run)
            total_files += rep.files_processed
            affected_runs.extend(rep.affected_run_ids)
        if has_s3:
            s3_rep = ingester.scan_s3_artifacts(dry_run=dry_run, sync_error_events=True)
            total_files += s3_rep.files_processed
            for rid in s3_rep.affected_run_ids:
                if rid not in affected_runs:
                    affected_runs.append(rid)
        if total_files > 0 and not dry_run:
            self._telemetry.refresh(force=True)
        return total_files, RecursionStageOutcome(
            stage="auto_ingest",
            status="ok",
            count=total_files,
            summary=(
                f"Ingested {total_files} new artifact file(s) across {len(affected_runs)} run(s)."
                if total_files > 0
                else "All watched local/S3 artifacts already ingested."
            ),
            details={"affected_run_ids": affected_runs[:10]},
        )

    def _stage_close_runs(
        self,
        *,
        dry_run: bool,
        max_backfill: int,
    ) -> tuple[int, list[CptLineageGain], RecursionStageOutcome]:
        cpt_gains = detect_cpt_checkpoint_gains(self._db, self._telemetry)
        audited_ids: list[str] = []

        if self._cfg.rsi.enable_post_run_skeptic_closure and self._db.role != DatabaseRole.MCP_READONLY:
            with self._db.session() as sess:
                reviewed_subq = sa.select(AgentReview.run_id).where(
                    AgentReview.reviewer_role == "skeptic"
                )
                missing_runs = list(
                    sess.execute(
                        sa.select(Run.run_id)
                        .where(
                            Run.status == RunStatus.COMPLETED.value,
                            Run.run_id.not_in(reviewed_subq),
                        )
                        .order_by(Run.ended_at.desc(), Run.created_at.desc(), Run.run_id.asc())
                        .limit(max_backfill)
                    ).scalars()
                )
            if missing_runs and not dry_run:
                orch = MultiAgentOrchestrator(
                    self._cfg,
                    self._db,
                    self._archive,
                    router=self._router,
                    harness_store=self._harness_store,
                )
                for rid in missing_runs:
                    with contextlib.suppress(Exception):
                        orch.run_adversarial_skeptic_audit(
                            rid,
                            telemetry_reader=self._telemetry,
                            use_llm_review=False,
                        )
                        audited_ids.append(rid)
            elif missing_runs and dry_run:
                audited_ids = list(missing_runs)

        summary_parts = [
            f"{'Would audit' if dry_run else 'Skeptic-audited'} {len(audited_ids)} completed run(s)",
            f"measured {len(cpt_gains)} CPT checkpoint lineage gain(s)",
        ]
        if cpt_gains:
            top = cpt_gains[0]
            summary_parts.append(
                f"top CPT: {top.winning_run_id} vs {top.baseline_run_id} = {top.stage_m_flop:.2f}x on {top.base_checkpoint_id}"
            )
        return len(audited_ids), cpt_gains, RecursionStageOutcome(
            stage="close_runs",
            status="ok",
            count=len(audited_ids) + len(cpt_gains),
            summary="; ".join(summary_parts) + ".",
            details={
                "audited_run_ids": audited_ids,
                "cpt_gains": [g.model_dump(mode="json") for g in cpt_gains[:5]],
            },
        )

    def _stage_synthesize_feedback_ideas(
        self,
        cpt_gains: Sequence[CptLineageGain],
        *,
        dry_run: bool,
        max_ideas: int,
        integrity_report: ArchiveIntegrityReport | None = None,
    ) -> tuple[int, int, RecursionStageOutcome]:
        if max_ideas <= 0 or self._db.role == DatabaseRole.MCP_READONLY:
            return 0, 0, RecursionStageOutcome(
                stage="synthesize_ideas",
                status="skipped",
                summary="Idea synthesis skipped (budget=0 or read-only role).",
            )

        with self._db.session() as sess:
            existing_titles = {
                str(t).strip().lower()
                for t in sess.execute(sa.select(IdeaInbox.title)).scalars()
                if t
            }
            open_incidents = list(
                sess.execute(
                    sa.select(Incident)
                    .where(Incident.status.in_(("open", "investigating")))
                    .order_by(
                        Incident.occurrence_count.desc(),
                        Incident.last_seen_at.desc(),
                        Incident.short_code.asc(),
                    )
                    .limit(6)
                ).scalars()
            )
            recent_wins = list(
                sess.execute(
                    sa.select(Experiment, Run)
                    .join(Run, Run.experiment_id == Experiment.experiment_id)
                    .where(
                        Run.status == RunStatus.COMPLETED.value,
                        Run.m_flop.is_not(None),
                        Run.m_flop >= 1.05,
                    )
                    .order_by(Run.m_flop.desc(), Run.created_at.desc(), Run.run_id.asc())
                    .limit(5)
                ).all()
            )
            recent_failures = list(
                sess.execute(
                    sa.select(Experiment, Run)
                    .join(Run, Run.experiment_id == Experiment.experiment_id)
                    .where(
                        Run.status.in_((RunStatus.FAILED.value, RunStatus.PRUNED.value)),
                        Run.exit_reason.is_not(None),
                    )
                    .order_by(Run.ended_at.desc(), Run.created_at.desc(), Run.run_id.asc())
                    .limit(4)
                ).all()
            )

        candidates: list[tuple[str, str, ExperimentAxis, int, dict[str, Any]]] = []

        # 1. Positive-signal CPT checkpoint follow-ups (horizon scaling + component ablation)
        for gain in cpt_gains[:2]:
            if gain.stage_m_flop >= 1.05:
                title_scale = (
                    f"Scale-horizon test of {gain.winning_run_id} on {gain.base_checkpoint_id} (2x-3x tokens)"
                )
                desc_scale = (
                    f"Feedback-loop follow-up: `{gain.winning_run_id}` achieved {gain.stage_m_flop:.2f}x "
                    f"Stage-FLOPs efficiency over `{gain.baseline_run_id}` on `{gain.base_checkpoint_id}` "
                    f"({gain.eval_suite_id}, best BPB={gain.best_bpb:.4f}). Extend token horizon 2x-3x to verify "
                    "whether the gain is a constant horizontal shift or an expanding scaling-exponent win."
                )
                candidates.append(
                    (
                        title_scale,
                        desc_scale,
                        ExperimentAxis.OPTIMIZER_SCHEDULE,
                        min(95, round(72 + 12 * math.log(max(1.01, gain.stage_m_flop)))),
                        {
                            "feedback_kind": "cpt_horizon_scale",
                            "base_checkpoint_id": gain.base_checkpoint_id,
                            "parent_run_id": gain.winning_run_id,
                            "observed_stage_m_flop": gain.stage_m_flop,
                        },
                    )
                )

                # If winning run combines multiple mechanisms (hyphenated recipe), propose clean ablation
                tokens = [
                    t
                    for t in re.split(r"[-_]+", gain.winning_run_id)
                    if t.lower() not in _STOPWORDS and not t.lower().startswith(("exp", "inkling")) and not t[0].isdigit()
                ]
                if len(tokens) >= 2:
                    combo_label = " + ".join(tokens[:4])
                    title_abl = f"Ablate {combo_label} individually on {gain.base_checkpoint_id}"
                    desc_abl = (
                        f"Feedback-loop ablation: `{gain.winning_run_id}` beat `{gain.baseline_run_id}` by "
                        f"{gain.stage_m_flop:.2f}x Stage FLOPs ({gain.best_bpb:.4f} vs {gain.baseline_best_bpb:.4f} BPB). "
                        f"Isolate each ingredient ({combo_label}) in matched single-variable arms to quantify "
                        "individual multipliers and stacking efficiency."
                    )
                    candidates.append(
                        (
                            title_abl,
                            desc_abl,
                            ExperimentAxis.OPTIMIZER_SCHEDULE,
                            82,
                            {
                                "feedback_kind": "cpt_component_ablation",
                                "base_checkpoint_id": gain.base_checkpoint_id,
                                "parent_run_id": gain.winning_run_id,
                                "ingredients": tokens[:4],
                            },
                        )
                    )

        # 2. Positive-signal from-scratch winner follow-ups
        for exp, run in recent_wins[:2]:
            ax = _safe_axis(exp.axis)
            m_val = float(run.m_flop or 1.0)
            title = f"Confirm scale transfer of {exp.short_code} ({m_val:.2f}x M_FLOP)"
            desc = (
                f"Feedback-loop follow-up: `{exp.short_code}` (`{run.run_id}`) reached M_FLOP={m_val:.2f}x "
                f"on axis `{exp.axis}`. Test scale transfer at next compute tier or compose with the "
                "leading orthogonal axis winner to verify multiplicative stacking."
            )
            candidates.append(
                (
                    title,
                    desc,
                    ax,
                    min(92, round(68 + 10 * math.log(max(1.01, m_val)))),
                    {
                        "feedback_kind": "winner_scale_transfer",
                        "parent_experiment_id": exp.experiment_id,
                        "parent_run_id": run.run_id,
                    },
                )
            )

        # 3. Negative-signal incident & failure remediation ideas
        for inc in open_incidents[:2]:
            ax = _incident_category_to_axis(inc.category)
            title = f"Remediate {inc.short_code}: {inc.title[:80]}"
            desc = (
                f"Incident feedback loop ({inc.severity}, occurrences={inc.occurrence_count}): "
                f"{inc.symptoms_summary}. Verify root-cause fix and add automated regression guard "
                f"before scaling next wave."
            )
            candidates.append(
                (
                    title,
                    desc,
                    ax,
                    88 if inc.severity in ("critical", "high") else 70,
                    {
                        "feedback_kind": "incident_remediation",
                        "incident_id": inc.incident_id,
                        "incident_short_code": inc.short_code,
                    },
                )
            )

        for exp, run in recent_failures[:1]:
            ax = _safe_axis(exp.axis)
            title = f"Guarded retry of {exp.short_code} after {run.exit_classification or run.status}"
            desc = (
                f"Failure feedback loop: `{run.run_id}` ended with `{run.exit_classification or run.status}` "
                f"({(run.exit_reason or '')[:180]}). Test isolated stabilization fix (LR/warmup/precision guard) "
                "on T1 proxy budget."
            )
            candidates.append(
                (
                    title,
                    desc,
                    ax,
                    66,
                    {
                        "feedback_kind": "failure_guarded_retry",
                        "parent_experiment_id": exp.experiment_id,
                        "failed_run_id": run.run_id,
                    },
                )
            )

        # 4. Saturated thread pivot idea
        with contextlib.suppress(Exception):
            sat = compute_thread_saturation(self._db)
            saturated = [t for t in sat.saturated_threads if t.should_pivot]
            if saturated and sat.recommended_pivot_axes:
                top_sat = saturated[0]
                pivot_ax = _safe_axis(sat.recommended_pivot_axes[0])
                title = f"Pivot from saturated {top_sat.axis} thread into {pivot_ax.value}"
                desc = (
                    f"Saturation feedback loop: thread `{top_sat.title}` ({top_sat.axis}) hit "
                    f"saturation_score={top_sat.saturation_score:.2f} ({top_sat.consecutive_zero_gain_runs} "
                    f"zero-gain runs). Allocate next exploratory arm to under-explored axis `{pivot_ax.value}`."
                )
                candidates.append(
                    (
                        title,
                        desc,
                        pivot_ax,
                        74,
                        {
                            "feedback_kind": "saturation_pivot",
                            "saturated_thread_id": top_sat.thread_id,
                            "pivot_axis": pivot_ax.value,
                        },
                    )
                )

        # 5. Critical recurring integrity findings remediation idea (bottleneck-guided)
        if integrity_report is not None:
            crit_by_rule: dict[str, list[str]] = {}
            crit_title: dict[str, str] = {}
            for finding in integrity_report.findings:
                if (
                    finding.severity == "critical"
                    and finding.dismissed_as is None
                    and finding.rule_id != "METH_SKEPTIC_AUDIT_MISSING"
                ):
                    crit_by_rule.setdefault(finding.rule_id, []).append(
                        finding.short_code or finding.entity_id
                    )
                    crit_title.setdefault(finding.rule_id, finding.title)
            if crit_by_rule:
                top_rule = sorted(
                    crit_by_rule.items(), key=lambda kv: (-len(kv[1]), kv[0])
                )[0]
                rule_id, affected = top_rule
                sample_refs = ", ".join(sorted(set(affected))[:3])
                title = f"Resolve recurring critical integrity rule {rule_id} ({len(affected)} findings)"
                desc = (
                    f"Integrity bottleneck feedback loop: `{rule_id}` triggered {len(affected)} active "
                    f"critical finding(s) ({crit_title[rule_id]}; sample: {sample_refs}). Audit telemetry "
                    "pipeline / experiment records and clear root cause so ranker evolution trust floor stays green."
                )
                candidates.append(
                    (
                        title,
                        desc,
                        ExperimentAxis.PRECISION_STABILITY,
                        86,
                        {
                            "feedback_kind": "integrity_remediation",
                            "rule_id": rule_id,
                            "finding_count": len(affected),
                        },
                    )
                )

        spawned = 0
        skipped_dup = 0
        spawned_titles: list[str] = []
        for title, desc, axis_enum, priority, meta in candidates:
            if spawned >= max_ideas:
                break
            norm_title = title.strip().lower()
            if norm_title in existing_titles:
                skipped_dup += 1
                continue
            prior = self._archive.check_idea_prior_art(
                PriorArtQuery(
                    title=title,
                    hypothesis=desc,
                    axis=axis_enum,
                    diff_categories=[axis_enum.value, str(meta.get("feedback_kind", "feedback_loop"))],
                )
            )
            if prior.classification == "already_done":
                skipped_dup += 1
                continue
            if not dry_run:
                idea = self._archive.enqueue_idea(
                    IdeaCreate(
                        title=title,
                        description=desc,
                        axis=axis_enum,
                        source="archive_synthesis",
                        priority=priority,
                    )
                )
                prior_payload = prior.model_dump(mode="json")
                prior_payload["feedback_metadata"] = meta
                self._archive.update_idea_status(
                    idea.idea_id,
                    "queued",
                    prior_art_report=prior_payload,
                )
            existing_titles.add(norm_title)
            spawned += 1
            spawned_titles.append(title)

        return spawned, skipped_dup, RecursionStageOutcome(
            stage="synthesize_ideas",
            status="ok",
            count=spawned,
            summary=(
                f"{'Would synthesize' if dry_run else 'Synthesized'} {spawned} novel follow-up idea(s) "
                f"(skipped {skipped_dup} duplicate(s))."
            ),
            details={"titles": spawned_titles},
        )

    def _stage_distill_memory(
        self,
        cpt_gains: Sequence[CptLineageGain],
        *,
        dry_run: bool,
        promotion_mode: RecursionPromotionMode,
        promotions_this_cycle: int,
        prediction_calibration: PredictionCalibrationSummary | None = None,
    ) -> tuple[bool, str | None, bool, bool, list[CheckBalanceResult], RecursionStageOutcome]:
        active = self._harness_store.get_active_version()
        current_memory = active.files.get("memory.md", "")

        with self._db.session() as sess:
            confirmed = list(
                sess.execute(
                    sa.select(Experiment)
                    .where(Experiment.verdict == Verdict.CONFIRMED.value)
                    .order_by(Experiment.short_code.desc(), Experiment.experiment_id.asc())
                    .limit(6)
                ).scalars()
            )
            refuted = list(
                sess.execute(
                    sa.select(Experiment)
                    .where(Experiment.verdict.in_((Verdict.REFUTED.value, Verdict.INVALID.value)))
                    .order_by(Experiment.short_code.desc(), Experiment.experiment_id.asc())
                    .limit(5)
                ).scalars()
            )
            incidents = list(
                sess.execute(
                    sa.select(Incident)
                    .order_by(Incident.occurrence_count.desc(), Incident.short_code.asc())
                    .limit(5)
                ).scalars()
            )

        lesson_items: list[tuple[str, str]] = []
        evidence_refs: list[str] = []

        for g in cpt_gains[:3]:
            evidence_refs.append(g.winning_run_id)
            step0_str = (
                f", {g.delta_from_step0_bpb:+.4f} vs step 0"
                if g.delta_from_step0_bpb is not None
                else ""
            )
            lesson_items.append(
                (
                    g.winning_run_id,
                    f"[CPT Win · {g.base_checkpoint_id}] `{g.winning_run_id}` achieved "
                    f"{g.stage_m_flop:.2f}x Stage-FLOPs vs `{g.baseline_run_id}` "
                    f"(BPB {g.best_bpb:.4f} vs {g.baseline_best_bpb:.4f}{step0_str} on {g.eval_suite_id}).",
                )
            )
        for exp in confirmed[:4]:
            evidence_refs.append(exp.short_code)
            diag = (exp.diagnosis or exp.minimal_diff_summary or exp.title).strip().replace("\n", " ")[:150]
            lesson_items.append(
                (
                    exp.short_code,
                    f"[Confirmed · {exp.short_code} · {exp.axis}] {exp.title[:70]} — {diag}",
                )
            )
        for exp in refuted[:4]:
            evidence_refs.append(exp.short_code)
            tags = ", ".join(exp.failure_mode_tags[:3]) if exp.failure_mode_tags else exp.verdict
            diag = (exp.diagnosis or exp.minimal_diff_summary or exp.title).strip().replace("\n", " ")[:140]
            lesson_items.append(
                (
                    exp.short_code,
                    f"[Avoid · {exp.short_code} · {tags}] {exp.title[:70]} — {diag}",
                )
            )
        for inc in incidents[:4]:
            evidence_refs.append(inc.short_code)
            fix = (inc.prevention_guard or inc.resolution_summary or inc.symptoms_summary).strip().replace("\n", " ")[:140]
            lesson_items.append(
                (
                    inc.short_code,
                    f"[Incident · {inc.short_code} · {inc.category}] {inc.title[:70]} — {fix}",
                )
            )

        if (
            prediction_calibration is not None
            and prediction_calibration.n_scored >= 3
            and prediction_calibration.mean_bias_m_flop is not None
            and abs(prediction_calibration.mean_bias_m_flop) >= 0.15
        ):
            cal_token = f"CAL_MAE_{prediction_calibration.n_scored}"
            direction = "over-optimistic" if prediction_calibration.mean_bias_m_flop > 0 else "conservative"
            lesson_items.append(
                (
                    cal_token,
                    f"[Calibration · {cal_token}] Historical M_FLOP predictions are {direction} "
                    f"(bias={prediction_calibration.mean_bias_m_flop:+.3f}, "
                    f"MAE={prediction_calibration.mae_m_flop or 0.0:.3f} across {prediction_calibration.n_scored} exps); "
                    "discount raw expected multipliers before allocating T2/T3 compute.",
                )
            )

        if not lesson_items:
            return False, None, False, False, [], RecursionStageOutcome(
                stage="distill_memory",
                status="skipped",
                summary="No verified archive verdicts, CPT gains, or incidents to distill yet.",
            )

        new_memory = _replace_distilled_block(current_memory, [text for _, text in lesson_items])
        if new_memory.strip() == current_memory.strip():
            return False, None, False, False, [], RecursionStageOutcome(
                stage="distill_memory",
                status="ok",
                count=0,
                summary="Zone-B memory.md is already up to date with latest empirical lessons.",
            )

        inc_cov = [1.0 if token in current_memory else 0.0 for token, _ in lesson_items]
        cand_cov = [1.0 if token in new_memory else 0.0 for token, _ in lesson_items]
        if sum(cand_cov) <= sum(inc_cov):
            return False, None, False, False, [], RecursionStageOutcome(
                stage="distill_memory",
                status="ok",
                count=0,
                summary="All empirical lesson tokens already covered in active memory.md.",
            )

        added = int(sum(cand_cov) - sum(inc_cov))
        if dry_run:
            return True, None, False, False, [], RecursionStageOutcome(
                stage="distill_memory",
                status="ok",
                count=added,
                summary=f"Dry-run: would distill {added} new empirical lesson(s) into Zone-B memory.md.",
            )

        ref_snippet = ", ".join(evidence_refs[:4]) if evidence_refs else "bootstrap"
        manifest = ChangeManifest(
            mechanism=(
                f"Closed-loop memory distillation citing verified archive evidence ({ref_snippet}) "
                "so future operator/MCP cycles retain positive wins, CPT gains, and failure traps."
            ),
            change=f"Refresh auto-distilled empirical lessons block in memory.md ({len(lesson_items)} entries).",
            components=["memory.md"],
            expected={
                "evidence_coverage": GateExpectation(
                    direction="raise",
                    size=f"+{added} lessons",
                    why="Newly verified archive outcomes and incidents are encoded in cross-session memory.",
                )
            },
        )
        proposal = self._harness_service.propose_edit(
            scope="planning",
            file_updates={"memory.md": new_memory},
            change_manifest=manifest,
            created_by="recursion_memory_distiller",
            run_shuffled_audit=False,
        )
        if not proposal.accepted_for_replay:
            return False, proposal.branch.branch_id, False, False, [], RecursionStageOutcome(
                stage="distill_memory",
                status="skipped",
                summary=f"Memory distillation branch {proposal.branch.branch_id} skipped: {proposal.reason}",
                details={"branch_id": proposal.branch.branch_id},
            )

        obs = GateMetricObservation(
            gate="evidence_coverage",
            incumbent_scores=inc_cov,
            candidate_scores=cand_cov,
            higher_is_better=True,
            reliable_pass_threshold=0.0,
        )
        verdict, branch = self._harness_service.replay_candidate(
            proposal.branch.branch_id,
            observations=[obs],
            primary_gate="evidence_coverage",
        )
        quorum_ok, quorum_checks = evaluate_promotion_quorum(
            scope="planning",
            branch=branch,
            cfg=self._cfg,
            harness_service=self._harness_service,
            cycle_store=self._cycle_store,
            promotions_this_cycle=promotions_this_cycle,
            db=self._db,
        )

        promoted = False
        staged_for_review = False
        promoted_ver: str | None = None
        if verdict.passed and quorum_ok:
            if promotion_mode == "auto_quorum":
                ver_rec, _ = self._harness_service.promote_candidate(
                    branch.branch_id,
                    actor="recursion_memory_distiller",
                    model_provider="reishi_recursion",
                    model_name="deterministic_distiller",
                )
                promoted = True
                promoted_ver = ver_rec.version_id
            else:
                staged_for_review = True
                self._harness_store.update_branch(
                    branch.branch_id,
                    decision_reason=(
                        f"Stage-only governance: passed >1 SE replay (z={verdict.primary_z:.2f}) "
                        f"and {len(quorum_checks)}/{len(quorum_checks)} Checks & Balances; awaiting human promotion."
                    ),
                )
        elif verdict.passed and not quorum_ok:
            failed_ids = [c.check_id for c in quorum_checks if c.blocking and not c.passed]
            self._harness_store.update_branch(
                branch.branch_id,
                decision_reason=(
                    f"Blocked by Checks & Balances quorum ({', '.join(failed_ids)}); "
                    "staged for inspection."
                ),
            )

        status_label = (
            f"promoted {promoted_ver}"
            if promoted
            else (
                f"staged {branch.branch_id} for human review (stage_only)"
                if staged_for_review
                else f"blocked by quorum on {branch.branch_id}"
            )
        )
        return True, branch.branch_id, promoted, staged_for_review, quorum_checks, RecursionStageOutcome(
            stage="distill_memory",
            status="ok",
            count=added,
            summary=f"Distilled {added} lesson(s) into memory.md -> {status_label} (z={verdict.primary_z:.2f}).",
            details={
                "branch_id": branch.branch_id,
                "promoted": promoted,
                "staged_for_review": staged_for_review,
                "quorum_passed": quorum_ok,
                "promoted_version_id": promoted_ver,
                "z_score": verdict.primary_z,
            },
        )

    def _stage_distill_guardrails(
        self,
        integrity_report: ArchiveIntegrityReport | None,
        *,
        dry_run: bool,
        promotion_mode: RecursionPromotionMode,
        promotions_this_cycle: int,
    ) -> tuple[bool, str | None, bool, bool, list[CheckBalanceResult], RecursionStageOutcome]:
        active = self._harness_store.get_active_version()
        current_guardrails = active.files.get("guardrails.md", "")

        with self._db.session() as sess:
            severe_incidents = list(
                sess.execute(
                    sa.select(Incident)
                    .where(
                        sa.or_(
                            Incident.severity.in_(("critical", "high")),
                            Incident.occurrence_count >= 2,
                        )
                    )
                    .order_by(Incident.occurrence_count.desc(), Incident.short_code.asc())
                    .limit(6)
                ).scalars()
            )

        guard_items: list[tuple[str, str]] = []
        evidence_refs: list[str] = []
        seen_tokens: set[str] = set()

        for inc in severe_incidents:
            token = inc.short_code
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            evidence_refs.append(token)
            guard_text = (
                inc.prevention_guard or inc.resolution_summary or inc.symptoms_summary
            ).strip().replace("\n", " ")[:150]
            guard_items.append(
                (
                    token,
                    f"[Guard · {token} · {inc.severity} · {inc.category}] "
                    f"{inc.title[:70]} — {guard_text}",
                )
            )

        if integrity_report is not None:
            active_findings = sorted(
                [
                    f
                    for f in integrity_report.findings
                    if f.dismissed_as is None and f.severity == "critical"
                ],
                key=lambda f: (f.rule_id, f.entity_id),
            )
            counts_by_rule: dict[str, int] = {}
            sample_title: dict[str, str] = {}
            for finding in active_findings:
                counts_by_rule[finding.rule_id] = counts_by_rule.get(finding.rule_id, 0) + 1
                sample_title.setdefault(finding.rule_id, finding.title)
            for rule_id in sorted(counts_by_rule.keys())[:4]:
                if rule_id in seen_tokens:
                    continue
                seen_tokens.add(rule_id)
                evidence_refs.append(rule_id)
                guard_items.append(
                    (
                        rule_id,
                        f"[Integrity · {rule_id}] Active critical invariant violated "
                        f"({counts_by_rule[rule_id]}x): {sample_title[rule_id][:120]} — "
                        "verify before promoting or reusing affected telemetry.",
                    )
                )

        if not guard_items:
            return False, None, False, False, [], RecursionStageOutcome(
                stage="distill_guardrails",
                status="skipped",
                summary="No high-severity/recurring incidents or critical integrity findings to harden.",
            )

        new_guardrails = _replace_guardrails_block(
            current_guardrails, [text for _, text in guard_items]
        )
        if new_guardrails.strip() == current_guardrails.strip():
            return False, None, False, False, [], RecursionStageOutcome(
                stage="distill_guardrails",
                status="ok",
                count=0,
                summary="Zone-B guardrails.md already covers all active incident & integrity guards.",
            )

        inc_cov = [1.0 if tok in current_guardrails else 0.0 for tok, _ in guard_items]
        cand_cov = [1.0 if tok in new_guardrails else 0.0 for tok, _ in guard_items]
        if sum(cand_cov) <= sum(inc_cov):
            return False, None, False, False, [], RecursionStageOutcome(
                stage="distill_guardrails",
                status="ok",
                count=0,
                summary="All severe incident/integrity tokens already present in guardrails.md.",
            )

        added = int(sum(cand_cov) - sum(inc_cov))
        if dry_run:
            return True, None, False, False, [], RecursionStageOutcome(
                stage="distill_guardrails",
                status="ok",
                count=added,
                summary=f"Dry-run: would harden {added} guardrail(s) into Zone-B guardrails.md.",
            )

        ref_snippet = ", ".join(evidence_refs[:4]) if evidence_refs else "bootstrap"
        manifest = ChangeManifest(
            mechanism=(
                f"Closed-loop guardrail hardening from recurring/severe incidents & critical integrity "
                f"invariants ({ref_snippet}) so operators prevent repeat failures."
            ),
            change=f"Update auto-hardened block in guardrails.md ({len(guard_items)} invariant(s)).",
            components=["guardrails.md"],
            expected={
                "guardrail_coverage": GateExpectation(
                    direction="raise",
                    size=f"+{added} guardrails",
                    why="Recurring severe incidents and critical integrity rules are explicitly enforced.",
                )
            },
        )
        proposal = self._harness_service.propose_edit(
            scope="integrity",
            file_updates={"guardrails.md": new_guardrails},
            change_manifest=manifest,
            created_by="recursion_guardrail_hardener",
            run_shuffled_audit=False,
        )
        if not proposal.accepted_for_replay:
            return False, proposal.branch.branch_id, False, False, [], RecursionStageOutcome(
                stage="distill_guardrails",
                status="skipped",
                summary=f"Guardrail branch {proposal.branch.branch_id} skipped: {proposal.reason}",
                details={"branch_id": proposal.branch.branch_id},
            )

        obs = GateMetricObservation(
            gate="guardrail_coverage",
            incumbent_scores=inc_cov,
            candidate_scores=cand_cov,
            higher_is_better=True,
            reliable_pass_threshold=0.0,
        )
        verdict, branch = self._harness_service.replay_candidate(
            proposal.branch.branch_id,
            observations=[obs],
            primary_gate="guardrail_coverage",
        )
        quorum_ok, quorum_checks = evaluate_promotion_quorum(
            scope="integrity",
            branch=branch,
            cfg=self._cfg,
            harness_service=self._harness_service,
            cycle_store=self._cycle_store,
            promotions_this_cycle=promotions_this_cycle,
            db=self._db,
        )

        promoted = False
        staged_for_review = False
        promoted_ver: str | None = None
        if verdict.passed and quorum_ok:
            if promotion_mode == "auto_quorum":
                ver_rec, _ = self._harness_service.promote_candidate(
                    branch.branch_id,
                    actor="recursion_guardrail_hardener",
                    model_provider="reishi_recursion",
                    model_name="deterministic_guardrail_hardener",
                )
                promoted = True
                promoted_ver = ver_rec.version_id
            else:
                staged_for_review = True
                self._harness_store.update_branch(
                    branch.branch_id,
                    decision_reason=(
                        f"Stage-only governance: guardrails.md passed >1 SE replay "
                        f"(z={verdict.primary_z:.2f}) and {len(quorum_checks)}/{len(quorum_checks)} Checks & Balances; awaiting human promotion."
                    ),
                )
        elif verdict.passed and not quorum_ok:
            failed_ids = [c.check_id for c in quorum_checks if c.blocking and not c.passed]
            self._harness_store.update_branch(
                branch.branch_id,
                decision_reason=(
                    f"Blocked by Checks & Balances quorum ({', '.join(failed_ids)}); "
                    "staged for inspection."
                ),
            )

        status_label = (
            f"promoted {promoted_ver}"
            if promoted
            else (
                f"staged {branch.branch_id} for human review (stage_only)"
                if staged_for_review
                else f"blocked by quorum on {branch.branch_id}"
            )
        )
        return True, branch.branch_id, promoted, staged_for_review, quorum_checks, RecursionStageOutcome(
            stage="distill_guardrails",
            status="ok",
            count=added,
            summary=f"Hardened {added} guardrail(s) in guardrails.md -> {status_label} (z={verdict.primary_z:.2f}).",
            details={
                "branch_id": branch.branch_id,
                "promoted": promoted,
                "staged_for_review": staged_for_review,
                "quorum_passed": quorum_ok,
                "promoted_version_id": promoted_ver,
                "z_score": verdict.primary_z,
            },
        )

    def _stage_evolve_ranker(
        self,
        *,
        dry_run: bool,
        promotion_mode: RecursionPromotionMode,
        promotions_this_cycle: int,
        k_folds: int,
        max_overfit_gap: float,
        integrity_report: ArchiveIntegrityReport | None,
        prediction_calibration: PredictionCalibrationSummary | None,
    ) -> tuple[
        bool,
        str | None,
        bool,
        bool,
        OosRankerAudit | None,
        list[CheckBalanceResult],
        RecursionStageOutcome,
    ]:
        items, targets = _build_archive_ranking_samples(self._db, limit=60)
        if len(items) < 5:
            return False, None, False, False, None, [], RecursionStageOutcome(
                stage="evolve_ranker",
                status="skipped",
                summary=(
                    f"Need >= 5 scored archive experiments for out-of-sample ranker evolution "
                    f"(found {len(items)})."
                ),
            )

        active = self._harness_store.get_active_version()
        inc_script = active.files.get("scripts/idea_ranker.py", "")
        if not inc_script:
            return False, None, False, False, None, [], RecursionStageOutcome(
                stage="evolve_ranker",
                status="skipped",
                summary="Active harness has no scripts/idea_ranker.py.",
            )

        # Build deterministic shadow-twin inputs from live queued ideas
        with self._db.session() as sess:
            queued_shadow = list(
                sess.execute(
                    sa.select(IdeaInbox)
                    .where(IdeaInbox.status == "queued")
                    .order_by(IdeaInbox.priority.desc(), IdeaInbox.title.asc(), IdeaInbox.idea_id.asc())
                    .limit(20)
                ).scalars()
            )
        shadow_items: list[dict[str, Any]] = []
        for q_idea in queued_shadow:
            rep = dict(q_idea.prior_art_report or {})
            cls = str(rep.get("classification") or "novel")
            shadow_items.append(
                {
                    "axis": (q_idea.axis or "architecture").strip() or "architecture",
                    "predicted_gain": max(-0.2, min(0.8, (float(q_idea.priority) - 50.0) / 100.0)),
                    "novelty_score": 0.85 if cls == "novel" else (0.55 if "precedent" in cls else 0.25),
                    "headroom_score": 0.6,
                    "risk_penalty": 0.15,
                }
            )

        mean_bias = (
            float(prediction_calibration.mean_bias_m_flop)
            if prediction_calibration is not None
            and prediction_calibration.mean_bias_m_flop is not None
            else 0.0
        )
        cand_script, oos_audit, oos_gate_obs = fit_and_audit_ranker_oos(
            inc_script,
            items,
            targets,
            shadow_items,
            k_folds=k_folds,
            max_overfit_gap=max_overfit_gap,
            prediction_bias_discount=mean_bias,
        )
        if cand_script is None or not oos_gate_obs:
            # Surface explicit check results when candidate failed anti-overfit or determinism
            pre_checks: list[CheckBalanceResult] = []
            if oos_audit.overfit_gap > max_overfit_gap:
                pre_checks.append(
                    CheckBalanceResult(
                        check_id="oos_generalization_and_shadow",
                        scope="modeling",
                        passed=False,
                        blocking=True,
                        summary=(
                            f"Blocked pre-staging: overfit_gap={oos_audit.overfit_gap:.4f} > "
                            f"limit {max_overfit_gap:.2f}."
                        ),
                        metrics={
                            "oos_delta": oos_audit.oos_delta,
                            "in_sample_delta": oos_audit.in_sample_delta,
                            "overfit_gap": oos_audit.overfit_gap,
                        },
                    )
                )
            elif not oos_audit.deterministic_verified or oos_audit.id_invariance_max_diff > 1e-6:
                pre_checks.append(
                    CheckBalanceResult(
                        check_id="determinism_and_id_invariance",
                        scope="modeling",
                        passed=False,
                        blocking=True,
                        summary=(
                            f"Blocked pre-staging: deterministic={oos_audit.deterministic_verified}, "
                            f"id_diff={oos_audit.id_invariance_max_diff}."
                        ),
                    )
                )
            return False, None, False, False, oos_audit, pre_checks, RecursionStageOutcome(
                stage="evolve_ranker",
                status="ok",
                count=0,
                summary=(
                    f"Active {active.version_id} idea_ranker.py retained under {oos_audit.k_folds}-fold OOS "
                    f"(incumbent={oos_audit.incumbent_oos:.3f}, best_oos_delta={oos_audit.oos_delta:+.4f}, "
                    f"z={oos_audit.oos_z:.2f}, overfit_gap={oos_audit.overfit_gap:.4f})."
                ),
                details=oos_audit.model_dump(mode="json"),
            )

        if dry_run:
            return True, None, False, False, oos_audit, [], RecursionStageOutcome(
                stage="evolve_ranker",
                status="ok",
                count=1,
                summary=(
                    f"Dry-run: found >1 SE {oos_audit.k_folds}-fold OOS candidate idea_ranker.py "
                    f"(oos_delta=+{oos_audit.oos_delta:.4f}, z={oos_audit.oos_z:.2f}, "
                    f"overfit_gap={oos_audit.overfit_gap:.4f}, det={oos_audit.deterministic_verified})."
                ),
                details=oos_audit.model_dump(mode="json"),
            )

        sample_codes = [str(it.get("short_code") or "") for it in items[:3] if it.get("short_code")]
        ev_ref = ", ".join(sample_codes) if sample_codes else "replay"
        manifest = ChangeManifest(
            mechanism=(
                f"Calibrated feature-only idea_ranker weights via deterministic {oos_audit.k_folds}-fold "
                f"out-of-sample paired archive replay across {oos_audit.n_samples} outcomes ({ev_ref}) "
                f"with overfit_gap={oos_audit.overfit_gap:.4f} and verified bit-for-bit determinism."
            ),
            change=(
                f"Update scripts/idea_ranker.py via {oos_audit.k_folds}-fold OOS ridge concordance "
                f"(oos_delta=+{oos_audit.oos_delta:.4f}, z={oos_audit.oos_z:.2f})."
            ),
            components=["scripts/idea_ranker.py"],
            expected={
                "oos_ranking_concordance": GateExpectation(
                    direction="raise",
                    size=f"+{oos_audit.oos_delta:.3f} (z={oos_audit.oos_z:.2f})",
                    why="Out-of-sample cross-validated feature weights improve pairwise winner ranking without overfitting.",
                )
            },
        )
        proposal = self._harness_service.propose_edit(
            scope="modeling",
            file_updates={"scripts/idea_ranker.py": cand_script},
            change_manifest=manifest,
            created_by="recursion_ranker_evolver",
            run_shuffled_audit=True,
        )
        if not proposal.accepted_for_replay:
            return True, proposal.branch.branch_id, False, False, oos_audit, [], RecursionStageOutcome(
                stage="evolve_ranker",
                status="skipped",
                summary=f"Ranker candidate {proposal.branch.branch_id} blocked by safety gate: {proposal.reason}",
                details={"branch_id": proposal.branch.branch_id, **oos_audit.model_dump(mode="json")},
            )

        verdict, branch = self._harness_service.replay_candidate(
            proposal.branch.branch_id,
            observations=oos_gate_obs,
            primary_gate="oos_ranking_concordance",
        )
        quorum_ok, quorum_checks = evaluate_promotion_quorum(
            scope="modeling",
            branch=branch,
            cfg=self._cfg,
            harness_service=self._harness_service,
            cycle_store=self._cycle_store,
            promotions_this_cycle=promotions_this_cycle,
            db=self._db,
            integrity_report=integrity_report,
            oos_audit=oos_audit,
            max_overfit_gap_override=max_overfit_gap,
        )

        promoted = False
        staged_for_review = False
        promoted_ver: str | None = None
        if verdict.passed and quorum_ok:
            if promotion_mode == "auto_quorum":
                ver_rec, _ = self._harness_service.promote_candidate(
                    branch.branch_id,
                    actor="recursion_ranker_evolver",
                    model_provider="reishi_recursion",
                    model_name="oos_concordance_optimizer",
                )
                promoted = True
                promoted_ver = ver_rec.version_id
            else:
                staged_for_review = True
                self._harness_store.update_branch(
                    branch.branch_id,
                    decision_reason=(
                        f"Stage-only governance: passed {oos_audit.k_folds}-fold OOS >1 SE replay "
                        f"(z={verdict.primary_z:.2f}) and {len(quorum_checks)}/{len(quorum_checks)} Checks & Balances; awaiting human promotion."
                    ),
                )
        elif verdict.passed and not quorum_ok:
            failed_ids = [c.check_id for c in quorum_checks if c.blocking and not c.passed]
            self._harness_store.update_branch(
                branch.branch_id,
                decision_reason=(
                    f"Blocked by Checks & Balances quorum ({', '.join(failed_ids)}); "
                    "staged for inspection."
                ),
            )

        if promoted:
            summary_text = (
                f"Evolved scripts/idea_ranker.py -> promoted {promoted_ver} "
                f"({oos_audit.k_folds}-fold OOS delta={verdict.primary_delta:+.4f}, "
                f"z={verdict.primary_z:.2f}, overfit_gap={oos_audit.overfit_gap:.4f})."
            )
        elif staged_for_review:
            summary_text = (
                f"Staged scripts/idea_ranker.py branch {branch.branch_id} for human review "
                f"({oos_audit.k_folds}-fold OOS delta={verdict.primary_delta:+.4f}, "
                f"z={verdict.primary_z:.2f}, {len(quorum_checks)}/{len(quorum_checks)} quorum passed)."
            )
        elif verdict.passed and not quorum_ok:
            failed_ids = [c.check_id for c in quorum_checks if c.blocking and not c.passed]
            summary_text = (
                f"Ranker branch {branch.branch_id} passed OOS replay but was blocked by "
                f"Checks & Balances quorum: {', '.join(failed_ids)}."
            )
        else:
            summary_text = f"Ranker branch {branch.branch_id} rejected at replay: {verdict.reason}"

        return (
            True,
            branch.branch_id,
            promoted,
            staged_for_review,
            oos_audit,
            quorum_checks,
            RecursionStageOutcome(
                stage="evolve_ranker",
                status="ok",
                count=1 if promoted else 0,
                summary=summary_text,
                details={
                    "branch_id": branch.branch_id,
                    "promoted": promoted,
                    "staged_for_review": staged_for_review,
                    "quorum_passed": quorum_ok,
                    "promoted_version_id": promoted_ver,
                    "delta": round(verdict.primary_delta, 4),
                    "z_score": round(verdict.primary_z, 2),
                    **oos_audit.model_dump(mode="json"),
                },
            ),
        )

    def _stage_calibrate_integrity(
        self,
        *,
        dry_run: bool,
    ) -> tuple[int, int, RecursionStageOutcome]:
        if self._db.role == DatabaseRole.MCP_READONLY:
            return 0, 0, RecursionStageOutcome(
                stage="calibrate_integrity",
                status="skipped",
                summary="Skipped in read-only role.",
            )

        auditor = self._get_auditor()
        report = auditor.audit_archive(
            include_info=False,
            persist_alerts=False,
            learn=not dry_run,
            log_events=not dry_run,
            event_source="recursion_cycle",
            limit_findings=200,
        )
        learned = report.learned_model
        already_seen = {fb.finding_id for fb in learned.feedback_history} | set(
            learned.dismissed_finding_ids.keys()
        )

        with self._db.session() as sess:
            exps = list(
                sess.execute(
                    sa.select(Experiment).order_by(Experiment.short_code.asc(), Experiment.experiment_id.asc())
                ).scalars()
            )
            runs = list(sess.execute(sa.select(Run).order_by(Run.run_id.asc())).scalars())
            approved_runs = set(
                sess.execute(
                    sa.select(AgentReview.run_id).where(
                        AgentReview.reviewer_role == "skeptic",
                        AgentReview.verdict == "approve_promotion",
                    )
                ).scalars()
            )
            resolved_incidents = list(
                sess.execute(
                    sa.select(Incident)
                    .where(
                        Incident.status.in_(("resolved", "mitigated")),
                        Incident.occurrence_count >= 1,
                    )
                    .order_by(Incident.short_code.asc(), Incident.incident_id.asc())
                ).scalars()
            )

        exp_verdict = {e.experiment_id: e.verdict for e in exps}
        run_exp_verdict = {r.run_id: exp_verdict.get(r.experiment_id, "running") for r in runs}
        run_clean = {
            r.run_id: (r.hardware_validity_flag == HardwareValidityFlag.CLEAN.value) for r in runs
        }

        calibrations = 0
        for finding in report.findings:
            if calibrations >= 20:
                break
            if finding.finding_id in already_seen or finding.dismissed_as is not None:
                continue
            verdict_str = (
                exp_verdict.get(finding.entity_id)
                if finding.entity_type == "experiment"
                else (run_exp_verdict.get(finding.entity_id) if finding.entity_type == "run" else None)
            )
            if verdict_str in (Verdict.REFUTED.value, Verdict.INVALID.value):
                if not dry_run:
                    auditor.record_feedback(
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        entity_type=finding.entity_type,
                        entity_id=finding.entity_id,
                        verdict="confirmed_catch",
                        note=f"Bidirectional recursion calibrator: confirmed catch on '{verdict_str}' entity.",
                        recorded_by="recursion_calibrator",
                    )
                already_seen.add(finding.finding_id)
                calibrations += 1
            elif (
                verdict_str == Verdict.CONFIRMED.value
                and finding.severity == "warning"
                and finding.rule_id not in HARD_PHYSICS_RULES
                and finding.entity_type == "run"
                and finding.entity_id in approved_runs
                and run_clean.get(finding.entity_id, False)
            ):
                if not dry_run:
                    auditor.record_feedback(
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        entity_type=finding.entity_type,
                        entity_id=finding.entity_id,
                        verdict="acknowledged",
                        note="Bidirectional recursion calibrator: non-physics warning on confirmed Skeptic-approved clean run.",
                        recorded_by="recursion_calibrator",
                    )
                already_seen.add(finding.finding_id)
                calibrations += 1

        # Mine resolved incidents with valid Run symptom thresholds into CustomIntegrityRules
        rules_mined = 0
        if self._cfg.rsi.enable_incident_rule_mining:
            existing_rule_ids = {r.rule_id for r in learned.custom_rules}
            for inc in resolved_incidents:
                sym = inc.symptom_metrics_json or {}
                if not isinstance(sym, dict):
                    continue
                for field_name, spec in sym.items():
                    if field_name not in _VALID_RUN_RULE_FIELDS or not isinstance(spec, dict):
                        continue
                    for op_key, thresh in spec.items():
                        inv_op = _INVERSE_SYMPTOM_OP.get(str(op_key).lower())
                        if inv_op is None or isinstance(thresh, bool) or not isinstance(thresh, (int, float)):
                            continue
                        if not math.isfinite(float(thresh)):
                            continue
                        rule_id = f"INC_{inc.short_code.replace('-', '_')}_{field_name.upper()}"
                        if rule_id in existing_rule_ids:
                            continue
                        if not dry_run:
                            auditor.teach_rule(
                                CustomIntegrityRule(
                                    rule_id=rule_id,
                                    title=f"Incident guard ({inc.short_code}): {inc.title[:72]}",
                                    target="run",
                                    field_name=field_name,
                                    operator=inv_op,
                                    threshold_value=float(thresh),
                                    severity="warning",
                                    rationale=(
                                        inc.prevention_guard
                                        or inc.resolution_summary
                                        or inc.symptoms_summary
                                    )[:240],
                                    created_by="recursion_incident_miner",
                                )
                            )
                        existing_rule_ids.add(rule_id)
                        rules_mined += 1
                        break

        return calibrations, rules_mined, RecursionStageOutcome(
            stage="calibrate_integrity",
            status="ok",
            count=calibrations + rules_mined,
            summary=(
                f"{'Would record' if dry_run else 'Recorded'} {calibrations} outcome calibration(s) "
                f"and mined {rules_mined} incident guard rule(s)."
            ),
            details={"calibrations": calibrations, "rules_mined": rules_mined},
        )

    def _stage_rerank_inbox(
        self,
        *,
        dry_run: bool,
        prediction_calibration: PredictionCalibrationSummary | None = None,
        idea_source_hit_rates: Sequence[IdeaSourceHitRate] = (),
    ) -> tuple[int, RecursionStageOutcome]:
        if self._db.role == DatabaseRole.MCP_READONLY:
            return 0, RecursionStageOutcome(
                stage="rerank_inbox", status="skipped", summary="Skipped in read-only role."
            )

        with self._db.session() as sess:
            queued_rows = list(
                sess.execute(
                    sa.select(IdeaInbox)
                    .where(IdeaInbox.status == "queued")
                    .order_by(
                        IdeaInbox.priority.desc(),
                        IdeaInbox.title.asc(),
                        IdeaInbox.idea_id.asc(),
                    )
                ).scalars()
            )
            if not queued_rows:
                return 0, RecursionStageOutcome(
                    stage="rerank_inbox", status="ok", count=0, summary="No queued ideas to re-rank."
                )
            ref_runs = list(
                sess.execute(
                    sa.select(Run.direct_flops, Run.n_active_params, Run.m_flop)
                    .where(Run.status == RunStatus.COMPLETED.value)
                    .order_by(Run.run_id.asc())
                ).all()
            )

        surrogate = ArchiveSurrogatePrior()
        surrogate.fit_from_archive(self._db)
        sat_report = compute_thread_saturation(self._db)
        headroom = compute_headroom_attribution(self._telemetry)
        headroom_by_axis: dict[str, float] = {}
        arena_axis = {
            "systems_kernels": "kernels",
            "precision_stability": "precision_stability",
            "optimization": "optimizer_schedule",
            "weight_space": "weight_space",
            "data": "corpus",
            "architecture_attention": "architecture",
        }
        for arena_name, arena_obj in headroom.arenas.items():
            ax_key = arena_axis.get(arena_name)
            if ax_key:
                headroom_by_axis[ax_key] = float(arena_obj.score)

        flops_vals = [float(r[0]) for r in ref_runs if r[0] is not None and float(r[0]) > 0.0]
        param_vals = [int(r[1]) for r in ref_runs if r[1] is not None and int(r[1]) > 0]
        m_vals = [float(r[2]) for r in ref_runs if r[2] is not None and float(r[2]) > 0.0]
        ref_flops = sorted(flops_vals)[len(flops_vals) // 2] if flops_vals else 1.0e16
        ref_params = sorted(param_vals)[len(param_vals) // 2] if param_vals else 100_000_000
        incumbent_best_m = max(m_vals) if m_vals else 1.0

        sat_axes = {t.axis: t.saturation_score for t in sat_report.saturated_threads}
        pivot_axes = set(sat_report.recommended_pivot_axes)
        source_adj_by_name = {h.source: h.priority_adjustment for h in idea_source_hit_rates}
        bias_by_axis = (
            dict(prediction_calibration.bias_by_axis)
            if prediction_calibration is not None
            else {}
        )

        feature_items: list[dict[str, Any]] = []
        idea_ids: list[str] = []
        idea_sources: list[str] = []
        surrogate_preds: list[tuple[float | None, float | None, float]] = []
        for idea in queued_rows:
            report_dict = dict(idea.prior_art_report or {})
            axis = (idea.axis or "architecture").strip() or "architecture"
            pred_gain = 0.0
            pred_m: float | None = None
            pred_ei: float | None = None
            pred_stab = 0.85
            if surrogate.is_fitted:
                pred = surrogate.predict(
                    axis=axis,
                    direct_flops=ref_flops,
                    n_active_params=ref_params,
                    config_features={},
                    incumbent_best_m_flop=incumbent_best_m,
                )
                pred_m = pred.predicted_m_flop
                pred_ei = pred.expected_improvement
                pred_stab = pred.stability_prob
                if pred_m is not None and math.isfinite(pred_m) and pred_m > 0.0:
                    pred_gain = math.log(pred_m)
            surrogate_preds.append((pred_m, pred_ei, pred_stab))
            classification = str(report_dict.get("classification") or "novel")
            novelty = 0.85 if classification == "novel" else (0.55 if "precedent" in classification else 0.25)
            h_score = headroom_by_axis.get(axis, 0.5)
            risk_pen = max(0.0, min(1.0, (1.0 - pred_stab) + 0.35 * sat_axes.get(axis, 0.0)))
            feature_items.append(
                {
                    "axis": axis,
                    "predicted_gain": pred_gain,
                    "novelty_score": novelty,
                    "headroom_score": h_score,
                    "risk_penalty": risk_pen,
                }
            )
            idea_ids.append(idea.idea_id)
            idea_sources.append(idea.source)

        harness_scores, harness_version_id = score_ideas_with_active_harness(
            self._harness_store,
            feature_items,
            context={
                "headroom_scale": 1.0,
                "prediction_bias_by_axis": bias_by_axis,
            },
        )

        updated = 0
        if not dry_run:
            with self._db.session() as sess:
                for idx, idea_id in enumerate(idea_ids):
                    idea_obj = sess.get(IdeaInbox, idea_id)
                    if idea_obj is None:
                        continue
                    report_dict = dict(idea_obj.prior_art_report or {})
                    raw_base = report_dict.get("surrogate_base_priority")
                    base_pri = (
                        float(raw_base)
                        if isinstance(raw_base, (int, float)) and not isinstance(raw_base, bool)
                        else float(idea_obj.priority)
                    )
                    axis = feature_items[idx]["axis"]
                    pred_m, pred_ei, pred_stab = surrogate_preds[idx]
                    h_val = harness_scores[idx] if harness_scores is not None else 0.0
                    pivot_bonus = 6.0 if axis in pivot_axes else 0.0
                    sat_pen = 18.0 * sat_axes.get(axis, 0.0)
                    src_bonus = float(source_adj_by_name.get(idea_sources[idx], 0.0))
                    raw_score = (
                        base_pri
                        + max(-25.0, min(30.0, 25.0 * h_val))
                        + pivot_bonus
                        + src_bonus
                        - sat_pen
                    )
                    bounded = max(1.0, min(max(100.0, base_pri), raw_score))
                    new_priority = round(bounded)
                    ranking_meta = {
                        "score": round(bounded, 3),
                        "harness_version_id": harness_version_id,
                        "harness_ranker_score": round(h_val, 4) if harness_scores is not None else None,
                        "pivot_bonus": round(pivot_bonus, 3),
                        "source_hit_rate_bonus": round(src_bonus, 3),
                        "axis_bias_discount": round(float(bias_by_axis.get(axis, 0.0)), 4),
                        "saturation_penalty": round(sat_pen, 3),
                        "predicted_m_flop": round(pred_m, 4) if pred_m is not None else None,
                        "expected_improvement": round(pred_ei, 5) if pred_ei is not None else None,
                        "stability_prob": round(pred_stab, 4),
                    }
                    report_dict["surrogate_base_priority"] = round(base_pri)
                    report_dict["surrogate_ranking"] = ranking_meta
                    idea_obj.prior_art_report = report_dict
                    if new_priority != idea_obj.priority:
                        idea_obj.priority = new_priority
                    updated += 1
        else:
            updated = len(idea_ids)

        return updated, RecursionStageOutcome(
            stage="rerank_inbox",
            status="ok",
            count=updated,
            summary=(
                f"{'Would re-rank' if dry_run else 'Re-ranked'} {updated} queued idea(s) "
                f"using surrogate + calibrated Zone-B {harness_version_id} idea_ranker.py."
            ),
            details={"harness_version_id": harness_version_id, "ideas_scored": updated},
        )

    def _stage_rollback_watchdog(
        self,
        *,
        dry_run: bool,
    ) -> tuple[bool, str | None, RecursionStageOutcome]:
        active = self._harness_store.get_active_version()
        if active.parent_version_id is None:
            return False, None, RecursionStageOutcome(
                stage="rollback_watchdog",
                status="ok",
                summary=f"Active harness is baseline {active.version_id}; no rollback applicable.",
            )
        target_ver = active.parent_version_id

        # Signal 1: Harness digest integrity + active script sandbox/determinism/order-invariance
        if compute_harness_digest(active.files) != active.digest:
            reason = (
                f"Auto-rollback by recursion watchdog: active {active.version_id} digest mismatch "
                "(content tamper or corruption detected)."
            )
            if not dry_run:
                self._harness_service.rollback(target_ver, reason=reason, actor="recursion_watchdog")
            return True, target_ver, RecursionStageOutcome(
                stage="rollback_watchdog",
                status="ok",
                count=1,
                summary=f"{'Would roll back' if dry_run else 'Rolled back'} {active.version_id} -> {target_ver} (digest mismatch).",
                details={"from_version": active.version_id, "to_version": target_ver, "trigger": "digest_mismatch"},
            )

        active_script = active.files.get("scripts/idea_ranker.py", "")
        if active_script:
            det_ok, id_diff, order_diff, adv_ok = verify_active_script_invariants(active_script)
            if not (det_ok and adv_ok and id_diff <= 1e-6 and order_diff <= 1e-9):
                reason = (
                    f"Auto-rollback by recursion watchdog: active {active.version_id} scripts/idea_ranker.py "
                    f"failed invariant check (det={det_ok}, adv={adv_ok}, id_diff={id_diff}, order_diff={order_diff})."
                )
                if not dry_run:
                    self._harness_service.rollback(target_ver, reason=reason, actor="recursion_watchdog")
                return True, target_ver, RecursionStageOutcome(
                    stage="rollback_watchdog",
                    status="ok",
                    count=1,
                    summary=f"{'Would roll back' if dry_run else 'Rolled back'} {active.version_id} -> {target_ver} (broken ranker invariant).",
                    details={"from_version": active.version_id, "to_version": target_ver, "trigger": "script_invariant"},
                )

        # Signal 2: Post-promotion credit accuracy degradation (<35% over >=3 branches)
        branches = self._harness_store.list_branches(limit=25)
        recent_post = [
            b
            for b in branches
            if b.parent_version_id == active.version_id and b.credit_accuracy is not None
        ]
        if len(recent_post) >= 3:
            mean_acc = sum(float(b.credit_accuracy or 0.0) for b in recent_post[:5]) / len(recent_post[:5])
            if mean_acc < 0.35:
                if not dry_run:
                    self._harness_service.rollback(
                        target_ver,
                        reason=(
                            f"Auto-rollback by recursion watchdog: post-promotion credit accuracy dropped "
                            f"to {mean_acc * 100:.1f}% (<35%)."
                        ),
                        actor="recursion_watchdog",
                    )
                return True, target_ver, RecursionStageOutcome(
                    stage="rollback_watchdog",
                    status="ok",
                    count=1,
                    summary=(
                        f"{'Would roll back' if dry_run else 'Rolled back'} {active.version_id} -> {target_ver} "
                        f"(credit accuracy={mean_acc * 100:.1f}%)."
                    ),
                    details={
                        "from_version": active.version_id,
                        "to_version": target_ver,
                        "trigger": "credit_accuracy",
                        "mean_credit_accuracy": mean_acc,
                    },
                )

        # Signal 3: Post-promotion empirical experiment confirmed-rate collapse (>=40pp drop & <25%)
        with contextlib.suppress(Exception):
            active_ts = datetime.fromisoformat(active.created_at)
            if active_ts.tzinfo is None:
                active_ts = active_ts.replace(tzinfo=UTC)
            terminal_vals = (Verdict.CONFIRMED.value, Verdict.REFUTED.value, Verdict.INVALID.value)
            with self._db.session() as sess:
                decided = list(
                    sess.execute(
                        sa.select(Experiment.verdict, Experiment.created_at).where(
                            Experiment.verdict.in_(terminal_vals)
                        )
                    ).all()
                )
            pre_v: list[str] = []
            post_v: list[str] = []
            for v_str, c_ts in decided:
                if c_ts is None:
                    continue
                ts_utc = c_ts if c_ts.tzinfo is not None else c_ts.replace(tzinfo=UTC)
                if ts_utc < active_ts:
                    pre_v.append(str(v_str))
                else:
                    post_v.append(str(v_str))
            if len(pre_v) >= 4 and len(post_v) >= 4:
                pre_rate = sum(1 for v in pre_v if v == Verdict.CONFIRMED.value) / len(pre_v)
                post_rate = sum(1 for v in post_v if v == Verdict.CONFIRMED.value) / len(post_v)
                if post_rate < 0.25 and (pre_rate - post_rate) >= 0.40:
                    reason = (
                        f"Auto-rollback by recursion watchdog: post-promotion confirmed rate collapsed "
                        f"from {pre_rate * 100:.1f}% to {post_rate * 100:.1f}% ({len(post_v)} exps)."
                    )
                    if not dry_run:
                        self._harness_service.rollback(target_ver, reason=reason, actor="recursion_watchdog")
                    return True, target_ver, RecursionStageOutcome(
                        stage="rollback_watchdog",
                        status="ok",
                        count=1,
                        summary=(
                            f"{'Would roll back' if dry_run else 'Rolled back'} {active.version_id} -> {target_ver} "
                            f"(outcome collapse {pre_rate * 100:.0f}%->{post_rate * 100:.0f}%)."
                        ),
                        details={
                            "from_version": active.version_id,
                            "to_version": target_ver,
                            "trigger": "empirical_outcome_collapse",
                            "pre_rate": round(pre_rate, 4),
                            "post_rate": round(post_rate, 4),
                        },
                    )

        credit_note = (
            f"credit={sum(float(b.credit_accuracy or 0.0) for b in recent_post[:5]) / len(recent_post[:5]) * 100:.1f}%"
            if len(recent_post) >= 3
            else f"{len(recent_post)}/3 post-promotion credit samples"
        )
        return False, None, RecursionStageOutcome(
            stage="rollback_watchdog",
            status="ok",
            summary=f"Active {active.version_id} healthy (digest OK, ranker invariants OK, {credit_note}).",
        )

    def _stage_sync_literature(
        self,
        queries: Sequence[str],
        *,
        dry_run: bool,
    ) -> tuple[int, RecursionStageOutcome]:
        if not queries or not self._cfg.rsi.enable_external_literature_feed:
            return 0, RecursionStageOutcome(
                stage="sync_literature",
                status="skipped",
                summary="Dynamic literature sync disabled or no queries derived.",
            )
        if dry_run:
            return 0, RecursionStageOutcome(
                stage="sync_literature",
                status="ok",
                count=len(queries),
                summary=f"Dry-run: would query arXiv with {len(queries)} adaptive query(ies).",
                details={"queries": list(queries)},
            )

        def _fetch(ingester: ExternalLiteratureIngester) -> int:
            items: list[LiteratureItem] = []
            seen: set[str] = set()
            for q in queries:
                for it in ingester.fetch_arxiv_feed(q):
                    if it.external_url not in seen:
                        seen.add(it.external_url)
                        items.append(it)
            if not items:
                return 0
            batch = ingester.distill_items(items, use_llm=self._router is not None)
            summary = ingest_literature_batch_to_archive(self._db, self._archive, batch)
            return summary.feed_items_stored

        if self._literature_ingester is not None:
            stored = _fetch(self._literature_ingester)
        else:
            with ExternalLiteratureIngester(router=self._router) as ingester:
                stored = _fetch(ingester)

        return stored, RecursionStageOutcome(
            stage="sync_literature",
            status="ok",
            count=stored,
            summary=f"Ingested {stored} new paper(s) from {len(queries)} adaptive query(ies).",
            details={"queries": list(queries)},
        )

    def run_cycle(self, options: RecursionCycleOptions | None = None) -> RecursionCycleRecord:
        """Execute a complete, deterministic, quorum-guarded closed-loop recursion cycle."""
        opts = options or RecursionCycleOptions()
        eff_mode: RecursionPromotionMode = (
            opts.promotion_mode
            if opts.promotion_mode is not None
            else self._cfg.rsi.recursion_promotion_mode
        )
        eff_max_overfit = (
            opts.max_overfit_gap
            if opts.max_overfit_gap is not None
            else self._cfg.rsi.max_ranker_overfit_gap
        )
        started_at = datetime.now(UTC).isoformat()
        cycle_id = f"rc_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}_{secrets.token_hex(3)}"
        version_before = self._harness_store.get_active_version().version_id

        stages: list[RecursionStageOutcome] = []
        all_checks: list[CheckBalanceResult] = []
        warnings: list[str] = []
        errors: list[str] = []

        auto_ingested_files = 0
        runs_audited = 0
        cpt_gains: list[CptLineageGain] = []
        ideas_outcome_closed = 0
        idea_source_hit_rates: list[IdeaSourceHitRate] = []
        ideas_synthesized = 0
        ideas_skipped_dup = 0
        ideas_reranked = 0
        memory_distilled = False
        memory_branch_id: str | None = None
        memory_promoted = False
        guardrails_distilled = False
        guardrails_branch_id: str | None = None
        guardrails_promoted = False
        ranker_evolved = False
        ranker_branch_id: str | None = None
        ranker_promoted = False
        oos_ranker_audit: OosRankerAudit | None = None
        integrity_calibrations = 0
        custom_rules_mined = 0
        harness_rolled_back = False
        rollback_target_version: str | None = None
        lit_ingested = 0
        promotions_this_cycle = 0
        staged_review_branches: list[str] = []

        self._telemetry.refresh()

        # Stage 1: Auto-Ingest
        if opts.auto_ingest:
            try:
                auto_ingested_files, st = self._stage_auto_ingest(opts.dry_run)
                stages.append(st)
            except Exception as exc:
                errors.append(f"auto_ingest: {exc}")
                stages.append(RecursionStageOutcome(stage="auto_ingest", status="error", summary=str(exc)))
        else:
            stages.append(RecursionStageOutcome(stage="auto_ingest", status="skipped", summary="Disabled for cycle."))

        # Canonical SHA-256 input snapshot digest over deterministically sorted inputs
        input_snapshot_digest = compute_input_snapshot_digest(self._db, self._harness_store)
        prev_cycles = self._cycle_store.list_recent(limit=1)
        last_persisted = prev_cycles[0] if prev_cycles else None
        external_mutation_detected = bool(
            last_persisted is not None
            and last_persisted.output_snapshot_digest
            and last_persisted.output_snapshot_digest != input_snapshot_digest
        )

        # Deterministic No-Op Short-Circuit: avoid redundant churn when state is provably unchanged
        if (
            opts.skip_if_unchanged
            and self._cfg.rsi.enable_noop_short_circuit
            and auto_ingested_files == 0
            and last_persisted is not None
            and last_persisted.output_snapshot_digest == input_snapshot_digest
        ):
            stages.append(
                RecursionStageOutcome(
                    stage="noop_short_circuit",
                    status="ok",
                    count=0,
                    summary=(
                        f"Snapshot {input_snapshot_digest[:12]} unchanged since {last_persisted.cycle_id}; "
                        "deterministically skipped redundant stages."
                    ),
                )
            )
            return RecursionCycleRecord(
                cycle_id=cycle_id,
                started_at=started_at,
                completed_at=datetime.now(UTC).isoformat(),
                trigger=opts.trigger,
                dry_run=opts.dry_run,
                promotion_mode=eff_mode,
                input_snapshot_digest=input_snapshot_digest,
                output_snapshot_digest=input_snapshot_digest,
                noop_skipped=True,
                external_mutation_detected=False,
                harness_version_before=version_before,
                harness_version_after=version_before,
                stages=stages,
                warnings=warnings,
                errors=errors,
            )

        dyn_queries = derive_dynamic_literature_queries(self._db, self._telemetry)

        pred_cal: PredictionCalibrationSummary | None = None
        if self._cfg.rsi.enable_prediction_calibration:
            with contextlib.suppress(Exception):
                pred_cal = compute_prediction_calibration(self._db)

        # Read-only integrity audit snapshot shared across guardrails hardening & trust floor
        pre_integrity_report: ArchiveIntegrityReport | None = None
        with contextlib.suppress(Exception):
            pre_integrity_report = self._get_auditor().audit_archive(
                include_info=False,
                persist_alerts=False,
                learn=False,
                log_events=False,
                limit_findings=200,
            )

        # Stage 2: Close Completed Runs (Skeptic backfill + CPT multipliers)
        if opts.close_runs:
            try:
                max_bf = opts.max_skeptic_backfill or self._cfg.rsi.max_skeptic_backfill_per_cycle
                runs_audited, cpt_gains, st = self._stage_close_runs(
                    dry_run=opts.dry_run, max_backfill=max_bf
                )
                stages.append(st)
            except Exception as exc:
                errors.append(f"close_runs: {exc}")
                stages.append(RecursionStageOutcome(stage="close_runs", status="error", summary=str(exc)))
        else:
            cpt_gains = detect_cpt_checkpoint_gains(self._db, self._telemetry)
            stages.append(RecursionStageOutcome(stage="close_runs", status="skipped", summary="Disabled for cycle."))

        # Stage 2b: Idea Outcome Feedback & Per-Source Hit-Rate Calibration
        try:
            ideas_outcome_closed, idea_source_hit_rates = close_idea_outcomes_and_hit_rates(
                self._db, dry_run=opts.dry_run
            )
            stages.append(
                RecursionStageOutcome(
                    stage="close_idea_outcomes",
                    status="ok",
                    count=ideas_outcome_closed,
                    summary=(
                        f"{'Would close' if opts.dry_run else 'Closed'} {ideas_outcome_closed} "
                        f"idea outcome(s); calibrated {len(idea_source_hit_rates)} idea source hit rate(s)."
                    ),
                    details={
                        "sources": [h.model_dump(mode="json") for h in idea_source_hit_rates],
                    },
                )
            )
        except Exception as exc:
            errors.append(f"close_idea_outcomes: {exc}")
            stages.append(
                RecursionStageOutcome(stage="close_idea_outcomes", status="error", summary=str(exc))
            )

        # Stage 3: Outcome-to-Hypothesis Feedback Synthesis
        if opts.synthesize_ideas and self._cfg.rsi.enable_feedback_idea_synthesis:
            try:
                max_ideas = (
                    opts.max_ideas_to_spawn
                    if opts.max_ideas_to_spawn is not None
                    else self._cfg.rsi.max_feedback_ideas_per_cycle
                )
                ideas_synthesized, ideas_skipped_dup, st = self._stage_synthesize_feedback_ideas(
                    cpt_gains,
                    dry_run=opts.dry_run,
                    max_ideas=max_ideas,
                    integrity_report=pre_integrity_report,
                )
                stages.append(st)
            except Exception as exc:
                errors.append(f"synthesize_ideas: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="synthesize_ideas", status="error", summary=str(exc))
                )
        else:
            stages.append(
                RecursionStageOutcome(stage="synthesize_ideas", status="skipped", summary="Disabled for cycle.")
            )

        # Stage 4: Cross-Session Memory Distillation (Quorum-Guarded)
        if opts.distill_memory and self._cfg.rsi.enable_memory_distillation:
            try:
                (
                    memory_distilled,
                    memory_branch_id,
                    memory_promoted,
                    mem_staged,
                    mem_checks,
                    st,
                ) = self._stage_distill_memory(
                    cpt_gains,
                    dry_run=opts.dry_run,
                    promotion_mode=eff_mode,
                    promotions_this_cycle=promotions_this_cycle,
                    prediction_calibration=pred_cal,
                )
                all_checks.extend(mem_checks)
                if memory_promoted:
                    promotions_this_cycle += 1
                if mem_staged and memory_branch_id is not None:
                    staged_review_branches.append(memory_branch_id)
                stages.append(st)
            except Exception as exc:
                errors.append(f"distill_memory: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="distill_memory", status="error", summary=str(exc))
                )
        else:
            stages.append(
                RecursionStageOutcome(stage="distill_memory", status="skipped", summary="Disabled for cycle.")
            )

        # Stage 4b: Self-Hardening Guardrails Distillation (Quorum-Guarded)
        if opts.distill_guardrails and self._cfg.rsi.enable_guardrail_distillation:
            try:
                (
                    guardrails_distilled,
                    guardrails_branch_id,
                    guardrails_promoted,
                    guard_staged,
                    guard_checks,
                    st,
                ) = self._stage_distill_guardrails(
                    pre_integrity_report,
                    dry_run=opts.dry_run,
                    promotion_mode=eff_mode,
                    promotions_this_cycle=promotions_this_cycle,
                )
                all_checks.extend(guard_checks)
                if guardrails_promoted:
                    promotions_this_cycle += 1
                if guard_staged and guardrails_branch_id is not None:
                    staged_review_branches.append(guardrails_branch_id)
                stages.append(st)
            except Exception as exc:
                errors.append(f"distill_guardrails: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="distill_guardrails", status="error", summary=str(exc))
                )
        else:
            stages.append(
                RecursionStageOutcome(stage="distill_guardrails", status="skipped", summary="Disabled for cycle.")
            )

        # Stage 5: Automated Zone-B Ranker Self-Evolution (K-Fold OOS + Anti-Overfit + Quorum)
        if opts.evolve_ranker and self._cfg.rsi.enable_recursive_harness_evolution:
            try:
                (
                    ranker_evolved,
                    ranker_branch_id,
                    ranker_promoted,
                    ranker_staged,
                    oos_ranker_audit,
                    ranker_checks,
                    st,
                ) = self._stage_evolve_ranker(
                    dry_run=opts.dry_run,
                    promotion_mode=eff_mode,
                    promotions_this_cycle=promotions_this_cycle,
                    k_folds=opts.k_folds,
                    max_overfit_gap=eff_max_overfit,
                    integrity_report=pre_integrity_report,
                    prediction_calibration=pred_cal,
                )
                all_checks.extend(ranker_checks)
                if ranker_promoted:
                    promotions_this_cycle += 1
                if ranker_staged and ranker_branch_id is not None:
                    staged_review_branches.append(ranker_branch_id)
                stages.append(st)
            except Exception as exc:
                errors.append(f"evolve_ranker: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="evolve_ranker", status="error", summary=str(exc))
                )
        else:
            stages.append(
                RecursionStageOutcome(stage="evolve_ranker", status="skipped", summary="Disabled for cycle.")
            )

        # Stage 6: Bidirectional Integrity Calibration & Incident Rule Mining
        if opts.calibrate_integrity and self._cfg.rsi.enable_outcome_integrity_calibration:
            try:
                integrity_calibrations, custom_rules_mined, st = self._stage_calibrate_integrity(
                    dry_run=opts.dry_run
                )
                stages.append(st)
            except Exception as exc:
                errors.append(f"calibrate_integrity: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="calibrate_integrity", status="error", summary=str(exc))
                )
        else:
            stages.append(
                RecursionStageOutcome(stage="calibrate_integrity", status="skipped", summary="Disabled for cycle.")
            )

        # Stage 7: Live Re-Ranking using Surrogate + Calibrated Zone-B idea_ranker.py + Source Hit Rates
        if opts.rerank_inbox and self._cfg.rsi.enable_surrogate_idea_ranking:
            try:
                ideas_reranked, st = self._stage_rerank_inbox(
                    dry_run=opts.dry_run,
                    prediction_calibration=pred_cal,
                    idea_source_hit_rates=idea_source_hit_rates,
                )
                stages.append(st)
            except Exception as exc:
                errors.append(f"rerank_inbox: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="rerank_inbox", status="error", summary=str(exc))
                )
        else:
            stages.append(
                RecursionStageOutcome(stage="rerank_inbox", status="skipped", summary="Disabled for cycle.")
            )

        # Stage 8: Optional Adaptive Literature Sync
        if opts.sync_literature:
            try:
                lit_ingested, st = self._stage_sync_literature(dyn_queries, dry_run=opts.dry_run)
                stages.append(st)
            except Exception as exc:
                errors.append(f"sync_literature: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="sync_literature", status="error", summary=str(exc))
                )

        # Stage 9: Harness Rollback Watchdog
        if opts.rollback_watchdog and self._cfg.rsi.enable_harness_rollback_watchdog:
            try:
                harness_rolled_back, rollback_target_version, st = self._stage_rollback_watchdog(
                    dry_run=opts.dry_run
                )
                stages.append(st)
            except Exception as exc:
                errors.append(f"rollback_watchdog: {exc}")
                stages.append(
                    RecursionStageOutcome(stage="rollback_watchdog", status="error", summary=str(exc))
                )

        for chk in all_checks:
            if chk.blocking and not chk.passed:
                warnings.append(f"[{chk.scope}:{chk.check_id}] {chk.summary}")

        version_after = self._harness_store.get_active_version().version_id
        output_snapshot_digest = compute_input_snapshot_digest(self._db, self._harness_store)
        record = RecursionCycleRecord(
            cycle_id=cycle_id,
            started_at=started_at,
            completed_at=datetime.now(UTC).isoformat(),
            trigger=opts.trigger,
            dry_run=opts.dry_run,
            promotion_mode=eff_mode,
            input_snapshot_digest=input_snapshot_digest,
            output_snapshot_digest=output_snapshot_digest,
            external_mutation_detected=external_mutation_detected,
            harness_version_before=version_before,
            harness_version_after=version_after,
            auto_ingested_files=auto_ingested_files,
            runs_skeptic_audited=runs_audited,
            cpt_gains_detected=cpt_gains,
            ideas_outcome_closed=ideas_outcome_closed,
            ideas_synthesized=ideas_synthesized,
            ideas_skipped_duplicate=ideas_skipped_dup,
            ideas_reranked=ideas_reranked,
            memory_distilled=memory_distilled,
            memory_branch_id=memory_branch_id,
            memory_promoted=memory_promoted,
            guardrails_distilled=guardrails_distilled,
            guardrails_branch_id=guardrails_branch_id,
            guardrails_promoted=guardrails_promoted,
            ranker_evolved=ranker_evolved,
            ranker_branch_id=ranker_branch_id,
            ranker_promoted=ranker_promoted,
            prediction_calibration=pred_cal,
            idea_source_hit_rates=idea_source_hit_rates,
            oos_ranker_audit=oos_ranker_audit,
            checks_and_balances=all_checks,
            approval_requests_created=staged_review_branches,
            integrity_calibrations=integrity_calibrations,
            custom_rules_mined=custom_rules_mined,
            harness_rolled_back=harness_rolled_back,
            rollback_target_version=rollback_target_version,
            literature_items_ingested=lit_ingested,
            dynamic_literature_queries=dyn_queries,
            stages=stages,
            warnings=warnings,
            errors=errors,
        )

        if not opts.dry_run:
            record = self._cycle_store.append(record)
            if self._db.role != DatabaseRole.MCP_READONLY:
                with contextlib.suppress(Exception):
                    self._archive.record_journal_entry(
                        JournalEntryCreate(
                            session_id=f"recursion:{opts.trigger}",
                            agent_role="strategist",
                            action_type="handoff_note",
                            summary=(
                                f"Recursion cycle {cycle_id} [{eff_mode}] "
                                f"(snap={input_snapshot_digest[:10]}->{output_snapshot_digest[:10]}): "
                                f"harness {version_before}->{version_after}, audited={runs_audited}, "
                                f"ideas=+{ideas_synthesized}, reranked={ideas_reranked}, "
                                f"mem={memory_promoted}, guard={guardrails_promoted}, ranker={ranker_promoted}, "
                                f"staged_review={len(staged_review_branches)}."
                            ),
                            rationale=(
                                "; ".join(s.summary for s in stages if s.summary)[:900]
                                or "Automated closed-loop recursion cycle completed."
                            ),
                        )
                    )
        return record

    def verify_determinism(self) -> DeterminismAuditReport:
        """Run a non-mutating proof across hash-chained ledger, harness digests, script & 2-pass replay."""
        checks: list[CheckBalanceResult] = []

        # 1. Cryptographic hash-chain verification over cycles.jsonl
        ledger = self._cycle_store.verify_chain()
        checks.append(
            CheckBalanceResult(
                check_id="ledger_hash_chain",
                scope="ledger",
                passed=ledger.chain_valid,
                blocking=True,
                summary=(
                    f"Hash chain intact ({ledger.chained_records} chained, "
                    f"{ledger.legacy_unchained_records} legacy, {ledger.external_transitions} external transitions)."
                    if ledger.chain_valid
                    else (
                        f"TAMPER/BREAK DETECTED: {len(ledger.tampered_record_ids)} tampered, "
                        f"{len(ledger.broken_links)} broken links."
                    )
                ),
                metrics=ledger.model_dump(mode="json"),
            )
        )

        # 2. Canonical SHA-256 verification of every stored Zone-B harness version
        digests_ok, ver_count, corrupted_vers = verify_harness_digests(self._harness_store)
        checks.append(
            CheckBalanceResult(
                check_id="harness_version_digests",
                scope="harness",
                passed=digests_ok,
                blocking=True,
                summary=(
                    f"All {ver_count} Zone-B harness version digest(s) verified."
                    if digests_ok
                    else f"Digest mismatch in harness version(s): {', '.join(corrupted_vers)}."
                ),
                metrics={"versions_checked": ver_count, "corrupted_versions": corrupted_vers},
            )
        )

        # 3. Active Zone-B scripts/idea_ranker.py determinism, ID/order invariance & adversarial probe
        active = self._harness_store.get_active_version()
        active_script = active.files.get("scripts/idea_ranker.py", "")
        if active_script:
            det_ok, id_diff, order_diff, adv_ok = verify_active_script_invariants(active_script)
            script_ok = det_ok and adv_ok and id_diff <= 1e-6 and order_diff <= 1e-9
            script_summary = (
                f"Active {active.version_id} scripts/idea_ranker.py passed double-exec, ID/order invariance & adversarial probes."
                if script_ok
                else f"Active {active.version_id} scripts/idea_ranker.py failed invariants (det={det_ok}, adv={adv_ok}, id={id_diff}, order={order_diff})."
            )
            script_metrics: dict[str, Any] = {
                "version_id": active.version_id,
                "deterministic": det_ok,
                "adversarial_ok": adv_ok,
                "id_invariance_max_diff": id_diff,
                "order_invariance_max_diff": order_diff,
            }
        else:
            script_ok = True
            script_summary = f"Active {active.version_id} has no scripts/idea_ranker.py."
            script_metrics = {"version_id": active.version_id}
        checks.append(
            CheckBalanceResult(
                check_id="active_script_invariants",
                scope="modeling",
                passed=script_ok,
                blocking=True,
                summary=script_summary,
                metrics=script_metrics,
            )
        )

        # 4. 2-pass non-mutating dry-run determinism check
        dry_opts = RecursionCycleOptions(
            trigger="manual_api",
            dry_run=True,
            skip_if_unchanged=False,
            auto_ingest=False,
            sync_literature=False,
        )
        pass_1 = self.run_cycle(dry_opts)
        pass_2 = self.run_cycle(dry_opts)

        def _det_view(rec: RecursionCycleRecord) -> dict[str, Any]:
            return {
                "input_snapshot_digest": rec.input_snapshot_digest,
                "cpt_gains": [g.model_dump(mode="json") for g in rec.cpt_gains_detected],
                "prediction_calibration": (
                    rec.prediction_calibration.model_dump(mode="json")
                    if rec.prediction_calibration is not None
                    else None
                ),
                "idea_source_hit_rates": [h.model_dump(mode="json") for h in rec.idea_source_hit_rates],
                "oos_ranker_audit": (
                    rec.oos_ranker_audit.model_dump(mode="json")
                    if rec.oos_ranker_audit is not None
                    else None
                ),
                "dynamic_literature_queries": list(rec.dynamic_literature_queries),
                "stages": [(s.stage, s.status, s.count, s.summary) for s in rec.stages],
            }

        view_1 = _det_view(pass_1)
        view_2 = _det_view(pass_2)
        concurrent_external_change = pass_1.input_snapshot_digest != pass_2.input_snapshot_digest
        two_pass_identical = view_1 == view_2
        mismatched_keys = [k for k in view_1 if view_1[k] != view_2[k]]
        checks.append(
            CheckBalanceResult(
                check_id="two_pass_dry_run_determinism",
                scope="replay",
                passed=two_pass_identical,
                blocking=True,
                summary=(
                    f"2-pass dry-run replay bit-for-bit identical on snapshot {pass_1.input_snapshot_digest[:12]}."
                    if two_pass_identical
                    else (
                        f"Snapshot mutated externally mid-audit ({pass_1.input_snapshot_digest[:10]} -> "
                        f"{pass_2.input_snapshot_digest[:10]}); re-run when archive is quiescent."
                        if concurrent_external_change
                        else f"Non-determinism detected in fields: {', '.join(mismatched_keys)}."
                    )
                ),
                metrics={
                    "pass1_snapshot": pass_1.input_snapshot_digest[:16],
                    "pass2_snapshot": pass_2.input_snapshot_digest[:16],
                    "concurrent_external_change": concurrent_external_change,
                    "mismatched_fields": mismatched_keys,
                },
            )
        )

        all_passed = all(c.passed for c in checks if c.blocking)
        passed_n = sum(1 for c in checks if c.passed)
        return DeterminismAuditReport(
            verified_at=datetime.now(UTC).isoformat(),
            all_passed=all_passed,
            snapshot_digest=pass_2.input_snapshot_digest,
            ledger=ledger,
            harness_versions_checked=ver_count,
            harness_digests_verified=digests_ok,
            corrupted_harness_versions=corrupted_vers,
            active_script_verified=script_ok,
            two_pass_replay_identical=two_pass_identical,
            checks=checks,
            summary=(
                f"Determinism & Ledger Audit PASSED ({passed_n}/{len(checks)} proofs verified)."
                if all_passed
                else f"Determinism & Ledger Audit FAILED ({passed_n}/{len(checks)} passed)."
            ),
        )


class BackgroundRecursionScheduler:
    """Thread-safe background loop runner embedded in `reishi serve` or daemon."""

    def __init__(
        self,
        engine_factory: Callable[[], RecursiveFeedbackEngine],
        *,
        on_cycle_complete: Callable[[RecursionCycleRecord], Any] | None = None,
        default_interval_sec: float = 300.0,
    ) -> None:
        self._engine_factory = engine_factory
        self._on_cycle_complete = on_cycle_complete
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._interval_sec = max(5.0, float(default_interval_sec))
        self._options = RecursionCycleOptions(trigger="scheduler", skip_if_unchanged=True)
        self._cycles_completed = 0
        self._last_started_at: str | None = None
        self._last_completed_at: str | None = None
        self._last_cycle_id: str | None = None
        self._last_error: str | None = None

    def status(self) -> RecursionSchedulerStatus:
        with self._lock:
            return RecursionSchedulerStatus(
                running=self._running,
                interval_sec=self._interval_sec,
                cycles_completed=self._cycles_completed,
                last_started_at=self._last_started_at,
                last_completed_at=self._last_completed_at,
                last_cycle_id=self._last_cycle_id,
                last_error=self._last_error,
                options=self._options,
            )

    def configure(
        self,
        *,
        enabled: bool | None = None,
        interval_sec: float | None = None,
        options: RecursionCycleOptions | None = None,
    ) -> RecursionSchedulerStatus:
        with self._lock:
            if interval_sec is not None:
                self._interval_sec = max(5.0, float(interval_sec))
            if options is not None:
                self._options = options.model_copy(update={"trigger": "scheduler", "dry_run": False})
            if enabled is True and not self._running:
                self._stop_event.clear()
                self._wake_event.clear()
                self._running = True
                self._thread = threading.Thread(
                    target=self._run_loop,
                    name="reishi-recursion-scheduler",
                    daemon=True,
                )
                self._thread.start()
            elif enabled is False and self._running:
                self._running = False
                self._stop_event.set()
                self._wake_event.set()
            else:
                self._wake_event.set()
        return self.status()

    def stop(self) -> None:
        thread: threading.Thread | None = None
        with self._lock:
            self._running = False
            self._stop_event.set()
            self._wake_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                if not self._running:
                    break
                opts = self._options
                interval = self._interval_sec
                self._last_started_at = datetime.now(UTC).isoformat()

            try:
                engine = self._engine_factory()
                rec = engine.run_cycle(opts)
                with self._lock:
                    self._cycles_completed += 1
                    self._last_completed_at = rec.completed_at
                    self._last_cycle_id = rec.cycle_id
                    self._last_error = rec.errors[0] if rec.errors else None
                if self._on_cycle_complete is not None:
                    with contextlib.suppress(Exception):
                        self._on_cycle_complete(rec)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)

            self._wake_event.clear()
            self._wake_event.wait(timeout=interval)


def _safe_axis(raw: str | None) -> ExperimentAxis:
    if not raw:
        return ExperimentAxis.ARCHITECTURE
    try:
        return ExperimentAxis(raw)
    except ValueError:
        return ExperimentAxis.ARCHITECTURE


def _incident_category_to_axis(category: str | None) -> ExperimentAxis:
    cat = (category or "").lower()
    if any(k in cat for k in ("kernel", "oom", "nccl", "throughput", "memory", "cuda")):
        return ExperimentAxis.KERNELS
    if any(k in cat for k in ("fp8", "precision", "nan", "grad", "numeric")):
        return ExperimentAxis.PRECISION_STABILITY
    if any(k in cat for k in ("data", "corpus", "pack", "token")):
        return ExperimentAxis.CORPUS
    if any(k in cat for k in ("opt", "lr", "sched", "muon")):
        return ExperimentAxis.OPTIMIZER_SCHEDULE
    return ExperimentAxis.ARCHITECTURE


__all__ = [
    "ActiveHarnessGuidance",
    "BackgroundRecursionScheduler",
    "RecursionCycleOptions",
    "RecursionSchedulerStatus",
    "RecursionStatusSnapshot",
    "RecursiveFeedbackEngine",
    "derive_dynamic_literature_queries",
    "detect_cpt_checkpoint_gains",
    "load_active_harness_guidance",
    "score_ideas_with_active_harness",
]
