"""Archive-grounded arXiv compute-multiplier recommender and cross-paper idea synthesizer.

Combines:
- Live arXiv / Hugging Face Daily Papers / ar5iv section ingestion
- Deterministic compute-multiplier scoring (FLOPs, token efficiency, scaling shift/slope, wallclock)
- Live lab headroom bottlenecks, thread saturation, active incidents, and confirmed frontier experiments
- Prior-art novelty gating against the Research Archive
- Cross-paper (Paper A x Paper B) and Paper x Confirmed-Archive synthesis
- Optional LLM synthesis refinement (`strategist` / `literature_distiller` role)
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import ExperimentAxis
from reishi.connectors.literature_feed import (
    ARXIV_FOCUS_PRESETS,
    ArxivFocusPreset,
    ArxivSortBy,
    ExternalLiteratureIngester,
    LiteratureItem,
    extract_compute_multiplier_signals,
    extract_mechanism_tags,
    literature_item_to_paper_record,
)
from reishi.connectors.model_providers import (
    ChatMessage,
    ModelCompletionRequest,
    ModelProviderRouter,
    ProviderError,
)
from reishi.orchestrator.headroom import compute_headroom_attribution
from reishi.orchestrator.surrogate import compute_thread_saturation
from reishi.storage.archive_repo import ArchiveRepository, IdeaCreate, PriorArtQuery
from reishi.storage.database import DatabaseManager
from reishi.storage.embeddings import LocalSemanticEmbedder, cosine_similarity
from reishi.storage.literature_store import (
    AcademicPaperRecord,
    LiteratureKnowledgeStore,
    MultiplierMechanism,
    PaperRecommendationRecord,
    RecommendationKind,
    canonical_arxiv_id,
    compute_recommendation_id,
    normalize_db_source_kind,
)
from reishi.storage.models import Experiment, ExternalLiteratureFeed, Incident, Run
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_ARENA_TO_AXES: dict[str, tuple[str, ...]] = {
    "systems_kernels": ("kernels",),
    "precision_stability": ("precision_stability",),
    "optimization": ("optimizer_schedule",),
    "weight_space": ("weight_space",),
    "data": ("corpus",),
    "architecture_attention": ("architecture", "attention"),
}

_SYNERGY_AXIS_PAIRS: dict[frozenset[str], tuple[float, MultiplierMechanism, str]] = {
    frozenset({"attention", "optimizer_schedule"}): (
        0.95,
        "slope",
        "Orthogonal sequence-mixer FLOP reduction compounded with faster per-step optimizer convergence.",
    ),
    frozenset({"architecture", "precision_stability"}): (
        0.93,
        "wallclock",
        "Higher representational capacity per active FLOP paired with low-precision hardware throughput multiplier.",
    ),
    frozenset({"attention", "kernels"}): (
        0.94,
        "wallclock",
        "Algebraic attention/KV reduction paired with IO-aware fused kernel execution for both FLOP and wallclock gains.",
    ),
    frozenset({"corpus", "optimizer_schedule"}): (
        0.91,
        "data_efficiency",
        "Higher information density per token multiplied by faster optimization convergence per token.",
    ),
    frozenset({"architecture", "weight_space"}): (
        0.88,
        "shift",
        "Improved architectural inductive bias paired with near-zero-FLOP checkpoint averaging / spectral regularization.",
    ),
    frozenset({"precision_stability", "kernels"}): (
        0.92,
        "wallclock",
        "Low-precision arithmetic format paired with fused quantization/dequantization kernels to remove overhead.",
    ),
    frozenset({"attention", "architecture"}): (
        0.90,
        "shift",
        "Sub-quadratic or latent sequence mixing integrated with sparse/recurrent backbone capacity.",
    ),
    frozenset({"corpus", "architecture"}): (
        0.87,
        "data_efficiency",
        "Curated/curriculum pretraining streams matched to higher-capacity or specialized architectural routing.",
    ),
    frozenset({"optimizer_schedule", "precision_stability"}): (
        0.86,
        "stability",
        "Optimizer preconditioning paired with numerical stability controls to sustain high LR in low precision.",
    ),
    frozenset({"optimizer_schedule", "weight_space"}): (
        0.85,
        "shift",
        "Accelerated optimization dynamics paired with trajectory weight averaging / WSD cooldown smoothing.",
    ),
}

_AXIS_BY_STR: dict[str, ExperimentAxis] = {ax.value: ax for ax in ExperimentAxis}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArxivSearchResult(_StrictModel):
    """Structured result from live arXiv / HF Daily Papers search and optional persistence."""

    arxiv_query: str
    focus: str | None = None
    source: str = "arxiv"
    fetched_count: int = 0
    stored_new_count: int = 0
    updated_count: int = 0
    papers: list[AcademicPaperRecord] = Field(default_factory=list)


class PaperRecommendationBatch(_StrictModel):
    """Archive-grounded recommendations ranked for compute-multiplier value per FLOP."""

    goal: str = ""
    focus: str | None = None
    top_headroom_axes: list[str] = Field(default_factory=list)
    saturated_axes: list[str] = Field(default_factory=list)
    candidate_papers_evaluated: int = 0
    recommendations: list[PaperRecommendationRecord] = Field(default_factory=list)


def _infer_multiplier_mechanism(paper: AcademicPaperRecord) -> MultiplierMechanism:
    cats = {sig.category for sig in paper.compute_multiplier_signals}
    axes = set(paper.axis_tags)
    if "wallclock_kernel" in cats or "kernels" in axes:
        return "wallclock"
    if "memory_kv_compression" in cats:
        return "memory_kv"
    if "data_curriculum" in cats or "sample_token_efficiency" in cats or "corpus" in axes:
        return "data_efficiency"
    if "precision_quantization" in cats or "precision_stability" in axes:
        return "stability"
    if "scaling_law_gain" in cats:
        return "slope"
    return "shift"


def _primary_axis_for_paper(paper: AcademicPaperRecord) -> str:
    for tag in paper.axis_tags:
        if tag in _AXIS_BY_STR:
            return tag
    return ExperimentAxis.ARCHITECTURE.value


def _estimate_multiplier_hint(
    papers: Sequence[AcademicPaperRecord],
    *,
    is_combo: bool = False,
) -> str:
    claims: list[str] = []
    for p in papers:
        for c in p.quantitative_claims:
            if c not in claims:
                claims.append(c)
            if len(claims) >= 3:
                break
    if claims:
        prefix = "Combined paper claims: " if is_combo else "Paper claims: "
        return prefix + "; ".join(claims)
    avg_score = sum(p.compute_multiplier_score for p in papers) / max(1, len(papers))
    if avg_score >= 0.7:
        return "High compute-multiplier signal (direct FLOP/sample efficiency or scaling gain)."
    if avg_score >= 0.4:
        return "Moderate compute-multiplier signal; verify at T1 proxy iso-FLOP budget."
    return "Exploratory mechanism; validate value-per-FLOP vs active frontier anchor."


def _detect_interaction_risks(
    papers: Sequence[AcademicPaperRecord],
    *,
    same_axis: bool = False,
    archive_axis: str | None = None,
) -> list[str]:
    mechs: set[str] = set()
    axes: set[str] = set()
    for p in papers:
        mechs.update(p.mechanism_tags)
        axes.update(p.axis_tags)
    if archive_axis:
        axes.add(archive_axis)

    risks: list[str] = []
    if same_axis:
        risks.append(
            "Multiple mechanisms target the same primary axis — run single-axis ablations before stacking to preserve attribution."
        )
    if ({"fp8", "fp4_nvfp4"} & mechs) and ({"muon", "soap"} & mechs):
        risks.append(
            "Low-precision gradients/activations can destabilize orthogonalized/second-order preconditioners; keep optimizer states in FP32 and monitor SQNR."
        )
    if ({"fp8", "fp4_nvfp4"} & mechs) and ("moe" in mechs):
        risks.append(
            "MoE router logits are sensitive to quantization noise; keep router projections and load-balance aux loss in BF16/FP32."
        )
    if ({"linear_attention", "deltanet", "mamba_ssm"} & mechs) and ("rope_long_ctx" in mechs):
        risks.append(
            "Check hybrid positional-encoding compatibility between recurrent/SSM blocks and RoPE attention layers."
        )
    if ("swa_ema_merging" in mechs) and ("wsd_schedule" in mechs):
        risks.append(
            "Checkpoint averaging interacts with WSD cooldown decay; evaluate both stable-trunk and post-cooldown averages."
        )
    if ("triton_kernel" in mechs) and ("attention" in axes or "architecture" in axes):
        risks.append(
            "Run T0 kernel numerical equivalence and causal-mask checks before T1/T2 training."
        )
    if not risks:
        risks.append(
            "Verify clean-hardware iso-FLOP and iso-wallclock parity against the active frontier anchor."
        )
    return risks


def _extract_json_object(content: str) -> dict[str, Any] | None:
    stripped = content.strip()
    candidates = [stripped]
    fenced = _JSON_FENCE_RE.search(stripped)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class LiteratureRecommender:
    """Orchestrates live arXiv search, archive-aware recommendation, and cross-paper synthesis."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        archive: ArchiveRepository,
        *,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        literature_store: LiteratureKnowledgeStore | None = None,
        ingester: ExternalLiteratureIngester | None = None,
        router: ModelProviderRouter | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._archive = archive
        self._telemetry = telemetry_reader
        self._store = (
            literature_store
            if literature_store is not None
            else LiteratureKnowledgeStore(cfg, base_dir=base_dir)
        )
        self._owns_ingester = ingester is None
        self._ingester = ingester if ingester is not None else ExternalLiteratureIngester(router=router)
        self._router = router
        self._embedder = LocalSemanticEmbedder(dim=1536)

    @property
    def store(self) -> LiteratureKnowledgeStore:
        return self._store

    def close(self) -> None:
        if self._owns_ingester:
            self._ingester.close()

    def _persist_to_db_feed(
        self,
        papers: Sequence[AcademicPaperRecord],
    ) -> None:
        """Mirror papers idempotently into `reishi.external_literature_feed`."""
        with self._db.session() as sess:
            for paper in papers:
                existing = sess.execute(
                    sa.select(ExternalLiteratureFeed).where(
                        ExternalLiteratureFeed.external_url == paper.external_url
                    )
                ).scalar_one_or_none()
                pub_date = None
                if paper.published_at:
                    with contextlib.suppress(ValueError):
                        pub_date = datetime.fromisoformat(paper.published_at).date()
                if existing is None:
                    sess.add(
                        ExternalLiteratureFeed(
                            source_kind=normalize_db_source_kind(paper.source_kind),
                            external_url=paper.external_url,
                            title=paper.title,
                            published_at=pub_date,
                            distilled_hypotheses=list(paper.distilled_hypotheses),
                            axis_tags=list(paper.axis_tags),
                            processed=bool(paper.distilled_hypotheses),
                        )
                    )
                else:
                    merged_tags = list(dict.fromkeys([*existing.axis_tags, *paper.axis_tags]))
                    existing.axis_tags = merged_tags
                    if paper.distilled_hypotheses and not existing.distilled_hypotheses:
                        existing.distilled_hypotheses = list(paper.distilled_hypotheses)
                        existing.processed = True

    def search_and_ingest_arxiv(
        self,
        *,
        query: str = "",
        focus: ArxivFocusPreset | None = None,
        categories: Sequence[str] | None = None,
        arxiv_ids: Sequence[str] | None = None,
        include_hf_daily: bool = False,
        max_results: int = 12,
        sort_by: ArxivSortBy = "relevance",
        persist: bool = True,
        min_multiplier_score: float = 0.0,
    ) -> ArxivSearchResult:
        """Search arXiv (by query, compute-multiplier preset, or exact IDs) and optionally store."""
        items: list[LiteratureItem] = []
        used_query = query.strip()
        source_label = "arxiv"

        if arxiv_ids:
            items.extend(self._ingester.fetch_arxiv_by_ids(arxiv_ids))
            used_query = f"id_list:{','.join(arxiv_ids)}"
        elif include_hf_daily and not query.strip() and focus is None:
            items.extend(self._ingester.fetch_hf_daily_papers(limit=max_results))
            used_query = "hf_daily_papers"
            source_label = "hf_daily_papers"
        else:
            used_query, fetched = self._ingester.fetch_arxiv_papers(
                query=query,
                focus=focus,
                categories=categories,
                max_results=max_results,
                sort_by=sort_by,
            )
            items.extend(fetched)
            if include_hf_daily:
                source_label = "arxiv+hf_daily_papers"
                with contextlib.suppress(Exception):
                    hf_items = self._ingester.fetch_hf_daily_papers(limit=min(max_results, 20))
                    # Merge HF upvotes onto matching arXiv items or append new ones
                    by_aid = {
                        canonical_arxiv_id(it.raw_id or it.external_url): idx
                        for idx, it in enumerate(items)
                        if canonical_arxiv_id(it.raw_id or it.external_url)
                    }
                    for hf in hf_items:
                        aid = canonical_arxiv_id(hf.raw_id or hf.external_url)
                        if aid and aid in by_aid:
                            idx = by_aid[aid]
                            items[idx] = items[idx].model_copy(update={"hf_upvotes": hf.hf_upvotes})
                        elif not query.strip():
                            items.append(hf)

        batch = self._ingester.distill_items(items, use_llm=False)
        hyps_by_url: dict[str, list[Any]] = {}
        for h in batch.distilled_hypotheses:
            hyps_by_url.setdefault(h.source_url, []).append(h)

        paper_records = [
            literature_item_to_paper_record(
                item,
                distilled_hypotheses=hyps_by_url.get(item.external_url, ()),
                search_query=used_query,
            )
            for item in items
        ]

        if min_multiplier_score > 0.0:
            paper_records = [
                p for p in paper_records if p.compute_multiplier_score >= min_multiplier_score
            ]

        paper_records.sort(
            key=lambda p: (
                round(p.compute_multiplier_score, 4),
                p.hf_upvotes or 0,
                p.published_at or "",
            ),
            reverse=True,
        )

        created = 0
        updated = 0
        if persist and paper_records:
            created, updated = self._store.upsert_papers(paper_records)
            with contextlib.suppress(Exception):
                self._persist_to_db_feed(paper_records)

        return ArxivSearchResult(
            arxiv_query=used_query,
            focus=focus,
            source=source_label,
            fetched_count=len(paper_records),
            stored_new_count=created,
            updated_count=updated,
            papers=paper_records,
        )

    def fetch_paper_details(
        self,
        paper_id_or_arxiv_id: str,
        *,
        fetch_sections: bool = True,
        persist: bool = True,
    ) -> AcademicPaperRecord:
        """Load a paper from local store or live arXiv and optionally extract ar5iv method sections."""
        record = self._store.get_paper(paper_id_or_arxiv_id)
        norm_arxiv = canonical_arxiv_id(paper_id_or_arxiv_id) or (
            record.arxiv_id if record is not None else None
        )

        if record is None:
            if not norm_arxiv:
                raise LookupError(f"Paper '{paper_id_or_arxiv_id}' not found in store and is not a valid arXiv ID.")
            fetched = self._ingester.fetch_arxiv_by_ids([norm_arxiv])
            if not fetched:
                raise LookupError(f"arXiv paper '{norm_arxiv}' not found.")
            batch = self._ingester.distill_items(fetched, use_llm=False)
            record = literature_item_to_paper_record(
                fetched[0],
                distilled_hypotheses=batch.distilled_hypotheses,
                search_query=f"id_list:{norm_arxiv}",
            )

        if fetch_sections and norm_arxiv and not record.extracted_sections:
            sections = self._ingester.fetch_arxiv_paper_sections(norm_arxiv)
            if sections:
                extra_text = " ".join(s.content for s in sections)
                new_mechs = list(
                    dict.fromkeys(
                        [
                            *record.mechanism_tags,
                            *extract_mechanism_tags(record.title, record.abstract, extra_text),
                        ]
                    )
                )
                signals, mult_score, claims = extract_compute_multiplier_signals(
                    record.title, record.abstract, extra_text
                )
                record = record.model_copy(
                    update={
                        "extracted_sections": sections,
                        "mechanism_tags": new_mechs,
                        "compute_multiplier_signals": signals if mult_score >= record.compute_multiplier_score else record.compute_multiplier_signals,
                        "compute_multiplier_score": max(record.compute_multiplier_score, mult_score),
                        "quantitative_claims": list(dict.fromkeys([*record.quantitative_claims, *claims])),
                        "updated_at": datetime.now(UTC).isoformat(),
                    }
                )

        if persist:
            self._store.upsert_papers([record])
            with contextlib.suppress(Exception):
                self._persist_to_db_feed([record])
        return record

    def _compute_lab_axis_priorities(
        self,
    ) -> tuple[dict[str, float], list[str], list[str], str]:
        """Compute live axis priority weights from headroom attribution, saturation, and incidents."""
        weights: dict[str, float] = {ax.value: 0.45 for ax in ExperimentAxis}
        top_headroom_axes: list[str] = []
        saturated_axes: list[str] = []
        context_snippets: list[str] = []

        if self._telemetry is not None:
            with contextlib.suppress(Exception):
                hr = compute_headroom_attribution(self._telemetry, self._archive)
                for rank_idx, arena_name in enumerate(hr.ranked_opportunities):
                    arena = hr.arenas.get(arena_name)
                    mapped = _ARENA_TO_AXES.get(arena_name, ())
                    raw_score = arena.score if arena is not None else 0.5
                    boost = max(0.25, 1.0 - 0.14 * rank_idx) * min(1.0, max(0.3, raw_score))
                    for ax in mapped:
                        weights[ax] = max(weights.get(ax, 0.45), round(boost, 4))
                        if ax not in top_headroom_axes and len(top_headroom_axes) < 4:
                            top_headroom_axes.append(ax)
                    drag_note = (
                        arena.top_drag or arena.recommended_action
                        if arena is not None
                        else None
                    )
                    if drag_note and len(context_snippets) < 3:
                        context_snippets.append(f"{arena_name}: {drag_note}")

        with contextlib.suppress(Exception):
            sat = compute_thread_saturation(self._db)
            for th in sat.saturated_threads:
                if th.should_pivot:
                    if th.axis not in saturated_axes:
                        saturated_axes.append(th.axis)
                    weights[th.axis] = max(0.15, weights.get(th.axis, 0.45) * 0.65)
            for pivot_ax in sat.recommended_pivot_axes:
                weights[pivot_ax] = min(1.0, weights.get(pivot_ax, 0.45) + 0.15)
                if pivot_ax not in top_headroom_axes and len(top_headroom_axes) < 4:
                    top_headroom_axes.append(pivot_ax)

        with self._db.session() as sess:
            open_incidents = list(
                sess.scalars(
                    sa.select(Incident)
                    .where(Incident.status != "resolved")
                    .order_by(Incident.last_seen_at.desc())
                    .limit(10)
                )
            )
        for inc in open_incidents:
            cat = (inc.category or "").lower()
            if any(k in cat for k in ("nan", "precision", "overflow", "stability")):
                weights["precision_stability"] = min(1.0, weights.get("precision_stability", 0.5) + 0.20)
            elif any(k in cat for k in ("oom", "memory")):
                weights["attention"] = min(1.0, weights.get("attention", 0.5) + 0.15)
                weights["precision_stability"] = min(1.0, weights.get("precision_stability", 0.5) + 0.12)
            elif any(k in cat for k in ("kernel", "perf", "compile")):
                weights["kernels"] = min(1.0, weights.get("kernels", 0.5) + 0.20)
            if len(context_snippets) < 5:
                context_snippets.append(f"Open incident [{inc.category}]: {inc.title}")

        return weights, top_headroom_axes, saturated_axes, " | ".join(context_snippets)

    def recommend_papers(
        self,
        *,
        goal: str = "",
        focus: ArxivFocusPreset | None = "compute_multipliers",
        target_axis: str | None = None,
        include_live_search: bool = False,
        max_live_results: int = 12,
        top_k: int = 8,
        persist: bool = True,
    ) -> PaperRecommendationBatch:
        """Rank papers for compute-multiplier potential, live headroom alignment, and archive novelty."""
        if include_live_search:
            self.search_and_ingest_arxiv(
                query=goal,
                focus=focus,
                max_results=max_live_results,
                persist=persist,
            )

        candidates = self._store.list_papers(axis=target_axis, limit=250)
        axis_weights, top_headroom_axes, saturated_axes, lab_context = self._compute_lab_axis_priorities()

        goal_text = " ".join(
            part
            for part in (
                goal.strip(),
                str(ARXIV_FOCUS_PRESETS[focus]["description"]) if focus and focus in ARXIV_FOCUS_PRESETS else "",
                lab_context,
            )
            if part
        )
        goal_vec = self._embedder.embed(goal_text) if goal_text else None

        recs: list[PaperRecommendationRecord] = []
        for paper in candidates:
            primary_axis = (
                target_axis.strip().lower()
                if target_axis and target_axis.strip().lower() in _AXIS_BY_STR
                else _primary_axis_for_paper(paper)
            )
            axis_enum = _AXIS_BY_STR.get(primary_axis, ExperimentAxis.ARCHITECTURE)

            paper_axes = paper.axis_tags or [primary_axis]
            headroom_align = max((axis_weights.get(ax, 0.45) for ax in paper_axes), default=0.45)
            if target_axis and target_axis.strip().lower() in {a.lower() for a in paper_axes}:
                headroom_align = min(1.0, headroom_align + 0.20)

            paper_text = f"{paper.title}. {paper.abstract} {' '.join(paper.mechanism_tags)}"
            goal_sim = (
                max(0.0, cosine_similarity(goal_vec, self._embedder.embed(paper_text)))
                if goal_vec is not None
                else 0.5
            )
            community_bonus = (
                min(0.15, 0.04 * math.log1p(paper.hf_upvotes)) if paper.hf_upvotes and paper.hf_upvotes > 0 else 0.0
            )

            prior = self._archive.check_idea_prior_art(
                PriorArtQuery(
                    title=paper.title[:160],
                    hypothesis=paper.abstract[:400] or paper.title,
                    axis=axis_enum,
                    diff_categories=list(dict.fromkeys([*paper.axis_tags, *paper.mechanism_tags]))[:8],
                )
            )
            closest_code = prior.closest_precedents[0].short_code if prior.closest_precedents else None
            if prior.classification == "already_done":
                novelty = 0.15
            elif prior.classification == "closest_precedent_found":
                novelty = 0.68
            else:
                novelty = 1.0

            overall = min(
                1.0,
                round(
                    0.38 * paper.compute_multiplier_score
                    + 0.24 * headroom_align
                    + 0.20 * novelty
                    + 0.18 * min(1.0, goal_sim + community_bonus),
                    4,
                ),
            )
            mech = _infer_multiplier_mechanism(paper)
            rec_id = compute_recommendation_id(
                kind="single_paper",
                source_paper_ids=[paper.paper_id],
                source_experiment_ids=[],
                target_axis=primary_axis,
            )

            synergy_parts = [
                f"Compute-multiplier score {paper.compute_multiplier_score:.2f} ({mech}).",
                f"Matches axis '{primary_axis}' (headroom alignment {headroom_align:.2f}).",
            ]
            if paper.mechanism_tags:
                synergy_parts.append(f"Mechanisms: {', '.join(paper.mechanism_tags[:5])}.")
            if closest_code:
                synergy_parts.append(f"Closest archive precedent: {closest_code} ({prior.classification}).")

            snippet = paper.abstract[:260].strip()
            hypothesis = (
                f"Test '{paper.title}' ({paper.arxiv_id or paper.paper_id}) as a {mech} compute multiplier "
                f"on axis '{primary_axis}': {snippet}"
            )

            recs.append(
                PaperRecommendationRecord(
                    recommendation_id=rec_id,
                    kind="single_paper",
                    source_paper_ids=[paper.paper_id],
                    source_paper_titles=[paper.title],
                    source_experiment_ids=[],
                    title=f"Try: {paper.title[:110]}",
                    hypothesis=hypothesis,
                    target_axis=primary_axis,
                    diff_categories=list(dict.fromkeys([*paper.axis_tags, *paper.mechanism_tags]))[:8],
                    multiplier_mechanism=mech,
                    synergy_rationale=" ".join(synergy_parts),
                    interaction_risks=_detect_interaction_risks([paper]),
                    expected_multiplier_hint=_estimate_multiplier_hint([paper], is_combo=False),
                    compute_multiplier_score=paper.compute_multiplier_score,
                    headroom_alignment_score=round(headroom_align, 4),
                    novelty_score=round(novelty, 4),
                    overall_score=overall,
                    prior_art_classification=prior.classification,
                    closest_experiment_short_code=closest_code,
                    created_by="recommender",
                )
            )

        recs.sort(key=lambda r: (r.overall_score, r.compute_multiplier_score), reverse=True)
        top_recs = recs[: max(1, top_k)]
        if persist and top_recs:
            top_recs = self._store.save_recommendations(top_recs)

        return PaperRecommendationBatch(
            goal=goal,
            focus=focus,
            top_headroom_axes=top_headroom_axes,
            saturated_axes=saturated_axes,
            candidate_papers_evaluated=len(candidates),
            recommendations=top_recs,
        )

    def _refine_combo_with_llm(
        self,
        papers: Sequence[AcademicPaperRecord],
        *,
        archive_exp: Experiment | None,
        goal: str,
        fallback_rec: PaperRecommendationRecord,
    ) -> PaperRecommendationRecord:
        if self._router is None:
            return fallback_rec
        paper_ctx = [
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "axis_tags": p.axis_tags,
                "mechanism_tags": p.mechanism_tags,
                "quantitative_claims": p.quantitative_claims,
                "abstract": p.abstract[:700],
            }
            for p in papers
        ]
        exp_ctx = (
            {
                "short_code": archive_exp.short_code,
                "title": archive_exp.title,
                "axis": archive_exp.axis,
                "hypothesis": archive_exp.hypothesis[:400],
            }
            if archive_exp is not None
            else None
        )
        prompt = (
            "Synthesize a concrete, falsifiable pretraining experiment combining the following ML papers "
            "(and confirmed baseline experiment if provided) to maximize compute-multiplier value per FLOP.\n"
            f"Research goal: {goal or 'maximize value per FLOP on pretraining frontier'}\n"
            f"Papers: {json.dumps(paper_ctx, indent=2)}\n"
            f"Confirmed baseline experiment: {json.dumps(exp_ctx, indent=2)}\n"
            'Return strict JSON with keys: "title", "hypothesis", "synergy_rationale", '
            '"interaction_risks" (list of strings), "expected_multiplier_hint".'
        )
        req = ModelCompletionRequest(
            messages=[
                ChatMessage(
                    role="system",
                    content="You are ReiShI's research synthesizer. Output strict JSON only.",
                ),
                ChatMessage(role="user", content=prompt),
            ],
            temperature=0.2,
        )
        try:
            resp = self._router.complete_for_role("strategist", req)
        except ProviderError:
            return fallback_rec
        parsed = _extract_json_object(resp.content)
        if not parsed:
            return fallback_rec
        updates: dict[str, Any] = {}
        if isinstance(parsed.get("title"), str) and parsed["title"].strip():
            updates["title"] = parsed["title"].strip()[:160]
        if isinstance(parsed.get("hypothesis"), str) and parsed["hypothesis"].strip():
            updates["hypothesis"] = parsed["hypothesis"].strip()[:1200]
        if isinstance(parsed.get("synergy_rationale"), str) and parsed["synergy_rationale"].strip():
            updates["synergy_rationale"] = parsed["synergy_rationale"].strip()[:800]
        if isinstance(parsed.get("expected_multiplier_hint"), str) and parsed["expected_multiplier_hint"].strip():
            updates["expected_multiplier_hint"] = parsed["expected_multiplier_hint"].strip()[:300]
        if isinstance(parsed.get("interaction_risks"), list):
            clean_risks = [str(x).strip() for x in parsed["interaction_risks"] if str(x).strip()]
            if clean_risks:
                updates["interaction_risks"] = clean_risks[:6]
        return fallback_rec.model_copy(update=updates) if updates else fallback_rec

    def _build_combo_recommendation(
        self,
        papers: Sequence[AcademicPaperRecord],
        *,
        archive_exp: Experiment | None,
        archive_m_flop: float | None,
        axis_weights: dict[str, float],
        goal: str,
        use_llm: bool,
        created_by: str,
    ) -> PaperRecommendationRecord:
        primary_axes = [_primary_axis_for_paper(p) for p in papers]
        unique_axes = list(dict.fromkeys(primary_axes))
        if archive_exp is not None and archive_exp.axis not in unique_axes:
            unique_axes.append(archive_exp.axis)

        pair_key = frozenset(unique_axes[:2]) if len(unique_axes) >= 2 else frozenset()
        synergy_meta = _SYNERGY_AXIS_PAIRS.get(pair_key)
        same_axis = len(papers) >= 2 and len(set(primary_axes)) == 1

        kind: RecommendationKind
        if archive_exp is not None and len(papers) == 1:
            kind = "paper_x_archive"
            target_axis = primary_axes[0]
            synergy_score = synergy_meta[0] if synergy_meta else 0.82
            mech: MultiplierMechanism = (
                synergy_meta[1] if synergy_meta else _infer_multiplier_mechanism(papers[0])
            )
            m_str = f" (M_FLOP={archive_m_flop:.2f}x)" if archive_m_flop is not None else ""
            title = f"Mix: {papers[0].title[:65]} x {archive_exp.short_code}"
            hypothesis = (
                f"Stack '{papers[0].title}' ({papers[0].arxiv_id or papers[0].paper_id}, "
                f"mechanisms={', '.join(papers[0].mechanism_tags[:3]) or target_axis}) onto confirmed "
                f"baseline {archive_exp.short_code} ('{archive_exp.title[:70]}'{m_str}) to test "
                f"multiplicative {mech} compute-efficiency gains at matched FLOPs."
            )
            synergy_rationale = (
                synergy_meta[2]
                if synergy_meta
                else f"Applies external mechanism from {papers[0].paper_id} directly onto confirmed frontier ingredient {archive_exp.short_code}."
            )
        else:
            kind = "cross_paper_combo"
            target_axis = max(unique_axes, key=lambda ax: axis_weights.get(ax, 0.45))
            synergy_score = synergy_meta[0] if synergy_meta else (0.58 if same_axis else 0.80)
            mech = synergy_meta[1] if synergy_meta else _infer_multiplier_mechanism(papers[0])
            short_titles = [p.title[:48].rstrip(" .:-") for p in papers[:3]]
            title = "Cross-Paper Mix: " + " + ".join(short_titles)
            paper_refs = ", ".join(
                f"{p.arxiv_id or p.paper_id} [{', '.join(p.mechanism_tags[:2]) or _primary_axis_for_paper(p)}]"
                for p in papers
            )
            goal_clause = f" Targeting: {goal.strip()}." if goal.strip() else ""
            hypothesis = (
                f"Combine complementary techniques across {paper_refs} on primary axis '{target_axis}' "
                f"to compound {mech} compute multipliers; compare single-paper ablations vs full stack "
                f"against the active iso-FLOP frontier anchor.{goal_clause}"
            )
            synergy_rationale = (
                synergy_meta[2]
                if synergy_meta
                else (
                    "Combines two same-axis proposals into a unified ablation matrix to isolate winner + stacking delta."
                    if same_axis
                    else f"Combines orthogonal axes ({' x '.join(unique_axes[:3])}) for compounding compute efficiency."
                )
            )

        diff_cats = list(
            dict.fromkeys(
                [
                    *unique_axes,
                    *(m for p in papers for m in p.mechanism_tags),
                ]
            )
        )[:10]
        axis_enum = _AXIS_BY_STR.get(target_axis, ExperimentAxis.ARCHITECTURE)
        prior = self._archive.check_idea_prior_art(
            PriorArtQuery(
                title=title[:160],
                hypothesis=hypothesis[:500],
                axis=axis_enum,
                diff_categories=diff_cats,
            )
        )
        closest_code = prior.closest_precedents[0].short_code if prior.closest_precedents else None
        novelty = (
            0.20
            if prior.classification == "already_done"
            else (0.72 if prior.classification == "closest_precedent_found" else 1.0)
        )
        mult_score = min(
            1.0,
            round(
                sum(p.compute_multiplier_score for p in papers) / max(1, len(papers))
                + (0.10 if not same_axis else 0.0),
                4,
            ),
        )
        headroom_align = max((axis_weights.get(ax, 0.45) for ax in unique_axes), default=0.5)
        overall = min(
            1.0,
            round(
                0.34 * mult_score
                + 0.28 * synergy_score
                + 0.20 * headroom_align
                + 0.18 * novelty,
                4,
            ),
        )
        src_exp_ids = [archive_exp.experiment_id] if archive_exp is not None else []
        rec = PaperRecommendationRecord(
            recommendation_id=compute_recommendation_id(
                kind=kind,
                source_paper_ids=[p.paper_id for p in papers],
                source_experiment_ids=src_exp_ids,
                target_axis=target_axis,
            ),
            kind=kind,
            source_paper_ids=[p.paper_id for p in papers],
            source_paper_titles=[p.title for p in papers],
            source_experiment_ids=src_exp_ids,
            title=title[:160],
            hypothesis=hypothesis,
            target_axis=target_axis,
            diff_categories=diff_cats,
            multiplier_mechanism=mech,
            synergy_rationale=synergy_rationale,
            interaction_risks=_detect_interaction_risks(
                papers,
                same_axis=same_axis,
                archive_axis=archive_exp.axis if archive_exp else None,
            ),
            expected_multiplier_hint=_estimate_multiplier_hint(papers, is_combo=True),
            compute_multiplier_score=mult_score,
            headroom_alignment_score=round(headroom_align, 4),
            novelty_score=round(novelty, 4),
            overall_score=overall,
            prior_art_classification=prior.classification,
            closest_experiment_short_code=closest_code,
            created_by=created_by,
        )
        if use_llm:
            rec = self._refine_combo_with_llm(
                papers,
                archive_exp=archive_exp,
                goal=goal,
                fallback_rec=rec,
            )
        return rec

    def _top_confirmed_experiments(self, limit: int = 6) -> list[tuple[Experiment, float | None]]:
        with self._db.session() as sess:
            exps = list(
                sess.scalars(
                    sa.select(Experiment)
                    .where(Experiment.verdict == "confirmed", Experiment.is_confounded.is_(False))
                    .order_by(Experiment.created_at.desc())
                    .limit(30)
                )
            )
            if not exps:
                return []
            exp_ids = [e.experiment_id for e in exps]
            runs = list(
                sess.scalars(
                    sa.select(Run).where(
                        Run.experiment_id.in_(exp_ids),
                        Run.status == "completed",
                    )
                )
            )
        best_m: dict[str, float] = {}
        for r in runs:
            if r.m_flop is not None and math.isfinite(r.m_flop):
                prev = best_m.get(r.experiment_id)
                if prev is None or r.m_flop > prev:
                    best_m[r.experiment_id] = float(r.m_flop)
        ranked = [(e, best_m.get(e.experiment_id)) for e in exps]
        ranked.sort(key=lambda pair: (pair[1] is not None, pair[1] or 0.0), reverse=True)
        return ranked[:limit]

    def synthesize_cross_paper_recommendations(
        self,
        *,
        paper_ids: Sequence[str] | None = None,
        goal: str = "",
        target_axes: Sequence[str] | None = None,
        combine_with_archive: bool = True,
        max_combos: int = 4,
        use_llm: bool = False,
        enqueue_to_inbox: bool = False,
        persist: bool = True,
        created_by: str = "synthesizer",
    ) -> PaperRecommendationBatch:
        """Mix complementary ideas across multiple arXiv papers and/or confirmed archive experiments."""
        axis_weights, top_headroom_axes, saturated_axes, _ = self._compute_lab_axis_priorities()
        confirmed_exps = self._top_confirmed_experiments(limit=6) if combine_with_archive else []

        combos: list[PaperRecommendationRecord] = []
        evaluated = 0

        if paper_ids:
            resolved: list[AcademicPaperRecord] = []
            for pid in paper_ids:
                rec = self._store.get_paper(pid)
                if rec is None and canonical_arxiv_id(pid):
                    rec = self.fetch_paper_details(pid, fetch_sections=False, persist=persist)
                if rec is not None and all(r.paper_id != rec.paper_id for r in resolved):
                    resolved.append(rec)
            if not resolved:
                raise LookupError("None of the requested paper_ids were found in the literature store or arXiv.")
            evaluated = len(resolved)
            if len(resolved) >= 2:
                combos.append(
                    self._build_combo_recommendation(
                        resolved[:4],
                        archive_exp=None,
                        archive_m_flop=None,
                        axis_weights=axis_weights,
                        goal=goal,
                        use_llm=use_llm,
                        created_by=created_by,
                    )
                )
            if combine_with_archive and confirmed_exps:
                best_exp, best_m = confirmed_exps[0]
                combos.append(
                    self._build_combo_recommendation(
                        [resolved[0]],
                        archive_exp=best_exp,
                        archive_m_flop=best_m,
                        axis_weights=axis_weights,
                        goal=goal,
                        use_llm=use_llm,
                        created_by=created_by,
                    )
                )
        else:
            all_papers = self._store.list_papers(limit=120)
            if target_axes:
                wanted = {a.strip().lower() for a in target_axes if a.strip()}
                filtered = [
                    p for p in all_papers if wanted & {t.lower() for t in p.axis_tags}
                ]
                pool = filtered if len(filtered) >= 2 else all_papers
            else:
                pool = all_papers
            pool = pool[:24]
            evaluated = len(pool)

            # 1. Cross-paper complementary pairs (prefer distinct synergistic axes)
            scored_pairs: list[tuple[float, AcademicPaperRecord, AcademicPaperRecord]] = []
            for i in range(len(pool)):
                for j in range(i + 1, len(pool)):
                    pa, pb = pool[i], pool[j]
                    ax_a = _primary_axis_for_paper(pa)
                    ax_b = _primary_axis_for_paper(pb)
                    same_ax = ax_a == ax_b
                    pair_key = frozenset({ax_a, ax_b})
                    syn = _SYNERGY_AXIS_PAIRS.get(pair_key)
                    syn_w = syn[0] if syn else (0.50 if same_ax else 0.78)
                    mech_overlap = len(set(pa.mechanism_tags) & set(pb.mechanism_tags))
                    diversity_penalty = 0.12 * mech_overlap
                    pair_score = (
                        syn_w
                        + 0.45 * (pa.compute_multiplier_score + pb.compute_multiplier_score)
                        + 0.25 * max(axis_weights.get(ax_a, 0.45), axis_weights.get(ax_b, 0.45))
                        - diversity_penalty
                    )
                    scored_pairs.append((pair_score, pa, pb))
            scored_pairs.sort(key=lambda item: item[0], reverse=True)

            used_pair_keys: set[tuple[str, str]] = set()
            target_cross = max(1, max_combos - (1 if confirmed_exps else 0))
            for _, pa, pb in scored_pairs:
                key = (min(pa.paper_id, pb.paper_id), max(pa.paper_id, pb.paper_id))
                if key in used_pair_keys:
                    continue
                used_pair_keys.add(key)
                combos.append(
                    self._build_combo_recommendation(
                        [pa, pb],
                        archive_exp=None,
                        archive_m_flop=None,
                        axis_weights=axis_weights,
                        goal=goal,
                        use_llm=use_llm,
                        created_by=created_by,
                    )
                )
                if len(combos) >= target_cross:
                    break

            # 2. Paper x Confirmed Archive Experiment synthesis
            if combine_with_archive and confirmed_exps and pool:
                for p in pool[:4]:
                    p_axis = _primary_axis_for_paper(p)
                    # Prefer pairing with a confirmed experiment on an orthogonal axis
                    chosen_exp = next(
                        ((e, m) for e, m in confirmed_exps if e.axis != p_axis),
                        confirmed_exps[0],
                    )
                    combos.append(
                        self._build_combo_recommendation(
                            [p],
                            archive_exp=chosen_exp[0],
                            archive_m_flop=chosen_exp[1],
                            axis_weights=axis_weights,
                            goal=goal,
                            use_llm=use_llm,
                            created_by=created_by,
                        )
                    )
                    if len(combos) >= max_combos:
                        break

        combos.sort(key=lambda r: (r.overall_score, r.compute_multiplier_score), reverse=True)
        combos = combos[: max(1, max_combos)]

        if persist and combos:
            combos = self._store.save_recommendations(combos)

        if enqueue_to_inbox and combos:
            queued_out: list[PaperRecommendationRecord] = []
            for combo_rec in combos:
                queued_out.append(self.queue_recommendation_to_inbox(combo_rec.recommendation_id))
            combos = queued_out

        return PaperRecommendationBatch(
            goal=goal,
            focus=None,
            top_headroom_axes=top_headroom_axes,
            saturated_axes=saturated_axes,
            candidate_papers_evaluated=evaluated,
            recommendations=combos,
        )

    def queue_recommendation_to_inbox(
        self,
        recommendation_id: str,
        *,
        priority_override: int | None = None,
    ) -> PaperRecommendationRecord:
        """Promote a stored paper recommendation into `reishi.idea_inbox` with full paper lineage."""
        rec = self._store.get_recommendation(recommendation_id)
        if rec is None:
            raise LookupError(f"Paper recommendation '{recommendation_id}' not found.")
        if rec.linked_idea_id and rec.status == "queued":
            return rec

        axis_enum = _AXIS_BY_STR.get(rec.target_axis, ExperimentAxis.ARCHITECTURE)
        priority = (
            max(1, min(100, int(priority_override)))
            if priority_override is not None
            else max(1, min(100, round(rec.overall_score * 100)))
        )
        papers_tag = ", ".join(rec.source_paper_ids)
        exp_tag = f" | baseline_experiments: {', '.join(rec.source_experiment_ids)}" if rec.source_experiment_ids else ""
        description = (
            f"{rec.hypothesis}\n\n"
            f"Synergy: {rec.synergy_rationale}\n"
            f"Multiplier hint ({rec.multiplier_mechanism}): {rec.expected_multiplier_hint}\n"
            f"Risks: {'; '.join(rec.interaction_risks)}\n"
            f"[recommendation_id: {rec.recommendation_id} | papers: {papers_tag}{exp_tag}]"
        )
        idea = self._archive.enqueue_idea(
            IdeaCreate(
                title=rec.title[:180],
                description=description,
                axis=axis_enum,
                source="external_literature",
                priority=priority,
            )
        )
        updated = self._store.update_recommendation(
            rec.recommendation_id,
            status="queued",
            linked_idea_id=idea.idea_id,
        )
        return updated or rec

    def dismiss_recommendation(self, recommendation_id: str) -> PaperRecommendationRecord:
        """Mark a recommendation as dismissed (recorded as negative preference signal in exports)."""
        updated = self._store.update_recommendation(recommendation_id, status="dismissed")
        if updated is None:
            raise LookupError(f"Paper recommendation '{recommendation_id}' not found.")
        return updated


__all__ = [
    "ArxivSearchResult",
    "LiteratureRecommender",
    "PaperRecommendationBatch",
]
