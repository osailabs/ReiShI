"""Persistent, S3-mirrored Academic Paper & Cross-Paper Recommendation Knowledge Store.

Stores rich arXiv / Hugging Face Daily Papers metadata (abstracts, authors, categories,
mechanism tags, compute-multiplier signals, optional ar5iv extracted sections) and
generated single-paper / cross-paper / paper-x-archive recommendations with lineage links
back to `idea_inbox` and `experiments` for RSI dataset export & recommender training.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.common.provenance import compute_sha256_hex
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy, create_artifact_store

LITERATURE_SCHEMA_VERSION = "reishi.literature.v1"
LITERATURE_REL_DIR = "data/literature"
LITERATURE_ARTIFACT_PREFIX = "literature"

ComputeMultiplierCategory = Literal[
    "flop_efficiency",
    "sample_token_efficiency",
    "scaling_law_gain",
    "wallclock_kernel",
    "precision_quantization",
    "memory_kv_compression",
    "parameter_efficiency",
    "data_curriculum",
]

MultiplierMechanism = Literal[
    "shift",
    "slope",
    "wallclock",
    "memory_kv",
    "data_efficiency",
    "stability",
]

RecommendationKind = Literal[
    "single_paper",
    "cross_paper_combo",
    "paper_x_archive",
]

RecommendationStatus = Literal[
    "proposed",
    "queued",
    "dismissed",
]

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ComputeMultiplierSignal(_StrictModel):
    """Structured compute-multiplier signal detected in a paper's abstract or sections."""

    category: ComputeMultiplierCategory
    matched_terms: list[str] = Field(default_factory=list)
    quantitative_claims: list[str] = Field(default_factory=list)
    score: float = Field(ge=0.0, le=1.0)


class PaperSectionExtract(_StrictModel):
    """Bounded text extract of a high-signal paper section (e.g. Method, Scaling, Experiments)."""

    section_title: str = Field(min_length=1)
    content: str = Field(default="")


class AcademicPaperRecord(_StrictModel):
    """Full structured record for an ingested arXiv / HF / external ML paper."""

    schema_version: str = LITERATURE_SCHEMA_VERSION
    paper_id: str = Field(min_length=1)
    arxiv_id: str | None = None
    source_kind: str = "arxiv"
    external_url: str = Field(min_length=1)
    pdf_url: str | None = None
    ar5iv_url: str | None = None
    title: str = Field(min_length=1)
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    published_at: str | None = None
    axis_tags: list[str] = Field(default_factory=list)
    mechanism_tags: list[str] = Field(default_factory=list)
    compute_multiplier_signals: list[ComputeMultiplierSignal] = Field(default_factory=list)
    compute_multiplier_score: float = Field(default=0.0, ge=0.0, le=1.0)
    quantitative_claims: list[str] = Field(default_factory=list)
    hf_upvotes: int | None = None
    extracted_sections: list[PaperSectionExtract] = Field(default_factory=list)
    distilled_hypotheses: list[dict[str, object]] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    ingested_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class PaperRecommendationRecord(_StrictModel):
    """Ranked single-paper, cross-paper combo, or paper-x-archive experiment recommendation."""

    schema_version: str = LITERATURE_SCHEMA_VERSION
    recommendation_id: str = Field(min_length=1)
    kind: RecommendationKind
    source_paper_ids: list[str] = Field(default_factory=list)
    source_paper_titles: list[str] = Field(default_factory=list)
    source_experiment_ids: list[str] = Field(default_factory=list)
    title: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    target_axis: str = Field(min_length=1)
    diff_categories: list[str] = Field(default_factory=list)
    multiplier_mechanism: MultiplierMechanism = "shift"
    synergy_rationale: str = ""
    interaction_risks: list[str] = Field(default_factory=list)
    expected_multiplier_hint: str = ""
    compute_multiplier_score: float = Field(default=0.0, ge=0.0, le=1.0)
    headroom_alignment_score: float = Field(default=0.0, ge=0.0, le=1.0)
    novelty_score: float = Field(default=0.5, ge=0.0, le=1.0)
    overall_score: float = Field(default=0.0, ge=0.0, le=1.0)
    prior_art_classification: str = "genuinely_novel"
    closest_experiment_short_code: str | None = None
    linked_idea_id: str | None = None
    linked_experiment_id: str | None = None
    status: RecommendationStatus = "proposed"
    created_by: str = "recommender"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def canonical_arxiv_id(raw: str | None) -> str | None:
    """Normalize an arXiv identifier or URL to canonical base ID (e.g. `2502.12345`)."""
    if not raw:
        return None
    match = _ARXIV_ID_RE.search(raw.strip())
    if match:
        return match.group(1)
    return None


def canonical_paper_id(*, arxiv_id: str | None = None, external_url: str = "") -> str:
    """Return a deterministic canonical paper ID (`arxiv:<id>` or `lit:<hash>`)."""
    norm = canonical_arxiv_id(arxiv_id or external_url)
    if norm:
        return f"arxiv:{norm}"
    return f"lit:{compute_sha256_hex(external_url.strip().lower())[:16]}"


def compute_recommendation_id(
    *,
    kind: RecommendationKind,
    source_paper_ids: Sequence[str],
    source_experiment_ids: Sequence[str],
    target_axis: str,
) -> str:
    """Compute a deterministic recommendation ID from its parent papers, experiments, and axis."""
    payload = "|".join(
        [
            kind,
            ",".join(sorted(set(source_paper_ids))),
            ",".join(sorted(set(source_experiment_ids))),
            target_axis.strip().lower(),
        ]
    )
    return f"prec_{compute_sha256_hex(payload)[:16]}"


def normalize_db_source_kind(source_kind: str) -> str:
    """Map rich connector source kinds into `reishi.external_literature_feed` CHECK values."""
    cleaned = source_kind.strip().lower()
    if cleaned in {"arxiv", "blog", "repo_kernel", "open_weights"}:
        return cleaned
    if cleaned in {"github_repo", "kernel_release"}:
        return "repo_kernel"
    if cleaned in {"hf_release", "hf_daily_papers"}:
        return "arxiv" if cleaned == "hf_daily_papers" else "open_weights"
    return "blog"


def _merge_str_lists(existing: Sequence[str], incoming: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in (*existing, *incoming):
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged


class LiteratureKnowledgeStore:
    """Thread-safe local + optional S3-mirrored store for rich papers and recommendations."""

    def __init__(
        self,
        cfg: ReishiConfig | None = None,
        *,
        base_dir: Path | None = None,
        store_dir: Path | None = None,
        artifact_store: ArtifactStore | None = None,
        sync_to_artifact_store: bool = True,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._sync_enabled = sync_to_artifact_store

        if store_dir is not None:
            self._store_dir = store_dir.resolve()
        elif cfg is not None:
            self._store_dir = resolve_path(LITERATURE_REL_DIR, base_dir)
        else:
            root = base_dir if base_dir is not None else Path.cwd()
            self._store_dir = (root / LITERATURE_REL_DIR).resolve()

        self._artifact_store = artifact_store
        if (
            self._artifact_store is None
            and sync_to_artifact_store
            and cfg is not None
            and cfg.profile.mode == StorageMode.REMOTE
        ):
            with contextlib.suppress(Exception):
                self._artifact_store = create_artifact_store(cfg, base_dir=base_dir)

        self._lock = threading.Lock()
        self._hydrated_remote = False

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    @property
    def papers_path(self) -> Path:
        return self._store_dir / "papers.jsonl"

    @property
    def recommendations_path(self) -> Path:
        return self._store_dir / "recommendations.jsonl"

    def _hydrate_from_remote_locked(self) -> None:
        if self._hydrated_remote or self._artifact_store is None:
            return
        self._hydrated_remote = True
        for filename in ("papers.jsonl", "recommendations.jsonl"):
            local_file = self._store_dir / filename
            if local_file.is_file():
                continue
            key = f"{LITERATURE_ARTIFACT_PREFIX}/{filename}"
            with contextlib.suppress(Exception):
                raw = self._artifact_store.get_bytes(key)
                if raw:
                    self._store_dir.mkdir(parents=True, exist_ok=True)
                    atomic_write_text(local_file, raw.decode("utf-8"))

    def _sync_file_to_remote_locked(self, local_file: Path) -> None:
        if not self._sync_enabled or self._artifact_store is None or not local_file.is_file():
            return
        key = f"{LITERATURE_ARTIFACT_PREFIX}/{local_file.name}"
        with contextlib.suppress(Exception):
            self._artifact_store.put_bytes(
                key,
                local_file.read_bytes(),
                retention_policy=RetentionPolicy.MILESTONE,
                metadata={"kind": "literature_store", "filename": local_file.name},
            )

    def _load_papers_map_locked(self) -> dict[str, AcademicPaperRecord]:
        self._hydrate_from_remote_locked()
        records: dict[str, AcademicPaperRecord] = {}
        if not self.papers_path.is_file():
            return records
        with contextlib.suppress(OSError):
            for raw_line in self.papers_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                with contextlib.suppress(Exception):
                    rec = AcademicPaperRecord.model_validate_json(line)
                    records[rec.paper_id] = rec
        return records

    def _save_papers_map_locked(self, records: dict[str, AcademicPaperRecord]) -> None:
        self._store_dir.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            records.values(),
            key=lambda r: (r.published_at or "", r.ingested_at, r.paper_id),
            reverse=True,
        )
        payload = "".join(
            json.dumps(r.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            for r in ordered
        )
        atomic_write_text(self.papers_path, payload)
        self._sync_file_to_remote_locked(self.papers_path)

    def _load_recs_map_locked(self) -> dict[str, PaperRecommendationRecord]:
        self._hydrate_from_remote_locked()
        records: dict[str, PaperRecommendationRecord] = {}
        if not self.recommendations_path.is_file():
            return records
        with contextlib.suppress(OSError):
            for raw_line in self.recommendations_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                with contextlib.suppress(Exception):
                    rec = PaperRecommendationRecord.model_validate_json(line)
                    records[rec.recommendation_id] = rec
        return records

    def _save_recs_map_locked(self, records: dict[str, PaperRecommendationRecord]) -> None:
        self._store_dir.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            records.values(),
            key=lambda r: (r.overall_score, r.updated_at, r.recommendation_id),
            reverse=True,
        )
        payload = "".join(
            json.dumps(r.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            for r in ordered
        )
        atomic_write_text(self.recommendations_path, payload)
        self._sync_file_to_remote_locked(self.recommendations_path)

    def upsert_papers(self, papers: Iterable[AcademicPaperRecord]) -> tuple[int, int]:
        """Upsert papers (merging richer fields like sections, upvotes, and queries).

        Returns `(created_count, updated_count)`.
        """
        incoming_list = list(papers)
        if not incoming_list:
            return 0, 0
        now_iso = datetime.now(UTC).isoformat()
        with self._lock:
            existing = self._load_papers_map_locked()
            created = 0
            updated = 0
            for item in incoming_list:
                prev = existing.get(item.paper_id)
                if prev is None:
                    existing[item.paper_id] = item.model_copy(update={"updated_at": now_iso})
                    created += 1
                else:
                    merged_sections = (
                        list(item.extracted_sections)
                        if item.extracted_sections
                        else list(prev.extracted_sections)
                    )
                    merged_signals = (
                        list(item.compute_multiplier_signals)
                        if item.compute_multiplier_score >= prev.compute_multiplier_score
                        and item.compute_multiplier_signals
                        else list(prev.compute_multiplier_signals)
                    )
                    merged_upvotes = (
                        max(prev.hf_upvotes or 0, item.hf_upvotes or 0)
                        if (prev.hf_upvotes is not None or item.hf_upvotes is not None)
                        else None
                    )
                    merged_hyps = (
                        list(item.distilled_hypotheses)
                        if item.distilled_hypotheses
                        else list(prev.distilled_hypotheses)
                    )
                    existing[item.paper_id] = prev.model_copy(
                        update={
                            "arxiv_id": item.arxiv_id or prev.arxiv_id,
                            "pdf_url": item.pdf_url or prev.pdf_url,
                            "ar5iv_url": item.ar5iv_url or prev.ar5iv_url,
                            "title": item.title or prev.title,
                            "abstract": item.abstract if len(item.abstract) >= len(prev.abstract) else prev.abstract,
                            "authors": list(item.authors) if item.authors else list(prev.authors),
                            "categories": _merge_str_lists(prev.categories, item.categories),
                            "published_at": item.published_at or prev.published_at,
                            "axis_tags": _merge_str_lists(prev.axis_tags, item.axis_tags),
                            "mechanism_tags": _merge_str_lists(prev.mechanism_tags, item.mechanism_tags),
                            "compute_multiplier_signals": merged_signals,
                            "compute_multiplier_score": max(
                                prev.compute_multiplier_score, item.compute_multiplier_score
                            ),
                            "quantitative_claims": _merge_str_lists(
                                prev.quantitative_claims, item.quantitative_claims
                            ),
                            "hf_upvotes": merged_upvotes,
                            "extracted_sections": merged_sections,
                            "distilled_hypotheses": merged_hyps,
                            "search_queries": _merge_str_lists(prev.search_queries, item.search_queries),
                            "updated_at": now_iso,
                        }
                    )
                    updated += 1
            self._save_papers_map_locked(existing)
            return created, updated

    def get_paper(self, paper_id_or_arxiv_id: str) -> AcademicPaperRecord | None:
        cleaned = paper_id_or_arxiv_id.strip()
        if not cleaned:
            return None
        norm_arxiv = canonical_arxiv_id(cleaned)
        with self._lock:
            papers = self._load_papers_map_locked()
            if cleaned in papers:
                return papers[cleaned]
            if norm_arxiv:
                cand = f"arxiv:{norm_arxiv}"
                if cand in papers:
                    return papers[cand]
            for rec in papers.values():
                if rec.external_url == cleaned or (norm_arxiv and rec.arxiv_id == norm_arxiv):
                    return rec
        return None

    def list_papers(
        self,
        *,
        axis: str | None = None,
        mechanism: str | None = None,
        search: str | None = None,
        min_multiplier_score: float = 0.0,
        limit: int = 100,
    ) -> list[AcademicPaperRecord]:
        with self._lock:
            papers = list(self._load_papers_map_locked().values())

        axis_norm = axis.strip().lower() if axis and axis.strip() else None
        mech_norm = mechanism.strip().lower() if mechanism and mechanism.strip() else None
        q_tokens = [t for t in re.split(r"\s+", (search or "").strip().lower()) if t]

        filtered: list[AcademicPaperRecord] = []
        for rec in papers:
            if rec.compute_multiplier_score < min_multiplier_score:
                continue
            if axis_norm and axis_norm not in {t.lower() for t in rec.axis_tags}:
                continue
            if mech_norm and mech_norm not in {t.lower() for t in rec.mechanism_tags}:
                continue
            if q_tokens:
                hay = " ".join(
                    [
                        rec.title,
                        rec.abstract,
                        rec.arxiv_id or "",
                        " ".join(rec.authors),
                        " ".join(rec.axis_tags),
                        " ".join(rec.mechanism_tags),
                        " ".join(rec.quantitative_claims),
                    ]
                ).lower()
                if not all(tok in hay for tok in q_tokens):
                    continue
            filtered.append(rec)

        filtered.sort(
            key=lambda r: (
                round(r.compute_multiplier_score, 4),
                r.hf_upvotes or 0,
                r.published_at or "",
                r.ingested_at,
            ),
            reverse=True,
        )
        return filtered[: max(1, limit)]

    def save_recommendations(
        self, recs: Iterable[PaperRecommendationRecord]
    ) -> list[PaperRecommendationRecord]:
        """Persist or refresh recommendations while preserving linked idea/status state."""
        incoming = list(recs)
        if not incoming:
            return []
        now_iso = datetime.now(UTC).isoformat()
        with self._lock:
            existing = self._load_recs_map_locked()
            saved: list[PaperRecommendationRecord] = []
            for rec in incoming:
                prev = existing.get(rec.recommendation_id)
                if prev is not None:
                    merged = rec.model_copy(
                        update={
                            "linked_idea_id": rec.linked_idea_id or prev.linked_idea_id,
                            "linked_experiment_id": (
                                rec.linked_experiment_id or prev.linked_experiment_id
                            ),
                            "status": (
                                prev.status
                                if prev.status == "queued" and rec.status == "proposed"
                                else rec.status
                            ),
                            "created_at": prev.created_at,
                            "updated_at": now_iso,
                        }
                    )
                else:
                    merged = rec.model_copy(update={"updated_at": now_iso})
                existing[merged.recommendation_id] = merged
                saved.append(merged)
            self._save_recs_map_locked(existing)
            return saved

    def get_recommendation(self, recommendation_id: str) -> PaperRecommendationRecord | None:
        with self._lock:
            return self._load_recs_map_locked().get(recommendation_id.strip())

    def list_recommendations(
        self,
        *,
        kind: RecommendationKind | None = None,
        axis: str | None = None,
        status: RecommendationStatus | None = None,
        limit: int = 50,
    ) -> list[PaperRecommendationRecord]:
        with self._lock:
            recs = list(self._load_recs_map_locked().values())

        axis_norm = axis.strip().lower() if axis and axis.strip() else None
        out: list[PaperRecommendationRecord] = []
        for rec in recs:
            if kind is not None and rec.kind != kind:
                continue
            if axis_norm is not None and rec.target_axis.lower() != axis_norm:
                continue
            if status is not None and rec.status != status:
                continue
            out.append(rec)

        out.sort(key=lambda r: (r.overall_score, r.updated_at), reverse=True)
        return out[: max(1, limit)]

    def update_recommendation(
        self,
        recommendation_id: str,
        *,
        status: RecommendationStatus | None = None,
        linked_idea_id: str | None = None,
        linked_experiment_id: str | None = None,
    ) -> PaperRecommendationRecord | None:
        with self._lock:
            recs = self._load_recs_map_locked()
            prev = recs.get(recommendation_id.strip())
            if prev is None:
                return None
            updates: dict[str, object] = {"updated_at": datetime.now(UTC).isoformat()}
            if status is not None:
                updates["status"] = status
            if linked_idea_id is not None:
                updates["linked_idea_id"] = linked_idea_id
            if linked_experiment_id is not None:
                updates["linked_experiment_id"] = linked_experiment_id
            updated = prev.model_copy(update=updates)
            recs[updated.recommendation_id] = updated
            self._save_recs_map_locked(recs)
            return updated


__all__ = [
    "LITERATURE_ARTIFACT_PREFIX",
    "LITERATURE_REL_DIR",
    "LITERATURE_SCHEMA_VERSION",
    "AcademicPaperRecord",
    "ComputeMultiplierCategory",
    "ComputeMultiplierSignal",
    "LiteratureKnowledgeStore",
    "MultiplierMechanism",
    "PaperRecommendationRecord",
    "PaperSectionExtract",
    "RecommendationKind",
    "RecommendationStatus",
    "canonical_arxiv_id",
    "canonical_paper_id",
    "compute_recommendation_id",
    "normalize_db_source_kind",
]
