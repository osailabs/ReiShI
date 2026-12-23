"""External frontier literature ingester and hypothesis distiller (arXiv + GitHub releases)."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime
from types import TracebackType
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from reishi.common.enums import ExperimentAxis
from reishi.connectors.github_connector import GitHubReleaseRecord
from reishi.connectors.model_providers import (
    ChatMessage,
    ModelCompletionRequest,
    ModelProviderRouter,
    ProviderError,
)

LiteratureSourceKind = Literal["arxiv", "blog", "github_repo", "hf_release", "kernel_release"]

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ARXIV_ABS_PREFIX_RE = re.compile(r"^https?://arxiv\.org/abs/", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_AXIS_TAG_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "kernels",
        (
            "triton",
            "flashattention",
            "flash attention",
            "flash-attention",
            "cutlass",
            "cuda kernel",
            "kernel",
            "cute",
            "tma",
            "pallas",
            "mosaic",
            "fused",
        ),
    ),
    (
        "precision_stability",
        (
            "fp8",
            "fp4",
            "nvfp4",
            "mxfp8",
            "bf16",
            "quantiz",
            "mixed precision",
            "mixed-precision",
            "loss spike",
            "z-loss",
            "qk-norm",
            "numerical stability",
        ),
    ),
    (
        "optimizer_schedule",
        (
            "muon",
            "adamw",
            "adam",
            "soap",
            "lion",
            "schedule-free",
            "wsd",
            "learning rate",
            "lr schedule",
            "warmup",
            "cooldown",
            "momentum",
            "preconditioner",
        ),
    ),
    (
        "attention",
        (
            "attention",
            "flashattention",
            "flash attention",
            "mla",
            "gqa",
            "mqa",
            "rope",
            "rotary",
            "kv cache",
            "kv-cache",
            "sliding window",
            "sparse attention",
            "linear attention",
        ),
    ),
    (
        "architecture",
        (
            "moe",
            "mixture of experts",
            "mixture-of-experts",
            "transformer",
            "hybrid",
            "rmsnorm",
            "swiglu",
            "mamba",
            "state space",
            "architecture",
            "backbone",
        ),
    ),
    (
        "weight_space",
        (
            "weight average",
            "weight averaging",
            "model soup",
            "swa",
            "ema",
            "ties",
            "dare",
            "merging",
            "grokking",
            "svd",
            "spectral",
            "weight space",
            "weight-space",
        ),
    ),
    (
        "corpus",
        (
            "corpus",
            "dataset",
            "pretraining data",
            "data mixture",
            "curriculum",
            "deduplicat",
            "quality filter",
            "synthetic data",
            "primer",
            "tokenizer",
            "bpe",
        ),
    ),
    (
        "posttrain_rlvr",
        (
            "rlvr",
            "grpo",
            "ppo",
            "dpo",
            "rlhf",
            "sft",
            "post-training",
            "posttraining",
            "verifiable reward",
            "reasoning",
            "instruction tuning",
        ),
    ),
)

_AXIS_BY_TAG: dict[str, ExperimentAxis] = {
    "kernels": ExperimentAxis.KERNELS,
    "precision_stability": ExperimentAxis.PRECISION_STABILITY,
    "optimizer_schedule": ExperimentAxis.OPTIMIZER_SCHEDULE,
    "attention": ExperimentAxis.ATTENTION,
    "architecture": ExperimentAxis.ARCHITECTURE,
    "weight_space": ExperimentAxis.WEIGHT_SPACE,
    "corpus": ExperimentAxis.CORPUS,
    "posttrain_rlvr": ExperimentAxis.POSTTRAIN_RLVR,
}

_KERNEL_RELEASE_RE = re.compile(
    r"\b(triton|flash[\s-]?attention|cutlass|cuda|kernel|pallas|cute|xformers|fla)\b",
    re.IGNORECASE,
)

_MODEL_PARAM_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9._-]*(?:[\s-]+[A-Za-z0-9._-]+){0,2}[\s-]+\d+(?:\.\d+)?[BMKTbmt])\b"
)
_OPEN_WEIGHT_CUE_RE = re.compile(
    r"\b(open[- ]weight|open[- ]source|base model|weights?|releasing|release|apache[- ]2\.0|mit license)\b",
    re.IGNORECASE,
)


class LiteratureFeedError(RuntimeError):
    """Raised when an external literature feed request fails."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LiteratureItem(_StrictModel):
    source_kind: LiteratureSourceKind
    external_url: str
    title: str
    abstract_or_summary: str
    authors: list[str] = Field(default_factory=list)
    published_at: datetime | None = None
    axis_tags: list[str] = Field(default_factory=list)
    raw_id: str


class DistilledHypothesis(_StrictModel):
    title: str
    hypothesis: str
    axis: ExperimentAxis
    diff_categories: list[str] = Field(default_factory=list)
    relevance_score: float = Field(ge=0.0, le=1.0)
    source_url: str
    source_title: str


class ExternalModelCandidate(_StrictModel):
    model_id: str
    display_name: str
    organization: str
    source_url: str
    notes: str


class LiteratureIngestBatch(_StrictModel):
    items: list[LiteratureItem] = Field(default_factory=list)
    distilled_hypotheses: list[DistilledHypothesis] = Field(default_factory=list)
    external_model_candidates: list[ExternalModelCandidate] = Field(default_factory=list)


def _collapse_ws(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _parse_iso_datetime(text: str | None) -> datetime | None:
    if not text:
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _matches_cue(lower_text: str, cue: str) -> bool:
    if " " in cue or "-" in cue:
        return cue in lower_text
    # Prefix-style stems (e.g. "quantiz", "deduplicat") match word start.
    if cue in {"quantiz", "deduplicat"}:
        return bool(re.search(rf"\b{re.escape(cue)}", lower_text))
    return bool(re.search(rf"\b{re.escape(cue)}\b", lower_text))


def infer_axis_tags(title: str, abstract_or_summary: str) -> list[str]:
    """Infer ordered experiment axis tags from title and abstract/summary text."""
    combined = f"{title} {abstract_or_summary}".lower()
    scored: list[tuple[int, int, str]] = []
    for priority, (tag, cues) in enumerate(_AXIS_TAG_PATTERNS):
        hits = sum(1 for cue in cues if _matches_cue(combined, cue))
        if hits > 0:
            scored.append((-hits, priority, tag))
    scored.sort()
    return [tag for _, _, tag in scored]


def _pick_arxiv_link(entry: ET.Element, fallback_id: str) -> str:
    alt_url: str | None = None
    first_url: str | None = None
    for link in entry.findall(f"{_ATOM_NS}link"):
        href = (link.attrib.get("href") or "").strip()
        if not href:
            continue
        if first_url is None:
            first_url = href
        rel = (link.attrib.get("rel") or "").lower()
        media_type = (link.attrib.get("type") or "").lower()
        if rel == "alternate" and (not media_type or media_type == "text/html"):
            alt_url = href
            break
    return alt_url or fallback_id or first_url or ""


def parse_arxiv_atom_xml(xml_text: str) -> list[LiteratureItem]:
    """Parse arXiv Atom XML feed text into normalized `LiteratureItem` records."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid arXiv Atom XML: {exc}") from exc

    items: list[LiteratureItem] = []
    for entry in root.findall(f"{_ATOM_NS}entry"):
        title = _collapse_ws(entry.findtext(f"{_ATOM_NS}title"))
        raw_id_text = _collapse_ws(entry.findtext(f"{_ATOM_NS}id"))
        summary = _collapse_ws(entry.findtext(f"{_ATOM_NS}summary"))
        external_url = _pick_arxiv_link(entry, raw_id_text)

        if not title or (not external_url and not raw_id_text):
            continue

        authors: list[str] = []
        for author_el in entry.findall(f"{_ATOM_NS}author"):
            name = _collapse_ws(author_el.findtext(f"{_ATOM_NS}name"))
            if name:
                authors.append(name)

        published_at = _parse_iso_datetime(
            entry.findtext(f"{_ATOM_NS}published")
            or entry.findtext(f"{_ATOM_NS}updated")
        )
        raw_id = _ARXIV_ABS_PREFIX_RE.sub("", raw_id_text or external_url).strip()
        axis_tags = infer_axis_tags(title, summary)

        items.append(
            LiteratureItem(
                source_kind="arxiv",
                external_url=external_url or raw_id_text,
                title=title,
                abstract_or_summary=summary,
                authors=authors,
                published_at=published_at,
                axis_tags=axis_tags,
                raw_id=raw_id or external_url,
            )
        )
    return items


def _slugify_model_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")
    return slug or "unknown-model"


def _extract_model_candidates(items: Sequence[LiteratureItem]) -> list[ExternalModelCandidate]:
    candidates: list[ExternalModelCandidate] = []
    seen_ids: set[str] = set()
    skip_prefixes = ("the ", "a ", "an ", "new ", "our ", "with ", "for ", "in ", "on ", "to ", "of ")

    for item in items:
        combined = f"{item.title}\n{item.abstract_or_summary}"
        if not _OPEN_WEIGHT_CUE_RE.search(combined):
            continue
        match = _MODEL_PARAM_RE.search(item.title) or _MODEL_PARAM_RE.search(item.abstract_or_summary)
        if not match:
            continue
        raw_name = _collapse_ws(match.group(1))
        lower_name = raw_name.lower()
        for prefix in skip_prefixes:
            if lower_name.startswith(prefix):
                raw_name = raw_name[len(prefix) :].strip()
                lower_name = raw_name.lower()
        if len(raw_name) < 3:
            continue

        org = item.authors[0] if item.authors else "external"
        model_id = _slugify_model_id(raw_name)
        if model_id in seen_ids:
            continue
        seen_ids.add(model_id)
        candidates.append(
            ExternalModelCandidate(
                model_id=model_id,
                display_name=raw_name,
                organization=org,
                source_url=item.external_url,
                notes=item.title[:240],
            )
        )
    return candidates


def _distill_deterministic(items: Sequence[LiteratureItem]) -> list[DistilledHypothesis]:
    hypotheses: list[DistilledHypothesis] = []
    for item in items:
        tags = item.axis_tags or infer_axis_tags(item.title, item.abstract_or_summary)
        primary_tag = tags[0] if tags else None
        axis = _AXIS_BY_TAG.get(primary_tag, ExperimentAxis.ARCHITECTURE) if primary_tag else ExperimentAxis.ARCHITECTURE
        relevance = min(0.95, 0.45 + 0.15 * len(tags)) if tags else 0.35
        snippet = item.abstract_or_summary[:220].strip()
        hypothesis_text = (
            f"Evaluate technique from '{item.title}' on axis '{axis.value}': {snippet}"
            if snippet
            else f"Evaluate technique from '{item.title}' on axis '{axis.value}'."
        )
        hypotheses.append(
            DistilledHypothesis(
                title=f"Explore: {item.title[:100]}",
                hypothesis=hypothesis_text,
                axis=axis,
                diff_categories=tags if tags else [axis.value],
                relevance_score=round(relevance, 3),
                source_url=item.external_url,
                source_title=item.title,
            )
        )
    return hypotheses


def _extract_json_object(content: str) -> dict[str, object] | None:
    stripped = content.strip()
    candidates = [stripped]
    fenced = _JSON_FENCE_RE.search(stripped)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class ExternalLiteratureIngester:
    """Fetches arXiv and GitHub release feeds and distills structured research hypotheses."""

    def __init__(
        self,
        *,
        timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        router: ModelProviderRouter | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=timeout_sec, transport=transport)
        )
        self._router = router

    def fetch_arxiv_feed(self, query: str, *, max_results: int = 10) -> list[LiteratureItem]:
        """Query the arXiv API and parse returned Atom entries into `LiteratureItem`s."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("arXiv query must not be empty")
        if max_results < 1:
            raise ValueError("max_results must be at least 1")

        try:
            response = self._client.get(
                _ARXIV_API_URL,
                params={
                    "search_query": cleaned_query,
                    "max_results": str(max_results),
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
        except httpx.HTTPError as exc:
            raise LiteratureFeedError(f"Failed to fetch arXiv feed: {exc}") from exc

        if response.status_code >= 400:
            raise LiteratureFeedError(
                f"arXiv API returned HTTP {response.status_code}: {response.text[:200]}"
            )

        return parse_arxiv_atom_xml(response.text)

    def items_from_github_releases(
        self,
        releases: Sequence[GitHubReleaseRecord],
    ) -> list[LiteratureItem]:
        """Convert GitHub release records into normalized `LiteratureItem` objects."""
        items: list[LiteratureItem] = []
        for rel in releases:
            title = f"{rel.repo} {rel.name or rel.tag_name}".strip()
            body = _collapse_ws(rel.body)
            is_kernel = bool(_KERNEL_RELEASE_RE.search(f"{rel.repo} {title} {body}"))
            source_kind: LiteratureSourceKind = "kernel_release" if is_kernel else "github_repo"
            owner = rel.repo.split("/")[0] if "/" in rel.repo else rel.repo
            items.append(
                LiteratureItem(
                    source_kind=source_kind,
                    external_url=rel.html_url,
                    title=title,
                    abstract_or_summary=body,
                    authors=[owner] if owner else [],
                    published_at=rel.published_at,
                    axis_tags=infer_axis_tags(title, body),
                    raw_id=f"{rel.repo}@{rel.tag_name}",
                )
            )
        return items

    def _distill_via_llm(self, items: Sequence[LiteratureItem]) -> LiteratureIngestBatch | None:
        if self._router is None or not items:
            return None
        payload = [
            {
                "title": item.title,
                "source_url": item.external_url,
                "abstract_or_summary": item.abstract_or_summary[:1000],
                "axis_tags": item.axis_tags,
            }
            for item in items
        ]
        prompt = (
            "Distill the following ML literature items into strict JSON with keys "
            "'distilled_hypotheses' (list of objects with title, hypothesis, axis, "
            "diff_categories, relevance_score, source_url, source_title) and "
            "'external_model_candidates' (list of objects with model_id, display_name, "
            "organization, source_url, notes).\n\n"
            f"Items:\n{json.dumps(payload, indent=2)}"
        )
        req = ModelCompletionRequest(
            messages=[
                ChatMessage(
                    role="system",
                    content="You are ReiShI's literature distiller. Respond with JSON only.",
                ),
                ChatMessage(role="user", content=prompt),
            ],
            temperature=0.0,
        )
        try:
            response = self._router.complete_for_role("literature_distiller", req)
        except ProviderError:
            return None

        parsed = _extract_json_object(response.content)
        if parsed is None:
            return None
        try:
            return LiteratureIngestBatch.model_validate(
                {
                    "items": [item.model_dump() for item in items],
                    "distilled_hypotheses": parsed.get("distilled_hypotheses", []),
                    "external_model_candidates": parsed.get("external_model_candidates", []),
                }
            )
        except ValidationError:
            return None

    def distill_items(
        self,
        items: Sequence[LiteratureItem],
        *,
        use_llm: bool = False,
    ) -> LiteratureIngestBatch:
        """Distill literature items into hypotheses and open-weight model candidates."""
        item_list = list(items)
        if use_llm and self._router is not None:
            llm_batch = self._distill_via_llm(item_list)
            if llm_batch is not None:
                return llm_batch

        return LiteratureIngestBatch(
            items=item_list,
            distilled_hypotheses=_distill_deterministic(item_list),
            external_model_candidates=_extract_model_candidates(item_list),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ExternalLiteratureIngester:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
