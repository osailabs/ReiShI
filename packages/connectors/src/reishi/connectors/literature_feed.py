"""External frontier literature ingester, compute-multiplier detector, and hypothesis distiller.

Supports:
- Public arXiv Atom API (`export.arxiv.org/api/query`) search, compute-multiplier presets, and ID lookup
- Hugging Face Daily Papers (`huggingface.co/api/daily_papers`) community-curated paper discovery
- Pure-stdlib ar5iv HTML (`ar5iv.labs.arxiv.org/html/<id>`) Method/Experiments section extraction
- GitHub repository & kernel release ingestion
- Compute-multiplier signal detection, mechanism tagging, and deterministic/LLM distillation
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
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
from reishi.storage.literature_store import (
    AcademicPaperRecord,
    ComputeMultiplierCategory,
    ComputeMultiplierSignal,
    PaperSectionExtract,
    canonical_arxiv_id,
    canonical_paper_id,
)

LiteratureSourceKind = Literal[
    "arxiv", "blog", "github_repo", "hf_release", "kernel_release", "hf_daily_papers"
]
ArxivSortBy = Literal["relevance", "submittedDate", "lastUpdatedDate"]
ArxivFocusPreset = Literal[
    "compute_multipliers",
    "optimizers_muon_soap",
    "attention_ssm_mla",
    "fp8_fp4_precision",
    "gpu_triton_kernels",
    "data_curation_curriculum",
    "architecture_moe",
    "weight_space_merging",
]

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_HF_DAILY_PAPERS_URL = "https://huggingface.co/api/daily_papers"
_AR5IV_HTML_BASE = "https://ar5iv.labs.arxiv.org/html"
_DEFAULT_USER_AGENT = "ReiShI/0.1 (+https://github.com/osailabs/ReiShI)"
_ARXIV_ABS_PREFIX_RE = re.compile(r"^https?://arxiv\.org/abs/", re.IGNORECASE)
_ARXIV_FIELD_PREFIX_RE = re.compile(r"\b(?:all|ti|au|abs|co|jr|cat|rn|id):", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

DEFAULT_ARXIV_CATEGORIES: tuple[str, ...] = ("cs.LG", "cs.CL", "cs.AI")

ARXIV_FOCUS_PRESETS: dict[ArxivFocusPreset, dict[str, object]] = {
    "compute_multipliers": {
        "label": "Compute Multipliers (FLOPs & Sample Efficiency)",
        "description": "Methods that reduce total pretraining FLOPs or increase value per FLOP (scaling law shift/slope, compute-optimal pretraining, token efficiency).",
        "query_terms": (
            '("compute-optimal" OR "compute efficiency" OR "fewer FLOPs" OR "sample efficiency" '
            'OR "scaling law" OR "training efficiency" OR "pretraining efficiency" OR "compute multiplier")'
        ),
        "categories": ("cs.LG", "cs.CL", "cs.AI"),
    },
    "optimizers_muon_soap": {
        "label": "Optimizers & LR Schedules (Muon / SOAP / WSD)",
        "description": "Second-order, orthogonalized, and schedule-free optimizers that accelerate pretraining convergence per FLOP.",
        "query_terms": (
            '(muon OR soap OR shampoo OR "preconditioned" OR "orthogonalized" OR "warmup-stable-decay" '
            'OR "schedule-free" OR "learning rate schedule") AND (pretraining OR transformer OR "language model")'
        ),
        "categories": ("cs.LG", "cs.CL"),
    },
    "attention_ssm_mla": {
        "label": "Attention, MLA, Linear Attention & Hybrids",
        "description": "Sub-quadratic, sparse, latent-KV, or hybrid state-space sequence mixers improving quality per FLOP and memory.",
        "query_terms": (
            '("multi-head latent attention" OR "linear attention" OR "gated deltanet" OR deltanet '
            'OR "sparse attention" OR "hybrid attention" OR mamba OR "kv cache compression")'
        ),
        "categories": ("cs.LG", "cs.CL"),
    },
    "fp8_fp4_precision": {
        "label": "Low-Precision Training (FP8 / MXFP8 / NVFP4)",
        "description": "Stable FP8/FP4 pretraining, microscaling formats, and outlier-mitigation techniques doubling hardware throughput.",
        "query_terms": (
            '(fp8 OR fp4 OR nvfp4 OR mxfp8 OR "low-precision training" OR "quantized training" '
            'OR "mixed precision" OR "numerical stability") AND (pretraining OR transformer OR llm)'
        ),
        "categories": ("cs.LG", "cs.CL", "cs.AR"),
    },
    "gpu_triton_kernels": {
        "label": "GPU / Triton / Custom Accelerator Kernels",
        "description": "Fused kernels, FlashAttention, CUTLASS, TMA, and compiler optimizations increasing MFU and wallclock speed.",
        "query_terms": (
            '(triton OR flashattention OR cutlass OR "fused kernel" OR "cuda kernel" '
            'OR "hardware-aware" OR "memory-bound") AND (transformer OR attention OR training)'
        ),
        "categories": ("cs.LG", "cs.DC", "cs.AR"),
    },
    "data_curation_curriculum": {
        "label": "Pretraining Data Curation, Quality Filtering & Curriculum",
        "description": "Data selection, deduplication, quality classifiers, synthetic primers, and curriculum schedules yielding token multipliers.",
        "query_terms": (
            '("data curation" OR "data selection" OR "quality filtering" OR "data mixture" '
            'OR "curriculum learning" OR "synthetic data" OR deduplication) AND ("pretraining" OR "language model")'
        ),
        "categories": ("cs.CL", "cs.LG"),
    },
    "architecture_moe": {
        "label": "MoE, Looped/Recurrent & Parameter-Efficient Architectures",
        "description": "Sparse MoE routing, multi-token prediction, looped/recurrent depth, and byte/patch models.",
        "query_terms": (
            '("mixture of experts" OR "multi-token prediction" OR "looped transformer" '
            'OR "recurrent depth" OR "byte-level" OR "dynamic patching") AND (pretraining OR "language model")'
        ),
        "categories": ("cs.LG", "cs.CL"),
    },
    "weight_space_merging": {
        "label": "Weight Averaging, Spectral Dynamics & Grokking",
        "description": "SWA/EMA, model soups, weight-space interpolation, spectral rank dynamics, and checkpoint merging.",
        "query_terms": (
            '("weight averaging" OR "model soup" OR "stochastic weight averaging" OR "model merging" '
            'OR "singular value" OR grokking) AND ("language model" OR transformer OR pretraining)'
        ),
        "categories": ("cs.LG", "cs.CL"),
    },
}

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

_MECHANISM_TAG_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("muon", ("muon", "newton-schulz", "orthogonalized momentum")),
    ("soap", ("soap", "shampoo", "kronecker")),
    ("wsd_schedule", ("wsd", "warmup-stable-decay", "cooldown", "schedule-free")),
    ("mup", ("mup", "maximal update", "width transfer", "hyperparameter transfer")),
    ("mla", ("multi-head latent attention", "latent attention", "mla")),
    ("gqa", ("grouped-query attention", "grouped query attention", "gqa", "mqa")),
    ("linear_attention", ("linear attention", "retnet", "gla", "rwkv")),
    ("deltanet", ("deltanet", "gated deltanet", "delta rule")),
    ("mamba_ssm", ("mamba", "state space", "ssm", "s4")),
    ("sparse_attention", ("sparse attention", "sliding window", "native sparse attention", "nsa", "ring attention")),
    ("flash_attention", ("flashattention", "flash attention", "flash-attention")),
    ("triton_kernel", ("triton", "cutlass", "cute", "tma", "fused kernel", "cuda kernel")),
    ("fp8", ("fp8", "mxfp8", "e4m3", "e5m2")),
    ("fp4_nvfp4", ("fp4", "nvfp4", "mxfp4", "4-bit training", "int4")),
    ("qk_norm_stability", ("qk-norm", "qk norm", "z-loss", "logit soft-capping", "loss spike")),
    ("moe", ("mixture of experts", "mixture-of-experts", "moe", "aux-loss-free", "expert routing")),
    ("mtp", ("multi-token prediction", "mtp", "next-n-token")),
    ("looped_recurrent", ("looped transformer", "recurrent depth", "universal transformer", "weight tying")),
    ("byte_patch", ("byte-level", "byte latent", "dynamic patching", "tokenizer-free")),
    ("swa_ema_merging", ("weight averaging", "swa", "ema", "model soup", "model merging", "la-wa")),
    ("spectral_svd", ("singular value", "svd", "spectral", "effective rank", "stable rank")),
    ("data_filtering", ("quality filtering", "data selection", "deduplicat", "data mixture", "doremi", "regmix")),
    ("curriculum_primer", ("curriculum", "annealing data", "mid-training", "midtraining", "synthetic data")),
    ("distillation", ("knowledge distillation", "logit distillation", "distilled")),
    ("rope_long_ctx", ("rope", "rotary position", "yarn", "long context", "context extension")),
    ("rlvr_grpo", ("rlvr", "grpo", "verifiable reward", "test-time compute")),
)

_MULTIPLIER_SIGNAL_PATTERNS: tuple[tuple[ComputeMultiplierCategory, float, tuple[str, ...]], ...] = (
    (
        "flop_efficiency",
        1.0,
        (
            "compute multiplier",
            "compute-optimal",
            "compute optimal",
            "fewer flops",
            "less flops",
            "flop reduction",
            "flops reduction",
            "compute efficiency",
            "compute-efficient",
            "compute budget",
            "iso-flop",
            "isoflop",
            "value per flop",
            "per flop",
            "training flops",
        ),
    ),
    (
        "sample_token_efficiency",
        0.92,
        (
            "sample efficiency",
            "sample-efficient",
            "token efficiency",
            "fewer tokens",
            "less tokens",
            "data efficiency",
            "data-efficient",
            "faster convergence",
            "fewer steps",
            "training speed",
        ),
    ),
    (
        "scaling_law_gain",
        0.95,
        (
            "scaling law",
            "scaling laws",
            "scaling exponent",
            "pareto frontier",
            "pareto-optimal",
            "chinchilla",
            "bits per byte",
            "bpb",
            "power law",
            "shift in scaling",
        ),
    ),
    (
        "wallclock_kernel",
        0.85,
        (
            "wall-clock",
            "wallclock",
            "mfu",
            "throughput",
            "tokens/s",
            "tokens per second",
            "kernel fusion",
            "fused kernel",
            "hardware utilization",
            "speedup",
            "faster training",
        ),
    ),
    (
        "precision_quantization",
        0.88,
        (
            "fp8 training",
            "fp4 training",
            "nvfp4",
            "mxfp8",
            "low-precision training",
            "quantized training",
            "qat",
            "mixed precision",
            "half the memory",
        ),
    ),
    (
        "memory_kv_compression",
        0.80,
        (
            "kv cache",
            "kv-cache",
            "memory footprint",
            "activation memory",
            "memory reduction",
            "lower memory",
            "sub-quadratic",
            "linear complexity",
            "o(n)",
        ),
    ),
    (
        "parameter_efficiency",
        0.84,
        (
            "sparse activation",
            "active parameters",
            "mixture of experts",
            "parameter efficiency",
            "parameter-efficient",
            "conditional computation",
            "weight sharing",
            "recurrent depth",
        ),
    ),
    (
        "data_curriculum",
        0.86,
        (
            "data curation",
            "data selection",
            "quality filter",
            "data mixture",
            "curriculum",
            "deduplicat",
            "synthetic data",
            "mid-training",
        ),
    ),
)

_QUANT_CLAIM_RE = re.compile(
    r"(?:"
    r"\b\d+(?:\.\d+)?\s*(?:x|\u00d7)\s*(?:fewer|less|faster|speedup|reduction|more\s+efficient|"
    r"compute|flops?|tokens?|steps?|throughput|memory|higher|lower|better|smaller)"
    r"(?:\s+(?:flops?|tokens?|steps?|compute|memory|parameters?|convergence|training|speedup|multiplier))?\b"
    r"|"
    r"\b\d+(?:\.\d+)?%\s*(?:fewer|less|faster|reduction|speedup|lower|higher|improvement|"
    r"savings?|flops?|tokens?|compute|memory|wall[- ]?clock|mfu)"
    r"(?:\s+(?:flops?|tokens?|steps?|compute|memory|convergence|training|wall[- ]?clock))?\b"
    r"|"
    r"\b(?:reduce[sd]?|cut[s]?|sav(?:e[sd]?|ing)|improv(?:e[sd]?|ing))\s+(?:[\w-]+\s+){0,4}?"
    r"(?:by\s+)?\d+(?:\.\d+)?(?:%|x|\u00d7)\b"
    r")",
    re.IGNORECASE,
)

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

_PRIORITY_SECTION_KEYWORDS: tuple[tuple[int, str], ...] = (
    (0, "method"),
    (0, "approach"),
    (0, "architecture"),
    (0, "algorithm"),
    (0, "design"),
    (1, "scaling"),
    (1, "efficiency"),
    (1, "compute"),
    (1, "analysis"),
    (2, "experiment"),
    (2, "result"),
    (2, "ablation"),
    (3, "introduction"),
    (4, "conclusion"),
    (4, "discussion"),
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
    categories: list[str] = Field(default_factory=list)
    pdf_url: str | None = None
    hf_upvotes: int | None = None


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
    if " " in cue or "-" in cue or "(" in cue or "/" in cue:
        return cue in lower_text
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


def extract_mechanism_tags(
    title: str,
    abstract_or_summary: str,
    extra_text: str = "",
) -> list[str]:
    """Extract specific ML technique/mechanism slugs for cross-paper matching & synthesis."""
    combined = f"{title} {abstract_or_summary} {extra_text}".lower()
    scored: list[tuple[int, int, str]] = []
    for idx, (slug, cues) in enumerate(_MECHANISM_TAG_PATTERNS):
        hits = sum(1 for cue in cues if _matches_cue(combined, cue))
        if hits > 0:
            scored.append((-hits, idx, slug))
    scored.sort()
    return [slug for _, _, slug in scored]


def extract_compute_multiplier_signals(
    title: str,
    abstract_or_summary: str,
    extra_text: str = "",
) -> tuple[list[ComputeMultiplierSignal], float, list[str]]:
    """Detect compute-multiplier evidence (FLOPs/token/scaling/wallclock/KV gains) & claims."""
    full_text = f"{title}. {abstract_or_summary} {extra_text}".strip()
    lower = full_text.lower()

    raw_claims: list[str] = []
    seen_claims: set[str] = set()
    for match in _QUANT_CLAIM_RE.finditer(full_text):
        snippet = _collapse_ws(match.group(0))
        key = snippet.lower()
        if snippet and key not in seen_claims:
            seen_claims.add(key)
            raw_claims.append(snippet)
            if len(raw_claims) >= 8:
                break

    signals: list[ComputeMultiplierSignal] = []
    weighted_sum = 0.0
    for cat, weight, cues in _MULTIPLIER_SIGNAL_PATTERNS:
        matched = [cue for cue in cues if _matches_cue(lower, cue)]
        if not matched:
            continue
        cat_score = min(1.0, (0.35 + 0.18 * len(matched)) * weight)
        cat_claims = [
            c
            for c in raw_claims
            if (cat == "flop_efficiency" and any(w in c.lower() for w in ("flop", "compute", "x", "\u00d7")))
            or (cat == "sample_token_efficiency" and any(w in c.lower() for w in ("token", "step", "sample", "efficient")))
            or (cat == "wallclock_kernel" and any(w in c.lower() for w in ("fast", "speed", "wall", "mfu", "throughput")))
            or (cat == "memory_kv_compression" and "memory" in c.lower())
        ]
        signals.append(
            ComputeMultiplierSignal(
                category=cat,
                matched_terms=matched[:8],
                quantitative_claims=cat_claims[:4],
                score=round(cat_score, 4),
            )
        )
        weighted_sum += cat_score

    signals.sort(key=lambda s: s.score, reverse=True)
    if not signals and not raw_claims:
        return [], 0.0, []

    top_cat = signals[0].score if signals else 0.0
    breadth_bonus = min(0.22, 0.07 * max(0, len(signals) - 1))
    claim_bonus = min(0.22, 0.08 * len(raw_claims))
    overall = min(1.0, round(0.62 * top_cat + breadth_bonus + claim_bonus + min(0.08, weighted_sum * 0.03), 4))
    return signals, overall, raw_claims


def build_arxiv_search_query(
    *,
    query: str = "",
    focus: ArxivFocusPreset | None = None,
    categories: Sequence[str] | None = None,
) -> str:
    """Build a valid arXiv API `search_query` string combining natural query, preset, and categories."""
    cleaned = _collapse_ws(query)
    preset = ARXIV_FOCUS_PRESETS.get(focus) if focus else None

    if cleaned and _ARXIV_FIELD_PREFIX_RE.search(cleaned):
        # Caller supplied explicit arXiv syntax; respect it and only attach category filter if explicit.
        parts = [f"({cleaned})"]
        if categories:
            cat_clause = " OR ".join(f"cat:{c.strip()}" for c in categories if c.strip())
            if cat_clause:
                parts.append(f"({cat_clause})")
        return " AND ".join(parts)

    parts_out: list[str] = []
    if cleaned:
        tokens = [t.strip('"\'') for t in re.split(r"\s+", cleaned) if t.strip('"\'')]
        if len(tokens) == 1:
            parts_out.append(f"all:{tokens[0]}")
        else:
            quoted = f'all:"{cleaned}"'
            anded = " AND ".join(f"all:{tok}" for tok in tokens[:6])
            parts_out.append(f"({quoted} OR ({anded}))")

    if preset is not None:
        preset_terms = str(preset["query_terms"])
        parts_out.append(f"({preset_terms})")

    if not parts_out:
        parts_out.append(str(ARXIV_FOCUS_PRESETS["compute_multipliers"]["query_terms"]))

    preset_cats = preset["categories"] if preset is not None else None
    eff_cats: list[str] = (
        list(categories)
        if categories
        else (
            [str(c) for c in preset_cats]
            if isinstance(preset_cats, (list, tuple))
            else list(DEFAULT_ARXIV_CATEGORIES)
        )
    )
    cat_terms = [f"cat:{c.strip()}" for c in eff_cats if c.strip()]
    if cat_terms:
        parts_out.append(f"({' OR '.join(cat_terms)})")

    return " AND ".join(parts_out)


def _pick_arxiv_links(entry: ET.Element, fallback_id: str) -> tuple[str, str | None]:
    alt_url: str | None = None
    pdf_url: str | None = None
    first_url: str | None = None
    for link in entry.findall(f"{_ATOM_NS}link"):
        href = (link.attrib.get("href") or "").strip()
        if not href:
            continue
        if first_url is None:
            first_url = href
        rel = (link.attrib.get("rel") or "").lower()
        media_type = (link.attrib.get("type") or "").lower()
        title_attr = (link.attrib.get("title") or "").lower()
        if title_attr == "pdf" or media_type == "application/pdf":
            pdf_url = href
        elif rel == "alternate" and (not media_type or media_type == "text/html"):
            alt_url = href
    return (alt_url or fallback_id or first_url or ""), pdf_url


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
        external_url, pdf_url = _pick_arxiv_links(entry, raw_id_text)

        if not title or (not external_url and not raw_id_text):
            continue

        authors: list[str] = []
        for author_el in entry.findall(f"{_ATOM_NS}author"):
            name = _collapse_ws(author_el.findtext(f"{_ATOM_NS}name"))
            if name:
                authors.append(name)

        categories: list[str] = []
        seen_cats: set[str] = set()
        for cat_el in entry.findall(f"{_ATOM_NS}category"):
            term = (cat_el.attrib.get("term") or "").strip()
            if term and term not in seen_cats:
                seen_cats.add(term)
                categories.append(term)

        published_at = _parse_iso_datetime(
            entry.findtext(f"{_ATOM_NS}published")
            or entry.findtext(f"{_ATOM_NS}updated")
        )
        raw_id = _ARXIV_ABS_PREFIX_RE.sub("", raw_id_text or external_url).strip()
        norm_arxiv = canonical_arxiv_id(raw_id or external_url)
        if pdf_url is None and norm_arxiv:
            pdf_url = f"https://arxiv.org/pdf/{norm_arxiv}.pdf"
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
                categories=categories,
                pdf_url=pdf_url,
            )
        )
    return items


class _Ar5ivSectionParser(HTMLParser):
    """Pure-stdlib HTML section extractor for ar5iv paper pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[tuple[str, str]] = []
        self._in_heading = False
        self._skip_depth = 0
        self._heading_buf: list[str] = []
        self._body_buf: list[str] = []
        self._current_title: str | None = None

    def _flush(self) -> None:
        if self._current_title is not None:
            body = _collapse_ws(" ".join(self._body_buf))
            if body:
                self.sections.append((self._current_title, body))
        self._body_buf.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "nav", "footer", "aside"}:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lower in {"h2", "h3"}:
            self._flush()
            self._in_heading = True
            self._heading_buf.clear()

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "nav", "footer", "aside"}:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower in {"h2", "h3"} and self._in_heading:
            self._in_heading = False
            title = _collapse_ws(" ".join(self._heading_buf))
            self._current_title = title or None

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading:
            self._heading_buf.append(data)
        elif self._current_title is not None:
            self._body_buf.append(data)

    def finalize(self) -> list[tuple[str, str]]:
        self._flush()
        return self.sections


def parse_ar5iv_html_sections(
    html_text: str,
    *,
    max_sections: int = 6,
    max_chars_per_section: int = 2000,
) -> list[PaperSectionExtract]:
    """Extract high-signal technical sections from ar5iv HTML without external HTML dependencies."""
    if not html_text.strip():
        return []
    parser = _Ar5ivSectionParser()
    parser.feed(html_text)
    raw_sections = parser.finalize()
    if not raw_sections:
        return []

    ignored_titles = {"references", "bibliography", "acknowledgments", "acknowledgements", "ethics"}
    ranked: list[tuple[int, int, str, str]] = []
    for idx, (title, body) in enumerate(raw_sections):
        tl = title.lower()
        if any(bad in tl for bad in ignored_titles):
            continue
        if len(body) < 40:
            continue
        priority = 5
        for p, kw in _PRIORITY_SECTION_KEYWORDS:
            if kw in tl:
                priority = p
                break
        ranked.append((priority, idx, title[:160], body[:max_chars_per_section]))

    ranked.sort(key=lambda item: (item[0], item[1]))
    chosen = ranked[: max(1, max_sections)]
    chosen.sort(key=lambda item: item[1])
    return [PaperSectionExtract(section_title=t, content=b) for _, _, t, b in chosen]


def literature_item_to_paper_record(
    item: LiteratureItem,
    *,
    extracted_sections: Sequence[PaperSectionExtract] = (),
    distilled_hypotheses: Sequence[DistilledHypothesis] = (),
    search_query: str | None = None,
) -> AcademicPaperRecord:
    """Convert a `LiteratureItem` into a rich `AcademicPaperRecord` with compute-multiplier scores."""
    norm_arxiv = canonical_arxiv_id(item.raw_id or item.external_url)
    paper_id = canonical_paper_id(arxiv_id=norm_arxiv, external_url=item.external_url)
    extra_text = " ".join(s.content for s in extracted_sections)
    axis_tags = list(item.axis_tags) or infer_axis_tags(item.title, item.abstract_or_summary)
    mech_tags = extract_mechanism_tags(item.title, item.abstract_or_summary, extra_text)
    signals, mult_score, quant_claims = extract_compute_multiplier_signals(
        item.title, item.abstract_or_summary, extra_text
    )
    pdf_url = item.pdf_url or (f"https://arxiv.org/pdf/{norm_arxiv}.pdf" if norm_arxiv else None)
    ar5iv_url = f"{_AR5IV_HTML_BASE}/{norm_arxiv}" if norm_arxiv else None

    return AcademicPaperRecord(
        paper_id=paper_id,
        arxiv_id=norm_arxiv,
        source_kind=item.source_kind,
        external_url=item.external_url,
        pdf_url=pdf_url,
        ar5iv_url=ar5iv_url,
        title=item.title,
        abstract=item.abstract_or_summary,
        authors=list(item.authors),
        categories=list(item.categories),
        published_at=item.published_at.date().isoformat() if item.published_at else None,
        axis_tags=axis_tags,
        mechanism_tags=mech_tags,
        compute_multiplier_signals=signals,
        compute_multiplier_score=mult_score,
        quantitative_claims=quant_claims,
        hf_upvotes=item.hf_upvotes,
        extracted_sections=list(extracted_sections),
        distilled_hypotheses=[h.model_dump(mode="json") for h in distilled_hypotheses],
        search_queries=[search_query.strip()] if search_query and search_query.strip() else [],
    )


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
        _, mult_score, claims = extract_compute_multiplier_signals(
            item.title, item.abstract_or_summary
        )
        base_rel = min(0.95, 0.45 + 0.15 * len(tags)) if tags else 0.35
        relevance = min(0.98, max(base_rel, 0.45 + 0.50 * mult_score))
        snippet = item.abstract_or_summary[:220].strip()
        claim_suffix = f" [claims: {', '.join(claims[:2])}]" if claims else ""
        hypothesis_text = (
            f"Evaluate technique from '{item.title}' on axis '{axis.value}': {snippet}{claim_suffix}"
            if snippet
            else f"Evaluate technique from '{item.title}' on axis '{axis.value}'.{claim_suffix}"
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
    """Fetches arXiv, Hugging Face Daily Papers, ar5iv sections, and GitHub releases."""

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
            else httpx.Client(
                timeout=timeout_sec,
                transport=transport,
                headers={"User-Agent": _DEFAULT_USER_AGENT},
                follow_redirects=True,
            )
        )
        self._router = router

    def fetch_arxiv_feed(
        self,
        query: str,
        *,
        max_results: int = 10,
        sort_by: ArxivSortBy = "submittedDate",
    ) -> list[LiteratureItem]:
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
                    "max_results": str(min(max_results, 100)),
                    "sortBy": sort_by,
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

    def fetch_arxiv_papers(
        self,
        *,
        query: str = "",
        focus: ArxivFocusPreset | None = None,
        categories: Sequence[str] | None = None,
        max_results: int = 15,
        sort_by: ArxivSortBy = "relevance",
    ) -> tuple[str, list[LiteratureItem]]:
        """Smart arXiv search supporting free-text goals, compute-multiplier presets, and categories."""
        arxiv_query = build_arxiv_search_query(
            query=query,
            focus=focus,
            categories=categories,
        )
        items = self.fetch_arxiv_feed(
            arxiv_query,
            max_results=max_results,
            sort_by=sort_by,
        )
        return arxiv_query, items

    def fetch_arxiv_by_ids(self, arxiv_ids: Sequence[str]) -> list[LiteratureItem]:
        """Fetch specific arXiv papers by their canonical arXiv IDs or URLs."""
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in arxiv_ids:
            aid = canonical_arxiv_id(raw)
            if aid and aid not in seen:
                seen.add(aid)
                normalized.append(aid)
        if not normalized:
            raise ValueError("No valid arXiv IDs provided (expected e.g. '2502.12345').")

        try:
            response = self._client.get(
                _ARXIV_API_URL,
                params={
                    "id_list": ",".join(normalized),
                    "max_results": str(len(normalized)),
                },
            )
        except httpx.HTTPError as exc:
            raise LiteratureFeedError(f"Failed to fetch arXiv IDs: {exc}") from exc

        if response.status_code >= 400:
            raise LiteratureFeedError(
                f"arXiv API returned HTTP {response.status_code}: {response.text[:200]}"
            )
        return parse_arxiv_atom_xml(response.text)

    def fetch_hf_daily_papers(self, *, limit: int = 20) -> list[LiteratureItem]:
        """Fetch trending ML papers with community upvotes from Hugging Face Daily Papers."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        try:
            response = self._client.get(_HF_DAILY_PAPERS_URL)
        except httpx.HTTPError as exc:
            raise LiteratureFeedError(f"Failed to fetch Hugging Face Daily Papers: {exc}") from exc

        if response.status_code >= 400:
            raise LiteratureFeedError(
                f"Hugging Face Daily Papers returned HTTP {response.status_code}: {response.text[:200]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise LiteratureFeedError(f"Invalid JSON from Hugging Face Daily Papers: {exc}") from exc

        if not isinstance(payload, list):
            return []

        items: list[LiteratureItem] = []
        for entry in payload[:limit]:
            if not isinstance(entry, dict):
                continue
            paper = entry.get("paper") if isinstance(entry.get("paper"), dict) else entry
            if not isinstance(paper, dict):
                continue
            raw_id = str(paper.get("id") or "").strip()
            norm_arxiv = canonical_arxiv_id(raw_id)
            title = _collapse_ws(str(paper.get("title") or entry.get("title") or ""))
            summary = _collapse_ws(str(paper.get("summary") or entry.get("summary") or ""))
            if not title or not norm_arxiv:
                continue

            authors: list[str] = []
            raw_authors = paper.get("authors")
            if isinstance(raw_authors, list):
                for auth in raw_authors:
                    if isinstance(auth, dict):
                        name = _collapse_ws(str(auth.get("name") or ""))
                        if name:
                            authors.append(name)
                    elif isinstance(auth, str) and auth.strip():
                        authors.append(auth.strip())

            upvotes_raw = paper.get("upvotes")
            upvotes = int(upvotes_raw) if isinstance(upvotes_raw, int) and not isinstance(upvotes_raw, bool) else None
            published_at = _parse_iso_datetime(
                str(paper.get("publishedAt") or entry.get("publishedAt") or "")
            )
            ext_url = f"https://arxiv.org/abs/{norm_arxiv}"
            items.append(
                LiteratureItem(
                    source_kind="arxiv",
                    external_url=ext_url,
                    title=title,
                    abstract_or_summary=summary,
                    authors=authors,
                    published_at=published_at,
                    axis_tags=infer_axis_tags(title, summary),
                    raw_id=norm_arxiv,
                    categories=["cs.LG"],
                    pdf_url=f"https://arxiv.org/pdf/{norm_arxiv}.pdf",
                    hf_upvotes=upvotes,
                )
            )
        return items

    def fetch_arxiv_paper_sections(
        self,
        arxiv_id: str,
        *,
        max_sections: int = 6,
        max_chars_per_section: int = 2000,
    ) -> list[PaperSectionExtract]:
        """Fetch and extract key technical sections from ar5iv HTML for an arXiv paper."""
        norm = canonical_arxiv_id(arxiv_id)
        if not norm:
            raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")
        url = f"{_AR5IV_HTML_BASE}/{norm}"
        try:
            response = self._client.get(url)
        except httpx.HTTPError:
            return []
        if response.status_code >= 400:
            return []
        return parse_ar5iv_html_sections(
            response.text,
            max_sections=max_sections,
            max_chars_per_section=max_chars_per_section,
        )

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
