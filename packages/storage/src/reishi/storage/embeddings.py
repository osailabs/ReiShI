"""Pure-Python deterministic semantic embeddings and hybrid prior-art similarity utilities."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from reishi.common.provenance import canonical_json

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)

_UNIGRAM_WEIGHT = 2.0
_BIGRAM_WEIGHT = 1.5
_CHAR4_WEIGHT = 0.75


class Embedder(Protocol):
    """Protocol for deterministic text-to-vector embedders."""

    dim: int

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


class HybridSimilarityScore(BaseModel):
    """Breakdown of semantic, tag-overlap, and config-overlap similarity for prior-art gating."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    combined: float
    semantic: float
    tag_jaccard: float
    config_overlap: float


def _tokenize(text: str) -> list[str]:
    """Normalize text and split `snake_case`, `camelCase`, `dot.paths`, and `tok/s` into tokens."""
    expanded = _ACRONYM_BOUNDARY_RE.sub(r"\1 \2", text)
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", expanded)
    raw_tokens = _TOKEN_SPLIT_RE.split(expanded.lower())
    return [tok for tok in raw_tokens if tok and tok not in _STOPWORDS]


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Cross-OS deterministic signed feature hash using BLAKE2b (never Python's salted `hash()`)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False)
    sign = 1.0 if (val & 1) == 0 else -1.0
    bucket = (val >> 1) % dim
    return bucket, sign


class LocalSemanticEmbedder:
    """Zero-dependency, deterministic signed feature-hashing embedder for local/offline mode.

    Combines word unigrams (weight 2.0, including technical sub-tokens from `snake_case`,
    `camelCase`, `dot.paths`, and `tok/s`), word bigrams (weight 1.5), and character 4-grams
    (weight 0.75) with sublinear TF weighting (`1 + log(tf)`), projected via BLAKE2b signed
    hashing and L2-normalized to a unit vector.
    """

    def __init__(self, dim: int = 1536) -> None:
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}.")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        tokens = _tokenize(text)
        if not tokens:
            return [0.0] * self.dim

        unigram_counts = Counter(tokens)
        bigram_counts = Counter(
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        )
        char4_counts: Counter[str] = Counter()
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    char4_counts[tok[i : i + 4]] += 1

        vec = [0.0] * self.dim

        for tok, tf in unigram_counts.items():
            idx, sign = _hash_feature(f"u:{tok}", self.dim)
            vec[idx] += sign * _UNIGRAM_WEIGHT * (1.0 + math.log(tf))

        for bg, tf in bigram_counts.items():
            idx, sign = _hash_feature(f"b:{bg}", self.dim)
            vec[idx] += sign * _BIGRAM_WEIGHT * (1.0 + math.log(tf))

        for gram, tf in char4_counts.items():
            idx, sign = _hash_feature(f"c4:{gram}", self.dim)
            vec[idx] += sign * _CHAR4_WEIGHT * (1.0 + math.log(tf))

        norm_sq = sum(v * v for v in vec)
        if norm_sq == 0.0:
            return [0.0] * self.dim
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [v * inv_norm for v in vec]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


HttpTransport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm_sq = sum(v * v for v in vec)
    if norm_sq == 0.0:
        return [0.0] * len(vec)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in vec]


def _default_http_post(
    url: str, headers: dict[str, str], payload: bytes, timeout_sec: float
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), bytes(resp.read())
    except urllib.error.HTTPError as exc:
        return int(exc.code), bytes(exc.read())


class OpenAICompatEmbedder:
    """Zero-dependency OpenAI-compatible `/embeddings` client using pure Python stdlib.

    Accepts an injectable `transport` callable `(url, headers, payload_bytes, timeout_sec) -> (status, body)`
    for deterministic offline testing. Returned vectors are sorted by `index`, dimension-checked,
    and L2-normalized.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        dim: int = 1536,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        transport: HttpTransport | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must not be empty.")
        if not model.strip():
            raise ValueError("model must not be empty.")
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}.")
        if timeout_sec <= 0.0:
            raise ValueError(f"timeout_sec must be positive, got {timeout_sec}.")
        self.url = f"{cleaned_url}/embeddings"
        self.model = model
        self.dim = dim
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self._transport: HttpTransport = transport if transport is not None else _default_http_post

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")

        status_code, body = self._transport(self.url, headers, payload, self.timeout_sec)
        if status_code < 200 or status_code >= 300:
            detail = body.decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Embedding request failed with HTTP {status_code}: {detail}")

        parsed: Any = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("data"), list):
            raise ValueError("Embedding response must be a JSON object containing a 'data' list.")

        raw_items: list[dict[str, Any]] = []
        for entry in parsed["data"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("index"), int):
                raise ValueError("Each embedding item must be an object with an integer 'index'.")
            if not isinstance(entry.get("embedding"), list):
                raise ValueError("Each embedding item must include an 'embedding' list.")
            raw_items.append(entry)

        if len(raw_items) != len(texts):
            raise ValueError(
                f"Expected {len(texts)} embeddings from API response, got {len(raw_items)}."
            )

        raw_items.sort(key=lambda item: int(item["index"]))
        vectors: list[list[float]] = []
        for item in raw_items:
            raw_vec = item["embedding"]
            if len(raw_vec) != self.dim:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.dim}, got {len(raw_vec)}."
                )
            floats = [float(x) for x in raw_vec]
            vectors.append(_l2_normalize(floats))
        return vectors


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact cosine similarity clamped to `[-1.0, 1.0]`; returns `0.0` for zero vectors."""
    if not a or len(a) != len(b):
        raise ValueError(
            f"Vectors must have equal non-zero length, got {len(a)} and {len(b)}."
        )
    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a_sq += x * x
        norm_b_sq += y * y
    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        return 0.0
    score = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    return max(-1.0, min(1.0, score))


def jaccard_similarity(tags_a: Iterable[str], tags_b: Iterable[str]) -> float:
    """Case-insensitive Jaccard similarity between two tag sets (`0.0` if both are empty)."""
    set_a = {t.strip().lower() for t in tags_a if t.strip()}
    set_b = {t.strip().lower() for t in tags_b if t.strip()}
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _flatten_config(cfg: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for raw_key, val in cfg.items():
        key = f"{prefix}.{raw_key}" if prefix else str(raw_key)
        if isinstance(val, Mapping) and val:
            flat.update(_flatten_config(val, prefix=key))
        else:
            flat[key] = canonical_json(val)
    return flat


def config_overlap_similarity(
    cfg_a: Mapping[str, Any], cfg_b: Mapping[str, Any]
) -> float:
    """Exact flattened key+value match ratio across nested config dicts (`0.0` if both empty)."""
    flat_a = _flatten_config(cfg_a)
    flat_b = _flatten_config(cfg_b)
    all_keys = set(flat_a) | set(flat_b)
    if not all_keys:
        return 0.0
    matches = sum(
        1 for key in all_keys if key in flat_a and key in flat_b and flat_a[key] == flat_b[key]
    )
    return matches / len(all_keys)


def compute_prior_art_similarity(
    query_embedding: Sequence[float],
    candidate_embedding: Sequence[float],
    *,
    query_tags: Iterable[str] = (),
    candidate_tags: Iterable[str] = (),
    query_config: Mapping[str, Any] | None = None,
    candidate_config: Mapping[str, Any] | None = None,
    semantic_weight: float = 0.60,
    tag_weight: float = 0.25,
    config_weight: float = 0.15,
) -> HybridSimilarityScore:
    """Combine semantic cosine, tag Jaccard, and config overlap into a hybrid prior-art score.

    Default weights are `0.60` semantic, `0.25` tag Jaccard, and `0.15` config overlap.
    When neither query nor candidate supplies tags (or config dicts), that component's weight
    is excluded from the denominator so unannotated ideas are not artificially penalized.
    """
    if semantic_weight < 0.0 or tag_weight < 0.0 or config_weight < 0.0:
        raise ValueError("Similarity weights must be non-negative.")

    semantic = cosine_similarity(query_embedding, candidate_embedding)
    q_tags = [t for t in query_tags if t.strip()]
    c_tags = [t for t in candidate_tags if t.strip()]
    tag_score = jaccard_similarity(q_tags, c_tags)

    q_cfg = query_config if query_config is not None else {}
    c_cfg = candidate_config if candidate_config is not None else {}
    cfg_score = config_overlap_similarity(q_cfg, c_cfg)

    weighted_sum = semantic_weight * semantic
    active_weight = semantic_weight

    if q_tags or c_tags:
        weighted_sum += tag_weight * tag_score
        active_weight += tag_weight

    if q_cfg or c_cfg:
        weighted_sum += config_weight * cfg_score
        active_weight += config_weight

    if active_weight <= 0.0:
        raise ValueError("At least one active similarity weight must be positive.")

    combined = max(-1.0, min(1.0, weighted_sum / active_weight))
    return HybridSimilarityScore(
        combined=combined,
        semantic=semantic,
        tag_jaccard=tag_score,
        config_overlap=cfg_score,
    )


def rank_top_k(
    query_vec: Sequence[float],
    candidates: Sequence[tuple[str, Sequence[float]]],
    top_k: int = 5,
    min_score: float = 0.0,
) -> list[tuple[str, float]]:
    """Return the top-`k` `(candidate_id, cosine_score)` pairs with `score >= min_score`."""
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}.")
    if top_k == 0 or not candidates:
        return []
    scored = [
        (candidate_id, score)
        for candidate_id, vec in candidates
        if (score := cosine_similarity(query_vec, vec)) >= min_score
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]
