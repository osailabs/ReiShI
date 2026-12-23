"""Cross-OS eval suite integrity manifests and train/eval n-gram contamination checks."""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.provenance import canonical_json, compute_sha256_hex

VALID_SUITE_KINDS: frozenset[str] = frozenset(
    {
        "uncheatable",
        "monorepo_pretrain",
        "monorepo_eval",
        "micro_probes",
        "continuous_downstream",
        "execution_verified",
    }
)

_TOKEN_RE = re.compile(r"\w+")
_WS_RE = re.compile(r"\s+")
_HASH_CHUNK_BYTES = 65536


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvalSuiteManifest(_StrictModel):
    """Deterministic cross-OS integrity manifest for an evaluation suite directory."""

    eval_suite_id: str
    suite_kind: str
    file_hashes: dict[str, str]
    manifest_sha256: str
    total_bytes: int = Field(ge=0)
    file_count: int = Field(ge=0)


class ContaminationReport(_StrictModel):
    """Summary of exact word n-gram overlap between training and evaluation texts."""

    ngram_size: int = Field(ge=1)
    eval_ngrams_total: int = Field(ge=0)
    overlapping_ngrams: int = Field(ge=0)
    overlap_rate: float = Field(ge=0.0, le=1.0)
    contaminated_doc_indices: list[int] = Field(default_factory=list)
    flagged: bool
    threshold: float = Field(ge=0.0, le=1.0)


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def _collect_suite_file_hashes(suite_dir: Path) -> tuple[dict[str, str], int]:
    files = sorted(
        (p for p in suite_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(suite_dir).as_posix(),
    )
    file_hashes: dict[str, str] = {}
    total_bytes = 0
    for path in files:
        rel_posix = path.relative_to(suite_dir).as_posix()
        file_sha, size = _sha256_file(path)
        file_hashes[rel_posix] = file_sha
        total_bytes += size
    return file_hashes, total_bytes


def build_suite_manifest(
    suite_dir: Path,
    *,
    eval_suite_id: str,
    suite_kind: str,
) -> EvalSuiteManifest:
    """Build a deterministic SHA-256 manifest across all files in `suite_dir`.

    Relative paths are normalized to sorted POSIX strings so manifests match identically
    across Linux, macOS, and Windows.
    """
    if not eval_suite_id.strip():
        raise ValueError("eval_suite_id must not be empty")
    if suite_kind not in VALID_SUITE_KINDS:
        known = ", ".join(sorted(VALID_SUITE_KINDS))
        raise ValueError(f"Unsupported suite_kind {suite_kind!r}; expected one of: {known}")
    if not suite_dir.exists() or not suite_dir.is_dir():
        raise FileNotFoundError(f"Eval suite directory does not exist: {suite_dir}")

    file_hashes, total_bytes = _collect_suite_file_hashes(suite_dir)
    manifest_sha256 = compute_sha256_hex(canonical_json(file_hashes))
    return EvalSuiteManifest(
        eval_suite_id=eval_suite_id,
        suite_kind=suite_kind,
        file_hashes=file_hashes,
        manifest_sha256=manifest_sha256,
        total_bytes=total_bytes,
        file_count=len(file_hashes),
    )


def verify_suite_manifest(suite_dir: Path, expected_sha256: str) -> bool:
    """Verify that `suite_dir` matches `expected_sha256` without any added, removed, or edited files."""
    if not suite_dir.exists() or not suite_dir.is_dir():
        return False
    expected = expected_sha256.strip().lower()
    if not expected:
        return False
    file_hashes, _ = _collect_suite_file_hashes(suite_dir)
    actual = compute_sha256_hex(canonical_json(file_hashes))
    return hmac.compare_digest(actual, expected)


def _normalize_and_tokenize(text: str) -> list[str]:
    normalized = _WS_RE.sub(" ", text.lower()).strip()
    if not normalized:
        return []
    return _TOKEN_RE.findall(normalized)


def _iter_word_ngrams(tokens: list[str], ngram_size: int) -> list[tuple[str, ...]]:
    n_tok = len(tokens)
    if n_tok < ngram_size:
        return []
    return [tuple(tokens[i : i + ngram_size]) for i in range(n_tok - ngram_size + 1)]


def check_ngram_contamination(
    train_texts: Sequence[str],
    eval_texts: Sequence[str],
    *,
    ngram_size: int = 13,
    flag_threshold: float = 0.02,
) -> ContaminationReport:
    """Measure exact word n-gram overlap between `train_texts` and `eval_texts`.

    Text is normalized by lowercasing, collapsing whitespace, and extracting `\\w+` tokens
    so punctuation differences cannot hide copied passages. Documents with fewer than
    `ngram_size` tokens contribute no `ngram_size`-grams and are therefore never partially
    scored under a shorter window.

    Sets `flagged = overlap_rate >= flag_threshold`.
    """
    if ngram_size < 1:
        raise ValueError("ngram_size must be >= 1")
    if not (0.0 <= flag_threshold <= 1.0):
        raise ValueError("flag_threshold must be within [0.0, 1.0]")

    train_ngrams: set[tuple[str, ...]] = set()
    for text in train_texts:
        tokens = _normalize_and_tokenize(text)
        train_ngrams.update(_iter_word_ngrams(tokens, ngram_size))

    eval_ngrams_total = 0
    overlapping_ngrams = 0
    contaminated_doc_indices: list[int] = []

    for doc_idx, text in enumerate(eval_texts):
        tokens = _normalize_and_tokenize(text)
        doc_ngrams = _iter_word_ngrams(tokens, ngram_size)
        if not doc_ngrams:
            continue
        eval_ngrams_total += len(doc_ngrams)
        doc_hits = sum(1 for gram in doc_ngrams if gram in train_ngrams)
        if doc_hits > 0:
            overlapping_ngrams += doc_hits
            contaminated_doc_indices.append(doc_idx)

    overlap_rate = (
        float(overlapping_ngrams) / float(eval_ngrams_total) if eval_ngrams_total > 0 else 0.0
    )
    return ContaminationReport(
        ngram_size=ngram_size,
        eval_ngrams_total=eval_ngrams_total,
        overlapping_ngrams=overlapping_ngrams,
        overlap_rate=overlap_rate,
        contaminated_doc_indices=contaminated_doc_indices,
        flagged=overlap_rate >= flag_threshold,
        threshold=flag_threshold,
    )


__all__ = [
    "VALID_SUITE_KINDS",
    "ContaminationReport",
    "EvalSuiteManifest",
    "build_suite_manifest",
    "check_ngram_contamination",
    "verify_suite_manifest",
]
