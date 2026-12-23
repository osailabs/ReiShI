"""Real corpus analytics: dedup, tokenizer diagnostics, packing mask verification, and window tracking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DocumentSample(_StrictModel):
    """Per-document sample record used for corpus quality, tokenizer, and window analytics."""

    doc_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    text: str
    token_count: int = Field(ge=0)
    byte_count: int | None = Field(default=None, ge=0)
    byte_fallback_tokens: int = Field(default=0, ge=0)
    quality_score: float | None = None
    ref_ppl: float | None = Field(default=None, ge=0.0)
    was_truncated: bool = False
    shard_uri: str | None = None

    @model_validator(mode="after")
    def _validate_fallback_tokens(self) -> DocumentSample:
        if self.byte_fallback_tokens > self.token_count:
            raise ValueError(
                f"byte_fallback_tokens ({self.byte_fallback_tokens}) cannot exceed "
                f"token_count ({self.token_count}) for doc_id={self.doc_id!r}"
            )
        return self

    def resolved_byte_count(self) -> int:
        if self.byte_count is not None:
            return self.byte_count
        return len(self.text.encode("utf-8"))


class TokenizerDiagnostics(_StrictModel):
    """Per-domain tokenizer efficiency and byte-fallback diagnostics."""

    domain: str
    fertility_tokens_per_word: float = Field(ge=0.0)
    bytes_per_token: float = Field(ge=0.0)
    byte_fallback_rate: float = Field(ge=0.0, le=1.0)
    doc_count: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class PackingDiagnostics(_StrictModel):
    """Sequence packing and intra-document causal attention mask audit summary."""

    total_sequences: int = Field(ge=0)
    truncation_rate: float = Field(ge=0.0, le=1.0)
    mean_docs_per_seq: float = Field(ge=0.0)
    doc_length_p50: float = Field(ge=0.0)
    doc_length_p90: float = Field(ge=0.0)
    doc_length_p99: float = Field(ge=0.0)
    cross_doc_leakage_flag: bool
    leakage_violations: int = Field(ge=0)


class DedupSummary(_StrictModel):
    """Exact SHA-256 and fuzzy 64-bit SimHash deduplication summary."""

    total_docs: int = Field(ge=0)
    exact_dup_count: int = Field(ge=0)
    fuzzy_dup_count: int = Field(ge=0)
    exact_dup_rate: float = Field(ge=0.0, le=1.0)
    fuzzy_dup_rate: float = Field(ge=0.0, le=1.0)
    combined_dedup_rate: float = Field(ge=0.0, le=1.0)


class CorpusWindowRow(_StrictModel):
    """Canonical row matching `corpus_windows` in `schemas/analytics/001_telemetry_tables.sql`."""

    run_id: str = Field(min_length=1)
    dataset_snapshot_id: str = Field(min_length=1)
    step_start: int = Field(ge=0)
    step_end: int = Field(ge=0)
    domain: str = Field(min_length=1)
    realized_token_share: float = Field(ge=0.0)
    nominal_token_share: float = Field(ge=0.0)
    epoch_num: float = Field(ge=0.0)
    quality_score_p50: float | None = None
    ref_ppl_p50: float | None = None
    dedup_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    tokenizer_fertility: float | None = Field(default=None, ge=0.0)
    truncation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    cross_doc_leakage_flag: bool = False
    val_loss_slope: float | None = None

    @model_validator(mode="after")
    def _validate_steps(self) -> CorpusWindowRow:
        if self.step_end < self.step_start:
            raise ValueError(
                f"step_end ({self.step_end}) must be >= step_start ({self.step_start})"
            )
        return self

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a row dict accepted directly by `ParquetTelemetryWriter`."""
        return self.model_dump(mode="python")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _hash64_blake2b(feature: str) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def compute_simhash64(text: str, *, shingle_size: int = 5) -> int | None:
    """Compute a deterministic 64-bit SimHash over lowercase word shingles.

    Returns `None` when the text contains no word tokens.
    """
    if shingle_size < 1:
        raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")

    words = _WORD_RE.findall(_normalize_text(text))
    if not words:
        return None

    if len(words) < shingle_size:
        features = Counter(words)
    else:
        features = Counter(
            " ".join(words[i : i + shingle_size])
            for i in range(len(words) - shingle_size + 1)
        )

    bit_weights = [0] * 64
    for feature, weight in features.items():
        h = _hash64_blake2b(feature)
        for bit in range(64):
            if (h >> bit) & 1:
                bit_weights[bit] += weight
            else:
                bit_weights[bit] -= weight

    fingerprint = 0
    for bit, total in enumerate(bit_weights):
        if total > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance64(a: int, b: int) -> int:
    """Compute exact Hamming distance between two 64-bit unsigned integer fingerprints."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


def compute_exact_and_fuzzy_dedup(
    texts: Sequence[str],
    *,
    shingle_size: int = 5,
    simhash_hamming_threshold: int = 3,
) -> DedupSummary:
    """Measure exact (normalized SHA-256) and near-duplicate (64-bit SimHash) rates."""
    if shingle_size < 1:
        raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")
    if not (0 <= simhash_hamming_threshold <= 64):
        raise ValueError(
            f"simhash_hamming_threshold must be in [0, 64], got {simhash_hamming_threshold}"
        )

    total_docs = len(texts)
    if total_docs == 0:
        return DedupSummary(
            total_docs=0,
            exact_dup_count=0,
            fuzzy_dup_count=0,
            exact_dup_rate=0.0,
            fuzzy_dup_rate=0.0,
            combined_dedup_rate=0.0,
        )

    seen_exact: set[bytes] = set()
    seen_simhashes: list[int] = []
    exact_dups = 0
    fuzzy_dups = 0

    for text in texts:
        norm = _normalize_text(text)
        exact_digest = hashlib.sha256(norm.encode("utf-8")).digest()
        if exact_digest in seen_exact:
            exact_dups += 1
            continue
        seen_exact.add(exact_digest)

        sig = compute_simhash64(text, shingle_size=shingle_size)
        if sig is None:
            continue

        is_fuzzy = any(
            hamming_distance64(sig, prev) <= simhash_hamming_threshold
            for prev in seen_simhashes
        )
        if is_fuzzy:
            fuzzy_dups += 1
        else:
            seen_simhashes.append(sig)

    return DedupSummary(
        total_docs=total_docs,
        exact_dup_count=exact_dups,
        fuzzy_dup_count=fuzzy_dups,
        exact_dup_rate=exact_dups / total_docs,
        fuzzy_dup_rate=fuzzy_dups / total_docs,
        combined_dedup_rate=(exact_dups + fuzzy_dups) / total_docs,
    )


def compute_tokenizer_diagnostics(
    docs: Sequence[DocumentSample],
) -> dict[str, TokenizerDiagnostics]:
    """Compute per-domain fertility (tokens/word), bytes/token, and byte-fallback rate."""
    by_domain: dict[str, list[DocumentSample]] = defaultdict(list)
    for doc in docs:
        by_domain[doc.domain].append(doc)

    results: dict[str, TokenizerDiagnostics] = {}
    for domain in sorted(by_domain):
        group = by_domain[domain]
        total_tokens = sum(d.token_count for d in group)
        total_words = sum(len(d.text.split()) for d in group)
        total_bytes = sum(d.resolved_byte_count() for d in group)
        total_fallback = sum(d.byte_fallback_tokens for d in group)

        fertility = (total_tokens / total_words) if total_words > 0 else 0.0
        bytes_per_token = (total_bytes / total_tokens) if total_tokens > 0 else 0.0
        fallback_rate = (total_fallback / total_tokens) if total_tokens > 0 else 0.0

        results[domain] = TokenizerDiagnostics(
            domain=domain,
            fertility_tokens_per_word=fertility,
            bytes_per_token=bytes_per_token,
            byte_fallback_rate=fallback_rate,
            doc_count=len(group),
            total_tokens=total_tokens,
        )
    return results


def _extract_doc_lengths_from_ids(doc_ids: NDArray[np.int64]) -> list[int]:
    counts: Counter[int] = Counter()
    for doc_id in doc_ids.tolist():
        if doc_id >= 0:
            counts[int(doc_id)] += 1
    return list(counts.values())


def verify_packing_attention_mask(
    doc_ids_per_seq: Sequence[Sequence[int]],
    attention_mask_per_seq: Sequence[NDArray[Any]] | None = None,
    *,
    truncated_flags: Sequence[bool] = (),
    doc_lengths: Sequence[int] = (),
) -> PackingDiagnostics:
    """Verify packed sequences obey strict causal + intra-document attention masks.

    For each sequence's `(L, L)` boolean/0-1 mask `M` and per-position `doc_ids`,
    every active entry `M[q, k] > 0` must satisfy both:
      - `k <= q` (causal), and
      - `doc_ids[q] == doc_ids[k]` (zero cross-document attention leakage).
    """
    total_sequences = len(doc_ids_per_seq)
    if attention_mask_per_seq is not None and len(attention_mask_per_seq) != total_sequences:
        raise ValueError(
            f"attention_mask_per_seq length ({len(attention_mask_per_seq)}) must match "
            f"doc_ids_per_seq length ({total_sequences})"
        )

    leakage_violations = 0
    total_docs_in_seqs = 0
    derived_lengths: list[int] = []

    for idx, raw_doc_ids in enumerate(doc_ids_per_seq):
        doc_ids_arr = np.asarray(raw_doc_ids, dtype=np.int64)
        if doc_ids_arr.ndim != 1:
            raise ValueError(
                f"Sequence {idx} doc_ids must be 1D, got shape {doc_ids_arr.shape}"
            )
        seq_len = int(doc_ids_arr.shape[0])
        seq_doc_lengths = _extract_doc_lengths_from_ids(doc_ids_arr)
        total_docs_in_seqs += len(seq_doc_lengths)
        derived_lengths.extend(seq_doc_lengths)

        if attention_mask_per_seq is None:
            continue

        mask_arr = np.asarray(attention_mask_per_seq[idx])
        if mask_arr.shape != (seq_len, seq_len):
            raise ValueError(
                f"Sequence {idx} attention mask must have shape ({seq_len}, {seq_len}), "
                f"got {mask_arr.shape}"
            )
        if seq_len == 0:
            continue

        active = mask_arr > 0
        positions = np.arange(seq_len)
        non_causal = active & (positions[None, :] > positions[:, None])
        cross_doc = active & (doc_ids_arr[:, None] != doc_ids_arr[None, :])
        leakage_violations += int(np.count_nonzero(non_causal | cross_doc))

    effective_lengths = list(doc_lengths) if doc_lengths else derived_lengths
    if effective_lengths:
        len_arr = np.asarray(effective_lengths, dtype=np.float64)
        if np.any(len_arr < 0):
            raise ValueError("doc_lengths must be non-negative")
        p50, p90, p99 = (float(v) for v in np.percentile(len_arr, [50.0, 90.0, 99.0]))
    else:
        p50 = p90 = p99 = 0.0

    truncation_rate = (
        sum(1 for flag in truncated_flags if flag) / len(truncated_flags)
        if truncated_flags
        else 0.0
    )
    mean_docs_per_seq = (total_docs_in_seqs / total_sequences) if total_sequences > 0 else 0.0

    return PackingDiagnostics(
        total_sequences=total_sequences,
        truncation_rate=truncation_rate,
        mean_docs_per_seq=mean_docs_per_seq,
        doc_length_p50=p50,
        doc_length_p90=p90,
        doc_length_p99=p99,
        cross_doc_leakage_flag=leakage_violations > 0,
        leakage_violations=leakage_violations,
    )


def compute_domain_loss_slope(
    steps: Sequence[int],
    val_losses: Sequence[float],
    *,
    use_log_step: bool = False,
) -> float | None:
    """Compute OLS slope dL/d(step) (or dL/d(log step)) over >= 2 finite observations."""
    if len(steps) != len(val_losses):
        raise ValueError(
            f"steps length ({len(steps)}) must match val_losses length ({len(val_losses)})"
        )

    pairs: list[tuple[float, float]] = []
    for step, loss in zip(steps, val_losses, strict=True):
        if not math.isfinite(loss):
            continue
        if use_log_step:
            if step <= 0:
                continue
            x_val = math.log(float(step))
        else:
            x_val = float(step)
        pairs.append((x_val, float(loss)))

    if len(pairs) < 2:
        return None

    x = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return None
    return float(np.dot(x_centered, y - y.mean()) / denom)


class CorpusWindowTracker:
    """Aggregates per-window realized mixture, epochs, quality, dedup, packing, and loss slopes."""

    def __init__(
        self,
        run_id: str,
        dataset_snapshot_id: str,
        nominal_shares: Mapping[str, float],
        corpus_domain_tokens: Mapping[str, int],
    ) -> None:
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not dataset_snapshot_id.strip():
            raise ValueError("dataset_snapshot_id must be a non-empty string")
        for dom, share in nominal_shares.items():
            if share < 0.0:
                raise ValueError(f"nominal_shares[{dom!r}] must be >= 0, got {share}")
        for dom, tok in corpus_domain_tokens.items():
            if tok < 0:
                raise ValueError(f"corpus_domain_tokens[{dom!r}] must be >= 0, got {tok}")

        self.run_id = run_id
        self.dataset_snapshot_id = dataset_snapshot_id
        self.nominal_shares: dict[str, float] = dict(nominal_shares)
        self.corpus_domain_tokens: dict[str, int] = dict(corpus_domain_tokens)

        self._cumulative_tokens: dict[str, int] = defaultdict(int)
        self._window_docs: list[DocumentSample] = []
        self._window_leakage_flag: bool = False
        self._window_packing_trunc_rates: list[float] = []
        self._val_loss_history: dict[str, list[tuple[int, float]]] = defaultdict(list)

    @property
    def cumulative_domain_tokens(self) -> dict[str, int]:
        """Return a snapshot of cumulative tokens consumed per domain."""
        return dict(self._cumulative_tokens)

    def record_step(
        self,
        step: int,
        docs: Sequence[DocumentSample],
        *,
        packing_diagnostics: PackingDiagnostics | None = None,
        val_losses_by_domain: Mapping[str, float] | None = None,
    ) -> None:
        """Record documents, optional packing diagnostics, and optional validation losses for a step."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")

        self._window_docs.extend(docs)
        if packing_diagnostics is not None:
            if packing_diagnostics.cross_doc_leakage_flag:
                self._window_leakage_flag = True
            self._window_packing_trunc_rates.append(packing_diagnostics.truncation_rate)

        if val_losses_by_domain is not None:
            for domain, loss in val_losses_by_domain.items():
                self._val_loss_history[domain].append((step, float(loss)))

    def flush_window(
        self,
        step_start: int,
        step_end: int,
        *,
        shingle_size: int = 5,
        simhash_hamming_threshold: int = 3,
        use_log_step_slope: bool = False,
    ) -> list[CorpusWindowRow]:
        """Finalize the current buffered window into canonical `CorpusWindowRow` records."""
        if step_start < 0 or step_end < step_start:
            raise ValueError(
                f"Invalid window range: step_start={step_start}, step_end={step_end}"
            )

        docs = self._window_docs
        leakage_flag = self._window_leakage_flag
        packing_trunc_rates = self._window_packing_trunc_rates

        self._window_docs = []
        self._window_leakage_flag = False
        self._window_packing_trunc_rates = []

        if not docs:
            return []

        by_domain: dict[str, list[DocumentSample]] = defaultdict(list)
        total_window_tokens = 0
        for doc in docs:
            by_domain[doc.domain].append(doc)
            total_window_tokens += doc.token_count

        tok_diags = compute_tokenizer_diagnostics(docs)
        window_has_doc_trunc_flags = any(d.was_truncated for d in docs)
        rows: list[CorpusWindowRow] = []

        for domain in sorted(by_domain):
            domain_docs = by_domain[domain]
            domain_tokens = sum(d.token_count for d in domain_docs)
            self._cumulative_tokens[domain] += domain_tokens

            realized_share = (
                domain_tokens / total_window_tokens if total_window_tokens > 0 else 0.0
            )
            nominal_share = self.nominal_shares.get(domain, 0.0)
            corpus_tokens = self.corpus_domain_tokens.get(domain, 0)
            epoch_num = (
                self._cumulative_tokens[domain] / corpus_tokens
                if corpus_tokens > 0
                else 0.0
            )

            quality_vals = [
                d.quality_score for d in domain_docs if d.quality_score is not None
            ]
            quality_p50 = (
                float(np.median(np.asarray(quality_vals, dtype=np.float64)))
                if quality_vals
                else None
            )

            ppl_vals = [d.ref_ppl for d in domain_docs if d.ref_ppl is not None]
            ref_ppl_p50 = (
                float(np.median(np.asarray(ppl_vals, dtype=np.float64)))
                if ppl_vals
                else None
            )

            dedup = compute_exact_and_fuzzy_dedup(
                [d.text for d in domain_docs],
                shingle_size=shingle_size,
                simhash_hamming_threshold=simhash_hamming_threshold,
            )

            if window_has_doc_trunc_flags:
                trunc_rate: float = sum(1 for d in domain_docs if d.was_truncated) / len(
                    domain_docs
                )
            elif packing_trunc_rates:
                trunc_rate = float(
                    np.mean(np.asarray(packing_trunc_rates, dtype=np.float64))
                )
            else:
                trunc_rate = 0.0

            history = self._val_loss_history.get(domain, ())
            val_loss_slope = (
                compute_domain_loss_slope(
                    [h[0] for h in history],
                    [h[1] for h in history],
                    use_log_step=use_log_step_slope,
                )
                if len(history) >= 2
                else None
            )

            rows.append(
                CorpusWindowRow(
                    run_id=self.run_id,
                    dataset_snapshot_id=self.dataset_snapshot_id,
                    step_start=step_start,
                    step_end=step_end,
                    domain=domain,
                    realized_token_share=realized_share,
                    nominal_token_share=nominal_share,
                    epoch_num=epoch_num,
                    quality_score_p50=quality_p50,
                    ref_ppl_p50=ref_ppl_p50,
                    dedup_rate=dedup.combined_dedup_rate,
                    tokenizer_fertility=tok_diags[domain].fertility_tokens_per_word,
                    truncation_rate=trunc_rate,
                    cross_doc_leakage_flag=leakage_flag,
                    val_loss_slope=val_loss_slope,
                )
            )

        return rows
