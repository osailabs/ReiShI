"""Synthetic data flywheel governance and model-collapse defense."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig

_TOKEN_RE = re.compile(r"\w+")

CollapseRiskLevel = Literal["low", "medium", "high"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DiversityMetrics(_StrictModel):
    """Lexical entropy, distinct-n, Zipf tail mass, and self-repetition diagnostics."""

    unigram_entropy_nats: float = Field(ge=0.0)
    bigram_entropy_nats: float = Field(ge=0.0)
    distinct_2_ratio: float = Field(ge=0.0, le=1.0)
    zipf_tail_retention: float = Field(ge=0.0, le=1.0)
    self_repetition_4gram_rate: float = Field(ge=0.0, le=1.0)
    vocab_size: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class FlywheelAuditReport(_StrictModel):
    """Result of auditing a candidate dataset mixture against model-collapse guards."""

    passed: bool
    recursion_depth: int = Field(ge=0)
    verifier_type: str
    real_token_frac: float = Field(ge=0.0, le=1.0)
    min_real_token_frac_required: float = Field(ge=0.0, le=1.0)
    candidate_diversity: DiversityMetrics
    organic_baseline_diversity: DiversityMetrics | None = None
    entropy_ratio_vs_organic: float | None = None
    tail_retention_ratio_vs_organic: float | None = None
    violations: list[str] = Field(default_factory=list)
    collapse_risk_level: CollapseRiskLevel


def _shannon_entropy_nats[K](counts: Mapping[K, int], total: int) -> float:
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log(p)
    return max(0.0, entropy)


def compute_text_diversity(
    texts: Sequence[str],
    *,
    tail_quantile_start: float = 0.5,
) -> DiversityMetrics:
    """Compute exact entropy, distinct-2, Zipf tail mass, and 4-gram repetition metrics."""
    if not (0.0 < tail_quantile_start < 1.0):
        raise ValueError(
            f"tail_quantile_start must be in (0, 1), got {tail_quantile_start}"
        )

    unigrams: Counter[str] = Counter()
    bigrams: Counter[tuple[str, str]] = Counter()
    fourgrams: Counter[tuple[str, str, str, str]] = Counter()
    total_bigrams = 0
    total_fourgrams = 0

    for text in texts:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            continue
        unigrams.update(tokens)

        n_tok = len(tokens)
        if n_tok >= 2:
            doc_bigrams = [(tokens[i], tokens[i + 1]) for i in range(n_tok - 1)]
            bigrams.update(doc_bigrams)
            total_bigrams += len(doc_bigrams)
        if n_tok >= 4:
            doc_fourgrams = [
                (tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3])
                for i in range(n_tok - 3)
            ]
            fourgrams.update(doc_fourgrams)
            total_fourgrams += len(doc_fourgrams)

    total_tokens = sum(unigrams.values())
    vocab_size = len(unigrams)

    if total_tokens == 0:
        return DiversityMetrics(
            unigram_entropy_nats=0.0,
            bigram_entropy_nats=0.0,
            distinct_2_ratio=0.0,
            zipf_tail_retention=0.0,
            self_repetition_4gram_rate=0.0,
            vocab_size=0,
            total_tokens=0,
        )

    unigram_entropy = _shannon_entropy_nats(unigrams, total_tokens)
    bigram_entropy = _shannon_entropy_nats(bigrams, total_bigrams)
    distinct_2 = (len(bigrams) / total_bigrams) if total_bigrams > 0 else 0.0

    # Fraction of token occurrences belonging to the rare-word lower frequency tail.
    sorted_counts = sorted(unigrams.values(), reverse=True)
    tail_start_idx = math.floor(vocab_size * tail_quantile_start)
    if vocab_size < 2 or tail_start_idx >= vocab_size:
        tail_mass = 0.0
    else:
        tail_mass = sum(sorted_counts[tail_start_idx:]) / total_tokens

    if total_fourgrams > 0:
        repeated_fourgrams = total_fourgrams - len(fourgrams)
        self_rep_4 = max(0.0, min(1.0, repeated_fourgrams / total_fourgrams))
    else:
        self_rep_4 = 0.0

    return DiversityMetrics(
        unigram_entropy_nats=unigram_entropy,
        bigram_entropy_nats=bigram_entropy,
        distinct_2_ratio=distinct_2,
        zipf_tail_retention=tail_mass,
        self_repetition_4gram_rate=self_rep_4,
        vocab_size=vocab_size,
        total_tokens=total_tokens,
    )


def audit_synthetic_flywheel(
    candidate_texts: Sequence[str],
    *,
    recursion_depth: int,
    verifier_type: str,
    real_token_frac: float,
    min_real_token_frac: float = 0.25,
    organic_baseline_texts: Sequence[str] | None = None,
    min_entropy_ratio: float = 0.85,
    max_self_repetition_4gram: float = 0.25,
    min_tail_retention_ratio: float = 0.70,
    tail_quantile_start: float = 0.5,
) -> FlywheelAuditReport:
    """Audit a synthetic/mixed corpus against real-token floor, verifier, and collapse guards."""
    if recursion_depth < 0:
        raise ValueError(f"recursion_depth must be >= 0, got {recursion_depth}")
    norm_verifier = verifier_type.strip().lower()
    if not norm_verifier:
        raise ValueError("verifier_type must be a non-empty string")
    if not (0.0 <= real_token_frac <= 1.0):
        raise ValueError(f"real_token_frac must be in [0, 1], got {real_token_frac}")
    if not (0.0 <= min_real_token_frac <= 1.0):
        raise ValueError(
            f"min_real_token_frac must be in [0, 1], got {min_real_token_frac}"
        )

    candidate_div = compute_text_diversity(
        candidate_texts,
        tail_quantile_start=tail_quantile_start,
    )
    organic_div = (
        compute_text_diversity(
            organic_baseline_texts,
            tail_quantile_start=tail_quantile_start,
        )
        if organic_baseline_texts is not None
        else None
    )

    violations: list[str] = []

    if candidate_div.total_tokens == 0:
        violations.append("Candidate corpus contains zero tokens.")

    if recursion_depth > 0 and real_token_frac < min_real_token_frac:
        violations.append(
            f"real_token_frac ({real_token_frac:.3f}) is below minimum floor "
            f"({min_real_token_frac:.3f}) for recursion_depth={recursion_depth}."
        )

    if recursion_depth >= 2 and norm_verifier == "unverified":
        violations.append(
            f"Unverified multi-generation recursion forbidden "
            f"(recursion_depth={recursion_depth}, verifier_type='unverified')."
        )

    entropy_ratio: float | None = None
    tail_ratio: float | None = None

    if organic_div is not None:
        if organic_div.unigram_entropy_nats > 0.0:
            entropy_ratio = (
                candidate_div.unigram_entropy_nats / organic_div.unigram_entropy_nats
            )
            if entropy_ratio < min_entropy_ratio:
                violations.append(
                    f"Entropy collapse detected: ratio vs organic ({entropy_ratio:.3f}) "
                    f"is below threshold ({min_entropy_ratio:.3f})."
                )
        if organic_div.zipf_tail_retention > 0.0:
            tail_ratio = (
                candidate_div.zipf_tail_retention / organic_div.zipf_tail_retention
            )
            if tail_ratio < min_tail_retention_ratio:
                violations.append(
                    f"Zipf tail collapse detected: tail retention ratio vs organic "
                    f"({tail_ratio:.3f}) is below threshold ({min_tail_retention_ratio:.3f})."
                )

    if candidate_div.self_repetition_4gram_rate > max_self_repetition_4gram:
        violations.append(
            f"Excessive 4-gram self-repetition ({candidate_div.self_repetition_4gram_rate:.3f}) "
            f"exceeds threshold ({max_self_repetition_4gram:.3f})."
        )

    severe_entropy_collapse = (
        entropy_ratio is not None and entropy_ratio < min_entropy_ratio * 0.90
    )
    severe_repetition = candidate_div.self_repetition_4gram_rate > max(
        max_self_repetition_4gram * 1.5, 0.45
    )

    collapse_risk_level: CollapseRiskLevel
    if not violations:
        collapse_risk_level = "low"
    elif (
        candidate_div.total_tokens == 0
        or severe_entropy_collapse
        or severe_repetition
        or len(violations) >= 2
    ):
        collapse_risk_level = "high"
    else:
        collapse_risk_level = "medium"

    return FlywheelAuditReport(
        passed=len(violations) == 0,
        recursion_depth=recursion_depth,
        verifier_type=norm_verifier,
        real_token_frac=real_token_frac,
        min_real_token_frac_required=min_real_token_frac,
        candidate_diversity=candidate_div,
        organic_baseline_diversity=organic_div,
        entropy_ratio_vs_organic=entropy_ratio,
        tail_retention_ratio_vs_organic=tail_ratio,
        violations=violations,
        collapse_risk_level=collapse_risk_level,
    )


class FlywheelGuard:
    """Config-bound helper for auditing synthetic data flywheel candidates."""

    def __init__(
        self,
        *,
        min_real_token_frac: float = 0.25,
        min_entropy_ratio: float = 0.85,
        max_self_repetition_4gram: float = 0.25,
        min_tail_retention_ratio: float = 0.70,
    ) -> None:
        if not (0.0 <= min_real_token_frac <= 1.0):
            raise ValueError(
                f"min_real_token_frac must be in [0, 1], got {min_real_token_frac}"
            )
        self.min_real_token_frac = min_real_token_frac
        self.min_entropy_ratio = min_entropy_ratio
        self.max_self_repetition_4gram = max_self_repetition_4gram
        self.min_tail_retention_ratio = min_tail_retention_ratio

    @classmethod
    def from_config(cls, cfg: ReishiConfig) -> FlywheelGuard:
        """Build a `FlywheelGuard` using `cfg.rsi.min_real_token_frac_synthetic_flywheel`."""
        return cls(min_real_token_frac=cfg.rsi.min_real_token_frac_synthetic_flywheel)

    def audit(
        self,
        candidate_texts: Sequence[str],
        *,
        recursion_depth: int,
        verifier_type: str,
        real_token_frac: float,
        organic_baseline_texts: Sequence[str] | None = None,
    ) -> FlywheelAuditReport:
        """Run `audit_synthetic_flywheel` with this guard's configured thresholds."""
        return audit_synthetic_flywheel(
            candidate_texts,
            recursion_depth=recursion_depth,
            verifier_type=verifier_type,
            real_token_frac=real_token_frac,
            min_real_token_frac=self.min_real_token_frac,
            organic_baseline_texts=organic_baseline_texts,
            min_entropy_ratio=self.min_entropy_ratio,
            max_self_repetition_4gram=self.max_self_repetition_4gram,
            min_tail_retention_ratio=self.min_tail_retention_ratio,
        )
