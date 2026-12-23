"""Synthetic capability micro-probes for induction, recall, state tracking, arithmetic, and NIAH."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from reishi.storage.parquet_sink import ParquetTelemetryWriter

MicroProbeKind = Literal[
    "induction",
    "associative_recall",
    "state_tracking",
    "arithmetic",
    "niah_ruler",
]

ALL_MICRO_PROBE_KINDS: tuple[MicroProbeKind, ...] = (
    "induction",
    "associative_recall",
    "state_tracking",
    "arithmetic",
    "niah_ruler",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MicroProbeExample(_StrictModel):
    """Single synthetic capability micro-probe example with explicit prompt and target token."""

    probe_id: str
    kind: MicroProbeKind
    context_len: int = Field(gt=0)
    prompt_tokens: list[int]
    target_token: int = Field(ge=0)
    distractor_tokens: list[int]
    metadata: dict[str, Any] = Field(default_factory=dict)


class MicroProbeKindSummary(_StrictModel):
    """Aggregated accuracy and NLL metrics for a single micro-probe category."""

    kind: MicroProbeKind
    count: int = Field(gt=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    mean_nll: float = Field(ge=0.0)
    mean_target_prob: float = Field(ge=0.0, le=1.0)


class MicroProbeSuiteReport(_StrictModel):
    """Suite-level evaluation report across one or more synthetic micro-probe kinds."""

    eval_suite_id: str
    total_examples: int = Field(gt=0)
    overall_accuracy: float = Field(ge=0.0, le=1.0)
    overall_mean_nll: float = Field(ge=0.0)
    by_kind: dict[str, MicroProbeKindSummary]


def _pick_distractors(
    rng: np.random.Generator,
    candidates: Sequence[int],
    exclude: int,
    *,
    max_count: int = 3,
) -> list[int]:
    pool = sorted({int(tok) for tok in candidates if int(tok) != exclude})
    if not pool:
        return []
    k = min(max_count, len(pool))
    chosen = rng.choice(pool, size=k, replace=False)
    return [int(x) for x in chosen]


def _gen_induction(
    rng: np.random.Generator,
    idx: int,
    vocab_size: int,
    context_len: int,
) -> MicroProbeExample:
    """Pattern `[... A, B, ... A] -> B` where trigger token A appears cleanly twice."""
    trigger = int(rng.integers(0, vocab_size))
    candidates = [t for t in range(vocab_size) if t != trigger]
    target = int(rng.choice(candidates))
    filler_pool = [t for t in range(vocab_size) if t not in (trigger, target)]

    max_pos = max(1, context_len - 3)
    first_a_pos = int(rng.integers(0, max_pos))
    prompt = [int(x) for x in rng.choice(filler_pool, size=context_len, replace=True)]
    prompt[first_a_pos] = trigger
    prompt[first_a_pos + 1] = target
    prompt[-1] = trigger

    distractors = _pick_distractors(rng, filler_pool, target, max_count=4)
    return MicroProbeExample(
        probe_id=f"induction_{idx:04d}",
        kind="induction",
        context_len=context_len,
        prompt_tokens=prompt,
        target_token=target,
        distractor_tokens=distractors,
        metadata={
            "trigger_token": trigger,
            "first_occurrence_pos": first_a_pos,
            "target_source_pos": first_a_pos + 1,
        },
    )


def _gen_associative_recall(
    rng: np.random.Generator,
    idx: int,
    vocab_size: int,
    context_len: int,
) -> MicroProbeExample:
    """Key-value pairs packed in context ending with a query key `k_q -> v_q`."""
    sep = 0
    usable = list(range(1, vocab_size))
    n_pairs = min(max(2, (context_len - 2) // 3), len(usable) // 2)
    picked = [int(x) for x in rng.choice(usable, size=2 * n_pairs, replace=False)]
    keys = picked[:n_pairs]
    values = picked[n_pairs:]

    query_idx = int(rng.integers(0, n_pairs))
    query_key = keys[query_idx]
    target = values[query_idx]

    body: list[int] = []
    for k, v in zip(keys, values, strict=True):
        body.extend((k, v, sep))

    filler_needed = context_len - 1 - len(body)
    prefix = [sep] * max(0, filler_needed)
    prompt = (prefix + body + [query_key])[-context_len:]
    if len(prompt) < context_len:
        prompt = [sep] * (context_len - len(prompt)) + prompt

    distractors = _pick_distractors(rng, values, target, max_count=4)
    return MicroProbeExample(
        probe_id=f"associative_recall_{idx:04d}",
        kind="associative_recall",
        context_len=context_len,
        prompt_tokens=prompt,
        target_token=target,
        distractor_tokens=distractors,
        metadata={
            "query_key": query_key,
            "num_pairs": n_pairs,
            "query_pair_index": query_idx,
        },
    )


def _gen_state_tracking(
    rng: np.random.Generator,
    idx: int,
    vocab_size: int,
    context_len: int,
) -> MicroProbeExample:
    """Track cumulative modular state `s <- (s + op) mod n_states` across context."""
    n_states = min(8, max(3, vocab_size // 4))
    op_offset = n_states
    n_ops = min(4, max(2, vocab_size - op_offset))
    sep = vocab_size - 1

    init_state = int(rng.integers(0, n_states))
    n_steps = max(2, min(context_len - 2, max(4, context_len // 2)))
    ops = [int(rng.integers(0, n_ops)) for _ in range(n_steps)]

    state = init_state
    for delta in ops:
        state = (state + delta) % n_states
    target = state

    op_tokens = [op_offset + d for d in ops]
    pad_len = context_len - 1 - len(op_tokens)
    prompt = [sep] * max(0, pad_len) + [init_state] + op_tokens
    prompt = prompt[-context_len:]
    if len(prompt) < context_len:
        prompt = [sep] * (context_len - len(prompt)) + prompt

    distractors = _pick_distractors(rng, list(range(n_states)), target, max_count=4)
    return MicroProbeExample(
        probe_id=f"state_tracking_{idx:04d}",
        kind="state_tracking",
        context_len=context_len,
        prompt_tokens=prompt,
        target_token=target,
        distractor_tokens=distractors,
        metadata={
            "n_states": n_states,
            "init_state": init_state,
            "n_transitions": n_steps,
            "op_token_offset": op_offset,
        },
    )


def _gen_arithmetic(
    rng: np.random.Generator,
    idx: int,
    vocab_size: int,
    context_len: int,
) -> MicroProbeExample:
    """Modular addition probe `[... pad ..., a, +, b, =] -> (a + b) mod base`."""
    plus_tok = vocab_size - 3
    eq_tok = vocab_size - 2
    pad_tok = vocab_size - 1
    base = max(4, vocab_size - 3)

    a = int(rng.integers(0, base))
    b = int(rng.integers(0, base))
    target = (a + b) % base

    expr = [a, plus_tok, b, eq_tok]
    pad_len = max(0, context_len - len(expr))
    prompt = ([pad_tok] * pad_len + expr)[-context_len:]

    distractors = _pick_distractors(
        rng,
        [(target + 1) % base, (target - 1) % base, (a * b) % base, a, b],
        target,
        max_count=4,
    )
    return MicroProbeExample(
        probe_id=f"arithmetic_{idx:04d}",
        kind="arithmetic",
        context_len=context_len,
        prompt_tokens=prompt,
        target_token=target,
        distractor_tokens=distractors,
        metadata={
            "a": a,
            "b": b,
            "base": base,
            "op": "add_mod",
            "plus_token": plus_tok,
            "eq_token": eq_tok,
        },
    )


def _gen_niah_ruler(
    rng: np.random.Generator,
    idx: int,
    vocab_size: int,
    context_len: int,
) -> MicroProbeExample:
    """Needle-in-a-Haystack retrieval with unique `(key, val)` planted at varied depth."""
    marker_tok = 0
    usable = list(range(1, vocab_size))
    needle_key, target = (int(x) for x in rng.choice(usable, size=2, replace=False))
    haystack_pool = [t for t in usable if t not in (needle_key, target)]

    prompt = [int(x) for x in rng.choice(haystack_pool, size=context_len, replace=True)]
    max_insert = max(0, context_len - 5)
    insert_pos = int(rng.integers(0, max_insert + 1))

    prompt[insert_pos] = marker_tok
    prompt[insert_pos + 1] = needle_key
    prompt[insert_pos + 2] = target
    prompt[-2] = marker_tok
    prompt[-1] = needle_key

    distractors = _pick_distractors(rng, haystack_pool, target, max_count=4)
    depth_frac = float(insert_pos) / float(max(context_len - 1, 1))
    return MicroProbeExample(
        probe_id=f"niah_ruler_{idx:04d}",
        kind="niah_ruler",
        context_len=context_len,
        prompt_tokens=prompt,
        target_token=target,
        distractor_tokens=distractors,
        metadata={
            "marker_token": marker_tok,
            "needle_key": needle_key,
            "needle_pos": insert_pos,
            "needle_depth_frac": depth_frac,
        },
    )


_GENERATORS: dict[
    MicroProbeKind,
    Callable[[np.random.Generator, int, int, int], MicroProbeExample],
] = {
    "induction": _gen_induction,
    "associative_recall": _gen_associative_recall,
    "state_tracking": _gen_state_tracking,
    "arithmetic": _gen_arithmetic,
    "niah_ruler": _gen_niah_ruler,
}


def generate_micro_probe_suite(
    *,
    kinds: Sequence[MicroProbeKind] | None = None,
    examples_per_kind: int = 16,
    vocab_size: int = 256,
    context_len: int = 64,
    seed: int = 42,
) -> list[MicroProbeExample]:
    """Deterministically generate synthetic capability micro-probe examples."""
    if examples_per_kind < 1:
        raise ValueError("examples_per_kind must be >= 1")
    if vocab_size < 16:
        raise ValueError("vocab_size must be >= 16")
    if context_len < 12:
        raise ValueError("context_len must be >= 12")

    selected_kinds: tuple[MicroProbeKind, ...] = (
        ALL_MICRO_PROBE_KINDS if kinds is None else tuple(kinds)
    )
    if not selected_kinds:
        raise ValueError("kinds must not be empty")
    for kind in selected_kinds:
        if kind not in _GENERATORS:
            raise ValueError(f"Unsupported micro-probe kind: {kind!r}")

    rng = np.random.default_rng(seed)
    examples: list[MicroProbeExample] = []
    for kind in selected_kinds:
        gen_fn = _GENERATORS[kind]
        for idx in range(examples_per_kind):
            ex = gen_fn(rng, idx, vocab_size, context_len)
            examples.append(ex)
    return examples


def _context_mode_for_len(context_len: int) -> str:
    if context_len >= 65536:
        return "long_ctx_64k"
    if context_len >= 16384:
        return "long_ctx_16k"
    return "file"


def evaluate_micro_probes(
    examples: Sequence[MicroProbeExample],
    score_fn: Callable[[Sequence[int], int], tuple[float, bool]],
    *,
    eval_suite_id: str = "micro_probes_v1",
    run_id: str | None = None,
    step: int = 0,
    direct_flops: float = 0.0,
    all_in_flops: float = 0.0,
    wallclock_gpu_hours: float = 0.0,
    tokens_seen: int = 0,
    telemetry_writer: ParquetTelemetryWriter | None = None,
    schedule_phase: str = "decayed",
    is_wsd_cooldown: bool = False,
    ts: datetime | None = None,
) -> MicroProbeSuiteReport:
    """Evaluate a micro-probe suite using `score_fn(prompt_tokens, target_token) -> (logprob, is_top1)`.

    Optionally writes `metric_name='acc'` and `metric_name='nll'` summary rows per kind
    into the Parquet `eval_results` table.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    if telemetry_writer is not None and not run_id:
        raise ValueError("run_id is required when telemetry_writer is provided")

    by_kind_nlls: dict[MicroProbeKind, list[float]] = defaultdict(list)
    by_kind_probs: dict[MicroProbeKind, list[float]] = defaultdict(list)
    by_kind_hits: dict[MicroProbeKind, list[float]] = defaultdict(list)
    by_kind_ctx_lens: dict[MicroProbeKind, set[int]] = defaultdict(set)

    all_nlls: list[float] = []
    all_hits: list[float] = []

    for ex in examples:
        raw_logprob, raw_correct = score_fn(ex.prompt_tokens, ex.target_token)
        if isinstance(raw_logprob, bool) or not isinstance(raw_logprob, (int, float)):
            raise ValueError(
                f"score_fn must return numeric logprob for {ex.probe_id}, got {raw_logprob!r}"
            )
        logprob = float(raw_logprob)
        if not math.isfinite(logprob) or logprob > 0.0:
            raise ValueError(
                f"score_fn returned invalid logprob {logprob!r} for {ex.probe_id} "
                "(must be finite and <= 0.0)"
            )
        if not isinstance(raw_correct, bool):
            raise ValueError(
                f"score_fn must return bool for is_top1_correct on {ex.probe_id}, "
                f"got {raw_correct!r}"
            )

        nll = -logprob
        prob = math.exp(logprob)
        hit = 1.0 if raw_correct else 0.0

        by_kind_nlls[ex.kind].append(nll)
        by_kind_probs[ex.kind].append(prob)
        by_kind_hits[ex.kind].append(hit)
        by_kind_ctx_lens[ex.kind].add(ex.context_len)

        all_nlls.append(nll)
        all_hits.append(hit)

    by_kind_summary: dict[str, MicroProbeKindSummary] = {}
    for kind in by_kind_nlls:
        nlls = by_kind_nlls[kind]
        probs = by_kind_probs[kind]
        hits = by_kind_hits[kind]
        count = len(nlls)
        by_kind_summary[kind] = MicroProbeKindSummary(
            kind=kind,
            count=count,
            accuracy=float(sum(hits) / count),
            mean_nll=float(sum(nlls) / count),
            mean_target_prob=float(sum(probs) / count),
        )

    total = len(all_nlls)
    report = MicroProbeSuiteReport(
        eval_suite_id=eval_suite_id,
        total_examples=total,
        overall_accuracy=float(sum(all_hits) / total),
        overall_mean_nll=float(sum(all_nlls) / total),
        by_kind=by_kind_summary,
    )

    if telemetry_writer is not None:
        assert run_id is not None
        event_ts = (
            ts.replace(tzinfo=UTC)
            if ts is not None and ts.tzinfo is None
            else (ts.astimezone(UTC) if ts is not None else datetime.now(UTC))
        )
        rows: list[dict[str, Any]] = []
        for kind_key, summary in by_kind_summary.items():
            kind_lit = summary.kind
            ctx_lens = by_kind_ctx_lens[kind_lit]
            eval_ctx_len = next(iter(ctx_lens)) if len(ctx_lens) == 1 else max(ctx_lens)
            ctx_mode = _context_mode_for_len(eval_ctx_len)
            nll_sum = float(sum(by_kind_nlls[kind_lit]))
            base_row: dict[str, Any] = {
                "run_id": run_id,
                "step": step,
                "ts": event_ts,
                "tokens_seen": tokens_seen,
                "direct_flops": direct_flops,
                "all_in_flops": all_in_flops,
                "wallclock_gpu_hours": wallclock_gpu_hours,
                "schedule_phase": schedule_phase,
                "is_wsd_cooldown": is_wsd_cooldown,
                "eval_suite_id": eval_suite_id,
                "domain": kind_key,
                "context_mode": ctx_mode,
                "eval_context_len": eval_ctx_len,
                "n_samples": summary.count,
                "nll_sum": nll_sum,
            }
            rows.append({**base_row, "metric_name": "acc", "value": summary.accuracy})
            rows.append({**base_row, "metric_name": "nll", "value": summary.mean_nll})
        telemetry_writer.write_rows("eval_results", rows)

    return report


__all__ = [
    "ALL_MICRO_PROBE_KINDS",
    "MicroProbeExample",
    "MicroProbeKind",
    "MicroProbeKindSummary",
    "MicroProbeSuiteReport",
    "evaluate_micro_probes",
    "generate_micro_probe_suite",
]
