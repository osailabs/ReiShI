"""Unit and integration tests for Layer 2 `reishi.corpus`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from reishi.common.config import ReishiConfig, RSIConfig
from reishi.corpus import (
    BadBatchForensicsIndex,
    BatchDocumentRef,
    CorpusWindowRow,
    CorpusWindowTracker,
    DocumentSample,
    FlywheelGuard,
    audit_synthetic_flywheel,
    compute_domain_loss_slope,
    compute_exact_and_fuzzy_dedup,
    compute_simhash64,
    compute_text_diversity,
    compute_tokenizer_diagnostics,
    hamming_distance64,
    verify_packing_attention_mask,
)
from reishi.storage.parquet_schemas import TELEMETRY_TABLE_SCHEMAS
from reishi.storage.parquet_sink import ParquetTelemetryWriter


def _build_block_diagonal_causal_mask(doc_ids: list[int]) -> NDArray[np.int8]:
    arr = np.asarray(doc_ids, dtype=np.int64)
    pos = np.arange(len(doc_ids))
    causal = pos[None, :] <= pos[:, None]
    same_doc = arr[:, None] == arr[None, :]
    mask: NDArray[np.int8] = np.asarray(causal & same_doc, dtype=np.int8)
    return mask


def test_exact_and_fuzzy_dedup_detection() -> None:
    base_words = [f"token{i:03d}" for i in range(180)]
    base_para = " ".join(base_words)
    # Single-word edit in a 180-word paragraph leaves ~97% of 5-word shingles intact.
    edited_words = list(base_words)
    edited_words[90] = "modifiedtoken"
    near_dup_para = " ".join(edited_words)
    exact_dup_para = "  " + base_para.upper().replace(" ", "   ") + "\n"
    unrelated_para = " ".join(f"astronomy{j:03d}" for j in range(180))

    sig_base = compute_simhash64(base_para, shingle_size=5)
    sig_near = compute_simhash64(near_dup_para, shingle_size=5)
    sig_unrelated = compute_simhash64(unrelated_para, shingle_size=5)
    assert sig_base is not None
    assert sig_near is not None
    assert sig_unrelated is not None

    near_dist = hamming_distance64(sig_base, sig_near)
    unrelated_dist = hamming_distance64(sig_base, sig_unrelated)
    assert near_dist <= 3
    assert unrelated_dist > 10

    summary = compute_exact_and_fuzzy_dedup(
        [base_para, exact_dup_para, near_dup_para, unrelated_para],
        shingle_size=5,
        simhash_hamming_threshold=3,
    )
    assert summary.total_docs == 4
    assert summary.exact_dup_count == 1
    assert summary.fuzzy_dup_count == 1
    assert summary.exact_dup_rate == pytest.approx(0.25)
    assert summary.fuzzy_dup_rate == pytest.approx(0.25)
    assert summary.combined_dedup_rate == pytest.approx(0.5)

    # Unrelated texts have 0% exact and fuzzy duplication.
    unrelated = compute_exact_and_fuzzy_dedup(
        [
            "Alpha beta gamma delta epsilon zeta eta theta iota kappa.",
            "Mountaineering requires durable ropes crampons helmets and alpine weather forecasting.",
            "SELECT user_id, COUNT(*) FROM events GROUP BY user_id HAVING COUNT(*) > 5;",
        ]
    )
    assert unrelated.exact_dup_count == 0
    assert unrelated.fuzzy_dup_count == 0
    assert unrelated.combined_dedup_rate == 0.0

    # Empty corpus handled cleanly.
    empty = compute_exact_and_fuzzy_dedup([])
    assert empty.total_docs == 0
    assert empty.combined_dedup_rate == 0.0


def test_dedup_validation_and_determinism() -> None:
    text = "deterministic hashing avoids python salted hash across operating systems"
    assert compute_simhash64(text, shingle_size=3) == compute_simhash64(text, shingle_size=3)
    assert compute_simhash64("   ... !!! ") is None

    with pytest.raises(ValueError, match="shingle_size"):
        compute_exact_and_fuzzy_dedup(["hello"], shingle_size=0)
    with pytest.raises(ValueError, match="simhash_hamming_threshold"):
        compute_exact_and_fuzzy_dedup(["hello"], simhash_hamming_threshold=65)


def test_tokenizer_diagnostics_exact_metrics() -> None:
    docs = [
        DocumentSample(
            doc_id="c1",
            domain="code",
            text="def add(a, b): return a + b",  # 7 whitespace words
            token_count=14,
            byte_count=27,
            byte_fallback_tokens=0,
        ),
        DocumentSample(
            doc_id="c2",
            domain="code",
            text="x = 1",  # 3 words
            token_count=6,
            byte_count=None,  # inferred UTF-8 = 5 bytes
            byte_fallback_tokens=2,
        ),
        DocumentSample(
            doc_id="w1",
            domain="web",
            text="café latte",  # 2 words, 11 UTF-8 bytes
            token_count=4,
            byte_fallback_tokens=1,
        ),
        DocumentSample(
            doc_id="empty",
            domain="empty",
            text="",
            token_count=0,
            byte_fallback_tokens=0,
        ),
    ]

    diags = compute_tokenizer_diagnostics(docs)
    assert set(diags) == {"code", "empty", "web"}

    code = diags["code"]
    assert code.doc_count == 2
    assert code.total_tokens == 20
    assert code.fertility_tokens_per_word == pytest.approx(20 / 10)
    assert code.bytes_per_token == pytest.approx((27 + 5) / 20)
    assert code.byte_fallback_rate == pytest.approx(2 / 20)

    web = diags["web"]
    assert web.fertility_tokens_per_word == pytest.approx(2.0)
    assert web.bytes_per_token == pytest.approx(len("café latte".encode()) / 4)
    assert web.byte_fallback_rate == pytest.approx(0.25)

    empty = diags["empty"]
    assert empty.fertility_tokens_per_word == 0.0
    assert empty.bytes_per_token == 0.0
    assert empty.byte_fallback_rate == 0.0

    with pytest.raises(ValidationError, match="byte_fallback_tokens"):
        DocumentSample(
            doc_id="bad",
            domain="code",
            text="hello",
            token_count=2,
            byte_fallback_tokens=3,
        )


def test_verify_packing_attention_mask_clean_and_leakage() -> None:
    seq1_docs = [10, 10, 10, 11, 11]
    seq2_docs = [20, 20, 21, 21, -1]  # -1 is padding
    clean_mask1 = _build_block_diagonal_causal_mask(seq1_docs)
    clean_mask2 = _build_block_diagonal_causal_mask(seq2_docs)

    clean = verify_packing_attention_mask(
        [seq1_docs, seq2_docs],
        [clean_mask1, clean_mask2],
        truncated_flags=[False, True],
    )
    assert clean.total_sequences == 2
    assert clean.cross_doc_leakage_flag is False
    assert clean.leakage_violations == 0
    assert clean.truncation_rate == pytest.approx(0.5)
    assert clean.mean_docs_per_seq == pytest.approx(2.0)
    # Derived non-padding doc lengths: [3, 2, 2, 2]
    assert clean.doc_length_p50 == pytest.approx(2.0)
    assert clean.doc_length_p99 >= 2.0

    # Inject exactly one cross-document leakage bit (query in doc 11 attending to key in doc 10).
    leaky_mask1 = clean_mask1.copy()
    leaky_mask1[3, 1] = 1
    leaky = verify_packing_attention_mask(
        [seq1_docs, seq2_docs],
        [leaky_mask1, clean_mask2],
    )
    assert leaky.cross_doc_leakage_flag is True
    assert leaky.leakage_violations == 1

    # Inject exactly one future causal violation inside the same doc.
    future_mask1 = clean_mask1.copy()
    future_mask1[0, 2] = 1
    future = verify_packing_attention_mask([seq1_docs], [future_mask1])
    assert future.cross_doc_leakage_flag is True
    assert future.leakage_violations == 1

    # Real token attending to padding (-1) is also a cross-doc violation.
    pad_leak_mask2 = clean_mask2.copy()
    pad_leak_mask2[4, 2] = 1
    pad_leak = verify_packing_attention_mask([seq2_docs], [pad_leak_mask2])
    assert pad_leak.cross_doc_leakage_flag is True
    assert pad_leak.leakage_violations == 1

    # Explicit doc_lengths override works cleanly.
    stats_only = verify_packing_attention_mask(
        [seq1_docs],
        attention_mask_per_seq=None,
        doc_lengths=[10, 20, 30, 100],
    )
    assert stats_only.cross_doc_leakage_flag is False
    assert stats_only.doc_length_p50 == pytest.approx(25.0)

    # Shape mismatch raises ValueError.
    with pytest.raises(ValueError, match="attention mask must have shape"):
        verify_packing_attention_mask([[0, 0]], [np.ones((3, 3), dtype=np.int8)])


def test_compute_domain_loss_slope() -> None:
    assert compute_domain_loss_slope([100], [2.5]) is None
    assert compute_domain_loss_slope([100, 100], [2.5, 2.3]) is None

    slope = compute_domain_loss_slope([100, 200, 300], [3.0, 2.5, 2.0])
    assert slope is not None
    assert slope == pytest.approx(-0.005)

    # Log-step OLS slope: y = 4.0 - 0.5 * ln(step)
    steps = [10, 100, 1000]
    losses = [4.0 - 0.5 * math.log(s) for s in steps]
    log_slope = compute_domain_loss_slope(steps, losses, use_log_step=True)
    assert log_slope is not None
    assert log_slope == pytest.approx(-0.5)

    # Non-finite values are skipped cleanly.
    filtered_slope = compute_domain_loss_slope(
        [0, 10, 20],
        [float("nan"), 2.0, 1.0],
    )
    assert filtered_slope == pytest.approx(-0.1)

    with pytest.raises(ValueError, match="must match"):
        compute_domain_loss_slope([1, 2], [1.0])


def test_corpus_window_tracker_and_parquet_writer_roundtrip(tmp_path: Path) -> None:
    tracker = CorpusWindowTracker(
        run_id="run-corpus-001",
        dataset_snapshot_id="snap-v1",
        nominal_shares={"code": 0.6, "web": 0.4},
        corpus_domain_tokens={"code": 1000, "web": 500},
    )

    clean_diag = verify_packing_attention_mask(
        [[0, 0, 1, 1]],
        [_build_block_diagonal_causal_mask([0, 0, 1, 1])],
        truncated_flags=[False],
    )
    tracker.record_step(
        step=10,
        docs=[
            DocumentSample(
                doc_id="c1",
                domain="code",
                text="def foo(x): return x * 2",
                token_count=300,
                quality_score=0.9,
                ref_ppl=8.0,
            ),
            DocumentSample(
                doc_id="c2",
                domain="code",
                text="def foo(x): return x * 2",  # exact dup inside domain
                token_count=300,
                quality_score=0.7,
                ref_ppl=10.0,
            ),
            DocumentSample(
                doc_id="w1",
                domain="web",
                text="Modern compiler pipelines optimize loops aggressively.",
                token_count=400,
                quality_score=0.5,
                ref_ppl=20.0,
                was_truncated=True,
            ),
        ],
        packing_diagnostics=clean_diag,
        val_losses_by_domain={"code": 2.0, "web": 2.5},
    )
    win1 = tracker.flush_window(step_start=1, step_end=10)
    assert [r.domain for r in win1] == ["code", "web"]
    assert tracker.flush_window(step_start=11, step_end=11) == []

    code_w1, web_w1 = win1
    assert code_w1.realized_token_share == pytest.approx(0.6)
    assert code_w1.nominal_token_share == pytest.approx(0.6)
    assert code_w1.epoch_num == pytest.approx(600 / 1000)
    assert code_w1.quality_score_p50 == pytest.approx(0.8)
    assert code_w1.ref_ppl_p50 == pytest.approx(9.0)
    assert code_w1.dedup_rate == pytest.approx(0.5)
    assert code_w1.cross_doc_leakage_flag is False
    assert code_w1.val_loss_slope is None

    assert web_w1.realized_token_share == pytest.approx(0.4)
    assert web_w1.epoch_num == pytest.approx(400 / 500)
    assert web_w1.truncation_rate == pytest.approx(1.0)

    # Window 2 carries cumulative epoch and computes val_loss_slope from history.
    leaky_diag = verify_packing_attention_mask(
        [[0, 0, 1, 1]],
        [np.ones((4, 4), dtype=np.int8)],
    )
    tracker.record_step(
        step=20,
        docs=[
            DocumentSample(
                doc_id="c3",
                domain="code",
                text="class Engine: pass",
                token_count=400,
                quality_score=0.95,
                ref_ppl=7.0,
            ),
        ],
        packing_diagnostics=leaky_diag,
        val_losses_by_domain={"code": 1.8},
    )
    win2 = tracker.flush_window(step_start=11, step_end=20)
    assert len(win2) == 1
    code_w2 = win2[0]
    assert code_w2.epoch_num == pytest.approx(1.0)
    assert code_w2.cross_doc_leakage_flag is True
    assert code_w2.val_loss_slope == pytest.approx((1.8 - 2.0) / (20 - 10))

    # Schema matches corpus_windows 1-to-1 and writes cleanly via ParquetTelemetryWriter.
    expected_cols = set(TELEMETRY_TABLE_SCHEMAS["corpus_windows"].names)
    assert set(CorpusWindowRow.model_fields) == expected_cols

    writer = ParquetTelemetryWriter(tmp_path / "spool")
    all_rows = [r.to_telemetry_row() for r in (*win1, *win2)]
    writer.write_rows("corpus_windows", all_rows)
    written_files = writer.flush()
    assert len(written_files) == 1

    table = pq.read_table(written_files[0])
    assert table.num_rows == 3
    assert set(table.column_names) == expected_cols
    assert table.column("run_id").to_pylist() == ["run-corpus-001"] * 3


def test_flywheel_diversity_and_collapse_defense() -> None:
    organic_texts = [
        "Distributed matrix multiplication relies on collective reduce scatter operations across high bandwidth interconnects.",
        "Botanical taxonomy classifies flowering angiosperms by floral morphology vascular anatomy and molecular phylogenetics.",
        "Medieval maritime republics charted Mediterranean currents using portolan compass charts and dead reckoning.",
        "Convex optimization guarantees global optimality whenever objective functions and feasible sets remain strictly convex.",
        "Seismographs detect primary compressional waves arriving significantly ahead of secondary shear vibrations.",
    ]

    organic_report = audit_synthetic_flywheel(
        organic_texts,
        recursion_depth=0,
        verifier_type="execution_verified",
        real_token_frac=1.0,
        organic_baseline_texts=organic_texts,
    )
    assert organic_report.passed is True
    assert organic_report.collapse_risk_level == "low"
    assert organic_report.violations == []
    assert organic_report.entropy_ratio_vs_organic == pytest.approx(1.0)
    assert organic_report.tail_retention_ratio_vs_organic == pytest.approx(1.0)

    # Low real_token_frac fails when recursion_depth > 0.
    low_real = audit_synthetic_flywheel(
        organic_texts,
        recursion_depth=1,
        verifier_type="execution_verified",
        real_token_frac=0.10,
        min_real_token_frac=0.25,
        organic_baseline_texts=organic_texts,
    )
    assert low_real.passed is False
    assert low_real.collapse_risk_level == "medium"
    assert any("real_token_frac" in v for v in low_real.violations)

    # Unverified multi-generation recursion is rejected.
    unverified_gen2 = audit_synthetic_flywheel(
        organic_texts,
        recursion_depth=2,
        verifier_type="unverified",
        real_token_frac=0.50,
    )
    assert unverified_gen2.passed is False
    assert any("Unverified multi-generation" in v for v in unverified_gen2.violations)

    # Degenerate repetitive synthetic corpus triggers "high" collapse risk.
    degenerate_texts = [
        "the model generates the same safe phrase " * 20,
        "the model generates the same safe phrase " * 20,
    ]
    collapse_report = audit_synthetic_flywheel(
        degenerate_texts,
        recursion_depth=2,
        verifier_type="heuristic",
        real_token_frac=0.40,
        organic_baseline_texts=organic_texts,
    )
    assert collapse_report.passed is False
    assert collapse_report.collapse_risk_level == "high"
    assert collapse_report.entropy_ratio_vs_organic is not None
    assert collapse_report.entropy_ratio_vs_organic < 0.85
    assert collapse_report.candidate_diversity.self_repetition_4gram_rate > 0.25
    assert len(collapse_report.violations) >= 2

    # Empty corpus diversity returns zeros and fails audit with high risk.
    empty_div = compute_text_diversity([])
    assert empty_div.total_tokens == 0
    assert empty_div.vocab_size == 0
    empty_report = audit_synthetic_flywheel(
        [],
        recursion_depth=0,
        verifier_type="execution_verified",
        real_token_frac=1.0,
    )
    assert empty_report.passed is False
    assert empty_report.collapse_risk_level == "high"

    # Config convenience helper reads cfg.rsi.min_real_token_frac_synthetic_flywheel.
    cfg = ReishiConfig(rsi=RSIConfig(min_real_token_frac_synthetic_flywheel=0.40))
    guard = FlywheelGuard.from_config(cfg)
    assert guard.min_real_token_frac == pytest.approx(0.40)
    guard_report = guard.audit(
        organic_texts,
        recursion_depth=1,
        verifier_type="formal_proof",
        real_token_frac=0.35,
    )
    assert guard_report.passed is False


def test_bad_batch_forensics_index_persistence_and_ranking(tmp_path: Path) -> None:
    index_dir = tmp_path / "forensics"

    doc_normal = BatchDocumentRef(
        doc_id="doc-normal",
        shard_uri="s3://bucket/shard_001.parquet",
        domain="web",
        byte_offset=0,
        byte_length=1024,
        token_count=256,
        quality_score=0.80,
        mean_nll=2.1,
    )
    doc_spike = BatchDocumentRef(
        doc_id="doc-spike",
        shard_uri="s3://bucket/shard_002.parquet",
        domain="code",
        byte_offset=4096,
        byte_length=2048,
        token_count=512,
        quality_score=0.15,
        mean_nll=9.7,
    )
    doc_tied_low_q = BatchDocumentRef(
        doc_id="doc-tied-low-q",
        shard_uri="s3://bucket/shard_003.parquet",
        domain="web",
        token_count=128,
        quality_score=0.10,
        mean_nll=5.0,
    )
    doc_tied_high_q = BatchDocumentRef(
        doc_id="doc-tied-high-q",
        shard_uri="s3://bucket/shard_003.parquet",
        domain="web",
        token_count=1024,
        quality_score=0.90,
        mean_nll=5.0,
    )
    doc_no_nll_big = BatchDocumentRef(
        doc_id="doc-no-nll-big",
        shard_uri="s3://bucket/shard_004.parquet",
        domain="math",
        token_count=2048,
        quality_score=None,
        mean_nll=None,
    )

    with BadBatchForensicsIndex(index_dir) as idx:
        m1 = idx.record_batch(
            "run-A",
            100,
            [doc_normal, doc_tied_high_q, doc_no_nll_big, doc_spike, doc_tied_low_q],
        )
        m2 = idx.record_batch("run-B", 50, [doc_normal])
        # Deterministic content hash: same documents produce same hash.
        m2_dup = idx.record_batch("run-C", 1, [doc_normal])
        assert m2.batch_hash == m2_dup.batch_hash
        assert m1.batch_hash != m2.batch_hash
        assert m1.total_tokens == 256 + 1024 + 2048 + 512 + 128

    # Reopen from disk to verify persistence.
    with BadBatchForensicsIndex(index_dir) as reopened:
        by_step = reopened.lookup_by_step("run-A", 100)
        assert by_step is not None
        assert by_step == m1

        by_hash = reopened.lookup_by_hash(m1.batch_hash)
        assert by_hash is not None
        assert by_hash.run_id == "run-A"
        assert by_hash.step == 100

        assert reopened.lookup_by_step("run-missing", 999) is None
        assert reopened.lookup_by_hash("0" * 64) is None

        ranked = reopened.rank_suspect_documents(by_step, top_k=5)
        assert [d.doc_id for d in ranked] == [
            "doc-spike",
            "doc-tied-low-q",
            "doc-tied-high-q",
            "doc-normal",
            "doc-no-nll-big",
        ]
        assert reopened.rank_suspect_documents(by_step, top_k=0) == []


def test_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        DocumentSample.model_validate(
            {
                "doc_id": "d1",
                "domain": "code",
                "text": "print(1)",
                "token_count": 3,
                "unexpected": True,
            }
        )
    with pytest.raises(ValidationError):
        BatchDocumentRef.model_validate(
            {
                "doc_id": "d1",
                "shard_uri": "s3://b/s.parquet",
                "domain": "code",
                "extra_field": 123,
            }
        )


def test_forensics_nonfinite_nll_ranks_first_and_persists_strict_json(tmp_path: Path) -> None:
    import json
    import sqlite3

    from reishi.corpus import BatchManifest

    doc_finite = BatchDocumentRef(
        doc_id="doc-finite",
        shard_uri="s3://bucket/s1.parquet",
        domain="web",
        token_count=200,
        quality_score=0.5,
        mean_nll=12.0,
    )
    doc_neginf = BatchDocumentRef(
        doc_id="doc-neginf",
        shard_uri="s3://bucket/s1.parquet",
        domain="web",
        token_count=300,
        quality_score=0.5,
        mean_nll=float("-inf"),
    )
    doc_nan = BatchDocumentRef(
        doc_id="doc-nan",
        shard_uri="s3://bucket/s2.parquet",
        domain="code",
        token_count=100,
        quality_score=0.2,
        mean_nll=float("nan"),
    )
    doc_inf = BatchDocumentRef(
        doc_id="doc-inf",
        shard_uri="s3://bucket/s2.parquet",
        domain="math",
        token_count=150,
        quality_score=0.8,
        mean_nll=float("inf"),
    )

    # In-memory ranking places NaN / +inf ahead of finite and -inf.
    in_mem_manifest = BatchManifest(
        run_id="run-mem",
        step=1,
        batch_hash="a" * 64,
        documents=[doc_finite, doc_neginf, doc_inf, doc_nan],
        total_tokens=750,
    )
    in_mem_ranked = BadBatchForensicsIndex.rank_suspect_documents(in_mem_manifest, top_k=4)
    assert [d.doc_id for d in in_mem_ranked] == [
        "doc-nan",
        "doc-inf",
        "doc-finite",
        "doc-neginf",
    ]

    # Persisted JSON must be strict RFC 8259 (no NaN/Infinity tokens) and preserve suspect ranking.
    index_dir = tmp_path / "forensics_nonfinite"
    with BadBatchForensicsIndex(index_dir) as idx:
        recorded = idx.record_batch(
            "run-nan",
            42,
            [doc_finite, doc_neginf, doc_inf, doc_nan],
        )

    conn = sqlite3.connect(str(index_dir / "batch_forensics.db"))
    try:
        raw_json = conn.execute(
            "SELECT documents_json FROM batch_manifests WHERE run_id = ? AND step = ?",
            ("run-nan", 42),
        ).fetchone()[0]
    finally:
        conn.close()
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    # Strict parse with parse_constant raising guarantees valid RFC 8259 JSON.
    json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    with BadBatchForensicsIndex(index_dir) as reopened:
        loaded = reopened.lookup_by_step("run-nan", 42)
        assert loaded is not None
        assert loaded == recorded
        ranked = reopened.rank_suspect_documents(loaded, top_k=4)
        assert [d.doc_id for d in ranked] == [
            "doc-nan",
            "doc-inf",
            "doc-finite",
            "doc-neginf",
        ]
        assert ranked[0].has_nonfinite_nll is True
        assert ranked[1].has_nonfinite_nll is True
        assert ranked[2].has_nonfinite_nll is False
        assert ranked[3].has_nonfinite_nll is False


def test_corpus_window_tracker_no_packing_truncation_leak_across_domains() -> None:
    tracker = CorpusWindowTracker(
        run_id="run-trunc-001",
        dataset_snapshot_id="snap-v1",
        nominal_shares={"code": 0.5, "web": 0.5},
        corpus_domain_tokens={"code": 1000, "web": 1000},
    )
    packing_diag = verify_packing_attention_mask(
        [[0, 0, 1, 1]],
        [_build_block_diagonal_causal_mask([0, 0, 1, 1])],
        truncated_flags=[False, True],  # truncation_rate = 0.5
    )
    assert packing_diag.truncation_rate == pytest.approx(0.5)

    tracker.record_step(
        step=1,
        docs=[
            DocumentSample(
                doc_id="c1",
                domain="code",
                text="def f(): return 1",
                token_count=100,
                was_truncated=False,
            ),
            DocumentSample(
                doc_id="w1",
                domain="web",
                text="a long web document truncated at max seq len",
                token_count=100,
                was_truncated=True,
            ),
        ],
        packing_diagnostics=packing_diag,
    )
    rows = {r.domain: r for r in tracker.flush_window(step_start=1, step_end=1)}
    assert rows["code"].truncation_rate == pytest.approx(0.0)
    assert rows["web"].truncation_rate == pytest.approx(1.0)

    # When no doc-level truncation flags are set in the window, fallback to packing_trunc_rates.
    tracker.record_step(
        step=2,
        docs=[
            DocumentSample(
                doc_id="c2",
                domain="code",
                text="x = 2",
                token_count=50,
                was_truncated=False,
            ),
        ],
        packing_diagnostics=packing_diag,
    )
    fallback_rows = tracker.flush_window(step_start=2, step_end=2)
    assert fallback_rows[0].truncation_rate == pytest.approx(0.5)
