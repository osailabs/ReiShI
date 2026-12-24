"""Unit and integration tests for `reishi.eval` (Layer 2 Evaluation Engine)."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
import sqlalchemy as sa

from reishi.common.flops import bayesian_shrunk_variance, nll_to_bpb, nll_to_log_ppl
from reishi.eval import (
    ArchiveNoiseModel,
    CapabilityThresholdLike,
    CapabilityThresholdSpec,
    EvalResultRow,
    ExternalBenchmarkSpec,
    PretrainEvalAdapter,
    SealedAuditWorker,
    build_suite_manifest,
    check_ngram_contamination,
    compute_bpb_and_log_ppl,
    compute_brier_score,
    compute_continuous_pass_at_k,
    compute_normalized_answer_prob,
    evaluate_monorepo_pair,
    pass_at_k_unbiased,
    register_external_reference_model,
    score_exact_match_probe,
    verify_suite_manifest,
    write_eval_results_to_parquet,
)
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.models import (
    CapabilityThreshold,
    EvalSuite,
    ExternalReferenceModel,
    ReishiBase,
    SealedDivergenceAlert,
    SealedEvalResult,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher
from reishi.storage.telemetry_query import DuckDBTelemetryReader

# ---------------------------------------------------------------------------
# 1. Metrics, Monorepo Pair, Continuous Proxies & Archive Noise Model
# ---------------------------------------------------------------------------


def test_compute_bpb_and_log_ppl_exact_and_deterministic_bootstrap() -> None:
    nlls = [12.0, 20.0, 18.0, 30.0]
    byte_counts = [16, 32, 24, 40]
    tok_counts = [5, 10, 8, 12]

    s1 = compute_bpb_and_log_ppl(nlls, byte_counts, tok_counts, n_bootstrap=400, seed=42)
    s2 = compute_bpb_and_log_ppl(nlls, byte_counts, tok_counts, n_bootstrap=400, seed=42)

    assert s1 == s2
    assert s1.nll_sum == pytest.approx(80.0)
    assert s1.byte_count == 112
    assert s1.token_count == 35
    assert s1.n_samples == 4
    assert s1.bpb == pytest.approx(nll_to_bpb(80.0, 112))
    assert s1.log_ppl == pytest.approx(nll_to_log_ppl(80.0, 35))
    assert s1.ci_low <= s1.bpb <= s1.ci_high
    assert s1.ci_low < s1.ci_high


def test_compute_bpb_and_log_ppl_single_sample_and_validation() -> None:
    single = compute_bpb_and_log_ppl([10.0], [20], [5])
    assert single.ci_low == single.bpb == single.ci_high
    assert single.bpb == pytest.approx(nll_to_bpb(10.0, 20))
    assert single.log_ppl == pytest.approx(2.0)

    with pytest.raises(ValueError, match="must not be empty"):
        compute_bpb_and_log_ppl([], [], [])
    with pytest.raises(ValueError, match="equal length"):
        compute_bpb_and_log_ppl([1.0, 2.0], [10], [5, 5])
    with pytest.raises(ValueError, match="non-negative"):
        compute_bpb_and_log_ppl([-1.0], [10], [5])
    with pytest.raises(ValueError, match="byte_count must be positive"):
        compute_bpb_and_log_ppl([0.0], [0], [5])
    with pytest.raises(ValueError, match="alpha"):
        compute_bpb_and_log_ppl([1.0], [10], [5], alpha=1.2)


def test_evaluate_monorepo_pair_and_threshold_crossings() -> None:
    pre = compute_bpb_and_log_ppl([10.0, 10.0], [20, 20], [10, 10])  # log_ppl=1.0, bpb=0.72135
    ev = compute_bpb_and_log_ppl([15.0, 15.0], [20, 20], [10, 10])  # log_ppl=1.5, bpb=1.08202

    orm_thresh = CapabilityThreshold(
        eval_suite_id="monorepo_eval_v1",
        label="repo_refactor_bpb",
        metric_name="bpb",
        threshold_value=1.10,
    )
    thresholds: list[CapabilityThresholdLike] = [
        CapabilityThresholdSpec(label="bugfix_ppl", metric_name="log_ppl", threshold_value=1.60),
        CapabilityThresholdSpec(label="hard_ppl", metric_name="log_ppl", threshold_value=1.20),
        orm_thresh,
        CapabilityThresholdSpec(label="strict_bpb", metric_name="bpb", threshold_value=0.90),
    ]

    summary = evaluate_monorepo_pair(
        pre, ev, context_mode="repo_cross_file", capability_thresholds=thresholds
    )
    assert summary.context_mode == "repo_cross_file"
    assert summary.generalization_gap_log_ppl == pytest.approx(0.5)
    assert summary.generalization_gap_bpb == pytest.approx(ev.bpb - pre.bpb)
    assert summary.crossed_thresholds == ["bugfix_ppl", "repo_refactor_bpb"]


def test_compute_brier_score_binary_and_multiclass() -> None:
    # Binary: ((0.8-1)^2 + (0.2-0)^2 + (0.5-1)^2) / 3 = (0.04 + 0.04 + 0.25)/3
    assert compute_brier_score([0.8, 0.2, 0.5], [1, 0, 1]) == pytest.approx(0.33 / 3.0)

    # Multi-class with integer indices:
    # Row 0: (0.7-1)^2 + 0.2^2 + 0.1^2 = 0.09 + 0.04 + 0.01 = 0.14
    # Row 1: 0.1^2 + (0.8-1)^2 + 0.1^2 = 0.01 + 0.04 + 0.01 = 0.06
    # Mean = 0.10
    probs_mc = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]
    assert compute_brier_score(probs_mc, [0, 1]) == pytest.approx(0.10)
    assert compute_brier_score(probs_mc, [[1, 0, 0], [0, 1, 0]]) == pytest.approx(0.10)

    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        compute_brier_score([1.2], [1])
    with pytest.raises(ValueError, match="out of bounds"):
        compute_brier_score(probs_mc, [0, 3])


def test_compute_normalized_answer_prob() -> None:
    # Large negative shift confirms log-sum-exp numerical stability.
    lps = [
        [-1000.0, -1000.0],  # exact 0.5
        [-500.0, -500.0 + math.log(3.0), -500.0],  # correct index 1 -> 3/5 = 0.6
    ]
    assert compute_normalized_answer_prob(lps, [0, 1]) == pytest.approx(0.55)

    with pytest.raises(ValueError, match="out of range"):
        compute_normalized_answer_prob([[-1.0, -2.0]], [2])


def test_continuous_and_unbiased_pass_at_k() -> None:
    # n == k: exact 1 - prod(1 - p_i)
    assert compute_continuous_pass_at_k([0.2, 0.5, 0.8], k=3) == pytest.approx(
        1.0 - (0.8 * 0.5 * 0.2)
    )
    # n == 1: exact 1 - (1 - p)^k
    assert compute_continuous_pass_at_k([0.3], k=4) == pytest.approx(1.0 - 0.7**4)
    # 1 < n < k: constant p matches 1 - (1 - p)^k
    assert compute_continuous_pass_at_k([0.25, 0.25], k=4) == pytest.approx(1.0 - 0.75**4)
    # n > k with binary {0, 1} probabilities matches Chen et al. unbiased pass@k exactly.
    binary_probs = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    for k in (1, 2, 3, 4, 5):
        assert compute_continuous_pass_at_k(binary_probs, k=k) == pytest.approx(
            pass_at_k_unbiased(6, 2, k)
        )
    # Constant p with n > k matches 1 - (1 - p)^k
    assert compute_continuous_pass_at_k([0.4] * 5, k=2) == pytest.approx(1.0 - 0.6**2)
    # Unbiased edge case: n - c < k => 1.0
    assert pass_at_k_unbiased(5, 3, 3) == 1.0

    with pytest.raises(ValueError, match="k must satisfy"):
        pass_at_k_unbiased(3, 1, 4)


def test_archive_noise_model_bayesian_shrinkage_and_bucketing() -> None:
    model = ArchiveNoiseModel(prior_var=0.04, prior_dof=5.0, min_runs_no_shrinkage=10)

    # N = 0 -> pure prior
    est0 = model.estimate("uncheatable_v1", "code", "T1")
    assert est0.used_prior_shrinkage is True
    assert est0.n_historical_runs == 0
    assert est0.variance == pytest.approx(0.04)
    assert est0.stderr == pytest.approx(0.2)

    # N = 5 -> shrunk toward prior
    deltas_5 = [-0.01, 0.01, -0.02, 0.02, 0.0]
    model.record_residuals("uncheatable_v1", "code", "T1", deltas_5)
    est5 = model.estimate("uncheatable_v1", "code", "T1")
    mean5 = sum(deltas_5) / 5.0
    sample_var5 = sum((x - mean5) ** 2 for x in deltas_5) / 4.0
    expected_shrunk = bayesian_shrunk_variance(sample_var5, 5, 0.04, prior_dof=5.0)
    assert est5.used_prior_shrinkage is True
    assert est5.n_historical_runs == 5
    assert est5.variance == pytest.approx(expected_shrunk)

    # Separate bucket remains uncontaminated (heteroscedastic).
    est_math = model.estimate("uncheatable_v1", "math", "T1")
    assert est_math.n_historical_runs == 0
    assert est_math.variance == pytest.approx(0.04)

    # N = 10 -> pure empirical sample variance (no prior shrinkage)
    deltas_more = [-0.01, 0.01, -0.015, 0.015, 0.0]
    model.record_residuals("uncheatable_v1", "code", "T1", deltas_more)
    est10 = model.estimate("uncheatable_v1", "code", "T1")
    all_10 = deltas_5 + deltas_more
    mean10 = sum(all_10) / 10.0
    expected_var10 = sum((x - mean10) ** 2 for x in all_10) / 9.0
    assert est10.used_prior_shrinkage is False
    assert est10.n_historical_runs == 10
    assert est10.variance == pytest.approx(expected_var10)
    assert est10.stderr == pytest.approx(math.sqrt(expected_var10))


# ---------------------------------------------------------------------------
# 2. Suite Integrity Manifests & N-Gram Contamination Checker
# ---------------------------------------------------------------------------


def test_suite_manifest_and_tamper_detection(tmp_path: Path) -> None:
    suite_dir = tmp_path / "uncheatable_code_v1"
    (suite_dir / "nested").mkdir(parents=True)
    file_a = suite_dir / "a.txt"
    file_b = suite_dir / "nested" / "b.jsonl"
    file_a.write_text("alpha benchmark\n", encoding="utf-8")
    file_b.write_text('{"doc": "beta"}\n', encoding="utf-8")

    manifest = build_suite_manifest(
        suite_dir, eval_suite_id="uncheatable_code_v1", suite_kind="uncheatable"
    )
    assert manifest.file_count == 2
    assert list(manifest.file_hashes.keys()) == ["a.txt", "nested/b.jsonl"]
    assert manifest.total_bytes == file_a.stat().st_size + file_b.stat().st_size
    assert verify_suite_manifest(suite_dir, manifest.manifest_sha256) is True

    # Tamper by editing file content
    file_a.write_text("alpha benchmark!\n", encoding="utf-8")
    assert verify_suite_manifest(suite_dir, manifest.manifest_sha256) is False

    # Restore and tamper by adding an unexpected file
    file_a.write_text("alpha benchmark\n", encoding="utf-8")
    assert verify_suite_manifest(suite_dir, manifest.manifest_sha256) is True
    extra = suite_dir / "extra.txt"
    extra.write_text("leak", encoding="utf-8")
    assert verify_suite_manifest(suite_dir, manifest.manifest_sha256) is False

    # Restore and tamper by deleting a file
    extra.unlink()
    file_b.unlink()
    assert verify_suite_manifest(suite_dir, manifest.manifest_sha256) is False

    # Missing directory returns False cleanly
    assert verify_suite_manifest(tmp_path / "missing", manifest.manifest_sha256) is False


def test_check_ngram_contamination_disjoint_and_copied() -> None:
    train_texts = [
        "the quick brown fox jumps over the lazy dog while coding python benchmarks accurately every day",
        "distributed transformer training utilizes mixed precision kernels across interconnected accelerator nodes efficiently",
    ]
    clean_eval = [
        "completely unrelated astrophysical observations describe distant spiral galaxies forming luminous blue stars rapidly",
        "short doc",
    ]
    clean_report = check_ngram_contamination(
        train_texts, clean_eval, ngram_size=6, flag_threshold=0.02
    )
    assert clean_report.overlap_rate == 0.0
    assert clean_report.overlapping_ngrams == 0
    assert clean_report.contaminated_doc_indices == []
    assert clean_report.flagged is False
    assert clean_report.eval_ngrams_total > 0

    # Copied passage with casing/punctuation/whitespace differences must still be caught.
    dirty_eval = [
        clean_eval[0],
        "Intro text. THE QUICK, brown   fox\njumps over the lazy dog! Outro text.",
    ]
    dirty_report = check_ngram_contamination(
        train_texts, dirty_eval, ngram_size=6, flag_threshold=0.02
    )
    assert dirty_report.overlapping_ngrams > 0
    assert dirty_report.overlap_rate >= 0.02
    assert dirty_report.contaminated_doc_indices == [1]
    assert dirty_report.flagged is True


# ---------------------------------------------------------------------------
# 3. PretrainEvalAdapter, DuckDB Views, External Registry & Exact-Match Probe
# ---------------------------------------------------------------------------


def test_pretrain_eval_adapter_submodules_and_git_sha(tmp_path: Path) -> None:
    repo = tmp_path / "model1-recipe"
    for rel in ("evals/pretrain-eval", "evals/general-eval", "evals/sft-eval"):
        (repo / rel).mkdir(parents=True)

    pretrain_dir = repo / "evals/pretrain-eval"
    subprocess.run(["git", "init", str(pretrain_dir)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(pretrain_dir), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(pretrain_dir), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
    )
    (pretrain_dir / "README.md").write_text("pinned eval\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(pretrain_dir), "add", "README.md"], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "-C", str(pretrain_dir), "commit", "-m", "init"], check=True, capture_output=True
    )

    adapter = PretrainEvalAdapter(repo)
    resolved = adapter.verify_submodules()
    assert len(resolved) == 3
    sha = adapter.get_eval_harness_sha()
    assert len(sha) == 40
    assert all(ch in "0123456789abcdef" for ch in sha)


def test_parse_pretrain_eval_json_and_duckdb_views_roundtrip(tmp_path: Path) -> None:
    ts = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    # Format 1: flat domain-dict format (uncheatable BPB + log_ppl auto-computed)
    uncheatable_json = tmp_path / "uncheatable.json"
    uncheatable_json.write_text(
        json.dumps(
            {
                "eval_suite_id": "uncheatable_v1",
                "context_mode": "file",
                "eval_context_len": 4096,
                "domains": {
                    "code": {
                        "nll_sum": 120.0,
                        "byte_count": 400,
                        "token_count": 100,
                        "n_samples": 10,
                        "ci_low": 0.41,
                        "ci_high": 0.45,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Format 2: list-of-metrics format for paired monorepo pretrain & eval suites
    mono_pretrain_json = tmp_path / "mono_pretrain.json"
    mono_pretrain_json.write_text(
        json.dumps(
            {
                "eval_suite_id": "monorepo_pretrain_v1",
                "results": [
                    {
                        "domain": "code",
                        "metric_name": "log_ppl",
                        "nll_sum": 100.0,
                        "byte_count": 400,
                        "token_count": 100,
                        "context_mode": "file",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    mono_eval_json = tmp_path / "mono_eval.json"
    mono_eval_json.write_text(
        json.dumps(
            [
                {
                    "eval_suite_id": "monorepo_eval_v1",
                    "domain": "code",
                    "metric_name": "log_ppl",
                    "nll_sum": 150.0,
                    "byte_count": 400,
                    "token_count": 100,
                    "context_mode": "file",
                }
            ]
        ),
        encoding="utf-8",
    )

    def _parse(path: Path) -> list[EvalResultRow]:
        return PretrainEvalAdapter.parse_pretrain_eval_json(
            path,
            run_id="run_eval_001",
            step=1000,
            tokens_seen=1_000_000,
            direct_flops=1.0e16,
            all_in_flops=1.1e16,
            wallclock_gpu_hours=0.5,
            schedule_phase="decayed",
            is_wsd_cooldown=True,
            ts=ts,
        )

    rows_unch = _parse(uncheatable_json)
    assert len(rows_unch) == 2
    bpb_row = next(r for r in rows_unch if r.metric_name == "bpb")
    assert bpb_row.value == pytest.approx(nll_to_bpb(120.0, 400))

    rows_pre = _parse(mono_pretrain_json)
    rows_eval = _parse(mono_eval_json)
    assert rows_pre[0].value == pytest.approx(1.0)
    assert rows_eval[0].value == pytest.approx(1.5)

    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"
    with ParquetTelemetryWriter(spool_dir) as writer:
        write_eval_results_to_parquet(writer, [*rows_unch, *rows_pre, *rows_eval])

    flusher = TelemetrySpoolFlusher(spool_dir, parquet_root)
    report = flusher.flush_once()
    assert report.files_flushed == 1
    assert report.failed_files == []

    with DuckDBTelemetryReader(parquet_root) as reader:
        evidence = reader.query_metrics_sql(
            "SELECT metric_name, arithmetic_status FROM v_eval_evidence "
            "WHERE eval_suite_id = 'uncheatable_v1' ORDER BY metric_name"
        )
        assert evidence.rows == [["bpb", "consistent"], ["log_ppl", "consistent"]]

        frontier = reader.get_frontier_bpb_points(eval_suite_id="uncheatable_v1")
        assert frontier.row_count == 1
        point = dict(zip(frontier.columns, frontier.rows[0], strict=True))
        assert point["bpb"] == pytest.approx(nll_to_bpb(120.0, 400))
        assert [point["ci_low"], point["ci_high"]] == pytest.approx([0.41, 0.45])

        mono = reader.query_metrics_sql("SELECT * FROM v_monorepo_progression")
        assert mono.row_count == 1
        row_map = dict(zip(mono.columns, mono.rows[0], strict=True))
        assert row_map["pretrain_log_ppl"] == pytest.approx(1.0)
        assert row_map["eval_log_ppl"] == pytest.approx(1.5)
        assert row_map["generalization_gap_log_ppl"] == pytest.approx(0.5)
        assert row_map["pretrain_bpb"] == pytest.approx(nll_to_bpb(100.0, 400))
        assert row_map["eval_bpb"] == pytest.approx(nll_to_bpb(150.0, 400))


def test_register_external_reference_model_idempotent_upsert(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"
    with DatabaseManager.from_url(db_url, role=DatabaseRole.ORCHESTRATOR) as db:
        db.create_schema()
        with db.session() as sess:
            sess.add(
                EvalSuite(
                    eval_suite_id="uncheatable_v1",
                    suite_kind="uncheatable",
                    manifest_sha256="a" * 64,
                )
            )

        spec_v1 = ExternalBenchmarkSpec(
            model_id="qwen-ref-7b",
            eval_suite_id="uncheatable_v1",
            display_name="Qwen Ref 7B",
            organization="Alibaba",
            n_active_params=7_000_000_000,
            n_total_params=7_000_000_000,
            training_tokens=1_000_000_000_000,
            tokens_provenance="published",
            estimated_pretraining_flops=4.2e22,
            bpb=0.612,
            notes="initial",
        )
        first = register_external_reference_model(db, spec_v1)
        assert first.bpb == pytest.approx(0.612)

        spec_v2 = spec_v1.model_copy(update={"bpb": 0.605, "notes": "re-evaluated"})
        second = register_external_reference_model(db, spec_v2)
        assert second.bpb == pytest.approx(0.605)
        assert second.notes == "re-evaluated"

        with db.session() as sess:
            all_rows = list(sess.scalars(sa.select(ExternalReferenceModel)).all())
            assert len(all_rows) == 1
            assert all_rows[0].bpb == pytest.approx(0.605)


def test_score_exact_match_probe() -> None:
    res = score_exact_match_probe(
        "niah_exact_4k",
        predictions=["  42 ", "alpha", "WRONG", "omega\n"],
        references=["42", "alpha", "beta", "omega"],
    )
    assert res.probe_name == "niah_exact_4k"
    assert res.n_items == 4
    assert res.score == pytest.approx(0.75)
    assert res.details["correct"] == 3
    assert res.details["incorrect"] == 1
    assert res.details["incorrect_indices"] == [2]


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_parse_pretrain_eval_json_rejects_non_finite_values(
    tmp_path: Path, bad_literal: str
) -> None:
    bad_json = tmp_path / f"bad_{bad_literal}.json"
    bad_json.write_text(
        f'{{"eval_suite_id": "uncheatable_v1", "results": [{{"domain": "code", "metric_name": "bpb", "value": {bad_literal}}}]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        PretrainEvalAdapter.parse_pretrain_eval_json(
            bad_json,
            run_id="run_bad",
            step=1,
            tokens_seen=100,
            direct_flops=1.0e12,
            all_in_flops=1.0e12,
            wallclock_gpu_hours=0.1,
        )


# ---------------------------------------------------------------------------
# 4. Isolated HUMAN_ADMIN-Only SealedAuditWorker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden_role",
    [DatabaseRole.ORCHESTRATOR, DatabaseRole.MCP_OPERATOR, DatabaseRole.MCP_READONLY],
)
def test_sealed_audit_worker_rejects_non_admin_roles(
    tmp_path: Path, forbidden_role: DatabaseRole
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"
    with (
        DatabaseManager.from_url(db_url, role=forbidden_role) as db,
        pytest.raises(RolePermissionError),
    ):
        SealedAuditWorker(db)


def test_sealed_audit_worker_records_alerts_and_isolates_reishi_tables(tmp_path: Path) -> None:
    main_db_path = tmp_path / "archive.db"
    db_url = f"sqlite:///{main_db_path.as_posix()}"

    with DatabaseManager.from_url(db_url, role=DatabaseRole.HUMAN_ADMIN) as db:
        db.create_schema()
        worker = SealedAuditWorker(db, warning_gap_bpb=0.02, critical_gap_bpb=0.05)

        ln2 = math.log(2.0)
        byte_count = 1000
        # 1. Clean gap = 0.01 (< 0.02) -> no alert
        out_clean = worker.record_sealed_eval(
            "run_001",
            100,
            "sealed_v1",
            "f" * 40,
            "scheduled_periodic",
            nll_sum=0.51 * byte_count * ln2,
            byte_count=byte_count,
            token_count=250,
            dev_bpb=0.50,
        )
        assert out_clean.sealed_bpb == pytest.approx(0.51)
        assert out_clean.dev_vs_sealed_gap_bpb == pytest.approx(0.01)
        assert out_clean.alert_triggered is False
        assert out_clean.alert_severity is None
        assert out_clean.alert_id is None

        # 2. Warning gap = 0.025 (>= 0.02, < 0.05)
        out_warn = worker.record_sealed_eval(
            "run_002",
            200,
            "sealed_v1",
            "f" * 40,
            "promotion_candidate",
            nll_sum=0.525 * byte_count * ln2,
            byte_count=byte_count,
            dev_bpb=0.50,
        )
        assert out_warn.alert_triggered is True
        assert out_warn.alert_severity == "warning"
        assert out_warn.alert_id is not None

        # 3. Critical gap = 0.06 (>= 0.05)
        out_crit = worker.record_sealed_eval(
            "run_003",
            300,
            "sealed_v1",
            "f" * 40,
            "tier3_milestone",
            nll_sum=0.56 * byte_count * ln2,
            byte_count=byte_count,
            dev_bpb=0.50,
        )
        assert out_crit.alert_triggered is True
        assert out_crit.alert_severity == "critical"
        assert out_crit.alert_id is not None

        # Mark warning alert acknowledged and verify filtering
        with db.sealed_session() as sess:
            warn_row = sess.get(SealedDivergenceAlert, out_warn.alert_id)
            assert warn_row is not None
            warn_row.acknowledged = True

        unack = worker.list_divergence_alerts(unacknowledged_only=True)
        all_alerts = worker.list_divergence_alerts(unacknowledged_only=False)
        assert len(unack) == 1
        assert unack[0].severity == "critical"
        assert len(all_alerts) == 2

        with db.sealed_session() as sess:
            sealed_rows = list(sess.scalars(sa.select(SealedEvalResult)).all())
            assert len(sealed_rows) == 3

        # Verify hard isolation: main `reishi.*` DB contains zero sealed tables or rows.
        inspector = sa.inspect(db.engine)
        main_tables = set(inspector.get_table_names())
        assert "sealed_eval_results" not in main_tables
        assert "divergence_alerts" not in main_tables
        assert "eval_results" not in main_tables
        assert main_tables == {t.name for t in ReishiBase.metadata.sorted_tables}


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_sealed_audit_worker_rejects_non_finite_values(tmp_path: Path, bad_val: float) -> None:
    db_url = f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"
    with DatabaseManager.from_url(db_url, role=DatabaseRole.HUMAN_ADMIN) as db:
        db.create_schema()
        worker = SealedAuditWorker(db)
        with pytest.raises(ValueError, match="dev_bpb must be finite"):
            worker.record_sealed_eval(
                "run_bad",
                10,
                "sealed_v1",
                "f" * 40,
                "manual",
                nll_sum=100.0,
                byte_count=1000,
                dev_bpb=bad_val,
            )
        with pytest.raises(ValueError, match="nll_sum must be finite"):
            worker.record_sealed_eval(
                "run_bad",
                10,
                "sealed_v1",
                "f" * 40,
                "manual",
                nll_sum=bad_val,
                byte_count=1000,
                dev_bpb=0.5,
            )
