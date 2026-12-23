"""Comprehensive CPU-only tests for Wave 4 `reishi.eval` advanced modules."""

from __future__ import annotations

import math
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from reishi.common.flops import nll_to_bpb
from reishi.eval import (
    ALL_MICRO_PROBE_KINDS,
    AttentionLengthBucket,
    InferenceBenchResult,
    audit_multi_length_attention_parity,
    compute_kv_bytes_per_token,
    evaluate_micro_probes,
    evaluate_ptq_sensitivity,
    generate_micro_probe_suite,
    plan_suite_rotation_back_evals,
    run_inference_benchmark,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    DatasetSnapshot,
    EnvFingerprint,
    EvalSuite,
    Experiment,
    Run,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher
from reishi.storage.telemetry_query import DuckDBTelemetryReader

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "analytics" / "001_telemetry_tables.sql"


def _sql_table_columns(table_name: str) -> set[str]:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    pattern = rf"CREATE TABLE IF NOT EXISTS {re.escape(table_name)}\s*\((.*?)\);"
    match = re.search(pattern, sql, flags=re.DOTALL)
    assert match is not None, f"Table {table_name} not found in {SCHEMA_PATH}"
    cols: set[str] = set()
    for line in match.group(1).splitlines():
        stripped = line.split("--", 1)[0].strip().rstrip(",")
        if not stripped:
            continue
        cols.add(stripped.split()[0])
    return cols


# ---------------------------------------------------------------------------
# 1. Synthetic Capability Micro-Probes
# ---------------------------------------------------------------------------


def test_generate_micro_probe_suite_all_kinds_and_determinism() -> None:
    s1 = generate_micro_probe_suite(examples_per_kind=6, vocab_size=128, context_len=48, seed=123)
    s2 = generate_micro_probe_suite(examples_per_kind=6, vocab_size=128, context_len=48, seed=123)
    assert s1 == s2
    assert len(s1) == 5 * 6

    seen_kinds = {ex.kind for ex in s1}
    assert seen_kinds == set(ALL_MICRO_PROBE_KINDS)

    for ex in s1:
        assert len(ex.prompt_tokens) == 48
        assert ex.context_len == 48
        assert 0 <= ex.target_token < 128
        assert all(0 <= tok < 128 for tok in ex.prompt_tokens)
        assert all(0 <= tok < 128 for tok in ex.distractor_tokens)
        assert ex.target_token not in ex.distractor_tokens

        if ex.kind == "induction":
            trig = ex.metadata["trigger_token"]
            first_pos = ex.metadata["first_occurrence_pos"]
            assert ex.prompt_tokens[first_pos] == trig
            assert ex.prompt_tokens[first_pos + 1] == ex.target_token
            assert ex.prompt_tokens[-1] == trig
        elif ex.kind == "associative_recall":
            qk = ex.metadata["query_key"]
            assert ex.prompt_tokens[-1] == qk
            pos = ex.prompt_tokens.index(qk)
            assert ex.prompt_tokens[pos + 1] == ex.target_token
        elif ex.kind == "state_tracking":
            n_states = ex.metadata["n_states"]
            assert 0 <= ex.target_token < n_states
            op_offset = ex.metadata["op_token_offset"]
            n_trans = ex.metadata["n_transitions"]
            init_idx = len(ex.prompt_tokens) - 1 - n_trans
            state = ex.prompt_tokens[init_idx]
            for tok in ex.prompt_tokens[init_idx + 1 :]:
                state = (state + (tok - op_offset)) % n_states
            assert state == ex.target_token
        elif ex.kind == "arithmetic":
            a = ex.metadata["a"]
            b = ex.metadata["b"]
            base = ex.metadata["base"]
            assert ex.prompt_tokens[-4] == a
            assert ex.prompt_tokens[-3] == ex.metadata["plus_token"]
            assert ex.prompt_tokens[-2] == b
            assert ex.prompt_tokens[-1] == ex.metadata["eq_token"]
            assert ex.target_token == (a + b) % base
        elif ex.kind == "niah_ruler":
            marker = ex.metadata["marker_token"]
            nkey = ex.metadata["needle_key"]
            npos = ex.metadata["needle_pos"]
            assert ex.prompt_tokens[npos] == marker
            assert ex.prompt_tokens[npos + 1] == nkey
            assert ex.prompt_tokens[npos + 2] == ex.target_token
            assert ex.prompt_tokens[-2] == marker
            assert ex.prompt_tokens[-1] == nkey


def test_evaluate_micro_probes_perfect_vs_random_and_parquet_emission(tmp_path: Path) -> None:
    examples = generate_micro_probe_suite(examples_per_kind=4, vocab_size=64, context_len=32, seed=7)

    perfect = evaluate_micro_probes(
        examples,
        lambda _prompt, _target: (-0.01, True),
        eval_suite_id="micro_probes_test",
    )
    assert perfect.total_examples == 20
    assert perfect.overall_accuracy == pytest.approx(1.0)
    assert perfect.overall_mean_nll == pytest.approx(0.01)
    assert len(perfect.by_kind) == 5
    for summary in perfect.by_kind.values():
        assert summary.count == 4
        assert summary.accuracy == pytest.approx(1.0)
        assert summary.mean_nll == pytest.approx(0.01)
        assert summary.mean_target_prob == pytest.approx(math.exp(-0.01))

    spool_dir = tmp_path / "spool"
    parquet_dir = tmp_path / "parquet"
    writer = ParquetTelemetryWriter(spool_dir)

    rng = np.random.default_rng(9)
    random_report = evaluate_micro_probes(
        examples,
        lambda _prompt, _target: (float(-rng.uniform(2.0, 4.0)), False),
        eval_suite_id="micro_probes_test",
        run_id="run-probe-1",
        step=250,
        direct_flops=1e12,
        all_in_flops=1.1e12,
        wallclock_gpu_hours=0.5,
        tokens_seen=1_000_000,
        telemetry_writer=writer,
    )
    assert random_report.overall_accuracy == pytest.approx(0.0)
    assert random_report.overall_mean_nll > 2.0

    writer.flush()
    TelemetrySpoolFlusher(spool_dir, parquet_dir).flush_once()
    reader = DuckDBTelemetryReader(parquet_root=parquet_dir)
    res = reader.query_metrics_sql(
        "SELECT domain, metric_name, value, n_samples FROM eval_results "
        "WHERE run_id = 'run-probe-1' ORDER BY domain, metric_name"
    )
    assert res.row_count == 10
    metrics_seen = {(row[0], row[1]) for row in res.rows}
    for kind in ALL_MICRO_PROBE_KINDS:
        assert (kind, "acc") in metrics_seen
        assert (kind, "nll") in metrics_seen

    with pytest.raises(ValueError, match=r"<= 0\.0"):
        evaluate_micro_probes(examples[:1], lambda _p, _t: (0.25, True))
    with pytest.raises(ValueError, match="finite"):
        evaluate_micro_probes(examples[:1], lambda _p, _t: (float("-inf"), False))


# ---------------------------------------------------------------------------
# 2. Inference Benchmark, SQL Schema 1-to-1 Match & DuckDB Summary View
# ---------------------------------------------------------------------------


def test_inference_bench_schema_match_and_duckdb_view_roundtrip(tmp_path: Path) -> None:
    assert set(InferenceBenchResult.model_fields) == _sql_table_columns("inference_benchmarks")

    kv_std = compute_kv_bytes_per_token(n_layers=32, n_kv_heads=8, head_dim=128, dtype_bytes=2.0)
    assert kv_std == 2 * 32 * 8 * 128 * 2

    kv_mla = compute_kv_bytes_per_token(
        n_layers=32, n_kv_heads=8, head_dim=128, dtype_bytes=2.0, mla_latent_dim=512
    )
    assert kv_mla == 32 * 512 * 2
    assert kv_mla < kv_std

    kv_ssm = compute_kv_bytes_per_token(
        n_layers=32, n_kv_heads=0, head_dim=0, ssm_state_bytes_per_layer=4096
    )
    assert kv_ssm == 32 * 4096

    spool_dir = tmp_path / "spool"
    parquet_dir = tmp_path / "parquet"
    writer = ParquetTelemetryWriter(spool_dir)

    res = run_inference_benchmark(
        run_id="run-inf-1",
        hardware_sku="H100-SXM5-80GB",
        serving_engine="vllm",
        batch_size=4,
        context_len=8192,
        prefill_fn=lambda: time.sleep(0.002),
        decode_step_fn=lambda: time.sleep(0.0005),
        decode_steps=4,
        model_active_params=1_000_000_000,
        kv_bytes_per_token=kv_std,
        weight_dtype_bytes=2.0,
        quant_scheme="bf16",
        ptq_bpb_delta=0.0,
        ptq_nll_delta=0.0,
        step=500,
        ts=datetime(2026, 12, 23, 12, 0, tzinfo=UTC),
        telemetry_writer=writer,
    )
    assert res.prefill_ttft_ms is not None and res.prefill_ttft_ms > 0.0
    assert res.decode_tpot_ms is not None and res.decode_tpot_ms > 0.0
    assert res.decode_tok_per_s is not None and res.decode_tok_per_s > 0.0
    assert res.ptq_format == "native"
    expected_kv_gb = (4 * 8192 * kv_std) / float(1024**3)
    assert res.kv_cache_gb == pytest.approx(expected_kv_gb)
    expected_decode_ai = (2.0 * 1e9 * 4.0) / (2.0 * 1e9 + 4 * 8192 * kv_std)
    assert res.decode_arith_intensity == pytest.approx(expected_decode_ai)

    writer.flush()
    TelemetrySpoolFlusher(spool_dir, parquet_dir).flush_once()
    reader = DuckDBTelemetryReader(parquet_root=parquet_dir)
    q = reader.query_metrics_sql(
        "SELECT run_id, hardware_sku, serving_engine, context_len, ptq_format, "
        "avg_ttft_ms, avg_tpot_ms, avg_decode_tok_s, avg_decode_arith_intensity, "
        "max_kv_cache_gb, avg_ptq_bpb_delta "
        "FROM v_inference_ptq_summary WHERE run_id = 'run-inf-1'"
    )
    assert q.row_count == 1
    row = q.rows[0]
    assert row[0] == "run-inf-1"
    assert row[1] == "H100-SXM5-80GB"
    assert row[2] == "vllm"
    assert row[3] == 8192
    assert row[4] == "native"
    assert row[9] == pytest.approx(expected_kv_gb)
    assert row[10] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. PTQ Sensitivity Analysis
# ---------------------------------------------------------------------------


def test_evaluate_ptq_sensitivity_sqnr_and_bpb_delta() -> None:
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((128, 64)).astype(np.float32)
    byte_count = 1000
    base_nll = 800.0

    def eval_fn(w: np.ndarray) -> tuple[float, int]:
        mse = float(np.mean((w - weights.astype(np.float64)) ** 2))
        return base_nll + 500.0 * mse, byte_count

    results = evaluate_ptq_sensitivity(
        weights,
        eval_fn,
        schemes=("int8", "fp8_e4m3", "nvfp4", "int4"),
    )
    by_scheme = {r.quant_scheme: r for r in results}
    assert set(by_scheme) == {"int8", "fp8_e4m3", "nvfp4", "int4"}

    # 8-bit formats must retain markedly higher SQNR than 4-bit formats.
    assert by_scheme["int8"].sqnr_db > by_scheme["fp8_e4m3"].sqnr_db
    assert by_scheme["fp8_e4m3"].sqnr_db > by_scheme["nvfp4"].sqnr_db
    assert by_scheme["fp8_e4m3"].sqnr_db > by_scheme["int4"].sqnr_db

    # Lower quantization error yields smaller BPB degradation.
    assert by_scheme["int8"].ptq_bpb_delta < by_scheme["nvfp4"].ptq_bpb_delta
    assert by_scheme["fp8_e4m3"].ptq_bpb_delta < by_scheme["int4"].ptq_bpb_delta
    for r in results:
        expected_bpb_delta = nll_to_bpb(base_nll + r.ptq_nll_delta, byte_count) - nll_to_bpb(
            base_nll, byte_count
        )
        assert r.ptq_bpb_delta == pytest.approx(expected_bpb_delta)
        assert r.bytes_per_param > 0.0


# ---------------------------------------------------------------------------
# 4. Multi-Length Attention Parity Audit
# ---------------------------------------------------------------------------


def test_audit_multi_length_attention_parity_pass_and_failure_modes() -> None:
    clean_buckets = [
        AttentionLengthBucket(context_len=4096, bpb=0.80, retrieval_acc=0.98),
        AttentionLengthBucket(context_len=16384, bpb=0.81, retrieval_acc=0.95),
        AttentionLengthBucket(context_len=32768, bpb=0.82, retrieval_acc=0.92),
        AttentionLengthBucket(context_len=65536, bpb=0.84, retrieval_acc=0.88),
    ]
    ok = audit_multi_length_attention_parity(
        clean_buckets,
        kv_or_state_bytes_per_token=32768,
        max_kv_bytes_per_token=65536,
    )
    assert ok.passed is True
    assert ok.missing_lengths == []
    assert ok.retrieval_floor_passed is True
    assert ok.long_context_degradation_bpb == pytest.approx(0.04)
    assert ok.failure_reasons == []

    # Catch missing 64k
    missing_64k = audit_multi_length_attention_parity(
        clean_buckets[:-1],
        kv_or_state_bytes_per_token=32768,
    )
    assert missing_64k.passed is False
    assert missing_64k.missing_lengths == [65536]

    # Catch BPB collapse, low retrieval acc, and KV budget violation simultaneously
    bad_buckets = [
        AttentionLengthBucket(context_len=4096, bpb=0.80, retrieval_acc=0.95),
        AttentionLengthBucket(context_len=16384, bpb=0.85, retrieval_acc=0.85),
        AttentionLengthBucket(context_len=32768, bpb=0.92, retrieval_acc=0.70),
        AttentionLengthBucket(context_len=65536, bpb=1.05, retrieval_acc=0.55),
    ]
    failed = audit_multi_length_attention_parity(
        bad_buckets,
        kv_or_state_bytes_per_token=131072,
        max_kv_bytes_per_token=65536,
        max_long_context_bpb_increase=0.05,
        min_retrieval_acc=0.80,
    )
    assert failed.passed is False
    assert failed.retrieval_floor_passed is False
    assert failed.long_context_degradation_bpb == pytest.approx(0.25)
    assert len(failed.failure_reasons) == 4


# ---------------------------------------------------------------------------
# 5. Uncheatable Eval Suite Rotation & Back-Eval Planner
# ---------------------------------------------------------------------------


def test_plan_suite_rotation_back_evals_detects_missing_suite(tmp_path: Path) -> None:
    db_path = tmp_path / "archive.db"
    db = DatabaseManager.from_url(f"sqlite:///{db_path}", role=DatabaseRole.HUMAN_ADMIN)
    db.create_schema()

    with db.session() as sess:
        sess.add_all(
            [
                EvalSuite(
                    eval_suite_id="uncheatable_v1",
                    suite_kind="uncheatable",
                    manifest_sha256="a" * 64,
                    is_active=True,
                ),
                EvalSuite(
                    eval_suite_id="uncheatable_v2",
                    suite_kind="uncheatable",
                    manifest_sha256="b" * 64,
                    is_active=True,
                ),
                EvalSuite(
                    eval_suite_id="uncheatable_v0_retired",
                    suite_kind="uncheatable",
                    manifest_sha256="c" * 64,
                    is_active=False,
                ),
                DatasetSnapshot(
                    snapshot_id="ds_v1",
                    name="Test DS",
                    tokenizer_id="tok",
                    tokenizer_hash="t" * 64,
                    total_tokens=1_000_000,
                    mixture_spec={"code": 1.0},
                ),
                EnvFingerprint(
                    fingerprint_hash="fp_1",
                    hardware_sku="H100",
                    gpu_count=8,
                    interconnect="nvlink",
                    container_digest="sha256:abc",
                    framework_version="torch-2.6",
                    driver_or_runtime_version="cuda-12.6",
                    dataset_snapshot_id="ds_v1",
                    tokenizer_hash="t" * 64,
                    eval_harness_sha="e" * 40,
                    dataloader_seed=42,
                ),
                Experiment(
                    experiment_id="00000000-0000-0000-0000-000000000001",
                    short_code="exp-001",
                    title="Baseline",
                    axis="architecture",
                    hypothesis="h",
                    minimal_diff_summary="d",
                    base_git_sha="1" * 40,
                    config_hash="2" * 64,
                    config_json={},
                ),
                Run(
                    run_id="run-frontier-1",
                    experiment_id="00000000-0000-0000-0000-000000000001",
                    fingerprint_hash="fp_1",
                    dataset_snapshot_id="ds_v1",
                    runner_adapter="bare_metal_torchrun",
                    hardware_sku="H100",
                    tier="T3_validation",
                    status="completed",
                    is_pareto_frontier=True,
                    n_active_params=100_000_000,
                    n_total_params=100_000_000,
                    target_tokens=1_000_000,
                    checkpoint_uri="s3://ckpts/run-frontier-1/final",
                ),
                Run(
                    run_id="run-frontier-no-ckpt",
                    experiment_id="00000000-0000-0000-0000-000000000001",
                    fingerprint_hash="fp_1",
                    dataset_snapshot_id="ds_v1",
                    runner_adapter="bare_metal_torchrun",
                    hardware_sku="H100",
                    tier="T3_validation",
                    status="completed",
                    is_pareto_frontier=True,
                    n_active_params=100_000_000,
                    n_total_params=100_000_000,
                    target_tokens=1_000_000,
                    checkpoint_uri=None,
                ),
                Run(
                    run_id="run-non-frontier",
                    experiment_id="00000000-0000-0000-0000-000000000001",
                    fingerprint_hash="fp_1",
                    dataset_snapshot_id="ds_v1",
                    runner_adapter="bare_metal_torchrun",
                    hardware_sku="H100",
                    tier="T1_proxy",
                    status="completed",
                    is_pareto_frontier=False,
                    n_active_params=100_000_000,
                    n_total_params=100_000_000,
                    target_tokens=1_000_000,
                    checkpoint_uri="s3://ckpts/run-non-frontier/final",
                ),
            ]
        )

    spool_dir = tmp_path / "spool"
    parquet_dir = tmp_path / "parquet"
    writer = ParquetTelemetryWriter(spool_dir)
    writer.write_row(
        "eval_results",
        {
            "run_id": "run-frontier-1",
            "step": 1000,
            "ts": datetime(2026, 12, 23, 12, 0, tzinfo=UTC),
            "tokens_seen": 1_000_000,
            "direct_flops": 1e15,
            "all_in_flops": 1e15,
            "wallclock_gpu_hours": 1.0,
            "eval_suite_id": "uncheatable_v1",
            "domain": "overall",
            "metric_name": "bpb",
            "value": 0.72,
        },
    )
    writer.flush()
    TelemetrySpoolFlusher(spool_dir, parquet_dir).flush_once()

    reader = DuckDBTelemetryReader(parquet_root=parquet_dir)
    plan = plan_suite_rotation_back_evals(db, reader, suite_kind="uncheatable")

    assert plan.active_suites == ["uncheatable_v1", "uncheatable_v2"]
    assert plan.frontier_runs_checked == 1
    assert len(plan.jobs) == 1
    job = plan.jobs[0]
    assert job.run_id == "run-frontier-1"
    assert job.checkpoint_uri == "s3://ckpts/run-frontier-1/final"
    assert job.missing_eval_suite_id == "uncheatable_v2"
    assert "uncheatable_v2" in job.reason
