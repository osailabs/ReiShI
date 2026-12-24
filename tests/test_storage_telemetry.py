"""Comprehensive tests for ReiShI Parquet schemas, lock-free sink, DuckDB reader, and SQL sandbox."""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reishi.common.config import ReishiConfig, load_config
from reishi.common.enums import StorageMode
from reishi.storage.parquet_schemas import (
    TABLE_PARTITION_KEY,
    TELEMETRY_TABLE_SCHEMAS,
    normalize_rows_to_table,
)
from reishi.storage.parquet_sink import (
    ParquetTelemetryWriter,
    TelemetrySpoolFlusher,
)
from reishi.storage.telemetry_query import (
    ALLOWED_TELEMETRY_RELATIONS,
    TELEMETRY_VIEWS,
    DuckDBTelemetryReader,
    QueryResult,
    SqlSandboxError,
    validate_readonly_sql,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SQL_SCHEMA_PATH = REPO_ROOT / "schemas" / "analytics" / "001_telemetry_tables.sql"

_LN2 = 0.6931471805599453


def _parse_sql_schema(sql_text: str) -> tuple[dict[str, list[tuple[str, str, bool]]], dict[str, str]]:
    """Parse CREATE TABLE definitions (columns, SQL types, NOT NULL) and CREATE VIEW blocks."""
    tables: dict[str, list[tuple[str, str, bool]]] = {}
    for match in re.finditer(
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+(\w+)\s*\((.*?)\)\s*;",
        sql_text,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        table_name = match.group(1)
        body = match.group(2)
        cols: list[tuple[str, str, bool]] = []
        for raw_line in body.splitlines():
            line = re.sub(r"--.*$", "", raw_line).strip().rstrip(",").strip()
            if not line:
                continue
            parts = line.split()
            col_name = parts[0]
            sql_type = parts[1].upper()
            not_null = bool(re.search(r"\bNOT\s+NULL\b", line, flags=re.IGNORECASE))
            cols.append((col_name, sql_type, not_null))
        tables[table_name] = cols

    views: dict[str, str] = {}
    for match in re.finditer(
        r"(CREATE\s+OR\s+REPLACE\s+VIEW\s+(\w+)\s+AS\s+.*?;)",
        sql_text,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        views[match.group(2)] = match.group(1).strip()

    return tables, views


def _expected_arrow_type(sql_type: str) -> pa.DataType:
    mapping: dict[str, pa.DataType] = {
        "TIMESTAMPTZ": pa.timestamp("us", tz="UTC"),
        "VARCHAR": pa.string(),
        "JSON": pa.string(),
        "DOUBLE": pa.float64(),
        "BIGINT": pa.int64(),
        "INTEGER": pa.int32(),
        "BOOLEAN": pa.bool_(),
    }
    return mapping[sql_type]


def _base_ts(offset_sec: int = 0) -> datetime:
    return datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_sec)


def _sample_rows_for_all_tables(run_id: str = "run_alpha") -> dict[str, list[dict[str, Any]]]:
    ts = _base_ts()
    return {
        "step_metrics": [
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "tokens_seen": 1_000_000,
                "direct_flops": 1.0e17,
                "all_in_flops": 1.1e17,
                "wallclock_gpu_hours": 0.25,
                "train_loss": 2.40,
                "train_bpb": 0.42,
                "val_bpb_overall": 0.47,
                "val_bpb_by_domain": {"code": 0.36, "math": 0.45},
                "loss_by_pos_bucket": {"0-128": 2.1, "128-1k": 1.9},
                "aux_losses": {"moe_load_balance": 0.01},
                "pred_entropy": 2.6,
                "calibration_gap": 0.2,
                "decision_tok_nll": 3.1,
                "boilerplate_tok_nll": 0.8,
                "icl_context_slope": -0.15,
                "top1_acc": 0.58,
                "true_tok_mrr": 0.71,
                "logit_z_loss": 0.004,
                "excess_rho_loss": 0.65,
                "memorization_canary_nll": 1.2,
                "lr": 3.0e-4,
                "joules_per_token": 0.002,
            }
        ],
        "layer_metrics": [
            {
                "run_id": run_id,
                "step": 100,
                "layer_idx": 0,
                "component": "attn_q",
                "grad_norm": 0.12,
                "param_norm": 4.5,
                "outlier_kurtosis": 3.2,
            }
        ],
        "weight_spectrum_metrics": [
            {
                "run_id": run_id,
                "step": 100,
                "layer_idx": 0,
                "component": "qkv",
                "frobenius_norm": 12.0,
                "delta2_frob_norm": 0.05,
                "stable_rank": 8.0,
                "delta_stable_rank": -0.2,
                "effective_rank": 10.0,
                "spectral_entropy": 2.3,
                "esd_powerlaw_alpha": 2.7,
                "top_singular_values": [4.2, 3.1, 2.5],
                "grad_low_freq_energy_ratio": 0.4,
                "cos_w_g_slow": 0.15,
                "delta_w_cos_sim": 0.8,
                "sam_sharpness_proxy": 0.01,
                "adjacent_subspace_alignment": 0.55,
            },
            {
                "run_id": run_id,
                "step": 100,
                "layer_idx": 1,
                "component": "mlp_up",
                "frobenius_norm": 14.0,
                "delta2_frob_norm": 0.09,
                "stable_rank": 12.0,
                "delta_stable_rank": -0.4,
                "effective_rank": 14.0,
                "spectral_entropy": 2.7,
                "esd_powerlaw_alpha": 3.1,
                "top_singular_values": [5.0, 3.8],
                "grad_low_freq_energy_ratio": 0.6,
                "cos_w_g_slow": 0.25,
                "delta_w_cos_sim": 0.9,
                "sam_sharpness_proxy": 0.03,
                "adjacent_subspace_alignment": 0.65,
            },
        ],
        "optimizer_metrics": [
            {
                "run_id": run_id,
                "step": 100,
                "param_group": "2d_hidden",
                "optimizer_name": "muon",
                "effective_lr": 0.02,
                "rms_update_norm": 0.01,
                "update_effective_rank": 64.0,
                "grad_update_cos_sim": 0.85,
                "momentum_sign_agreement": 0.78,
                "grad_noise_scale_b_simple": 1.2e6,
                "batch_to_gns_ratio": 0.5,
                "ortho_residual_err": 1.5e-3,
                "opt_step_ms": 4.2,
                "opt_vram_gb": 12.5,
                "opt_flops_per_step": 1.0e12,
            },
            {
                "run_id": run_id,
                "step": 200,
                "param_group": "2d_hidden",
                "optimizer_name": "muon",
                "effective_lr": 0.015,
                "rms_update_norm": 0.008,
                "update_effective_rank": 60.0,
                "grad_update_cos_sim": 0.81,
                "momentum_sign_agreement": 0.74,
                "grad_noise_scale_b_simple": 1.4e6,
                "batch_to_gns_ratio": 0.6,
                "ortho_residual_err": 2.1e-3,
                "opt_step_ms": 4.6,
                "opt_vram_gb": 13.0,
                "opt_flops_per_step": 2.0e12,
            },
        ],
        "precision_metrics": [
            {
                "run_id": run_id,
                "step": 100,
                "layer_idx": 0,
                "tensor_role": "activations",
                "numeric_format": "fp8_e4m3",
                "sqnr_db": 22.0,
                "clip_saturation_frac": 0.001,
                "underflow_zero_frac": 0.02,
                "update_swamping_frac": 0.005,
                "precision_gap_bpb": 0.002,
            },
            {
                "run_id": run_id,
                "step": 200,
                "layer_idx": 1,
                "tensor_role": "activations",
                "numeric_format": "fp8_e4m3",
                "sqnr_db": 18.0,
                "clip_saturation_frac": 0.004,
                "underflow_zero_frac": 0.03,
                "update_swamping_frac": 0.007,
                "precision_gap_bpb": 0.005,
            },
        ],
        "kernel_benchmarks": [
            {
                "run_id": run_id,
                "ts": ts,
                "kernel_name": "fused_linear_ce",
                "backend": "triton",
                "hardware_sku": "H100-SXM5-80GB",
                "shape_signature": "B=4,L=4096,V=128k",
                "fwd_latency_us": 420.0,
                "bwd_latency_us": 680.0,
                "speedup_vs_baseline": 1.85,
                "sanitizer_passed": True,
                "equiv_passed": True,
            }
        ],
        "resource_profiles": [
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "node_id": "node-01",
                "hardware_sku": "H100-SXM5-80GB",
                "rank": 0,
                "gpu_sm_util_pct": 92.0,
                "tensor_core_util_pct": 80.0,
                "mfu": 0.54,
                "hbm_alloc_gb": 60.0,
                "hbm_read_gbps": 1800.0,
                "hbm_write_gbps": 600.0,
                "step_time_ms": 100.0,
                "comm_wait_ms": 10.0,
                "dataloader_stall_ms": 5.0,
                "checkpoint_pause_ms": 0.0,
                "straggler_skew_ms": 2.0,
                "comm_op_breakdown_json": {"AllReduce": {"busbw": 350.0}},
                "pipeline_stage_ms_json": {"fetch_ms": 1.5, "tok_ms": 2.0},
                "clock_throttled": False,
                "ecc_xid_count": 0,
                "hardware_validity_flag": "clean",
            },
            {
                "run_id": run_id,
                "step": 200,
                "ts": _base_ts(10),
                "node_id": "node-01",
                "hardware_sku": "H100-SXM5-80GB",
                "rank": 0,
                "gpu_sm_util_pct": 88.0,
                "tensor_core_util_pct": 76.0,
                "mfu": 0.50,
                "hbm_alloc_gb": 64.0,
                "hbm_read_gbps": 2000.0,
                "hbm_write_gbps": 800.0,
                "step_time_ms": 100.0,
                "comm_wait_ms": 20.0,
                "dataloader_stall_ms": 5.0,
                "checkpoint_pause_ms": 10.0,
                "straggler_skew_ms": 12.0,
                "clock_throttled": True,
                "ecc_xid_count": 1,
                "hardware_validity_flag": "degraded_throttled",
            },
        ],
        "loss_anomalies": [
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "anomaly_type": "loss_spike",
                "delta_loss": 0.85,
                "recovery_steps": 12,
                "suspected_cause": "data",
                "offending_doc_ids": ["doc_11", "doc_99"],
            }
        ],
        "eval_results": [
            # Direct BPB metric
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "tokens_seen": 1_000_000,
                "direct_flops": 1.0e17,
                "all_in_flops": 1.1e17,
                "wallclock_gpu_hours": 0.25,
                "eval_suite_id": "uncheatable_code_v1",
                "domain": "code",
                "metric_name": "bpb",
                "value": 0.38,
                "ci_low": 0.37,
                "ci_high": 0.39,
            },
            # Derived BPB from nll_sum / (byte_count * ln(2))
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "tokens_seen": 1_000_000,
                "direct_flops": 1.0e17,
                "all_in_flops": 1.1e17,
                "wallclock_gpu_hours": 0.25,
                "eval_suite_id": "uncheatable_math_v1",
                "domain": "math",
                "metric_name": "log_ppl",
                "value": 0.70,
                "nll_sum": 100.0 * _LN2,
                "byte_count": 200,
            },
            # Monorepo pretrain & eval pair for v_monorepo_progression
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "tokens_seen": 1_000_000,
                "direct_flops": 1.0e17,
                "all_in_flops": 1.1e17,
                "wallclock_gpu_hours": 0.25,
                "eval_suite_id": "monorepo_pretrain_v1",
                "domain": "code",
                "metric_name": "log_ppl",
                "context_mode": "repo_cross_file",
                "value": 0.72,
                "nll_sum": 72.0 * _LN2,
                "byte_count": 200,
            },
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "tokens_seen": 1_000_000,
                "direct_flops": 1.0e17,
                "all_in_flops": 1.1e17,
                "wallclock_gpu_hours": 0.25,
                "eval_suite_id": "monorepo_eval_v1",
                "domain": "code",
                "metric_name": "log_ppl",
                "context_mode": "repo_cross_file",
                "value": 0.80,
                "nll_sum": 80.0 * _LN2,
                "byte_count": 200,
            },
        ],
        "corpus_windows": [
            {
                "run_id": run_id,
                "dataset_snapshot_id": "ds_2026_12",
                "step_start": 0,
                "step_end": 100,
                "domain": "code",
                "realized_token_share": 0.42,
                "nominal_token_share": 0.40,
                "epoch_num": 1.0,
            }
        ],
        "inference_benchmarks": [
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "hardware_sku": "H100-SXM5-80GB",
                "serving_engine": "vllm",
                "batch_size": 8,
                "context_len": 8192,
                "prefill_ttft_ms": 40.0,
                "decode_tpot_ms": 12.0,
                "decode_tok_per_s": 83.3,
                "decode_arith_intensity": 24.0,
                "kv_cache_gb": 6.5,
                "ptq_format": "fp8",
                "ptq_bpb_delta": 0.004,
            },
            {
                "run_id": run_id,
                "step": 100,
                "ts": ts,
                "hardware_sku": "H100-SXM5-80GB",
                "serving_engine": "vllm",
                "batch_size": 16,
                "context_len": 8192,
                "prefill_ttft_ms": 60.0,
                "decode_tpot_ms": 16.0,
                "decode_tok_per_s": 62.5,
                "decode_arith_intensity": 48.0,
                "kv_cache_gb": 13.0,
                "ptq_format": "fp8",
                "ptq_bpb_delta": 0.006,
            },
        ],
        "cluster_goodput_windows": [
            {
                "window_start": ts,
                "window_end": _base_ts(3600),
                "node_id": "node-01",
                "hardware_sku": "H100-SXM5-80GB",
                "useful_train_frac": 0.88,
                "effective_goodput_pct": 88.0,
            }
        ],
    }


def test_schema_and_view_parity_with_sql_file() -> None:
    sql_text = SQL_SCHEMA_PATH.read_text(encoding="utf-8")
    sql_tables, sql_views = _parse_sql_schema(sql_text)

    assert len(sql_tables) == 12
    assert set(TELEMETRY_TABLE_SCHEMAS.keys()) == set(sql_tables.keys())
    assert set(TABLE_PARTITION_KEY.keys()) == set(sql_tables.keys())
    assert TABLE_PARTITION_KEY["cluster_goodput_windows"] == "node_id"
    for tbl in sql_tables:
        if tbl != "cluster_goodput_windows":
            assert TABLE_PARTITION_KEY[tbl] == "run_id"

    for table_name, sql_cols in sql_tables.items():
        schema = TELEMETRY_TABLE_SCHEMAS[table_name]
        assert schema.names == [name for name, _, _ in sql_cols], f"Column mismatch in {table_name}"
        for col_name, sql_type, not_null in sql_cols:
            field = schema.field(col_name)
            assert field.type == _expected_arrow_type(sql_type), (
                f"Type mismatch in {table_name}.{col_name}: {field.type} vs {sql_type}"
            )
            assert field.nullable is (not not_null), (
                f"Nullability mismatch in {table_name}.{col_name}"
            )

    assert len(sql_views) == 8
    assert set(TELEMETRY_VIEWS.keys()) == set(sql_views.keys())
    for view_name, sql_def in sql_views.items():
        assert TELEMETRY_VIEWS[view_name].strip() == sql_def.strip(), (
            f"View SQL drift in {view_name}"
        )

    assert set(sql_tables.keys()) | set(sql_views.keys()) == ALLOWED_TELEMETRY_RELATIONS


def test_normalize_rows_validation_and_conversions() -> None:
    # JSON dict/list serialization, timezone normalization, defaults applied
    non_utc = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone(timedelta(hours=-5)))
    tbl = normalize_rows_to_table(
        "step_metrics",
        [
            {
                "run_id": "r1",
                "step": 1,
                "ts": non_utc,
                "tokens_seen": 100,
                "direct_flops": 1e9,
                "all_in_flops": 1.1e9,
                "wallclock_gpu_hours": 0.01,
                "train_loss": 3.0,
                "train_bpb": 0.9,
                "lr": 1e-3,
                "val_bpb_by_domain": {"math": 0.8, "code": 0.7},
            }
        ],
    )
    row = tbl.to_pylist()[0]
    assert row["schedule_phase"] == "stable_trunk"
    assert row["is_wsd_cooldown"] is False
    assert row["fp8_overflow_count"] == 0
    assert row["jit_compile_sec"] == 0.0
    assert row["val_bpb_by_domain"] == '{"code":0.7,"math":0.8}'
    assert row["ts"].utcoffset() == timedelta(0)
    assert row["ts"].hour == 12

    # Unknown column rejected
    with pytest.raises(ValueError, match="unknown column"):
        normalize_rows_to_table("layer_metrics", [{"run_id": "r1", "step": 1, "layer_idx": 0, "component": "mlp", "bogus": 1}])

    # Missing required non-null column rejected
    with pytest.raises(ValueError, match="missing required"):
        normalize_rows_to_table("layer_metrics", [{"run_id": "r1", "step": 1, "layer_idx": 0}])

    # Empty table keeps exact schema
    empty_tbl = normalize_rows_to_table("step_metrics", [])
    assert empty_tbl.num_rows == 0
    assert empty_tbl.schema == TELEMETRY_TABLE_SCHEMAS["step_metrics"]


def test_empty_store_queries_all_tables_and_views(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    with DuckDBTelemetryReader(parquet_root) as reader:
        counts = reader.get_table_row_counts()
        assert len(counts) == 12
        assert all(c == 0 for c in counts.values())

        for rel in sorted(ALLOWED_TELEMETRY_RELATIONS):
            res = reader.query_metrics_sql(f'SELECT * FROM "{rel}"')
            assert isinstance(res, QueryResult)
            assert res.row_count == 0
            assert res.rows == []
            assert res.truncated is False
            assert len(res.columns) > 0


def test_write_flush_and_all_eight_analytical_views(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"
    sample = _sample_rows_for_all_tables("run_alpha")

    with ParquetTelemetryWriter(spool_dir, row_group_size=10) as writer:
        for table_name, rows in sample.items():
            writer.write_rows(table_name, rows)

    # Confirm hive-partitioned ZSTD parquet segments were created in spool
    spooled_files = sorted(spool_dir.rglob("*.parquet"))
    assert len(spooled_files) == 12
    assert (spool_dir / "cluster_goodput_windows" / "node_id=node-01").is_dir()
    assert (spool_dir / "step_metrics" / "run_id=run_alpha").is_dir()
    meta = pq.read_metadata(spooled_files[0])
    assert meta.row_group(0).column(0).compression == "ZSTD"

    # Drop a stray .tmp file to verify flusher ignores incomplete writes
    tmp_marker = spool_dir / "step_metrics" / "run_id=run_alpha" / ".part_999.parquet.tmp"
    tmp_marker.write_bytes(b"partial")

    flusher = TelemetrySpoolFlusher(spool_dir, parquet_root)
    report = flusher.flush_once()
    assert report.files_flushed == 12
    assert report.bytes_flushed > 0
    assert report.failed_files == []
    assert list(spool_dir.rglob("*.parquet")) == []
    assert tmp_marker.exists()

    with DuckDBTelemetryReader(parquet_root) as reader:
        counts = reader.get_table_row_counts()
        for table_name, rows in sample.items():
            assert counts[table_name] == len(rows)

        # 1. v_frontier_bpb_vs_flops (both direct bpb and nll_sum / (byte_count * ln(2)))
        frontier = reader.get_frontier_bpb_points()
        assert frontier.row_count == 4
        bpb_by_suite = {
            row[frontier.columns.index("eval_suite_id")]: row[frontier.columns.index("bpb")]
            for row in frontier.rows
        }
        assert bpb_by_suite["uncheatable_code_v1"] == pytest.approx(0.38)
        assert bpb_by_suite["uncheatable_math_v1"] == pytest.approx(0.50)

        # 2. v_monorepo_progression
        mono = reader.query_metrics_sql("SELECT * FROM v_monorepo_progression")
        assert mono.row_count == 1
        idx = {name: i for i, name in enumerate(mono.columns)}
        assert mono.rows[0][idx["generalization_gap_log_ppl"]] == pytest.approx(0.08)
        assert mono.rows[0][idx["pretrain_bpb"]] == pytest.approx(0.36)
        assert mono.rows[0][idx["eval_bpb"]] == pytest.approx(0.40)

        # 3. v_run_resource_summary
        res_sum = reader.query_metrics_sql("SELECT * FROM v_run_resource_summary")
        assert res_sum.row_count == 1
        idx = {name: i for i, name in enumerate(res_sum.columns)}
        assert res_sum.rows[0][idx["profile_samples"]] == 2
        assert res_sum.rows[0][idx["avg_hbm_total_gbps"]] == pytest.approx(2600.0)
        assert res_sum.rows[0][idx["peak_hbm_alloc_gb"]] == pytest.approx(64.0)
        assert res_sum.rows[0][idx["comm_wait_frac"]] == pytest.approx(0.15)
        assert res_sum.rows[0][idx["throttled_samples"]] == 1
        assert res_sum.rows[0][idx["degraded_samples"]] == 1
        assert res_sum.rows[0][idx["total_ecc_xid_errors"]] == 1

        # 4. v_nll_information_profile
        nll = reader.query_metrics_sql("SELECT * FROM v_nll_information_profile")
        assert nll.row_count == 1
        idx = {name: i for i, name in enumerate(nll.columns)}
        assert nll.rows[0][idx["calibration_gap"]] == pytest.approx(0.2)
        assert nll.rows[0][idx["joules_per_token"]] == pytest.approx(0.002)

        # 5. v_inference_ptq_summary
        ptq = reader.query_metrics_sql("SELECT * FROM v_inference_ptq_summary")
        assert ptq.row_count == 1
        idx = {name: i for i, name in enumerate(ptq.columns)}
        assert ptq.rows[0][idx["avg_ptq_bpb_delta"]] == pytest.approx(0.005)
        assert ptq.rows[0][idx["max_kv_cache_gb"]] == pytest.approx(13.0)

        # 6. v_precision_health_summary
        prec = reader.query_metrics_sql("SELECT * FROM v_precision_health_summary")
        assert prec.row_count == 1
        idx = {name: i for i, name in enumerate(prec.columns)}
        assert prec.rows[0][idx["min_sqnr_db"]] == pytest.approx(18.0)
        assert prec.rows[0][idx["avg_sqnr_db"]] == pytest.approx(20.0)
        assert prec.rows[0][idx["max_precision_gap_bpb"]] == pytest.approx(0.005)

        # 7. v_weight_grokking_signals
        grok = reader.query_metrics_sql("SELECT * FROM v_weight_grokking_signals")
        assert grok.row_count == 1
        idx = {name: i for i, name in enumerate(grok.columns)}
        assert grok.rows[0][idx["mean_effective_rank"]] == pytest.approx(12.0)
        assert grok.rows[0][idx["mean_stable_rank"]] == pytest.approx(10.0)
        assert grok.rows[0][idx["train_val_gap_bpb"]] == pytest.approx(0.05)

        # 8. v_optimizer_efficiency_summary
        opt = reader.query_metrics_sql("SELECT * FROM v_optimizer_efficiency_summary")
        assert opt.row_count == 1
        idx = {name: i for i, name in enumerate(opt.columns)}
        assert opt.rows[0][idx["total_opt_flops"]] == pytest.approx(3.0e12)
        assert opt.rows[0][idx["max_ortho_residual_err"]] == pytest.approx(2.1e-3)
        assert opt.rows[0][idx["peak_opt_vram_gb"]] == pytest.approx(13.0)

        # Verify convenience helper and JSON-column roundtrip
        step_res = reader.get_run_step_metrics("run_alpha")
        assert step_res.row_count == 1
        val_domain_idx = step_res.columns.index("val_bpb_by_domain")
        assert json.loads(step_res.rows[0][val_domain_idx]) == {"code": 0.36, "math": 0.45}


def test_concurrent_multi_writer_and_live_reader(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"
    flusher = TelemetrySpoolFlusher(spool_dir, parquet_root)
    reader = DuckDBTelemetryReader(parquet_root)
    errors: list[BaseException] = []
    stop_reader = threading.Event()

    def _writer_worker(run_id: str, count: int) -> None:
        try:
            with ParquetTelemetryWriter(spool_dir, row_group_size=5) as writer:
                for step in range(count):
                    writer.write_row(
                        "step_metrics",
                        {
                            "run_id": run_id,
                            "step": step,
                            "ts": _base_ts(step),
                            "tokens_seen": (step + 1) * 1000,
                            "direct_flops": float((step + 1) * 1e12),
                            "all_in_flops": float((step + 1) * 1.1e12),
                            "wallclock_gpu_hours": 0.01 * (step + 1),
                            "train_loss": 2.5 - 0.01 * step,
                            "train_bpb": 0.5 - 0.001 * step,
                            "lr": 1e-4,
                        },
                    )
                    if step % 10 == 0:
                        flusher.flush_once()
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    def _reader_worker() -> None:
        try:
            while not stop_reader.is_set():
                reader.refresh()
                res = reader.query_metrics_sql(
                    "SELECT run_id, COUNT(*) AS n FROM step_metrics GROUP BY run_id"
                )
                assert res.row_count <= 2
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    t1 = threading.Thread(target=_writer_worker, args=("run_w1", 40))
    t2 = threading.Thread(target=_writer_worker, args=("run_w2", 40))
    tr = threading.Thread(target=_reader_worker)

    tr.start()
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    stop_reader.set()
    tr.join()

    assert errors == []
    flusher.flush_once()
    reader.refresh()
    final = reader.query_metrics_sql(
        "SELECT run_id, COUNT(*) AS n FROM step_metrics GROUP BY run_id ORDER BY run_id"
    )
    reader.close()
    assert final.rows == [["run_w1", 40], ["run_w2", 40]]


def test_spool_backpressure_downsamples_only_layer_metrics(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"

    with ParquetTelemetryWriter(
        spool_dir,
        max_spool_bytes=1,  # Force immediate backpressure after first file lands
        row_group_size=100,
        downsample_layer_metrics_on_backpressure=True,
        downsample_factor=4,
    ) as writer:
        # Seed spool with one critical step_metrics row so spool_bytes >= max_spool_bytes
        writer.write_row(
            "step_metrics",
            {
                "run_id": "run_bp",
                "step": 0,
                "ts": _base_ts(0),
                "tokens_seen": 1000,
                "direct_flops": 1e12,
                "all_in_flops": 1.1e12,
                "wallclock_gpu_hours": 0.01,
                "train_loss": 2.0,
                "train_bpb": 0.5,
                "lr": 1e-4,
            },
        )
        writer.flush()
        assert writer.spool_bytes() > 1
        assert writer.backpressure_active is True

        # Now write 40 layer_metrics rows + critical tables under backpressure
        for i in range(40):
            writer.write_row(
                "layer_metrics",
                {
                    "run_id": "run_bp",
                    "step": i,
                    "layer_idx": 0,
                    "component": "mlp",
                    "grad_norm": float(i),
                },
            )
        for i in range(1, 20):
            writer.write_row(
                "step_metrics",
                {
                    "run_id": "run_bp",
                    "step": i,
                    "ts": _base_ts(i),
                    "tokens_seen": (i + 1) * 1000,
                    "direct_flops": float((i + 1) * 1e12),
                    "all_in_flops": float((i + 1) * 1.1e12),
                    "wallclock_gpu_hours": 0.01 * (i + 1),
                    "train_loss": 2.0,
                    "train_bpb": 0.5,
                    "lr": 1e-4,
                },
            )
        for i in range(10):
            writer.write_row(
                "eval_results",
                {
                    "run_id": "run_bp",
                    "step": i,
                    "ts": _base_ts(i),
                    "tokens_seen": (i + 1) * 1000,
                    "direct_flops": float((i + 1) * 1e12),
                    "all_in_flops": float((i + 1) * 1.1e12),
                    "wallclock_gpu_hours": 0.01 * (i + 1),
                    "eval_suite_id": "uncheatable_code_v1",
                    "domain": "code",
                    "metric_name": "bpb",
                    "value": 0.4,
                },
            )
        for i in range(5):
            writer.write_row(
                "loss_anomalies",
                {
                    "run_id": "run_bp",
                    "step": i,
                    "ts": _base_ts(i),
                    "anomaly_type": "loss_spike",
                },
            )

        assert writer.backpressure_active is True
        assert writer.downsampled_rows == 30  # 40 rows, keep 1 in 4 => 10 kept, 30 dropped

    TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()
    with DuckDBTelemetryReader(parquet_root) as reader:
        counts = reader.get_table_row_counts()
        assert counts["layer_metrics"] == 10
        assert counts["step_metrics"] == 20
        assert counts["eval_results"] == 10
        assert counts["loss_anomalies"] == 5


def test_sql_sandbox_allows_safe_queries_and_enforces_truncation(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"

    with ParquetTelemetryWriter(spool_dir) as writer:
        for step in range(25):
            writer.write_row(
                "step_metrics",
                {
                    "run_id": "run_q",
                    "step": step,
                    "ts": _base_ts(step),
                    "tokens_seen": (step + 1) * 1000,
                    "direct_flops": float((step + 1) * 1e12),
                    "all_in_flops": float((step + 1) * 1.1e12),
                    "wallclock_gpu_hours": 0.01 * (step + 1),
                    "train_loss": 2.0 + step * 0.01,
                    "train_bpb": 0.5,
                    "lr": 1e-4,
                },
            )
    TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()

    with DuckDBTelemetryReader(parquet_root) as reader:
        # CTE + JOIN + aggregation
        cte_sql = """
            WITH early AS (
                SELECT run_id, step, train_loss FROM step_metrics WHERE step < 5
            )
            SELECT e.run_id, COUNT(*) AS cnt, AVG(e.train_loss) AS avg_loss
            FROM early e
            LEFT JOIN v_nll_information_profile v
              ON e.run_id = v.run_id AND e.step = v.step
            GROUP BY e.run_id
        """
        res = reader.query_metrics_sql(cte_sql)
        assert res.row_count == 1
        assert res.truncated is False
        assert res.rows[0][1] == 5

        # Row limit truncation
        lim = reader.query_metrics_sql("SELECT step FROM step_metrics ORDER BY step", limit=7)
        assert lim.row_count == 7
        assert lim.truncated is True

        # Byte payload cap truncation
        byte_cap = reader.query_metrics_sql(
            "SELECT run_id, step, train_loss, direct_flops FROM step_metrics ORDER BY step",
            limit=25,
            max_bytes=160,
        )
        assert byte_cap.truncated is True
        assert byte_cap.row_count < 25

        # Union allowed
        union_res = reader.query_metrics_sql(
            "SELECT run_id FROM step_metrics UNION SELECT run_id FROM layer_metrics"
        )
        assert union_res.rows == [["run_q"]]


@pytest.mark.parametrize(
    "attack_sql",
    [
        "",
        "   ",
        "COPY step_metrics TO '/tmp/leak.csv'",
        "ATTACH '/tmp/evil.db' AS evil",
        "DETACH evil",
        "PRAGMA database_list",
        "INSTALL httpfs",
        "LOAD httpfs",
        "SET memory_limit = '1GB'",
        "EXPORT DATABASE '/tmp/out'",
        "DROP TABLE step_metrics",
        "DELETE FROM step_metrics",
        "CREATE TABLE pwn (x INT)",
        "INSERT INTO step_metrics VALUES ('a', 1)",
        "SELECT * FROM read_parquet('/etc/passwd')",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_json_auto('/tmp/x.json')",
        "SELECT * FROM glob('*')",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM duckdb_secrets()",
        "SELECT getenv('PATH')",
        "SELECT current_setting('threads')",
        "SELECT * FROM unknown_table",
        "SELECT * FROM sealed_audit.eval_results",
        "SELECT * FROM main.step_metrics",
        "SELECT * FROM '/etc/passwd'",
        "SELECT 1; DROP TABLE step_metrics",
        "WITH evil AS (SELECT * FROM read_parquet('/etc/passwd')) SELECT * FROM evil",
        "SELECT * FROM (SELECT * FROM secret_tbl) s",
    ],
)
def test_sql_sandbox_blocks_all_attacks(attack_sql: str) -> None:
    with pytest.raises(SqlSandboxError):
        validate_readonly_sql(attack_sql, set(ALLOWED_TELEMETRY_RELATIONS))


def test_config_constructors_and_s3_backoff_helper(tmp_path: Path) -> None:
    cfg = ReishiConfig()
    writer = ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path)
    assert writer.spool_dir == (tmp_path / "data" / "spool").resolve()

    sleep_delays: list[float] = []
    flusher = TelemetrySpoolFlusher(
        tmp_path / "data" / "spool",
        tmp_path / "data" / "parquet",
        remote_parquet_uri="s3://reishi-test-bucket/telemetry",
        max_retries=3,
        retry_backoff_max_sec=5,
        sleep_fn=sleep_delays.append,
    )

    attempts = 0

    class _FakeS3Client:
        def upload_file(self, filename: str, bucket: str, key: str) -> None:
            nonlocal attempts
            attempts += 1
            assert bucket == "reishi-test-bucket"
            assert key.startswith("telemetry/")
            if attempts < 3:
                raise ConnectionError("transient tailscale blip")

    flusher._s3_client = _FakeS3Client()

    with writer:
        writer.write_row(
            "layer_metrics",
            {"run_id": "run_s3", "step": 1, "layer_idx": 0, "component": "mlp"},
        )

    report = flusher.flush_once()
    assert report.files_flushed == 1
    assert report.failed_files == []
    assert attempts == 3
    assert sleep_delays == [1.0, 2.0]

    with DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path) as reader:
        assert reader.get_table_row_counts()["layer_metrics"] == 1


def test_query_timeout_interrupt(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"
    with ParquetTelemetryWriter(spool_dir) as writer:
        for i in range(40):
            writer.write_row(
                "layer_metrics",
                {"run_id": "run_t", "step": i, "layer_idx": 0, "component": "mlp"},
            )
    TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()

    with DuckDBTelemetryReader(parquet_root) as reader:
        # Verify the interrupt mechanism triggers TimeoutError on runaway cross-join
        sql = (
            "SELECT COUNT(*) FROM layer_metrics a "
            "CROSS JOIN layer_metrics b "
            "CROSS JOIN layer_metrics c "
            "CROSS JOIN layer_metrics d "
            "CROSS JOIN layer_metrics e "
            "CROSS JOIN layer_metrics f"
        )
        with pytest.raises((TimeoutError, duckdb.InterruptException)):
            reader.query_metrics_sql(sql, timeout_sec=0.05)


def test_flusher_from_config_respects_profile_mode(tmp_path: Path) -> None:
    example_cfg_path = REPO_ROOT / "config" / "reishi.example.toml"
    cfg = load_config(example_cfg_path)
    assert cfg.profile.mode == StorageMode.LOCAL
    assert cfg.analytics_db.remote_parquet_uri.startswith("s3://")

    flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=tmp_path)
    assert flusher.remote_parquet_uri == ""

    with ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path) as writer:
        writer.write_row(
            "layer_metrics",
            {"run_id": "run_local", "step": 1, "layer_idx": 0, "component": "attn_q"},
        )

    # Must succeed purely locally without importing boto3 or contacting S3.
    report = flusher.flush_once()
    assert report.files_flushed == 1
    assert report.failed_files == []

    # In remote mode, missing or invalid remote_parquet_uri must fail loudly.
    remote_profile = cfg.profile.model_copy(update={"mode": StorageMode.REMOTE})
    remote_missing = cfg.model_copy(
        update={
            "profile": remote_profile,
            "analytics_db": cfg.analytics_db.model_copy(update={"remote_parquet_uri": ""}),
        }
    )
    with pytest.raises(ValueError, match="remote_parquet_uri"):
        TelemetrySpoolFlusher.from_config(remote_missing, base_dir=tmp_path)

    remote_bad = cfg.model_copy(
        update={
            "profile": remote_profile,
            "analytics_db": cfg.analytics_db.model_copy(
                update={"remote_parquet_uri": "https://not-s3.example/bucket"}
            ),
        }
    )
    with pytest.raises(ValueError, match="s3://"):
        TelemetrySpoolFlusher.from_config(remote_bad, base_dir=tmp_path)


def test_hive_partition_keys_stay_varchar_for_numeric_and_mixed_ids(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"

    with ParquetTelemetryWriter(spool_dir) as writer:
        writer.write_row(
            "step_metrics",
            {
                "run_id": "12345",
                "step": 1,
                "ts": _base_ts(0),
                "tokens_seen": 1000,
                "direct_flops": 1e12,
                "all_in_flops": 1.1e12,
                "wallclock_gpu_hours": 0.01,
                "train_loss": 2.0,
                "train_bpb": 0.5,
                "lr": 1e-4,
            },
        )
        writer.write_row(
            "cluster_goodput_windows",
            {
                "window_start": _base_ts(0),
                "window_end": _base_ts(60),
                "node_id": "007",
                "hardware_sku": "H100",
                "useful_train_frac": 0.9,
                "effective_goodput_pct": 90.0,
            },
        )
    TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()

    # Numeric-only partitions must still resolve as VARCHAR (not BIGINT).
    with DuckDBTelemetryReader(parquet_root) as reader:
        only_num = reader.query_metrics_sql(
            "SELECT run_id, typeof(run_id) FROM step_metrics"
        )
        assert only_num.rows == [["12345", "VARCHAR"]]

        node_num = reader.query_metrics_sql(
            "SELECT node_id, typeof(node_id) FROM cluster_goodput_windows"
        )
        assert node_num.rows == [["007", "VARCHAR"]]

        # Add a non-numeric string run_id alongside the numeric one.
        with ParquetTelemetryWriter(spool_dir) as writer:
            writer.write_row(
                "step_metrics",
                {
                    "run_id": "run_alpha",
                    "step": 2,
                    "ts": _base_ts(10),
                    "tokens_seen": 2000,
                    "direct_flops": 2e12,
                    "all_in_flops": 2.2e12,
                    "wallclock_gpu_hours": 0.02,
                    "train_loss": 1.8,
                    "train_bpb": 0.45,
                    "lr": 1e-4,
                },
            )
        TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()
        reader.refresh()

        mixed = reader.query_metrics_sql(
            "SELECT run_id, typeof(run_id) FROM step_metrics ORDER BY step"
        )
        assert mixed.rows == [["12345", "VARCHAR"], ["run_alpha", "VARCHAR"]]


def test_non_finite_floats_sanitized_to_none_for_strict_json(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"

    with ParquetTelemetryWriter(spool_dir) as writer:
        writer.write_row(
            "step_metrics",
            {
                "run_id": "run_div",
                "step": 1,
                "ts": _base_ts(0),
                "tokens_seen": 1000,
                "direct_flops": 1e12,
                "all_in_flops": 1.1e12,
                "wallclock_gpu_hours": 0.01,
                "train_loss": float("nan"),
                "train_bpb": float("inf"),
                "val_bpb_overall": float("-inf"),
                "lr": 1e-4,
            },
        )
    TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()

    with DuckDBTelemetryReader(parquet_root) as reader:
        res = reader.query_metrics_sql(
            "SELECT train_loss, train_bpb, val_bpb_overall FROM step_metrics"
        )
        assert res.rows == [[None, None, None]]
        # Must serialize cleanly under strict RFC-8259 JSON (allow_nan=False).
        encoded = json.dumps(res.model_dump(), allow_nan=False)
        assert json.loads(encoded)["rows"] == [[None, None, None]]


def test_duckdb_refresh_ttl_invalidation_and_cached_counts(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"

    with ParquetTelemetryWriter(spool_dir) as writer:
        writer.write_row(
            "step_metrics",
            {
                "run_id": "run_ttl",
                "step": 1,
                "ts": _base_ts(0),
                "tokens_seen": 1000,
                "direct_flops": 1e12,
                "all_in_flops": 1.1e12,
                "wallclock_gpu_hours": 0.01,
                "train_loss": 2.1,
                "train_bpb": 0.6,
                "lr": 1e-4,
            },
        )
    TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()

    with DuckDBTelemetryReader(parquet_root, refresh_ttl_sec=60.0) as reader:
        stats0 = reader.get_lifecycle_stats()
        assert stats0["storage_mode"] == "local_parquet"
        assert stats0["refresh_count"] == 1
        assert "step_metrics" in stats0["populated_tables"]

        # Within TTL window, non-forced refresh is a no-op.
        assert reader.refresh() is False
        assert reader.get_lifecycle_stats()["refresh_count"] == 1

        counts1 = reader.get_table_row_counts()
        assert counts1["step_metrics"] == 1

        # Write a second row to disk.
        with ParquetTelemetryWriter(spool_dir) as writer:
            writer.write_row(
                "step_metrics",
                {
                    "run_id": "run_ttl",
                    "step": 2,
                    "ts": _base_ts(10),
                    "tokens_seen": 2000,
                    "direct_flops": 2e12,
                    "all_in_flops": 2.2e12,
                    "wallclock_gpu_hours": 0.02,
                    "train_loss": 1.9,
                    "train_bpb": 0.55,
                    "lr": 1e-4,
                },
            )
        TelemetrySpoolFlusher(spool_dir, parquet_root).flush_once()

        # Cached row counts stay warm within TTL until invalidated or force-refreshed.
        assert reader.get_table_row_counts()["step_metrics"] == 1

        # Invalidation forces the next refresh to re-scan immediately.
        reader.invalidate()
        assert reader.refresh() is True
        assert reader.get_lifecycle_stats()["refresh_count"] == 2
        assert reader.get_table_row_counts()["step_metrics"] == 2

        # Explicit force=True bypasses TTL too.
        assert reader.refresh(force=True) is True
        assert reader.get_lifecycle_stats()["refresh_count"] == 3


def test_remote_s3_configures_httpfs_once_across_refreshes() -> None:
    from reishi.storage.telemetry_query import RemoteS3ParquetConfig

    remote_cfg = RemoteS3ParquetConfig(
        remote_parquet_uri="s3://reishi-telemetry",
        s3_endpoint="127.0.0.1:9000",
        s3_region="us-east-1",
        access_key="ak",
        secret_key="sk",
        use_ssl=False,
    )
    with DuckDBTelemetryReader(
        parquet_root=None,
        remote_s3=remote_cfg,
        load_httpfs=False,
        refresh_ttl_sec=30.0,
    ) as reader:
        assert reader._s3_config_calls == 1
        assert reader.refresh() is False
        assert reader.refresh(force=True) is True
        # S3 secret/httpfs init runs once per DuckDB connection, not on every refresh.
        assert reader._s3_config_calls == 1
        stats = reader.get_lifecycle_stats()
        assert stats["storage_mode"] == "remote_s3"
        assert stats["cache_remote_tables"] is True
        assert stats["refresh_ttl_sec"] == 30.0
