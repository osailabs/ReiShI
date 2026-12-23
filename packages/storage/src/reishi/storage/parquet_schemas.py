"""Exact PyArrow schemas and row normalization for all 12 ReiShI telemetry tables.

Source of truth: `schemas/analytics/001_telemetry_tables.sql`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa

_TS = pa.timestamp("us", tz="UTC")
_STR = pa.string()
_F64 = pa.float64()
_I64 = pa.int64()
_I32 = pa.int32()
_BOOL = pa.bool_()


def _field(name: str, dtype: pa.DataType, *, nullable: bool = True) -> pa.Field:
    return pa.field(name, dtype, nullable=nullable)


TELEMETRY_TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "step_metrics": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("ts", _TS, nullable=False),
            # Compute & progression axes
            _field("tokens_seen", _I64, nullable=False),
            _field("direct_flops", _F64, nullable=False),
            _field("all_in_flops", _F64, nullable=False),
            _field("wallclock_gpu_hours", _F64, nullable=False),
            _field("schedule_phase", _STR, nullable=False),
            _field("is_wsd_cooldown", _BOOL, nullable=False),
            # Decomposed loss, NLL & information-theoretic signals
            _field("train_loss", _F64, nullable=False),
            _field("train_bpb", _F64, nullable=False),
            _field("loss_p50", _F64),
            _field("loss_p90", _F64),
            _field("loss_p99", _F64),
            _field("pred_entropy", _F64),
            _field("calibration_gap", _F64),
            _field("decision_tok_nll", _F64),
            _field("boilerplate_tok_nll", _F64),
            _field("icl_context_slope", _F64),
            _field("top1_acc", _F64),
            _field("top5_acc", _F64),
            _field("true_tok_mrr", _F64),
            _field("logit_z_loss", _F64),
            _field("excess_rho_loss", _F64),
            _field("memorization_canary_nll", _F64),
            _field("val_bpb_overall", _F64),
            _field("val_bpb_by_domain", _STR),
            _field("loss_by_pos_bucket", _STR),
            _field("aux_losses", _STR),
            # Optimization & numerical health
            _field("lr", _F64, nullable=False),
            _field("grad_norm_global", _F64),
            _field("grad_clip_rate", _F64),
            _field("loss_scale", _F64),
            _field("fp8_overflow_count", _I32),
            _field("nan_inf_count", _I32),
            # Efficiency, compilation tax & energy at step
            _field("tokens_per_sec_per_gpu", _F64),
            _field("mfu", _F64),
            _field("hfu", _F64),
            _field("jit_compile_sec", _F64),
            _field("joules_per_token", _F64),
            # Live Archive-as-Baseline comparison
            _field("frontier_ref_bpb", _F64),
            _field("frontier_delta_bpb", _F64),
            _field("frontier_delta_slope", _F64),
            _field("frontier_z_score", _F64),
            _field("live_m_flop_est", _F64),
        ]
    ),
    "layer_metrics": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("layer_idx", _I32, nullable=False),
            _field("component", _STR, nullable=False),
            _field("grad_norm", _F64),
            _field("param_norm", _F64),
            _field("update_to_weight_ratio", _F64),
            _field("act_max", _F64),
            _field("outlier_kurtosis", _F64),
            _field("max_attn_logit", _F64),
            _field("dead_unit_frac", _F64),
            _field("repr_rank_proxy", _F64),
            _field("residual_branch_ratio", _F64),
            _field("layer_delta_cos_sim", _F64),
            _field("attn_sink_mass", _F64),
            _field("attn_head_entropy", _F64),
            _field("mean_attended_dist", _F64),
            _field("router_flip_rate", _F64),
            _field("loop_pass_idx", _I32),
            _field("loop_residual_delta", _F64),
            _field("loop_exit_nll", _F64),
            _field("adam_v_mean", _F64),
            _field("grad_cos_sim", _F64),
        ]
    ),
    "weight_spectrum_metrics": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("layer_idx", _I32, nullable=False),
            _field("component", _STR, nullable=False),
            # Spectral weight geometry
            _field("frobenius_norm", _F64),
            _field("delta_frob_norm_rel", _F64),
            _field("delta2_frob_norm", _F64),
            _field("spectral_norm", _F64),
            _field("sigma1_to_frob", _F64),
            _field("stable_rank", _F64),
            _field("delta_stable_rank", _F64),
            _field("effective_rank", _F64),
            _field("sigma1_to_sigma2", _F64),
            _field("sigma4_to_sigma16", _F64),
            _field("spectral_entropy", _F64),
            _field("esd_powerlaw_alpha", _F64),
            _field("weight_kurtosis", _F64),
            _field("weight_near_zero_frac", _F64),
            _field("top_singular_values", _STR),
            # Temporal gradient dynamics
            _field("grad_low_freq_energy_ratio", _F64),
            _field("cos_g_fast_g_slow", _F64),
            _field("grad_temporal_persistence", _F64),
            _field("cos_w_g_slow", _F64),
            _field("cos_w_g_fast", _F64),
            # Weight trajectory & landscape sharpness
            _field("delta_w_norm", _F64),
            _field("delta_w_cos_sim", _F64),
            _field("dist_from_init_ratio", _F64),
            _field("sam_sharpness_proxy", _F64),
            _field("hessian_top_eig_proxy", _F64),
            # Cross-module & specialization invariants
            _field("adjacent_subspace_alignment", _F64),
            _field("specialization_entropy", _F64),
            # Compressed weight-delta pointer
            _field("weight_delta_uri", _STR),
        ]
    ),
    "optimizer_metrics": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("param_group", _STR, nullable=False),
            _field("optimizer_name", _STR, nullable=False),
            _field("effective_lr", _F64, nullable=False),
            _field("rms_update_norm", _F64),
            _field("update_to_weight_ratio", _F64),
            _field("update_effective_rank", _F64),
            _field("grad_update_cos_sim", _F64),
            _field("momentum_sign_agreement", _F64),
            _field("grad_noise_scale_b_simple", _F64),
            _field("batch_to_gns_ratio", _F64),
            _field("precond_cond_p99_p50", _F64),
            _field("ortho_residual_err", _F64),
            _field("opt_step_ms", _F64),
            _field("opt_vram_gb", _F64),
            _field("opt_flops_per_step", _F64),
        ]
    ),
    "precision_metrics": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("layer_idx", _I32, nullable=False),
            _field("tensor_role", _STR, nullable=False),
            _field("numeric_format", _STR, nullable=False),
            _field("sqnr_db", _F64),
            _field("rel_l2_quant_error", _F64),
            _field("clip_saturation_frac", _F64),
            _field("underflow_zero_frac", _F64),
            _field("update_swamping_frac", _F64),
            _field("block_scale_exp_p50", _F64),
            _field("block_scale_exp_p99", _F64),
            _field("precision_gap_bpb", _F64),
        ]
    ),
    "kernel_benchmarks": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("ts", _TS, nullable=False),
            _field("kernel_name", _STR, nullable=False),
            _field("backend", _STR, nullable=False),
            _field("hardware_sku", _STR, nullable=False),
            _field("shape_signature", _STR, nullable=False),
            # Performance & roofline
            _field("fwd_latency_us", _F64),
            _field("bwd_latency_us", _F64),
            _field("baseline_latency_us", _F64),
            _field("speedup_vs_baseline", _F64),
            _field("achieved_tflops", _F64),
            _field("achieved_hbm_gbps", _F64),
            _field("roofline_pct", _F64),
            _field("occupancy_pct", _F64),
            _field("register_spills", _I32),
            _field("vram_delta_mb", _F64),
            # Numerical equivalence
            _field("fwd_max_abs_err", _F64),
            _field("fwd_rel_l2_err", _F64),
            _field("fwd_cos_sim", _F64),
            _field("bwd_max_abs_err", _F64),
            _field("bwd_rel_l2_err", _F64),
            _field("bwd_cos_sim", _F64),
            _field("sanitizer_passed", _BOOL, nullable=False),
            _field("equiv_passed", _BOOL, nullable=False),
        ]
    ),
    "resource_profiles": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("ts", _TS, nullable=False),
            _field("node_id", _STR, nullable=False),
            _field("hardware_sku", _STR, nullable=False),
            _field("rank", _I32, nullable=False),
            # Compute & accelerator matrix saturation
            _field("gpu_sm_util_pct", _F64),
            _field("tensor_core_util_pct", _F64),
            _field("accel_matrix_util_pct", _F64),
            _field("mfu", _F64),
            _field("compile_graph_breaks", _I32),
            # Memory hierarchy & bus bandwidth
            _field("hbm_alloc_gb", _F64),
            _field("hbm_reserved_gb", _F64),
            _field("hbm_frag_ratio", _F64),
            _field("hbm_bw_util_pct", _F64),
            _field("hbm_read_gbps", _F64),
            _field("hbm_write_gbps", _F64),
            _field("l2_hit_rate_pct", _F64),
            _field("pcie_h2d_gbps", _F64),
            _field("pcie_d2h_gbps", _F64),
            _field("roofline_regime", _STR),
            # Step-time decomposition
            _field("step_time_ms", _F64),
            _field("fwd_ms", _F64),
            _field("bwd_ms", _F64),
            _field("opt_ms", _F64),
            _field("comm_wait_ms", _F64),
            _field("dataloader_stall_ms", _F64),
            _field("checkpoint_pause_ms", _F64),
            # Interconnect, collective busbw & straggler skew
            _field("nvlink_gbps", _F64),
            _field("ib_gbps", _F64),
            _field("accel_fabric_gbps", _F64),
            _field("comm_algbw_gbps", _F64),
            _field("comm_busbw_gbps", _F64),
            _field("comm_op_breakdown_json", _STR),
            _field("comm_hidden_overlap_frac", _F64),
            _field("straggler_skew_ms", _F64),
            # Storage, dataloader pipeline & WAN/Tailscale bandwidth
            _field("nvme_read_mbps", _F64),
            _field("nvme_write_mbps", _F64),
            _field("page_cache_hit_pct", _F64),
            _field("dataloader_tok_per_s_per_core", _F64),
            _field("pipeline_stage_ms_json", _STR),
            _field("wan_tailscale_mbps", _F64),
            _field("wan_rtt_ms", _F64),
            # Host, thermals & energy efficiency
            _field("cpu_util_pct", _F64),
            _field("host_ram_gb", _F64),
            _field("gpu_temp_c", _F64),
            _field("gpu_power_w", _F64),
            _field("tflops_per_watt", _F64),
            _field("tok_per_sec_per_watt", _F64),
            _field("clock_throttled", _BOOL),
            _field("ecc_xid_count", _I32),
            _field("hardware_validity_flag", _STR, nullable=False),
        ]
    ),
    "loss_anomalies": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("ts", _TS, nullable=False),
            _field("anomaly_type", _STR, nullable=False),
            _field("delta_loss", _F64),
            _field("recovery_steps", _I32),
            _field("suspected_cause", _STR),
            _field("first_bad_tensor", _STR),
            _field("batch_hash", _STR),
            _field("offending_doc_ids", _STR),
            _field("forensics_uri", _STR),
        ]
    ),
    "eval_results": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("ts", _TS, nullable=False),
            _field("tokens_seen", _I64, nullable=False),
            _field("direct_flops", _F64, nullable=False),
            _field("all_in_flops", _F64, nullable=False),
            _field("wallclock_gpu_hours", _F64, nullable=False),
            _field("schedule_phase", _STR, nullable=False),
            _field("is_wsd_cooldown", _BOOL, nullable=False),
            _field("eval_suite_id", _STR, nullable=False),
            _field("domain", _STR, nullable=False),
            _field("metric_name", _STR, nullable=False),
            _field("context_mode", _STR, nullable=False),
            _field("eval_context_len", _I32),
            _field("value", _F64, nullable=False),
            _field("ci_low", _F64),
            _field("ci_high", _F64),
            _field("n_samples", _I32),
            _field("nll_sum", _F64),
            _field("byte_count", _I64),
            _field("token_count", _I64),
        ]
    ),
    "corpus_windows": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("dataset_snapshot_id", _STR, nullable=False),
            _field("step_start", _I64, nullable=False),
            _field("step_end", _I64, nullable=False),
            _field("domain", _STR, nullable=False),
            _field("realized_token_share", _F64, nullable=False),
            _field("nominal_token_share", _F64, nullable=False),
            _field("epoch_num", _F64, nullable=False),
            _field("quality_score_p50", _F64),
            _field("ref_ppl_p50", _F64),
            _field("dedup_rate", _F64),
            _field("tokenizer_fertility", _F64),
            _field("truncation_rate", _F64),
            _field("cross_doc_leakage_flag", _BOOL),
            _field("val_loss_slope", _F64),
        ]
    ),
    "inference_benchmarks": pa.schema(
        [
            _field("run_id", _STR, nullable=False),
            _field("step", _I64, nullable=False),
            _field("ts", _TS, nullable=False),
            _field("hardware_sku", _STR, nullable=False),
            _field("serving_engine", _STR, nullable=False),
            _field("batch_size", _I32, nullable=False),
            _field("context_len", _I32, nullable=False),
            _field("prefill_ttft_ms", _F64),
            _field("decode_tpot_ms", _F64),
            _field("decode_tok_per_s", _F64),
            _field("prefill_arith_intensity", _F64),
            _field("decode_arith_intensity", _F64),
            _field("kv_cache_gb", _F64),
            _field("ptq_format", _STR, nullable=False),
            _field("ptq_eval_suite_id", _STR),
            _field("ptq_bpb_delta", _F64),
            _field("ptq_nll_delta", _F64),
        ]
    ),
    "cluster_goodput_windows": pa.schema(
        [
            _field("window_start", _TS, nullable=False),
            _field("window_end", _TS, nullable=False),
            _field("node_id", _STR, nullable=False),
            _field("hardware_sku", _STR, nullable=False),
            _field("useful_train_frac", _F64, nullable=False),
            _field("jit_compile_frac", _F64, nullable=False),
            _field("checkpoint_frac", _F64, nullable=False),
            _field("eval_frac", _F64, nullable=False),
            _field("idle_queue_frac", _F64, nullable=False),
            _field("pruned_failed_frac", _F64, nullable=False),
            _field("effective_goodput_pct", _F64, nullable=False),
        ]
    ),
}

TABLE_PARTITION_KEY: dict[str, str] = {
    table_name: ("node_id" if table_name == "cluster_goodput_windows" else "run_id")
    for table_name in TELEMETRY_TABLE_SCHEMAS
}

JSON_COLUMNS: dict[str, frozenset[str]] = {
    "step_metrics": frozenset({"val_bpb_by_domain", "loss_by_pos_bucket", "aux_losses"}),
    "weight_spectrum_metrics": frozenset({"top_singular_values"}),
    "resource_profiles": frozenset({"comm_op_breakdown_json", "pipeline_stage_ms_json"}),
    "loss_anomalies": frozenset({"offending_doc_ids"}),
}

TABLE_DEFAULTS: dict[str, dict[str, Any]] = {
    "step_metrics": {
        "schedule_phase": "stable_trunk",
        "is_wsd_cooldown": False,
        "fp8_overflow_count": 0,
        "nan_inf_count": 0,
        "jit_compile_sec": 0.0,
    },
    "kernel_benchmarks": {
        "register_spills": 0,
        "sanitizer_passed": False,
        "equiv_passed": False,
    },
    "resource_profiles": {
        "compile_graph_breaks": 0,
        "clock_throttled": False,
        "ecc_xid_count": 0,
        "hardware_validity_flag": "clean",
    },
    "eval_results": {
        "schedule_phase": "decayed",
        "is_wsd_cooldown": False,
        "context_mode": "file",
    },
    "corpus_windows": {
        "cross_doc_leakage_flag": False,
    },
    "inference_benchmarks": {
        "ptq_format": "native",
    },
    "cluster_goodput_windows": {
        "jit_compile_frac": 0.0,
        "checkpoint_frac": 0.0,
        "eval_frac": 0.0,
        "idle_queue_frac": 0.0,
        "pruned_failed_frac": 0.0,
    },
}


def get_table_schema(table_name: str) -> pa.Schema:
    """Return the canonical PyArrow schema for a telemetry table."""
    schema = TELEMETRY_TABLE_SCHEMAS.get(table_name)
    if schema is None:
        known = ", ".join(sorted(TELEMETRY_TABLE_SCHEMAS))
        raise ValueError(f"Unknown telemetry table '{table_name}'. Known tables: {known}")
    return schema


def _normalize_timestamp(table_name: str, field_name: str, value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = f"{raw[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(
                f"Table '{table_name}' column '{field_name}' expects a UTC timestamp, got {value!r}"
            ) from exc
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    raise ValueError(
        f"Table '{table_name}' column '{field_name}' expects datetime or ISO-8601 string, "
        f"got {type(value).__name__}"
    )


def _normalize_json_value(table_name: str, field_name: str, value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    if isinstance(value, str):
        return value
    raise ValueError(
        f"Table '{table_name}' JSON column '{field_name}' expects dict, list, or str, "
        f"got {type(value).__name__}"
    )


def normalize_rows_to_table(
    table_name: str,
    rows: Sequence[Mapping[str, Any]],
) -> pa.Table:
    """Validate and convert row mappings into a strictly typed PyArrow Table.

    - Rejects unknown columns.
    - Applies SQL schema defaults for omitted columns where defined.
    - Rejects missing or `None` values on `nullable=False` columns.
    - Auto-serializes `dict`/`list` values in JSON columns to compact JSON strings.
    - Normalizes timestamps to timezone-aware UTC.
    """
    schema = get_table_schema(table_name)
    valid_cols = set(schema.names)
    json_cols = JSON_COLUMNS.get(table_name, frozenset())
    defaults = TABLE_DEFAULTS.get(table_name, {})

    if not rows:
        return pa.Table.from_pydict(
            {field.name: pa.array([], type=field.type) for field in schema},
            schema=schema,
        )

    columns: dict[str, list[Any]] = {name: [] for name in schema.names}
    for row_idx, row in enumerate(rows):
        unknown = sorted(set(row.keys()) - valid_cols)
        if unknown:
            raise ValueError(
                f"Table '{table_name}' row {row_idx} contains unknown column(s): {unknown}"
            )

        for field in schema:
            name = field.name
            if name in row:
                val = row[name]
            elif name in defaults:
                val = defaults[name]
            else:
                val = None

            if val is None:
                if not field.nullable:
                    raise ValueError(
                        f"Table '{table_name}' row {row_idx} missing required non-null column '{name}'"
                    )
                columns[name].append(None)
                continue

            if name in json_cols:
                columns[name].append(_normalize_json_value(table_name, name, val))
            elif pa.types.is_timestamp(field.type):
                columns[name].append(_normalize_timestamp(table_name, name, val))
            elif pa.types.is_boolean(field.type):
                if not isinstance(val, bool):
                    raise ValueError(
                        f"Table '{table_name}' row {row_idx} column '{name}' expects bool, "
                        f"got {type(val).__name__}"
                    )
                columns[name].append(val)
            elif pa.types.is_integer(field.type):
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(
                        f"Table '{table_name}' row {row_idx} column '{name}' expects int, "
                        f"got {type(val).__name__}"
                    )
                columns[name].append(val)
            elif pa.types.is_floating(field.type):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(
                        f"Table '{table_name}' row {row_idx} column '{name}' expects float, "
                        f"got {type(val).__name__}"
                    )
                columns[name].append(float(val))
            elif pa.types.is_string(field.type):
                if not isinstance(val, str):
                    raise ValueError(
                        f"Table '{table_name}' row {row_idx} column '{name}' expects str, "
                        f"got {type(val).__name__}"
                    )
                columns[name].append(val)
            else:
                columns[name].append(val)

    return pa.Table.from_pydict(columns, schema=schema)
