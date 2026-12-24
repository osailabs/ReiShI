"""Read-only in-memory DuckDB analytical engine & Layer 3 SQL AST sandbox."""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import duckdb
import pyarrow as pa
import sqlglot
from pydantic import BaseModel, ConfigDict, field_validator
from sqlglot import exp
from sqlglot.errors import ParseError

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import resolve_path
from reishi.storage.parquet_schemas import TABLE_PARTITION_KEY, TELEMETRY_TABLE_SCHEMAS


class SqlSandboxError(ValueError):
    """Raised when a SQL query violates the read-only telemetry sandbox policy."""


class QueryResult(BaseModel):
    """Bounded, JSON-safe result returned by `DuckDBTelemetryReader.query_metrics_sql`."""

    model_config = ConfigDict(extra="forbid")

    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    row_count: int
    elapsed_ms: float


# Verbatim analytical views from `schemas/analytics/001_telemetry_tables.sql`.
TELEMETRY_VIEWS: dict[str, str] = {
    "v_eval_evidence": """CREATE OR REPLACE VIEW v_eval_evidence AS
WITH metrics AS (
    SELECT *,
        CASE
            WHEN metric_name = 'bpb' AND byte_count > 0
                THEN nll_sum / (byte_count * LN(2.0))
            WHEN metric_name = 'log_ppl' AND token_count > 0
                THEN nll_sum / token_count
        END AS recomputed_value
    FROM eval_results
)
SELECT *,
    CASE
        WHEN NOT isfinite(value) THEN 'invalid'
        WHEN metric_name NOT IN ('bpb', 'log_ppl') THEN 'unsupported'
        WHEN value < 0 OR nll_sum < 0 OR NOT isfinite(nll_sum)
            OR (metric_name = 'bpb' AND byte_count <= 0)
            OR (metric_name = 'log_ppl' AND token_count <= 0) THEN 'invalid'
        WHEN recomputed_value IS NULL THEN 'missing_totals'
        WHEN ABS(value - recomputed_value) > 0.000001 + 0.00001 * ABS(recomputed_value)
            THEN 'mismatch'
        ELSE 'consistent'
    END AS arithmetic_status,
    CASE
        WHEN n_samples <= 0 OR eval_context_len <= 0
            OR (ci_low IS NULL) <> (ci_high IS NULL)
            OR NOT isfinite(ci_low) OR NOT isfinite(ci_high)
            OR ci_low > ci_high THEN TRUE
        ELSE FALSE
    END AS invalid_metadata,
    min(value) OVER same_eval IS DISTINCT FROM max(value) OVER same_eval AS conflicting_values
FROM metrics
WINDOW same_eval AS (
    PARTITION BY run_id, step, eval_suite_id, domain, metric_name, context_mode,
                 eval_context_len, schedule_phase, is_wsd_cooldown
);""",
    "v_frontier_bpb_vs_flops": """CREATE OR REPLACE VIEW v_frontier_bpb_vs_flops AS
SELECT
    run_id,
    step,
    ts,
    eval_suite_id,
    domain,
    schedule_phase,
    is_wsd_cooldown,
    direct_flops,
    all_in_flops,
    wallclock_gpu_hours,
    tokens_seen,
    CASE
        WHEN metric_name = 'bpb' THEN value
        WHEN nll_sum IS NOT NULL AND byte_count > 0 THEN nll_sum / (byte_count * LN(2.0))
        ELSE NULL
    END AS bpb,
    CASE WHEN metric_name = 'bpb' THEN ci_low END AS ci_low,
    CASE WHEN metric_name = 'bpb' THEN ci_high END AS ci_high
FROM eval_results
WHERE metric_name = 'bpb' OR (nll_sum IS NOT NULL AND byte_count > 0)
QUALIFY metric_name = 'bpb' OR NOT bool_or(metric_name = 'bpb') OVER (
    PARTITION BY run_id, step, eval_suite_id, domain, context_mode, eval_context_len, schedule_phase, is_wsd_cooldown
);""",
    "v_monorepo_progression": """CREATE OR REPLACE VIEW v_monorepo_progression AS
SELECT
    p.run_id,
    p.step,
    p.ts,
    p.direct_flops,
    p.all_in_flops,
    p.wallclock_gpu_hours,
    p.domain,
    p.context_mode,
    p.value AS pretrain_log_ppl,
    e.value AS eval_log_ppl,
    (e.value - p.value) AS generalization_gap_log_ppl,
    CASE WHEN p.nll_sum IS NOT NULL AND p.byte_count > 0
         THEN p.nll_sum / (p.byte_count * LN(2.0)) END AS pretrain_bpb,
    CASE WHEN e.nll_sum IS NOT NULL AND e.byte_count > 0
         THEN e.nll_sum / (e.byte_count * LN(2.0)) END AS eval_bpb
FROM eval_results p
JOIN eval_results e
  ON p.run_id = e.run_id
 AND p.step = e.step
 AND p.domain = e.domain
 AND p.context_mode = e.context_mode
 AND p.eval_context_len IS NOT DISTINCT FROM e.eval_context_len
WHERE p.eval_suite_id LIKE 'monorepo_pretrain%'
  AND e.eval_suite_id LIKE 'monorepo_eval%'
  AND p.metric_name = 'log_ppl'
  AND e.metric_name = 'log_ppl';""",
    "v_run_resource_summary": """CREATE OR REPLACE VIEW v_run_resource_summary AS
SELECT
    run_id,
    ANY_VALUE(hardware_sku) AS hardware_sku,
    COUNT(*) AS profile_samples,
    AVG(gpu_sm_util_pct) AS avg_sm_util_pct,
    AVG(tensor_core_util_pct) AS avg_tensor_core_pct,
    AVG(mfu) AS avg_mfu,
    MAX(hbm_alloc_gb) AS peak_hbm_alloc_gb,
    AVG(hbm_frag_ratio) AS avg_hbm_frag_ratio,
    AVG(hbm_read_gbps + hbm_write_gbps) AS avg_hbm_total_gbps,
    AVG(l2_hit_rate_pct) AS avg_l2_hit_rate_pct,
    AVG(pcie_h2d_gbps) AS avg_pcie_h2d_gbps,
    AVG(comm_busbw_gbps) AS avg_comm_busbw_gbps,
    AVG(comm_hidden_overlap_frac) AS avg_comm_overlap_frac,
    AVG(nvme_read_mbps) AS avg_nvme_read_mbps,
    AVG(wan_tailscale_mbps) AS avg_wan_mbps,
    AVG(dataloader_tok_per_s_per_core) AS avg_dl_tok_s_per_core,
    AVG(tflops_per_watt) AS avg_tflops_per_watt,
    AVG(tok_per_sec_per_watt) AS avg_tok_s_per_watt,
    AVG(step_time_ms) AS avg_step_time_ms,
    AVG(comm_wait_ms / NULLIF(step_time_ms, 0)) AS comm_wait_frac,
    AVG(dataloader_stall_ms / NULLIF(step_time_ms, 0)) AS dataloader_stall_frac,
    AVG(checkpoint_pause_ms / NULLIF(step_time_ms, 0)) AS checkpoint_pause_frac,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY straggler_skew_ms) AS p95_straggler_skew_ms,
    SUM(CASE WHEN clock_throttled THEN 1 ELSE 0 END) AS throttled_samples,
    SUM(CASE WHEN hardware_validity_flag <> 'clean' THEN 1 ELSE 0 END) AS degraded_samples,
    SUM(ecc_xid_count) AS total_ecc_xid_errors,
    SUM(compile_graph_breaks) AS total_compile_breaks
FROM resource_profiles
GROUP BY run_id;""",
    "v_nll_information_profile": """CREATE OR REPLACE VIEW v_nll_information_profile AS
SELECT
    run_id,
    step,
    direct_flops,
    train_bpb,
    val_bpb_overall,
    pred_entropy,
    calibration_gap,
    decision_tok_nll,
    boilerplate_tok_nll,
    icl_context_slope,
    top1_acc,
    true_tok_mrr,
    logit_z_loss,
    excess_rho_loss,
    memorization_canary_nll,
    joules_per_token
FROM step_metrics;""",
    "v_inference_ptq_summary": """CREATE OR REPLACE VIEW v_inference_ptq_summary AS
SELECT
    run_id,
    hardware_sku,
    serving_engine,
    context_len,
    ptq_format,
    AVG(prefill_ttft_ms) AS avg_ttft_ms,
    AVG(decode_tpot_ms) AS avg_tpot_ms,
    AVG(decode_tok_per_s) AS avg_decode_tok_s,
    AVG(decode_arith_intensity) AS avg_decode_arith_intensity,
    MAX(kv_cache_gb) AS max_kv_cache_gb,
    AVG(ptq_bpb_delta) AS avg_ptq_bpb_delta
FROM inference_benchmarks
GROUP BY run_id, hardware_sku, serving_engine, context_len, ptq_format;""",
    "v_precision_health_summary": """CREATE OR REPLACE VIEW v_precision_health_summary AS
SELECT
    run_id,
    numeric_format,
    tensor_role,
    MIN(sqnr_db) AS min_sqnr_db,
    AVG(sqnr_db) AS avg_sqnr_db,
    MAX(clip_saturation_frac) AS max_clip_frac,
    MAX(underflow_zero_frac) AS max_underflow_frac,
    AVG(update_swamping_frac) AS avg_update_swamping_frac,
    MAX(precision_gap_bpb) AS max_precision_gap_bpb
FROM precision_metrics
GROUP BY run_id, numeric_format, tensor_role;""",
    "v_weight_grokking_signals": """CREATE OR REPLACE VIEW v_weight_grokking_signals AS
SELECT
    w.run_id,
    w.step,
    AVG(w.effective_rank) AS mean_effective_rank,
    AVG(w.stable_rank) AS mean_stable_rank,
    AVG(w.delta_stable_rank) AS mean_delta_stable_rank,
    AVG(w.delta2_frob_norm) AS mean_delta2_frob_norm,
    AVG(w.spectral_entropy) AS mean_spectral_entropy,
    AVG(w.esd_powerlaw_alpha) AS mean_esd_alpha,
    AVG(w.cos_w_g_slow) AS mean_cos_w_g_slow,
    AVG(w.adjacent_subspace_alignment) AS mean_adjacent_subspace_align,
    AVG(w.delta_w_cos_sim) AS mean_trajectory_persistence,
    AVG(w.sam_sharpness_proxy) AS mean_sharpness,
    AVG(w.grad_low_freq_energy_ratio) AS mean_low_freq_grad_ratio,
    s.train_bpb,
    s.val_bpb_overall,
    (s.val_bpb_overall - s.train_bpb) AS train_val_gap_bpb
FROM weight_spectrum_metrics w
LEFT JOIN step_metrics s
  ON w.run_id = s.run_id AND w.step = s.step
GROUP BY w.run_id, w.step, s.train_bpb, s.val_bpb_overall;""",
    "v_optimizer_efficiency_summary": """CREATE OR REPLACE VIEW v_optimizer_efficiency_summary AS
SELECT
    run_id,
    optimizer_name,
    param_group,
    AVG(rms_update_norm) AS avg_rms_update_norm,
    AVG(update_effective_rank) AS avg_update_eff_rank,
    AVG(grad_update_cos_sim) AS avg_grad_update_cos,
    AVG(momentum_sign_agreement) AS avg_momentum_sign_agree,
    AVG(grad_noise_scale_b_simple) AS avg_gns_b_crit,
    AVG(batch_to_gns_ratio) AS avg_batch_to_gns,
    MAX(ortho_residual_err) AS max_ortho_residual_err,
    AVG(opt_step_ms) AS avg_opt_step_ms,
    MAX(opt_vram_gb) AS peak_opt_vram_gb,
    SUM(opt_flops_per_step) AS total_opt_flops
FROM optimizer_metrics
GROUP BY run_id, optimizer_name, param_group;""",
}

ALLOWED_TELEMETRY_RELATIONS: frozenset[str] = frozenset(TELEMETRY_TABLE_SCHEMAS) | frozenset(
    TELEMETRY_VIEWS
)

_ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

_FORBIDDEN_NODE_NAMES: tuple[str, ...] = (
    "Copy",
    "Attach",
    "Detach",
    "Command",
    "Create",
    "Drop",
    "Insert",
    "Update",
    "Delete",
    "Alter",
    "Pragma",
    "Set",
    "Transaction",
    "Export",
    "Load",
    "Merge",
    "TruncateTable",
    "Use",
    "Show",
    "Describe",
    "Install",
    "Summarize",
    "Pivot",
    "Call",
    "Commit",
    "Rollback",
    "Grant",
    "Revoke",
    "Comment",
    "Analyze",
    "Check",
    "Explain",
    "Into",
)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls for name in _FORBIDDEN_NODE_NAMES if (cls := getattr(exp, name, None)) is not None
)

_FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_parquet",
        "read_csv",
        "read_csv_auto",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_ndjson_objects",
        "read_text",
        "read_blob",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "parquet_file_metadata",
        "parquet_kv_metadata",
        "csv_scan",
        "json_scan",
        "ndjson_scan",
        "glob",
        "sniff_csv",
        "sqlite_scan",
        "sqlite_attach",
        "postgres_scan",
        "postgres_query",
        "mysql_scan",
        "http_get",
        "http_post",
        "duckdb_settings",
        "duckdb_secrets",
        "duckdb_tables",
        "duckdb_views",
        "duckdb_databases",
        "duckdb_extensions",
        "duckdb_files",
        "duckdb_functions",
        "duckdb_logs",
        "duckdb_schemas",
        "duckdb_columns",
        "duckdb_memory",
        "duckdb_temporary_files",
        "which_secret",
        "getenv",
        "current_setting",
        "query",
        "query_table",
        "iceberg_scan",
        "delta_scan",
        "readparquet",
        "readcsv",
    }
)

_FORBIDDEN_FUNC_PREFIXES: tuple[str, ...] = (
    "read_",
    "duckdb_",
    "pragma_",
    "http_",
    "s3_",
    "azure_",
    "gcs_",
    "sqlite_",
    "postgres_",
    "mysql_",
    "iceberg_",
    "delta_",
)


def _is_forbidden_function_name(name: str) -> bool:
    low = name.strip().lower()
    if not low:
        return False
    return (
        low in _FORBIDDEN_FUNCTIONS
        or low.startswith(_FORBIDDEN_FUNC_PREFIXES)
        or low.endswith("_scan")
    )


def validate_readonly_sql(sql: str, allowed_relations: set[str] | frozenset[str]) -> str:
    """Validate SQL against the Layer 3 read-only DuckDB AST sandbox.

    Returns the normalized single-statement DuckDB SQL string on success; raises
    `SqlSandboxError` on any parse error, multi-statement input, forbidden command,
    external/filesystem function, schema-qualified reference, or unknown relation.
    """
    if not sql or not sql.strip():
        raise SqlSandboxError("SQL query must not be empty.")

    try:
        expressions = sqlglot.parse(sql, read="duckdb")
    except ParseError as exc:
        raise SqlSandboxError(f"Failed to parse SQL query: {exc}") from exc

    non_empty = [expr for expr in expressions if expr is not None]
    if len(non_empty) != 1:
        raise SqlSandboxError(
            f"Only a single SQL statement is allowed (got {len(non_empty)})."
        )

    stmt = non_empty[0]
    if not isinstance(stmt, _ALLOWED_ROOT_TYPES):
        raise SqlSandboxError(
            f"Disallowed top-level SQL statement type: {type(stmt).__name__}."
        )

    allowed_lower = {rel.lower() for rel in allowed_relations}
    cte_names: set[str] = {
        cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name
    }

    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SqlSandboxError(f"Forbidden SQL expression/command: {type(node).__name__}.")

        if isinstance(node, exp.Anonymous):
            fn_name = str(node.name or "")
            if _is_forbidden_function_name(fn_name):
                raise SqlSandboxError(f"Forbidden SQL function: '{fn_name}'.")
        elif isinstance(node, exp.Func):
            for candidate in (
                node.sql_name(),
                str(getattr(node, "name", "") or ""),
                type(node).__name__,
            ):
                if _is_forbidden_function_name(candidate):
                    raise SqlSandboxError(f"Forbidden SQL function: '{candidate}'.")

    for table in stmt.find_all(exp.Table):
        if table.catalog or table.db:
            qualified = ".".join(part for part in (table.catalog, table.db, table.name) if part)
            raise SqlSandboxError(
                f"Schema- or catalog-qualified table references are forbidden: '{qualified}'."
            )
        if not isinstance(table.this, exp.Identifier):
            raise SqlSandboxError(
                f"Table-valued functions or non-identifier sources are forbidden: '{table.sql(dialect='duckdb')}'."
            )
        rel_name = table.name.lower()
        if rel_name not in allowed_lower and rel_name not in cte_names:
            raise SqlSandboxError(
                f"Relation '{table.name}' is not in the allowed telemetry relations."
            )

    return stmt.sql(dialect="duckdb")


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, bytes):
        return value.hex()
    return value


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _strip_endpoint_scheme(endpoint: str) -> tuple[str, bool]:
    """Return `(host_port_path, use_ssl)` from an S3/MinIO endpoint URL or host string."""
    raw = endpoint.strip()
    if not raw:
        raise ValueError("s3_endpoint must be a non-empty host or URL.")
    if "://" in raw:
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"s3_endpoint must use http:// or https:// scheme with a valid host, got {endpoint!r}."
            )
        use_ssl = parsed.scheme == "https"
        stripped = f"{parsed.netloc}{parsed.path}".rstrip("/")
        return stripped, use_ssl
    return raw.rstrip("/"), True


class RemoteS3ParquetConfig(BaseModel):
    """Configuration for reading Hive-partitioned Parquet telemetry over DuckDB `httpfs`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    remote_parquet_uri: str
    s3_endpoint: str
    s3_region: str = "us-east-1"
    access_key: str
    secret_key: str
    use_ssl: bool = True
    url_style: Literal["path", "vhost"] = "path"

    @field_validator("remote_parquet_uri")
    @classmethod
    def _validate_s3_uri(cls, value: str) -> str:
        raw = value.strip()
        parsed = urlparse(raw)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(
                f"remote_parquet_uri must be a valid s3://bucket/prefix URI, got {value!r}."
            )
        return raw.rstrip("/")

    @field_validator("s3_endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str) -> str:
        stripped, _ = _strip_endpoint_scheme(value)
        return stripped

    def normalized_endpoint(self) -> str:
        """Return endpoint without scheme or trailing slash, suitable for DuckDB `httpfs`."""
        stripped, _ = _strip_endpoint_scheme(self.s3_endpoint)
        return stripped

    def table_glob_uri(self, table_name: str) -> str:
        """Return `s3://<bucket>/<prefix>/<table_name>/**/*.parquet`."""
        parsed = urlparse(self.remote_parquet_uri)
        bucket = parsed.netloc
        prefix = parsed.path.strip("/")
        if prefix:
            return f"s3://{bucket}/{prefix}/{table_name}/**/*.parquet"
        return f"s3://{bucket}/{table_name}/**/*.parquet"


def build_s3_config_statements(
    remote_s3: RemoteS3ParquetConfig,
    *,
    load_httpfs: bool = True,
    redact_secrets: bool = False,
) -> list[str]:
    """Build DuckDB SQL statements to configure `httpfs` and the `reishi_s3` secret."""
    stmts: list[str] = []
    if load_httpfs:
        stmts.append("LOAD httpfs")
    endpoint = _escape_sql_literal(remote_s3.normalized_endpoint())
    region = _escape_sql_literal(remote_s3.s3_region)
    key_id = "***REDACTED***" if redact_secrets else _escape_sql_literal(remote_s3.access_key)
    secret = "***REDACTED***" if redact_secrets else _escape_sql_literal(remote_s3.secret_key)
    use_ssl_sql = "true" if remote_s3.use_ssl else "false"
    url_style = _escape_sql_literal(remote_s3.url_style)
    stmts.append(
        "CREATE OR REPLACE SECRET reishi_s3 ("
        "TYPE s3, "
        f"KEY_ID '{key_id}', "
        f"SECRET '{secret}', "
        f"REGION '{region}', "
        f"ENDPOINT '{endpoint}', "
        f"URL_STYLE '{url_style}', "
        f"USE_SSL {use_ssl_sql}"
        ")"
    )
    return stmts


def _build_remote_view_sql(
    remote_s3: RemoteS3ParquetConfig,
    table_name: str,
    *,
    materialize: bool = False,
) -> str:
    glob_uri = _escape_sql_literal(remote_s3.table_glob_uri(table_name))
    part_key = TABLE_PARTITION_KEY[table_name]
    kind = "TABLE" if materialize else "VIEW"
    return (
        f'CREATE OR REPLACE {kind} "{table_name}" AS '
        f"SELECT * FROM read_parquet('{glob_uri}', "
        f"hive_partitioning=true, hive_types={{'{part_key}': 'VARCHAR'}}, "
        "union_by_name=true)"
    )


def _discover_nonempty_s3_tables(remote_s3: RemoteS3ParquetConfig) -> set[str] | None:
    """Fast single-bucket probe via optional boto3 to skip empty S3 table globs.

    Returns the set of table names containing at least one `.parquet` object,
    or `None` if boto3 is unavailable or the probe fails (falling back to DuckDB).
    """
    try:
        import boto3
        from botocore.config import Config as BotoConfig
    except ImportError:
        return None

    parsed = urlparse(remote_s3.remote_parquet_uri)
    bucket = parsed.netloc
    base_prefix = parsed.path.strip("/")
    if not bucket:
        return None

    scheme = "https" if remote_s3.use_ssl else "http"
    endpoint_url = f"{scheme}://{remote_s3.normalized_endpoint()}"
    try:
        client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=remote_s3.s3_region,
            aws_access_key_id=remote_s3.access_key,
            aws_secret_access_key=remote_s3.secret_key,
            config=BotoConfig(
                s3={"addressing_style": remote_s3.url_style},
                connect_timeout=3,
                read_timeout=5,
                retries={"max_attempts": 1},
            ),
        )
        prefix_with_slash = f"{base_prefix}/" if base_prefix else ""
        paginator = client.get_paginator("list_objects_v2")
        nonempty: set[str] = set()
        known_tables = set(TELEMETRY_TABLE_SCHEMAS)
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix_with_slash):
            for obj in page.get("Contents", ()):
                key = str(obj.get("Key", ""))
                if not key.endswith(".parquet"):
                    continue
                rel = key[len(prefix_with_slash) :] if prefix_with_slash else key
                top = rel.split("/", 1)[0]
                if top in known_tables:
                    nonempty.add(top)
        return nonempty
    except Exception:
        return None


def _is_missing_remote_parquet_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = (
        "no files found",
        "404",
        "not found",
        "does not exist",
        "no such key",
        "unable to connect",
        "http error",
        "io error",
        "httpfs",
    )
    return any(marker in msg for marker in markers)


class DuckDBTelemetryReader:
    """In-memory read-only DuckDB analytical reader over Hive-partitioned Parquet telemetry."""

    DEFAULT_REMOTE_REFRESH_TTL_SEC: float = 30.0

    def __init__(
        self,
        parquet_root: Path | None = None,
        *,
        remote_s3: RemoteS3ParquetConfig | None = None,
        load_httpfs: bool = True,
        cache_remote_tables: bool = True,
        refresh_ttl_sec: float | None = None,
        default_limit: int = 500,
        default_max_bytes: int = 65536,
        default_timeout_sec: float = 10.0,
    ) -> None:
        if default_limit <= 0:
            raise ValueError("default_limit must be > 0")
        if default_max_bytes <= 0:
            raise ValueError("default_max_bytes must be > 0")
        if default_timeout_sec <= 0:
            raise ValueError("default_timeout_sec must be > 0")
        if parquet_root is None and remote_s3 is None:
            raise ValueError("Either parquet_root or remote_s3 must be provided.")
        if refresh_ttl_sec is not None and (refresh_ttl_sec < 0.0 or not math.isfinite(refresh_ttl_sec)):
            raise ValueError("refresh_ttl_sec must be finite and >= 0.0")

        self.parquet_root: Path | None = parquet_root.resolve() if parquet_root is not None else None
        self.remote_s3: RemoteS3ParquetConfig | None = remote_s3
        self.load_httpfs: bool = load_httpfs
        self.cache_remote_tables: bool = cache_remote_tables
        self.refresh_ttl_sec: float = (
            float(refresh_ttl_sec)
            if refresh_ttl_sec is not None
            else (self.DEFAULT_REMOTE_REFRESH_TTL_SEC if remote_s3 is not None else 0.0)
        )
        self.default_limit = default_limit
        self.default_max_bytes = default_max_bytes
        self.default_timeout_sec = default_timeout_sec
        self.allowed_relations: frozenset[str] = ALLOWED_TELEMETRY_RELATIONS
        self.s3_config_statements: list[str] = []
        self.mounted_table_sql: dict[str, str] = {}

        self._conn = duckdb.connect(":memory:")
        self._lock = threading.Lock()
        self._registered_empty: set[str] = set()
        self._s3_configured: bool = False
        self._s3_config_calls: int = 0
        self._refresh_count: int = 0
        self._last_refresh_mono: float | None = None
        self._last_refresh_at: datetime | None = None
        self._row_counts_cache: dict[str, int] | None = None
        self._row_counts_mono: float | None = None
        self.refresh(force=True)

    @classmethod
    def from_config(
        cls,
        cfg: ReishiConfig,
        base_dir: Path | None = None,
        *,
        load_httpfs: bool = True,
        refresh_ttl_sec: float | None = None,
        cache_remote_tables: bool = True,
    ) -> DuckDBTelemetryReader:
        if cfg.profile.mode == StorageMode.LOCAL:
            return cls(
                parquet_root=resolve_path(cfg.analytics_db.local_parquet_root, base_dir),
                refresh_ttl_sec=refresh_ttl_sec,
                default_limit=cfg.mcp.sql_max_rows,
                default_max_bytes=cfg.mcp.sql_max_bytes,
                default_timeout_sec=float(cfg.mcp.sql_query_timeout_sec),
            )

        analytics = cfg.analytics_db
        remote_uri = analytics.remote_parquet_uri.strip()
        if not remote_uri.startswith("s3://"):
            raise ValueError(
                "Remote telemetry mode requires analytics_db.remote_parquet_uri "
                f"to start with 's3://', got {analytics.remote_parquet_uri!r}."
            )
        access_key = (cfg.resolve_secret(analytics.s3_access_key_env, base_dir=base_dir) or "").strip()
        if not access_key:
            raise ValueError(
                f"Missing S3 access key for remote telemetry mode: "
                f"environment variable '{analytics.s3_access_key_env}' is unset or empty."
            )
        secret_key = (cfg.resolve_secret(analytics.s3_secret_key_env, base_dir=base_dir) or "").strip()
        if not secret_key:
            raise ValueError(
                f"Missing S3 secret key for remote telemetry mode: "
                f"environment variable '{analytics.s3_secret_key_env}' is unset or empty."
            )
        endpoint_host, use_ssl = _strip_endpoint_scheme(analytics.s3_endpoint)
        remote_cfg = RemoteS3ParquetConfig(
            remote_parquet_uri=remote_uri,
            s3_endpoint=endpoint_host,
            s3_region=analytics.s3_region,
            access_key=access_key,
            secret_key=secret_key,
            use_ssl=use_ssl,
            url_style="path",
        )
        return cls(
            parquet_root=None,
            remote_s3=remote_cfg,
            load_httpfs=load_httpfs,
            cache_remote_tables=cache_remote_tables,
            refresh_ttl_sec=refresh_ttl_sec,
            default_limit=cfg.mcp.sql_max_rows,
            default_max_bytes=cfg.mcp.sql_max_bytes,
            default_timeout_sec=float(cfg.mcp.sql_query_timeout_sec),
        )

    def _drop_relation_any_kind(self, table_name: str) -> None:
        """Drop an existing table or view named `table_name` so view<->table swaps stay clean."""
        with contextlib.suppress(duckdb.Error):
            self._conn.execute(f'DROP VIEW IF EXISTS "{table_name}"')
        with contextlib.suppress(duckdb.Error):
            self._conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')

    def _register_empty_table_view(self, table_name: str, schema: pa.Schema) -> None:
        empty_name = f"__empty_{table_name}"
        empty_tbl = pa.Table.from_pydict(
            {field.name: pa.array([], type=field.type) for field in schema},
            schema=schema,
        )
        self._drop_relation_any_kind(table_name)
        self._conn.register(empty_name, empty_tbl)
        self._registered_empty.add(empty_name)
        self._conn.execute(
            f'CREATE OR REPLACE VIEW "{table_name}" AS SELECT * FROM "{empty_name}"'
        )

    def _configure_remote_s3(self, remote_s3: RemoteS3ParquetConfig) -> None:
        if self._s3_configured:
            return
        self._s3_config_calls += 1
        self.s3_config_statements = build_s3_config_statements(
            remote_s3,
            load_httpfs=self.load_httpfs,
            redact_secrets=True,
        )
        if not self.load_httpfs:
            self._s3_configured = True
            return
        exec_stmts = build_s3_config_statements(
            remote_s3,
            load_httpfs=self.load_httpfs,
            redact_secrets=False,
        )
        try:
            self._conn.execute("LOAD httpfs")
        except duckdb.Error:
            self._conn.execute("INSTALL httpfs")
            self._conn.execute("LOAD httpfs")
        for stmt in exec_stmts:
            if stmt == "LOAD httpfs":
                continue
            self._conn.execute(stmt)
        self._s3_configured = True

    def _mount_relations(self) -> None:
        self.mounted_table_sql.clear()
        if self.remote_s3 is not None:
            self._configure_remote_s3(self.remote_s3)
            nonempty_tables = (
                _discover_nonempty_s3_tables(self.remote_s3) if self.load_httpfs else set()
            )
            for table_name, schema in TELEMETRY_TABLE_SCHEMAS.items():
                empty_name = f"__empty_{table_name}"
                mount_sql = _build_remote_view_sql(
                    self.remote_s3,
                    table_name,
                    materialize=self.cache_remote_tables,
                )
                self.mounted_table_sql[table_name] = mount_sql
                if not self.load_httpfs or (
                    nonempty_tables is not None and table_name not in nonempty_tables
                ):
                    self._register_empty_table_view(table_name, schema)
                    continue
                try:
                    self._drop_relation_any_kind(table_name)
                    self._conn.execute(mount_sql)
                    if empty_name in self._registered_empty:
                        self._conn.unregister(empty_name)
                        self._registered_empty.discard(empty_name)
                except duckdb.Error as exc:
                    if _is_missing_remote_parquet_error(exc):
                        self._register_empty_table_view(table_name, schema)
                    else:
                        raise
        else:
            assert self.parquet_root is not None
            for table_name, schema in TELEMETRY_TABLE_SCHEMAS.items():
                table_dir = self.parquet_root / table_name
                empty_name = f"__empty_{table_name}"
                has_parquet = table_dir.exists() and any(
                    p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")
                    for p in table_dir.rglob("*.parquet")
                )

                if has_parquet:
                    glob_posix = _escape_sql_literal(
                        (table_dir / "**" / "*.parquet").resolve().as_posix()
                    )
                    part_key = TABLE_PARTITION_KEY[table_name]
                    view_sql = (
                        f'CREATE OR REPLACE VIEW "{table_name}" AS '
                        f"SELECT * FROM read_parquet('{glob_posix}', "
                        f"hive_partitioning=true, hive_types={{'{part_key}': 'VARCHAR'}}, "
                        "union_by_name=true)"
                    )
                    self.mounted_table_sql[table_name] = view_sql
                    self._drop_relation_any_kind(table_name)
                    self._conn.execute(view_sql)
                    if empty_name in self._registered_empty:
                        self._conn.unregister(empty_name)
                        self._registered_empty.discard(empty_name)
                else:
                    self._register_empty_table_view(table_name, schema)

        for view_sql in TELEMETRY_VIEWS.values():
            self._conn.execute(view_sql)

    def get_s3_config_sql(self, *, redact_secrets: bool = True) -> list[str]:
        """Return DuckDB S3/MinIO configuration statements (redacted by default)."""
        if self.remote_s3 is None:
            return []
        return build_s3_config_statements(
            self.remote_s3,
            load_httpfs=self.load_httpfs,
            redact_secrets=redact_secrets,
        )

    def invalidate(self) -> None:
        """Invalidate TTL caches so the next `refresh()` or `get_table_row_counts()` re-scans."""
        with self._lock:
            self._last_refresh_mono = None
            self._row_counts_cache = None
            self._row_counts_mono = None

    def refresh(self, *, force: bool = False) -> bool:
        """Re-scan telemetry source and remount relations if TTL expired or `force=True`.

        Returns `True` if a remount occurred, or `False` if skipped due to fresh TTL cache.
        """
        with self._lock:
            now_mono = time.monotonic()
            if (
                not force
                and self._last_refresh_mono is not None
                and self.refresh_ttl_sec > 0.0
                and (now_mono - self._last_refresh_mono) < self.refresh_ttl_sec
            ):
                return False
            self._mount_relations()
            self._refresh_count += 1
            self._last_refresh_mono = time.monotonic()
            self._last_refresh_at = datetime.now(UTC)
            self._row_counts_cache = None
            self._row_counts_mono = None
            return True

    def get_lifecycle_stats(self) -> dict[str, Any]:
        """Return store lifecycle and cache freshness diagnostics for API/MCP observability."""
        with self._lock:
            age_sec = (
                round(max(0.0, time.monotonic() - self._last_refresh_mono), 3)
                if self._last_refresh_mono is not None
                else None
            )
            empty_tables = sorted(
                name.removeprefix("__empty_") for name in self._registered_empty
            )
            populated_tables = sorted(set(TELEMETRY_TABLE_SCHEMAS) - set(empty_tables))
            return {
                "storage_mode": "remote_s3" if self.remote_s3 is not None else "local_parquet",
                "cache_remote_tables": self.cache_remote_tables if self.remote_s3 is not None else False,
                "refresh_ttl_sec": self.refresh_ttl_sec,
                "refresh_count": self._refresh_count,
                "last_refresh_at": (
                    self._last_refresh_at.isoformat() if self._last_refresh_at is not None else None
                ),
                "seconds_since_refresh": age_sec,
                "populated_tables": populated_tables,
                "empty_tables": empty_tables,
            }

    def query_metrics_sql(
        self,
        sql: str,
        *,
        limit: int | None = None,
        max_bytes: int | None = None,
        timeout_sec: float | None = None,
    ) -> QueryResult:
        """Execute a validated read-only SQL query with row, byte, and timeout caps."""
        eff_limit = self.default_limit if limit is None else limit
        eff_max_bytes = self.default_max_bytes if max_bytes is None else max_bytes
        eff_timeout = self.default_timeout_sec if timeout_sec is None else timeout_sec
        if eff_limit <= 0:
            raise ValueError("limit must be > 0")
        if eff_max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        if eff_timeout <= 0:
            raise ValueError("timeout_sec must be > 0")

        validated_sql = validate_readonly_sql(sql, self.allowed_relations)
        wrapped_sql = f"SELECT * FROM ({validated_sql}) AS _reishi_subq LIMIT {eff_limit + 1}"

        start = time.perf_counter()
        timed_out = threading.Event()

        def _interrupt() -> None:
            timed_out.set()
            self._conn.interrupt()

        with self._lock:
            timer = threading.Timer(eff_timeout, _interrupt)
            timer.daemon = True
            timer.start()
            try:
                cursor = self._conn.execute(wrapped_sql)
                columns = [desc[0] for desc in (cursor.description or ())]
                raw_rows = cursor.fetchmany(eff_limit + 1)
            except duckdb.InterruptException as exc:
                if timed_out.is_set():
                    raise TimeoutError(
                        f"SQL query exceeded timeout of {eff_timeout:.2f}s"
                    ) from exc
                raise
            finally:
                timer.cancel()

        truncated = len(raw_rows) > eff_limit
        if truncated:
            raw_rows = raw_rows[:eff_limit]

        header_bytes = len(
            json.dumps(columns, separators=(",", ":"), allow_nan=False).encode("utf-8")
        )
        total_bytes = header_bytes
        out_rows: list[list[Any]] = []
        for raw_row in raw_rows:
            converted = [_to_json_safe(val) for val in raw_row]
            row_bytes = len(
                json.dumps(
                    converted, separators=(",", ":"), default=str, allow_nan=False
                ).encode("utf-8")
            )
            if total_bytes + row_bytes > eff_max_bytes:
                truncated = True
                break
            total_bytes += row_bytes
            out_rows.append(converted)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return QueryResult(
            columns=columns,
            rows=out_rows,
            truncated=truncated,
            row_count=len(out_rows),
            elapsed_ms=elapsed_ms,
        )

    def get_table_row_counts(self, *, max_age_sec: float | None = None) -> dict[str, int]:
        """Return exact row counts for all 12 telemetry tables (optionally TTL-cached)."""
        eff_ttl = self.refresh_ttl_sec if max_age_sec is None else max(0.0, float(max_age_sec))
        with self._lock:
            if (
                eff_ttl > 0.0
                and self._row_counts_cache is not None
                and self._row_counts_mono is not None
                and (time.monotonic() - self._row_counts_mono) < eff_ttl
            ):
                return dict(self._row_counts_cache)
            empty_tables = set(self._registered_empty)

        counts: dict[str, int] = {}
        for table_name in TELEMETRY_TABLE_SCHEMAS:
            if f"__empty_{table_name}" in empty_tables:
                counts[table_name] = 0
                continue
            res = self.query_metrics_sql(
                f'SELECT COUNT(*) AS n FROM "{table_name}"',
                limit=1,
            )
            counts[table_name] = int(res.rows[0][0]) if res.rows else 0

        with self._lock:
            self._row_counts_cache = dict(counts)
            self._row_counts_mono = time.monotonic()
        return counts

    def get_run_step_metrics(self, run_id: str, *, limit: int = 500) -> QueryResult:
        """Return step-level telemetry for a single run ordered by step."""
        escaped = _escape_sql_literal(run_id)
        return self.query_metrics_sql(
            f"SELECT * FROM step_metrics WHERE run_id = '{escaped}' ORDER BY step ASC",
            limit=limit,
        )

    def get_frontier_bpb_points(
        self,
        *,
        eval_suite_id: str | None = None,
        limit: int = 500,
    ) -> QueryResult:
        """Return BPB-vs-FLOPs points from `v_frontier_bpb_vs_flops`."""
        if eval_suite_id is None:
            sql = "SELECT * FROM v_frontier_bpb_vs_flops ORDER BY direct_flops ASC"
        else:
            escaped = _escape_sql_literal(eval_suite_id)
            sql = (
                "SELECT * FROM v_frontier_bpb_vs_flops "
                f"WHERE eval_suite_id = '{escaped}' ORDER BY direct_flops ASC"
            )
        return self.query_metrics_sql(sql, limit=limit)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> DuckDBTelemetryReader:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
