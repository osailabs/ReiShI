"""Run-scoped, non-sealed evidence shared by audits, exports and agent tools."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import batched
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from reishi.storage.telemetry_query import DuckDBTelemetryReader

# Keep this allowlist explicit. Cluster windows belong to nodes, never to runs.
RunTable = Literal[
    "step_metrics",
    "eval_results",
    "resource_profiles",
    "loss_anomalies",
    "layer_metrics",
    "optimizer_metrics",
    "precision_metrics",
    "weight_spectrum_metrics",
    "kernel_benchmarks",
    "corpus_windows",
    "inference_benchmarks",
]
RUN_TABLES: tuple[str, ...] = get_args(RunTable)


class RunEvidence(BaseModel):
    """Full-run counts and sample statistics, independent of any raw export or MCP page cap."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows_by_table: dict[str, int] = Field(default_factory=lambda: dict.fromkeys(RUN_TABLES, 0))
    first_step: int | None = None
    last_step: int | None = None
    last_step_at: str | None = None
    distinct_steps: int = 0
    train_loss_samples: int = 0
    train_bpb_samples: int = 0
    validation_samples: int = 0
    last_validation_step: int | None = None
    throughput_samples: int = 0
    median_tokens_per_sec_per_gpu: float | None = None
    p95_grad_norm: float | None = None
    gradient_samples: int = 0
    nonfinite_loss_rows: int = 0
    eval_checkpoints: int = 0
    last_eval_step: int | None = None
    last_eval_at: str | None = None
    eval_consistent: int = 0
    eval_missing_totals: int = 0
    eval_mismatches: int = 0
    eval_invalid: int = 0
    eval_unsupported: int = 0
    eval_invalid_metadata: int = 0
    eval_with_sample_count: int = 0
    eval_with_interval: int = 0
    conflicting_eval_keys: int = 0
    step_time_samples: int = 0
    median_step_ms: float | None = None
    p95_step_ms: float | None = None
    degraded_resource_samples: int = 0
    throttled_samples: int = 0
    ecc_xid_samples: int = 0

    @property
    def has_eval_conflicts(self) -> bool:
        return bool(self.eval_mismatches or self.eval_invalid or self.conflicting_eval_keys)

    def next_actions(self) -> list[str]:
        actions = []
        if self.has_eval_conflicts or self.eval_invalid_metadata:
            actions.append("Inspect conflicting evaluation rows before using the reported result.")
        if not self.rows_by_table["eval_results"]:
            actions.append("Record a held-out evaluation with its suite, domain and context.")
        if self.eval_missing_totals:
            actions.append("Provide nll_sum and byte_count for BPB or token_count for log-PPL.")
        if not self.distinct_steps:
            actions.append("Check the run ID and flush or ingest training telemetry.")
        elif self.distinct_steps < self.rows_by_table["step_metrics"]:
            actions.append("Inspect repeated steps for restarts or duplicate writers.")
        if self.nonfinite_loss_rows:
            actions.append("Inspect non-finite training losses and nearby loss anomalies.")
        if self.degraded_resource_samples or self.throttled_samples or self.ecc_xid_samples:
            actions.append("Inspect resource profiles before comparing wallclock results.")
        return actions


_STEP_STATS = """
    min(step) AS first_step, max(step) AS last_step, max(ts) AS last_step_at,
    count(DISTINCT step) AS distinct_steps,
    count(*) FILTER (WHERE isfinite(train_loss)) AS train_loss_samples,
    count(*) FILTER (WHERE NOT isfinite(train_loss)) AS nonfinite_loss_rows,
    count(*) FILTER (WHERE isfinite(train_bpb)) AS train_bpb_samples,
    count(*) FILTER (WHERE isfinite(val_bpb_overall)) AS validation_samples,
    max(step) FILTER (WHERE isfinite(val_bpb_overall)) AS last_validation_step,
    count(*) FILTER (WHERE isfinite(tokens_per_sec_per_gpu)) AS throughput_samples,
    median(tokens_per_sec_per_gpu) FILTER (WHERE isfinite(tokens_per_sec_per_gpu))
        AS median_tokens_per_sec_per_gpu,
    count(*) FILTER (WHERE isfinite(grad_norm_global)) AS gradient_samples,
    quantile_cont(grad_norm_global, 0.95) FILTER (WHERE isfinite(grad_norm_global))
        AS p95_grad_norm
"""
_EVAL_STATS = """
    count(DISTINCT (step, eval_suite_id, domain, metric_name, context_mode,
                    eval_context_len, schedule_phase, is_wsd_cooldown))
        FILTER (WHERE conflicting_values) AS conflicting_eval_keys,
    count(DISTINCT step) AS eval_checkpoints, max(step) AS last_eval_step,
    max(ts) AS last_eval_at,
    count(*) FILTER (WHERE arithmetic_status = 'consistent') AS eval_consistent,
    count(*) FILTER (WHERE arithmetic_status = 'missing_totals') AS eval_missing_totals,
    count(*) FILTER (WHERE arithmetic_status = 'mismatch') AS eval_mismatches,
    count(*) FILTER (WHERE arithmetic_status = 'invalid') AS eval_invalid,
    count(*) FILTER (WHERE arithmetic_status = 'unsupported') AS eval_unsupported,
    count(*) FILTER (WHERE invalid_metadata) AS eval_invalid_metadata,
    count(*) FILTER (WHERE n_samples > 0) AS eval_with_sample_count,
    count(*) FILTER (WHERE isfinite(ci_low) AND isfinite(ci_high) AND ci_low <= ci_high)
        AS eval_with_interval
"""
_RESOURCE_STATS = """
    count(*) FILTER (WHERE isfinite(step_time_ms)) AS step_time_samples,
    median(step_time_ms) FILTER (WHERE isfinite(step_time_ms)) AS median_step_ms,
    quantile_cont(step_time_ms, 0.95) FILTER (WHERE isfinite(step_time_ms)) AS p95_step_ms,
    count(*) FILTER (WHERE hardware_validity_flag <> 'clean') AS degraded_resource_samples,
    count(*) FILTER (WHERE clock_throttled) AS throttled_samples,
    count(*) FILTER (WHERE ecc_xid_count > 0) AS ecc_xid_samples
"""


def run_filter(run_ids: Iterable[str]) -> str:
    """Build a run_id predicate for the validated read-only telemetry SQL interface."""
    literals = ["'" + rid.replace("'", "''") + "'" for rid in run_ids]
    return "run_id IN (" + ",".join(literals) + ")" if literals else "FALSE"


def load_run_evidence(
    reader: DuckDBTelemetryReader, run_ids: Iterable[str]
) -> dict[str, RunEvidence]:
    """Aggregate before applying result limits. Never report a truncated scan as zero rows."""
    evidence: dict[str, RunEvidence] = {}
    for batch in batched(dict.fromkeys(run_ids), 500):
        where = run_filter(batch)
        counts = {rid: dict.fromkeys(RUN_TABLES, 0) for rid in batch}
        stats: dict[str, dict[str, Any]] = {rid: {} for rid in batch}

        def read(sql: str, limit: int) -> list[dict[str, Any]]:
            result = reader.query_metrics_sql(sql, limit=limit, max_bytes=4 * 1024 * 1024)
            if result.truncated:
                raise ValueError("Incomplete run evidence. Reduce the run selection.")
            return [dict(zip(result.columns, row, strict=True)) for row in result.rows]

        for table, relation, columns in (
            ("step_metrics", "step_metrics", _STEP_STATS),
            ("eval_results", "v_eval_evidence", _EVAL_STATS),
            ("resource_profiles", "resource_profiles", _RESOURCE_STATS),
        ):
            sql = f"SELECT run_id, count(*) AS n, {columns} FROM {relation} WHERE {where} GROUP BY run_id"
            for row in read(sql, len(batch)):
                rid = row.pop("run_id")
                counts[rid][table] = row.pop("n")
                stats[rid].update(row)

        extra_tables = RUN_TABLES[3:]
        sql = " UNION ALL ".join(
            f"SELECT run_id, '{table}' AS source_table, count(*) AS n FROM {table} "
            f"WHERE {where} GROUP BY run_id"
            for table in extra_tables
        )
        for row in read(sql, len(batch) * len(extra_tables)):
            counts[row["run_id"]][row["source_table"]] = row["n"]
        for rid in batch:
            evidence[rid] = RunEvidence(rows_by_table=counts[rid], **stats[rid])
    return evidence


def comparable_bpb(
    rows: Iterable[dict[str, Any]],
    *,
    suite_id: str | None = None,
) -> list[dict[str, Any]]:
    """Select one unambiguous overall series. Never mix domains or context variants."""
    candidates = [
        row
        for row in rows
        if row["metric_name"] == "bpb"
        and row["domain"] == "overall"
        and row["value"] is not None
        and not row["eval_suite_id"].startswith("monorepo_")
    ]
    if suite_id is not None:
        candidates = [row for row in candidates if row["eval_suite_id"] == suite_id]
    else:
        preferred = [r for r in candidates if r["eval_suite_id"].startswith("uncheatable")]
        candidates = preferred or candidates
    series = {
        (
            row["eval_suite_id"],
            row["context_mode"],
            row.get("eval_context_len"),
            row["schedule_phase"],
            row["is_wsd_cooldown"],
        )
        for row in candidates
    }
    if len(series) != 1:
        return []
    by_step: dict[int, float] = {}
    for row in candidates:
        if by_step.setdefault(row["step"], row["value"]) != row["value"]:
            return []
    return sorted(candidates, key=lambda row: row["step"])
