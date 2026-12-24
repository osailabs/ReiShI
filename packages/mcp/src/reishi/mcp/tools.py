"""ReiShI MCP service layer implementing all Layer 0-3 read and control tools.

Enforces strict 3-tier DB role separation (``MCP_READONLY`` + ``MCP_OPERATOR`` only),
read-only DuckDB Parquet sandboxing, idempotency keys, Three-Zone path blocking,
and honest empty/bootstrap outputs.
"""

from __future__ import annotations

import math
import secrets
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import sqlalchemy as sa

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    CodeZone,
    ExperimentAxis,
    HardwareValidityFlag,
    IncidentCategory,
    IncidentStatus,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.common.flops import (
    ModelFlopSpec,
    PowerLawFrontier,
    compute_multiplier_with_ci,
    direct_flops_per_token,
    should_prune_in_flight,
    total_direct_flops,
)
from reishi.common.paths import classify_code_zone, resolve_path
from reishi.common.provenance import compute_config_hash
from reishi.connectors.auto_ingest import IngestArtifactInput, UniversalAutoIngester
from reishi.corpus.dataset_export import DatasetExportOptions, ExportFormat, RsiDatasetExporter
from reishi.eval.metrics import ArchiveNoiseModel
from reishi.mcp.charts import ChartRenderResult, ChartView, FrontierXAxis, render_frontier_chart
from reishi.mcp.context import build_research_context
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import (
    ArchiveRepository,
    ExperimentCreate,
    ExperimentUpdate,
    JournalEntryCreate,
    PriorArtQuery,
    RunCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.incident_repo import (
    ErrorEventCreate,
    ErrorPhase,
    IncidentRepository,
    IncidentResolution,
    IncidentSeverity,
    IncidentUpsert,
)
from reishi.storage.models import (
    AgentReview,
    ApprovalRequest,
    ClusterNode,
    DatasetSnapshot,
    EnvFingerprint,
    Experiment,
    ExternalLiteratureFeed,
    FrontierAnchor,
    ModelProvider,
    Run,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_ALLOWED_READ_ROLES = frozenset({DatabaseRole.MCP_READONLY})
_ALLOWED_WRITE_ROLES = frozenset({DatabaseRole.MCP_OPERATOR})

_PRECISION_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "tf32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "mxfp8": 1.0,
    "nvfp4": 0.5,
    "int8": 1.0,
    "int4": 0.5,
}


def _escape_sql(value: str) -> str:
    return value.replace("'", "''")


def _rows_as_dicts(columns: list[str], rows: list[list[Any]]) -> list[dict[str, Any]]:
    return [dict(zip(columns, row, strict=True)) for row in rows]


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _require_idempotency_key(key: str | None) -> str:
    cleaned = (key or "").strip()
    if not cleaned:
        raise ValueError("Mutating MCP tool calls require a non-empty 'idempotency_key'.")
    return cleaned


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


def _frontier_from_anchor(anchor: FrontierAnchor | None) -> PowerLawFrontier | None:
    if anchor is None:
        return None
    params = anchor.curve_fit_params or {}
    e_val = _finite(_first_present(params, "irreducible_e", "e", "E"))
    a_val = _finite(_first_present(params, "scale_a", "a", "A"))
    alpha_val = _finite(params.get("alpha"))
    if (
        e_val is None
        or e_val < 0.0
        or a_val is None
        or a_val <= 0.0
        or alpha_val is None
        or alpha_val <= 0.0
    ):
        return None
    return PowerLawFrontier(irreducible_e=e_val, scale_a=a_val, alpha=alpha_val)


def _scale_bucket(direct_flops: float) -> str:
    if direct_flops <= 0.0:
        return "unknown"
    return f"1e{math.floor(math.log10(direct_flops))}"


def _build_noise_model(read_db: DatabaseManager, eval_suite_id: str | None = None) -> ArchiveNoiseModel:
    model = ArchiveNoiseModel(prior_var=1e-4, prior_dof=5.0, min_runs_no_shrinkage=10)
    with read_db.session() as session:
        anchors = list(
            session.execute(
                sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            ).scalars()
        )
        runs = list(
            session.execute(
                sa.select(Run).where(
                    Run.status == RunStatus.COMPLETED.value,
                    Run.final_uncheatable_bpb.is_not(None),
                    Run.direct_flops > 0,
                )
            ).scalars()
        )
        for anchor in anchors:
            if eval_suite_id and anchor.eval_suite_id != eval_suite_id:
                continue
            frontier = _frontier_from_anchor(anchor)
            if frontier is None:
                continue
            for run in runs:
                if run.final_uncheatable_bpb is None:
                    continue
                pred = frontier.predict_bpb(float(run.direct_flops))
                residual = float(run.final_uncheatable_bpb) - pred
                if math.isfinite(residual):
                    model.add_observation(
                        anchor.eval_suite_id,
                        "overall",
                        _scale_bucket(float(run.direct_flops)),
                        residual,
                    )
    return model


def _build_run_filter_sql(run_ids: list[str] | None, col: str = "run_id") -> str:
    if not run_ids:
        return ""
    quoted = ", ".join(f"'{_escape_sql(r)}'" for r in run_ids if r)
    return f"{col} IN ({quoted})" if quoted else ""


class ReishiMcpService:
    """Unified Layer 0-3 read/analytics/control service backing the MCP server."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        read_db: DatabaseManager | None = None,
        write_db: DatabaseManager | None = None,
        telemetry: DuckDBTelemetryReader | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_dir = base_dir
        self._owns_read_db = read_db is None
        self._owns_write_db = write_db is None
        self._owns_telemetry = telemetry is None

        if read_db is not None and read_db.role not in _ALLOWED_READ_ROLES:
            raise RolePermissionError(
                f"ReishiMcpService read_db must use MCP_READONLY role, got '{read_db.role.value}'."
            )
        if write_db is not None and write_db.role not in _ALLOWED_WRITE_ROLES:
            raise RolePermissionError(
                f"ReishiMcpService write_db must use MCP_OPERATOR role, got '{write_db.role.value}'."
            )

        self.read_db = (
            read_db
            if read_db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_READONLY, base_dir=base_dir)
        )
        self.write_db = (
            write_db
            if write_db is not None
            else DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_OPERATOR, base_dir=base_dir)
        )
        self.telemetry = (
            telemetry
            if telemetry is not None
            else DuckDBTelemetryReader.from_config(cfg, base_dir=base_dir)
        )

        self.archive_read = ArchiveRepository(self.read_db)
        self.archive_write = ArchiveRepository(self.write_db)
        self.incidents_read = IncidentRepository(self.read_db)
        self.incidents_write = IncidentRepository(self.write_db)

        self.control_dir = resolve_path(cfg.telemetry_sync.spool_dir, base_dir).parent / "control"
        self._idem_lock = threading.Lock()
        self._idem_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _refresh_telemetry(self) -> None:
        self.telemetry.refresh()

    def _get_cached_idem(self, op: str, key: str) -> dict[str, Any] | None:
        with self._idem_lock:
            hit = self._idem_cache.get((op, key))
            return dict(hit) if hit is not None else None

    def _store_idem(self, op: str, key: str, result: dict[str, Any]) -> dict[str, Any]:
        with self._idem_lock:
            self._idem_cache[(op, key)] = dict(result)
        return result

    def close(self) -> None:
        if self._owns_telemetry:
            self.telemetry.close()
        if self._owns_read_db:
            self.read_db.dispose()
        if self._owns_write_db:
            self.write_db.dispose()

    def __enter__(self) -> ReishiMcpService:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Layer 0 — Decision-Ready Context Snapshot
    # ------------------------------------------------------------------

    def get_research_context(
        self,
        *,
        eval_suite_id: str | None = None,
        include_frontier_chart: bool = False,
        max_tokens: int | None = None,
    ) -> tuple[dict[str, Any], ChartRenderResult | None]:
        self._refresh_telemetry()
        probe_path = resolve_path(self.cfg.artifact_store.local_root, self.base_dir)
        if not probe_path.exists():
            probe_path = self.base_dir or Path.cwd()
        payload = build_research_context(
            self.cfg,
            self.read_db,
            self.telemetry,
            eval_suite_id=eval_suite_id,
            max_tokens=max_tokens,
            disk_probe_path=probe_path,
        )
        chart: ChartRenderResult | None = None
        if include_frontier_chart:
            chart = render_frontier_chart(
                "bpb_vs_flops",
                telemetry=self.telemetry,
                read_db=self.read_db,
                dpi=self.cfg.mcp.chart_render_dpi,
                eval_suite_id=eval_suite_id,
                include_external_models=True,
            )
        return payload, chart

    # ------------------------------------------------------------------
    # Layer 1 — Digests, Archive Search & Visual Mirrors
    # ------------------------------------------------------------------

    def get_frontier_state(
        self,
        *,
        eval_suite_id: str | None = None,
        axis_type: str | None = None,
        schedule_phase: str | None = None,
    ) -> dict[str, Any]:
        with self.read_db.session() as session:
            completed_count = int(
                session.execute(
                    sa.select(sa.func.count())
                    .select_from(Run)
                    .where(Run.status == RunStatus.COMPLETED.value)
                ).scalar_one()
            )
            anchor_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            if eval_suite_id:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
            if axis_type:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.axis_type == axis_type)
            if schedule_phase:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.schedule_phase == schedule_phase)
            anchors = list(
                session.execute(anchor_stmt.order_by(FrontierAnchor.promoted_at.desc())).scalars()
            )
            pareto_runs = list(
                session.execute(
                    sa.select(Run)
                    .where(Run.is_pareto_frontier.is_(True))
                    .order_by(Run.direct_flops.asc())
                ).scalars()
            )

        wf_rows = self.archive_read.get_multiplier_waterfall()
        return {
            "bootstrap_mode": completed_count < self.cfg.scaling.bootstrap_min_historical_runs,
            "completed_run_count": completed_count,
            "bootstrap_min_historical_runs": self.cfg.scaling.bootstrap_min_historical_runs,
            "active_anchors": [
                {
                    "anchor_id": a.anchor_id,
                    "version_tag": a.version_tag,
                    "eval_suite_id": a.eval_suite_id,
                    "axis_type": a.axis_type,
                    "schedule_phase": a.schedule_phase,
                    "hardware_sku": a.hardware_sku,
                    "promoted_from_run_id": a.promoted_from_run_id,
                    "curve_fit_params": a.curve_fit_params,
                    "noise_model_params": a.noise_model_params,
                    "promoted_at": a.promoted_at.isoformat(),
                }
                for a in anchors
            ],
            "pareto_runs": [
                {
                    "run_id": r.run_id,
                    "experiment_id": r.experiment_id,
                    "tier": r.tier,
                    "schedule_phase": r.schedule_phase,
                    "direct_flops": r.direct_flops,
                    "all_in_flops": r.all_in_flops,
                    "wallclock_gpu_hours": r.wallclock_gpu_hours,
                    "final_uncheatable_bpb": r.final_uncheatable_bpb,
                    "m_flop": r.m_flop,
                    "m_wallclock": r.m_wallclock,
                }
                for r in pareto_runs
            ],
            "multiplier_waterfall": [
                {
                    "generation_seq": w.generation_seq,
                    "promoted_run_id": w.promoted_run_id,
                    "experiment_id": w.experiment_id,
                    "axis": w.axis,
                    "label": w.label,
                    "incremental_m_flop": w.incremental_m_flop,
                    "incremental_m_wallclock": w.incremental_m_wallclock,
                    "incremental_m_dollar": w.incremental_m_dollar,
                    "cumulative_m_flop": w.cumulative_m_flop,
                    "cumulative_m_wallclock": w.cumulative_m_wallclock,
                    "cumulative_m_dollar": w.cumulative_m_dollar,
                    "stacking_efficiency": w.stacking_efficiency,
                    "promoted_at": w.promoted_at.isoformat(),
                }
                for w in wf_rows
            ],
        }

    def get_run_digest(
        self,
        run_id: str,
        *,
        reference_anchor_id: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            exp = session.get(Experiment, run.experiment_id)
            anchor: FrontierAnchor | None = None
            if reference_anchor_id:
                anchor = session.get(FrontierAnchor, reference_anchor_id)
            elif run.compared_anchor_id:
                anchor = session.get(FrontierAnchor, run.compared_anchor_id)
            else:
                anchor = session.execute(
                    sa.select(FrontierAnchor)
                    .where(
                        FrontierAnchor.is_active.is_(True),
                        FrontierAnchor.schedule_phase == run.schedule_phase,
                    )
                    .order_by(FrontierAnchor.promoted_at.desc())
                ).scalars().first()
                if anchor is None:
                    anchor = session.execute(
                        sa.select(FrontierAnchor)
                        .where(FrontierAnchor.is_active.is_(True))
                        .order_by(FrontierAnchor.promoted_at.desc())
                    ).scalars().first()

            fp_match: bool | None = None
            if anchor is not None:
                fp_match = run.fingerprint_hash == anchor.fingerprint_hash

        esc = _escape_sql(run_id)
        step_q = self.telemetry.query_metrics_sql(
            f"SELECT step, tokens_seen, direct_flops, all_in_flops, wallclock_gpu_hours, "
            f"train_bpb, val_bpb_overall, mfu, frontier_delta_bpb, frontier_delta_slope, "
            f"frontier_z_score, live_m_flop_est FROM step_metrics WHERE run_id = '{esc}' "
            f"ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        latest_step = (
            dict(zip(step_q.columns, step_q.rows[0], strict=True)) if step_q.rows else None
        )
        res_q = self.telemetry.query_metrics_sql(
            f"SELECT avg_mfu, avg_sm_util_pct, comm_wait_frac, dataloader_stall_frac, "
            f"p95_straggler_skew_ms, degraded_samples FROM v_run_resource_summary "
            f"WHERE run_id = '{esc}' LIMIT 1",
            limit=1,
        )
        resource_summary = (
            dict(zip(res_q.columns, res_q.rows[0], strict=True)) if res_q.rows else None
        )
        anom_q = self.telemetry.query_metrics_sql(
            f"SELECT step, anomaly_type, delta_loss, suspected_cause, first_bad_tensor "
            f"FROM loss_anomalies WHERE run_id = '{esc}' "
            f"ORDER BY ABS(COALESCE(delta_loss, 0)) DESC, step DESC LIMIT 3",
            limit=3,
        )
        top_anomalies = _rows_as_dicts(anom_q.columns, anom_q.rows)

        mono_q = self.telemetry.query_metrics_sql(
            f"SELECT step, pretrain_log_ppl, eval_log_ppl, generalization_gap_log_ppl, "
            f"pretrain_bpb, eval_bpb FROM v_monorepo_progression "
            f"WHERE run_id = '{esc}' ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        monorepo = (
            dict(zip(mono_q.columns, mono_q.rows[0], strict=True)) if mono_q.rows else None
        )

        frontier = _frontier_from_anchor(anchor)
        iso_flop_delta: float | None = None
        if (
            frontier is not None
            and run.final_uncheatable_bpb is not None
            and run.direct_flops > 0.0
        ):
            iso_flop_delta = float(run.final_uncheatable_bpb) - frontier.predict_bpb(
                float(run.direct_flops)
            )
        wallclock_confounded = run.hardware_validity_flag != HardwareValidityFlag.CLEAN.value

        return {
            "run_id": run.run_id,
            "experiment": {
                "experiment_id": exp.experiment_id if exp else run.experiment_id,
                "short_code": exp.short_code if exp else None,
                "title": exp.title if exp else None,
                "axis": exp.axis if exp else None,
                "verdict": exp.verdict if exp else None,
            },
            "status": run.status,
            "tier": run.tier,
            "schedule_phase": run.schedule_phase,
            "provenance": {
                "base_git_sha": exp.base_git_sha if exp else None,
                "candidate_git_sha": exp.candidate_git_sha if exp else None,
                "config_hash": exp.config_hash if exp else None,
                "fingerprint_hash": run.fingerprint_hash,
                "reference_anchor_id": anchor.anchor_id if anchor else None,
                "env_fingerprint_match": fp_match,
            },
            "preflight_flags": {
                "layering_dag_passed": run.layering_dag_passed,
                "causality_check_passed": run.causality_check_passed,
                "gradcheck_passed": run.gradcheck_passed,
                "mup_check_passed": run.mup_check_passed,
                "kernel_equiv_passed": run.kernel_equiv_passed,
                "touches_protected_paths": exp.touches_protected_paths if exp else False,
            },
            "hardware_validity_flag": run.hardware_validity_flag,
            "wallclock_confounded": wallclock_confounded,
            "metrics": {
                "realized_tokens": run.realized_tokens,
                "direct_flops": run.direct_flops,
                "all_in_flops": run.all_in_flops,
                "wallclock_gpu_hours": run.wallclock_gpu_hours,
                "final_uncheatable_bpb": run.final_uncheatable_bpb,
                "iso_flop_delta_bpb": iso_flop_delta,
                "m_flop": {
                    "point": run.m_flop,
                    "ci_low": run.m_flop_ci_low,
                    "ci_high": run.m_flop_ci_high,
                },
                "m_wallclock": {
                    "point": run.m_wallclock,
                    "ci_low": run.m_wallclock_ci_low,
                    "ci_high": run.m_wallclock_ci_high,
                    "confounded": wallclock_confounded,
                },
                "multiplier_trend": run.multiplier_trend,
            },
            "latest_step": latest_step,
            "resource_summary": resource_summary,
            "top_anomalies": top_anomalies,
            "monorepo": monorepo,
        }

    def check_idea_prior_art(
        self,
        *,
        title: str,
        hypothesis: str,
        axis: str | None = None,
        diff_categories: list[str] | None = None,
        config_diff: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        report = self.archive_read.check_idea_prior_art(
            PriorArtQuery(
                title=title,
                hypothesis=hypothesis,
                axis=axis,
                diff_categories=list(diff_categories or []),
                config_diff=dict(config_diff or {}),
                top_k=top_k,
                duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
            )
        )
        return report.model_dump(mode="json")

    def search_archive(
        self,
        *,
        query: str = "",
        axis: str | None = None,
        verdicts: list[str] | None = None,
        failure_mode_tags: list[str] | None = None,
        include_negative_results: bool = True,
        limit: int = 15,
    ) -> dict[str, Any]:
        results = self.archive_read.search_archive(
            query,
            axis=axis,
            verdicts=verdicts,
            failure_mode_tags=failure_mode_tags,
            include_negative_results=include_negative_results,
            limit=limit,
        )
        return {
            "count": len(results),
            "results": [r.model_dump(mode="json") for r in results],
        }

    def search_incidents(
        self,
        *,
        query: str = "",
        error_fingerprint: str | None = None,
        category: str | None = None,
        affected_components: list[str] | None = None,
        status: list[str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        matches = self.incidents_read.search_incidents(
            query,
            error_fingerprint=error_fingerprint,
            category=category,
            affected_components=affected_components,
            statuses=status,
            limit=limit,
        )
        return {
            "count": len(matches),
            "matches": [m.model_dump(mode="json") for m in matches],
        }

    def render_frontier_chart(
        self,
        *,
        view: ChartView = "bpb_vs_flops",
        run_ids: list[str] | None = None,
        x_axis: FrontierXAxis = "direct_flops",
        eval_suite_id: str | None = None,
        include_external_models: bool = True,
    ) -> ChartRenderResult:
        self._refresh_telemetry()
        return render_frontier_chart(
            view,
            telemetry=self.telemetry,
            read_db=self.read_db,
            dpi=self.cfg.mcp.chart_render_dpi,
            run_ids=run_ids,
            x_axis=x_axis,
            eval_suite_id=eval_suite_id,
            include_external_models=include_external_models,
        )

    # ------------------------------------------------------------------
    # Layer 2 — Targeted Analytical Drill-Downs
    # ------------------------------------------------------------------

    def compare_runs(
        self,
        *,
        run_ids: list[str] | None = None,
        x_axis: Literal["direct_flops", "all_in_flops", "wallclock", "tokens", "step"] = "direct_flops",
        eval_suite_id: str | None = None,
        schedule_phase: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        x_col_map = {
            "direct_flops": "direct_flops",
            "all_in_flops": "all_in_flops",
            "wallclock": "wallclock_gpu_hours",
            "tokens": "tokens_seen",
            "step": "step",
        }
        x_col = x_col_map[x_axis]
        where: list[str] = ["bpb IS NOT NULL"]
        if eval_suite_id:
            where.append(f"eval_suite_id = '{_escape_sql(eval_suite_id)}'")
        if schedule_phase:
            where.append(f"schedule_phase = '{_escape_sql(schedule_phase)}'")
        rf = _build_run_filter_sql(run_ids)
        if rf:
            where.append(rf)

        qres = self.telemetry.query_metrics_sql(
            f"SELECT run_id, step, eval_suite_id, schedule_phase, {x_col} AS x_val, bpb, "
            f"ci_low, ci_high FROM v_frontier_bpb_vs_flops WHERE {' AND '.join(where)} "
            f"ORDER BY {x_col} ASC, run_id ASC",
            limit=500,
        )
        rows = _rows_as_dicts(qres.columns, qres.rows)
        phases_seen = sorted({str(r["schedule_phase"]) for r in rows if r.get("schedule_phase")})

        with self.read_db.session() as session:
            anchor_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            if eval_suite_id:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
            if schedule_phase:
                anchor_stmt = anchor_stmt.where(FrontierAnchor.schedule_phase == schedule_phase)
            anchor = session.execute(
                anchor_stmt.order_by(FrontierAnchor.promoted_at.desc())
            ).scalars().first()
            frontier = _frontier_from_anchor(anchor)

            r_stmt = sa.select(Run)
            if run_ids:
                r_stmt = r_stmt.where(Run.run_id.in_(run_ids))
            db_runs = {r.run_id: r for r in session.execute(r_stmt).scalars()}

        deltas: list[dict[str, Any]] = []
        for r in rows:
            xv = _finite(r.get("x_val"))
            bpb = _finite(r.get("bpb"))
            delta: float | None = None
            if (
                frontier is not None
                and x_axis in ("direct_flops", "all_in_flops")
                and xv is not None
                and xv > 0.0
                and bpb is not None
            ):
                delta = bpb - frontier.predict_bpb(xv)
            deltas.append({**r, "delta_vs_anchor_bpb": delta})

        run_summaries = [
            {
                "run_id": rid,
                "schedule_phase": r.schedule_phase,
                "direct_flops": r.direct_flops,
                "all_in_flops": r.all_in_flops,
                "wallclock_gpu_hours": r.wallclock_gpu_hours,
                "final_uncheatable_bpb": r.final_uncheatable_bpb,
                "m_flop": r.m_flop,
                "multiplier_trend": r.multiplier_trend,
            }
            for rid, r in sorted(db_runs.items())
        ]
        return {
            "x_axis": x_axis,
            "schedule_phase_filter": schedule_phase,
            "phases_present": phases_seen,
            "phase_fairness_ok": len(phases_seen) <= 1,
            "anchor_version_tag": anchor.version_tag if anchor else None,
            "aligned_points": deltas,
            "run_summaries": run_summaries,
        }

    def inspect_resource_profile(
        self,
        run_id: str,
        *,
        window: Literal["full", "last_15m", "step_range"] = "full",
        step_start: int | None = None,
        step_end: int | None = None,
        group_by: Literal["step", "node", "rank"] = "step",
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        esc = _escape_sql(run_id)
        where = [f"run_id = '{esc}'"]
        if window == "step_range":
            if step_start is not None:
                where.append(f"step >= {int(step_start)}")
            if step_end is not None:
                where.append(f"step <= {int(step_end)}")
        elif window == "last_15m":
            where.append("ts >= (SELECT MAX(ts) - INTERVAL '15 minutes' FROM resource_profiles "
                         f"WHERE run_id = '{esc}')")

        group_col = {"step": "step", "node": "node_id", "rank": "rank"}[group_by]
        qres = self.telemetry.query_metrics_sql(
            f"SELECT {group_col} AS group_key, COUNT(*) AS samples, "
            f"AVG(gpu_sm_util_pct) AS avg_sm_util_pct, "
            f"AVG(tensor_core_util_pct) AS avg_tensor_core_util_pct, "
            f"AVG(mfu) AS avg_mfu, "
            f"MAX(hbm_alloc_gb) AS peak_hbm_alloc_gb, "
            f"AVG(hbm_read_gbps + hbm_write_gbps) AS avg_hbm_total_gbps, "
            f"AVG(l2_hit_rate_pct) AS avg_l2_hit_rate_pct, "
            f"AVG(pcie_h2d_gbps) AS avg_pcie_h2d_gbps, "
            f"AVG(comm_busbw_gbps) AS avg_comm_busbw_gbps, "
            f"AVG(comm_hidden_overlap_frac) AS avg_comm_overlap_frac, "
            f"AVG(nvme_read_mbps) AS avg_nvme_read_mbps, "
            f"AVG(wan_tailscale_mbps) AS avg_wan_mbps, "
            f"AVG(step_time_ms) AS avg_step_time_ms, "
            f"AVG(straggler_skew_ms) AS avg_straggler_skew_ms, "
            f"AVG(tflops_per_watt) AS avg_tflops_per_watt, "
            f"ANY_VALUE(roofline_regime) AS roofline_regime, "
            f"ANY_VALUE(hardware_validity_flag) AS hardware_validity_flag "
            f"FROM resource_profiles WHERE {' AND '.join(where)} "
            f"GROUP BY {group_col} ORDER BY {group_col} ASC",
            limit=500,
        )
        summary_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_run_resource_summary WHERE run_id = '{esc}' LIMIT 1",
            limit=1,
        )
        goodput_q = self.telemetry.query_metrics_sql(
            "SELECT node_id, AVG(effective_goodput_pct) AS avg_effective_goodput_pct, "
            "AVG(useful_train_frac) AS avg_useful_train_frac "
            "FROM cluster_goodput_windows GROUP BY node_id ORDER BY node_id ASC",
            limit=50,
        )
        return {
            "run_id": run_id,
            "window": window,
            "group_by": group_by,
            "summary": (
                dict(zip(summary_q.columns, summary_q.rows[0], strict=True))
                if summary_q.rows
                else None
            ),
            "series": _rows_as_dicts(qres.columns, qres.rows),
            "cluster_goodput": _rows_as_dicts(goodput_q.columns, goodput_q.rows),
        }

    def inspect_inference_ptq(
        self,
        run_id: str,
        *,
        serving_engine: str | None = None,
        context_len: int | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if serving_engine:
            where.append(f"serving_engine = '{_escape_sql(serving_engine)}'")
        if context_len is not None:
            where.append(f"context_len = {int(context_len)}")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_inference_ptq_summary WHERE {' AND '.join(where)} "
            f"ORDER BY context_len ASC, ptq_format ASC",
            limit=200,
        )
        raw_q = self.telemetry.query_metrics_sql(
            f"SELECT context_len, ptq_format, prefill_ttft_ms, decode_tpot_ms, decode_tok_per_s, "
            f"decode_arith_intensity, kv_cache_gb, ptq_bpb_delta, ptq_nll_delta "
            f"FROM inference_benchmarks WHERE {' AND '.join(where)} ORDER BY step DESC",
            limit=200,
        )
        return {
            "run_id": run_id,
            "summary": _rows_as_dicts(qres.columns, qres.rows),
            "benchmarks": _rows_as_dicts(raw_q.columns, raw_q.rows),
        }

    def inspect_kernel_benchmark(
        self,
        run_id: str,
        *,
        kernel_name: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if kernel_name:
            where.append(f"kernel_name = '{_escape_sql(kernel_name)}'")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM kernel_benchmarks WHERE {' AND '.join(where)} "
            f"ORDER BY kernel_name ASC, ts DESC",
            limit=200,
        )
        return {
            "run_id": run_id,
            "count": qres.row_count,
            "benchmarks": _rows_as_dicts(qres.columns, qres.rows),
        }

    def inspect_precision_health(
        self,
        run_id: str,
        *,
        step_range: list[int] | None = None,
        tensor_role: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if step_range and len(step_range) == 2:
            where.append(f"step BETWEEN {int(step_range[0])} AND {int(step_range[1])}")
        if tensor_role:
            where.append(f"tensor_role = '{_escape_sql(tensor_role)}'")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM precision_metrics WHERE {' AND '.join(where)} "
            f"ORDER BY step ASC, layer_idx ASC",
            limit=300,
        )
        summary_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_precision_health_summary WHERE run_id = '{_escape_sql(run_id)}'",
            limit=100,
        )
        return {
            "run_id": run_id,
            "summary": _rows_as_dicts(summary_q.columns, summary_q.rows),
            "samples": _rows_as_dicts(qres.columns, qres.rows),
        }

    def inspect_weight_space(
        self,
        run_id: str,
        *,
        step_range: list[int] | None = None,
        layers: list[int] | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if step_range and len(step_range) == 2:
            where.append(f"step BETWEEN {int(step_range[0])} AND {int(step_range[1])}")
        if layers:
            layer_list = ", ".join(str(int(idx)) for idx in layers)
            where.append(f"layer_idx IN ({layer_list})")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM weight_spectrum_metrics WHERE {' AND '.join(where)} "
            f"ORDER BY step ASC, layer_idx ASC",
            limit=300,
        )
        grok_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_weight_grokking_signals WHERE run_id = '{_escape_sql(run_id)}' "
            f"ORDER BY step ASC",
            limit=200,
        )
        from reishi.storage.models import WeightIntervention

        with self.read_db.session() as session:
            interventions = list(
                session.execute(
                    sa.select(WeightIntervention)
                    .where(WeightIntervention.run_id == run_id)
                    .order_by(WeightIntervention.step.asc())
                ).scalars()
            )
        return {
            "run_id": run_id,
            "grokking_signals": _rows_as_dicts(grok_q.columns, grok_q.rows),
            "layer_spectra": _rows_as_dicts(qres.columns, qres.rows),
            "interventions": [
                {
                    "intervention_id": wi.intervention_id,
                    "step": wi.step,
                    "intervention_kind": wi.intervention_kind,
                    "opt_state_policy": wi.opt_state_policy,
                    "nudge_rel_norm": wi.nudge_rel_norm,
                    "pre_val_bpb": wi.pre_val_bpb,
                    "post_0step_val_bpb": wi.post_0step_val_bpb,
                    "post_kstep_val_bpb": wi.post_kstep_val_bpb,
                    "survived_opt_washout": wi.survived_opt_washout,
                    "rolled_back": wi.rolled_back,
                }
                for wi in interventions
            ],
        }

    def inspect_optimizer_dynamics(
        self,
        run_id: str,
        *,
        step_range: list[int] | None = None,
        param_group: str | None = None,
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where = [f"run_id = '{_escape_sql(run_id)}'"]
        if step_range and len(step_range) == 2:
            where.append(f"step BETWEEN {int(step_range[0])} AND {int(step_range[1])}")
        if param_group:
            where.append(f"param_group = '{_escape_sql(param_group)}'")
        qres = self.telemetry.query_metrics_sql(
            f"SELECT * FROM optimizer_metrics WHERE {' AND '.join(where)} "
            f"ORDER BY step ASC, param_group ASC",
            limit=300,
        )
        summary_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM v_optimizer_efficiency_summary WHERE run_id = '{_escape_sql(run_id)}'",
            limit=100,
        )
        return {
            "run_id": run_id,
            "summary": _rows_as_dicts(summary_q.columns, summary_q.rows),
            "samples": _rows_as_dicts(qres.columns, qres.rows),
        }

    def inspect_anomaly(self, run_id: str, step: int) -> dict[str, Any]:
        self._refresh_telemetry()
        esc = _escape_sql(run_id)
        lo = max(0, int(step) - 5)
        hi = int(step) + 5
        anom_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM loss_anomalies WHERE run_id = '{esc}' AND step = {int(step)} LIMIT 10",
            limit=10,
        )
        step_q = self.telemetry.query_metrics_sql(
            f"SELECT step, train_loss, train_bpb, val_bpb_overall, grad_norm_global, lr, "
            f"fp8_overflow_count, nan_inf_count FROM step_metrics "
            f"WHERE run_id = '{esc}' AND step BETWEEN {lo} AND {hi} ORDER BY step ASC",
            limit=20,
        )
        layer_q = self.telemetry.query_metrics_sql(
            f"SELECT layer_idx, component, grad_norm, act_max, outlier_kurtosis, max_attn_logit "
            f"FROM layer_metrics WHERE run_id = '{esc}' AND step = {int(step)} "
            f"ORDER BY COALESCE(grad_norm, 0) DESC LIMIT 20",
            limit=20,
        )
        res_q = self.telemetry.query_metrics_sql(
            f"SELECT * FROM resource_profiles WHERE run_id = '{esc}' "
            f"AND step BETWEEN {lo} AND {hi} ORDER BY step ASC",
            limit=20,
        )
        return {
            "run_id": run_id,
            "step": int(step),
            "anomalies": _rows_as_dicts(anom_q.columns, anom_q.rows),
            "surrounding_steps": _rows_as_dicts(step_q.columns, step_q.rows),
            "layer_state": _rows_as_dicts(layer_q.columns, layer_q.rows),
            "hardware_state": _rows_as_dicts(res_q.columns, res_q.rows),
        }

    def query_corpus(
        self,
        *,
        dataset_snapshot_id: str | None = None,
        run_id: str | None = None,
        breakdown: Literal["mixture", "quality", "tokenizer", "loss_attribution", "packing"] = "mixture",
    ) -> dict[str, Any]:
        self._refresh_telemetry()
        where: list[str] = []
        if dataset_snapshot_id:
            where.append(f"dataset_snapshot_id = '{_escape_sql(dataset_snapshot_id)}'")
        if run_id:
            where.append(f"run_id = '{_escape_sql(run_id)}'")
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        col_map = {
            "mixture": "domain, AVG(realized_token_share) AS realized_share, "
                       "AVG(nominal_token_share) AS nominal_share, MAX(epoch_num) AS max_epoch",
            "quality": "domain, AVG(quality_score_p50) AS quality_p50, "
                       "AVG(ref_ppl_p50) AS ref_ppl_p50, AVG(dedup_rate) AS dedup_rate",
            "tokenizer": "domain, AVG(tokenizer_fertility) AS tokenizer_fertility",
            "loss_attribution": "domain, AVG(val_loss_slope) AS avg_val_loss_slope, "
                                "MIN(val_loss_slope) AS steepest_val_loss_slope",
            "packing": "domain, AVG(truncation_rate) AS avg_truncation_rate, "
                       "MAX(CASE WHEN cross_doc_leakage_flag THEN 1 ELSE 0 END) AS leakage_flagged",
        }
        cols = col_map[breakdown]
        qres = self.telemetry.query_metrics_sql(
            f"SELECT {cols} FROM corpus_windows {where_sql} GROUP BY domain ORDER BY domain ASC",
            limit=200,
        )
        snapshot_meta: dict[str, Any] | None = None
        if dataset_snapshot_id:
            with self.read_db.session() as session:
                snap = session.get(DatasetSnapshot, dataset_snapshot_id)
                if snap is not None:
                    snapshot_meta = {
                        "snapshot_id": snap.snapshot_id,
                        "name": snap.name,
                        "tokenizer_id": snap.tokenizer_id,
                        "total_tokens": snap.total_tokens,
                        "real_token_frac": snap.real_token_frac,
                        "recursion_depth": snap.recursion_depth,
                        "verifier_type": snap.verifier_type,
                    }
        return {
            "dataset_snapshot_id": dataset_snapshot_id,
            "run_id": run_id,
            "breakdown": breakdown,
            "snapshot": snapshot_meta,
            "rows": _rows_as_dicts(qres.columns, qres.rows),
        }

    def evaluate_scaling_decision(self, run_id: str) -> dict[str, Any]:
        self._refresh_telemetry()
        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            anchor = (
                session.get(FrontierAnchor, run.compared_anchor_id)
                if run.compared_anchor_id
                else None
            )
            if anchor is None:
                anchor = session.execute(
                    sa.select(FrontierAnchor)
                    .where(
                        FrontierAnchor.is_active.is_(True),
                        FrontierAnchor.axis_type == "direct_flops",
                    )
                    .order_by(FrontierAnchor.promoted_at.desc())
                ).scalars().first()
            completed_count = int(
                session.execute(
                    sa.select(sa.func.count())
                    .select_from(Run)
                    .where(Run.status == RunStatus.COMPLETED.value)
                ).scalar_one()
            )

        esc = _escape_sql(run_id)
        step_q = self.telemetry.query_metrics_sql(
            f"SELECT step, tokens_seen, direct_flops, val_bpb_overall, train_bpb, "
            f"frontier_delta_bpb, frontier_delta_slope, frontier_z_score "
            f"FROM step_metrics WHERE run_id = '{esc}' ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        latest = dict(zip(step_q.columns, step_q.rows[0], strict=True)) if step_q.rows else {}

        tokens_seen = _finite(latest.get("tokens_seen")) or float(run.realized_tokens or 0)
        progress_frac = (
            min(1.0, tokens_seen / float(run.target_tokens)) if run.target_tokens > 0 else 0.0
        )
        within_grace = progress_frac < run.grace_period_pct
        frontier = _frontier_from_anchor(anchor)
        noise_model = _build_noise_model(
            self.read_db, eval_suite_id=anchor.eval_suite_id if anchor else None
        )
        cand_compute = _finite(latest.get("direct_flops")) or float(run.direct_flops or 0.0)
        cand_bpb = (
            run.final_uncheatable_bpb
            if run.final_uncheatable_bpb is not None
            else _finite(latest.get("val_bpb_overall")) or _finite(latest.get("train_bpb"))
        )
        slope = _finite(latest.get("frontier_delta_slope"))
        z_score = _finite(latest.get("frontier_z_score"))

        m_flop_dict: dict[str, float | None] = {"point": None, "ci_low": None, "ci_high": None}
        in_ambiguity_band = True
        bpb_stderr = 0.0
        if frontier is not None and cand_bpb is not None and cand_compute > 0.0:
            suite_key = anchor.eval_suite_id if anchor else "default"
            noise_est = noise_model.estimate(suite_key, "overall", _scale_bucket(cand_compute))
            bpb_stderr = noise_est.stderr
            if cand_bpb > frontier.irreducible_e:
                m_est = compute_multiplier_with_ci(
                    frontier,
                    candidate_bpb=float(cand_bpb),
                    candidate_compute=cand_compute,
                    bpb_stderr=bpb_stderr,
                )
                m_flop_dict = {
                    "point": m_est.point,
                    "ci_low": m_est.ci_low,
                    "ci_high": m_est.ci_high,
                }
                in_ambiguity_band = m_est.in_ambiguity_band
            if z_score is None and bpb_stderr > 0.0:
                z_score = (float(cand_bpb) - frontier.predict_bpb(cand_compute)) / bpb_stderr

        m_wall_dict = {
            "point": run.m_wallclock,
            "ci_low": run.m_wallclock_ci_low,
            "ci_high": run.m_wallclock_ci_high,
        }
        m_dollar_dict = {
            "point": run.m_dollar,
            "ci_low": run.m_dollar_ci_low,
            "ci_high": run.m_dollar_ci_high,
        }
        hw_clean = run.hardware_validity_flag == HardwareValidityFlag.CLEAN.value
        baseline_fairness_ok = (
            anchor is None or run.schedule_phase == anchor.schedule_phase
        )

        # Decision policy
        confidence = 0.5
        if not hw_clean:
            rec = "rebenchmark_clean_hw"
            confidence = 0.90
            rationale = f"Hardware flagged '{run.hardware_validity_flag}'; re-run on clean hardware before deciding."
        elif frontier is None or cand_bpb is None or cand_compute <= 0.0:
            rec = "continue"
            confidence = 0.35
            rationale = (
                "Insufficient active frontier anchor or BPB observations "
                f"(bootstrap={completed_count < self.cfg.scaling.bootstrap_min_historical_runs})."
            )
        elif run.status == RunStatus.RUNNING.value:
            eff_z = z_score if z_score is not None else 0.0
            eff_slope = slope if slope is not None else 0.0
            if should_prune_in_flight(
                progress_frac=progress_frac,
                grace_period_frac=run.grace_period_pct,
                frontier_z_score=eff_z,
                frontier_delta_slope=eff_slope,
            ):
                rec = "kill"
                confidence = min(0.99, 0.75 + 0.05 * min(eff_z, 5.0))
                rationale = (
                    f"Past grace ({progress_frac * 100:.1f}% >= {run.grace_period_pct * 100:.1f}%), "
                    f"z={eff_z:.2f} > 2.0, slope={eff_slope:.4f} >= 0."
                )
            elif eff_z < -2.0 and baseline_fairness_ok:
                rec = "extend_in_flight"
                confidence = min(0.95, 0.70 + 0.05 * min(abs(eff_z), 5.0))
                rationale = f"Outperforming frontier with z={eff_z:.2f} and slope={eff_slope:.4f}."
            else:
                rec = "continue"
                confidence = 0.65
                rationale = f"Within expected band (z={eff_z:.2f}, grace={within_grace})."
        else:
            ci_low = m_flop_dict["ci_low"]
            ci_high = m_flop_dict["ci_high"]
            if ci_low is not None and ci_low > 1.0 and baseline_fairness_ok:
                if run.tier == RunTier.T3_VALIDATION.value:
                    rec = "promote"
                    confidence = 0.92
                    rationale = f"Completed T3 run beats frontier with CI low={ci_low:.3f} > 1.0."
                else:
                    rec = "scale_next_tier"
                    confidence = 0.85
                    rationale = f"Verified win (CI low={ci_low:.3f} > 1.0); scale to next tier."
            elif ci_high is not None and ci_high < 1.0:
                rec = "kill"
                confidence = 0.88
                rationale = f"Clear loss against frontier (CI high={ci_high:.3f} < 1.0)."
            else:
                rec = "confirm_seed"
                confidence = 0.55
                rationale = "Multiplier CI overlaps 1.0 ambiguity band; run confirmation seed."

        return {
            "recommendation": rec,
            "confidence": round(confidence, 4),
            "within_grace_period": within_grace,
            "frontier_delta_slope": slope,
            "hardware_validity_flag": run.hardware_validity_flag,
            "m_flop": m_flop_dict,
            "m_wallclock": m_wall_dict,
            "m_dollar": m_dollar_dict,
            "multiplier_trend": run.multiplier_trend or "single_point",
            "in_ambiguity_band": in_ambiguity_band,
            "baseline_fairness_ok": baseline_fairness_ok,
            "bpb_stderr_used": bpb_stderr,
            "rationale": rationale,
        }

    # ------------------------------------------------------------------
    # Layer 3 — Read-Only DuckDB SQL Escape Hatch
    # ------------------------------------------------------------------

    def query_metrics_sql(self, sql: str, *, limit: int | None = None) -> dict[str, Any]:
        self._refresh_telemetry()
        eff_limit = (
            min(limit, self.cfg.mcp.sql_max_rows)
            if limit is not None
            else self.cfg.mcp.sql_max_rows
        )
        res = self.telemetry.query_metrics_sql(
            sql,
            limit=eff_limit,
            max_bytes=self.cfg.mcp.sql_max_bytes,
            timeout_sec=float(self.cfg.mcp.sql_query_timeout_sec),
        )
        return res.model_dump(mode="json")

    # ------------------------------------------------------------------
    # Write, Archive CRUD, Continuity & Orchestration Tools
    # ------------------------------------------------------------------

    def archive_create_experiment(
        self,
        *,
        idempotency_key: str,
        title: str,
        axis: str,
        hypothesis: str,
        minimal_diff_summary: str,
        base_git_sha: str,
        config_json: dict[str, Any],
        diff_categories: list[str] | None = None,
        thread_id: str | None = None,
        parent_experiment_id: str | None = None,
        baseline_anchor_id: str | None = None,
        quantitative_prediction: dict[str, Any] | None = None,
        changed_paths: list[str] | None = None,
        created_by: str = "operator",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        prior_art = self.archive_read.check_idea_prior_art(
            PriorArtQuery(
                title=title,
                hypothesis=hypothesis,
                axis=axis,
                diff_categories=list(diff_categories or []),
                config_diff=config_json,
                top_k=5,
                duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
            )
        )
        zone, matched_paths = classify_code_zone(
            changed_paths or [],
            self.cfg.runner.zone_c_immutable_paths,
            self.cfg.runner.zone_b_replay_paths,
        )
        exp, report = self.archive_write.create_experiment(
            ExperimentCreate(
                title=title,
                axis=ExperimentAxis(axis),
                hypothesis=hypothesis,
                minimal_diff_summary=minimal_diff_summary,
                base_git_sha=base_git_sha,
                config_json=config_json,
                idempotency_key=idem_key,
                thread_id=thread_id,
                parent_experiment_id=parent_experiment_id,
                baseline_anchor_id=baseline_anchor_id,
                code_zone=zone,
                quantitative_prediction=dict(quantitative_prediction or {}),
                novelty_status=prior_art.recommended_novelty_status,
                closest_precedent_ids=[p.experiment_id for p in prior_art.closest_precedents],
                prior_art_delta_summary=prior_art.suggested_action,
                diff_categories=list(diff_categories or []),
                touches_protected_paths=(zone == CodeZone.ZONE_C_BLOCKED),
                created_by=created_by,
            ),
            duplicate_cosine_threshold=self.cfg.mcp.max_duplicate_idea_cosine,
        )
        return {
            "experiment_id": exp.experiment_id,
            "short_code": exp.short_code,
            "config_hash": exp.config_hash,
            "base_git_sha": exp.base_git_sha,
            "code_zone": exp.code_zone,
            "matched_paths": matched_paths,
            "novelty_status": exp.novelty_status,
            "duplicate_warning": report.duplicate_warning if report is not None else prior_art.duplicate_warning,
            "prior_art": (report or prior_art).model_dump(mode="json"),
        }

    def archive_update_experiment(
        self,
        *,
        idempotency_key: str,
        experiment_id: str,
        title: str | None = None,
        hypothesis: str | None = None,
        quantitative_prediction: dict[str, Any] | None = None,
        human_notes: str | None = None,
        failure_mode_tags: list[str] | None = None,
        diagnosis: str | None = None,
        candidate_git_sha: str | None = None,
        git_patch_uri: str | None = None,
        is_confounded: bool | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("archive_update_experiment", idem_key)
        if cached is not None:
            return cached
        raw_patch: dict[str, Any] = {
            "title": title,
            "hypothesis": hypothesis,
            "quantitative_prediction": quantitative_prediction,
            "human_notes": human_notes,
            "failure_mode_tags": failure_mode_tags,
            "diagnosis": diagnosis,
            "candidate_git_sha": candidate_git_sha,
            "git_patch_uri": git_patch_uri,
            "is_confounded": is_confounded,
        }
        patch_kwargs = {k: v for k, v in raw_patch.items() if v is not None}
        exp = self.archive_write.update_experiment(
            experiment_id,
            ExperimentUpdate(**patch_kwargs),
        )
        out = {
            "experiment_id": exp.experiment_id,
            "short_code": exp.short_code,
            "title": exp.title,
            "verdict": exp.verdict,
            "diagnosis": exp.diagnosis,
            "is_confounded": exp.is_confounded,
        }
        return self._store_idem("archive_update_experiment", idem_key, out)

    def archive_record_verdict(
        self,
        *,
        idempotency_key: str,
        experiment_id: str,
        verdict: str,
        diagnosis: str,
        failure_mode_tags: list[str] | None = None,
        failed_scale_regime: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("archive_record_verdict", idem_key)
        if cached is not None:
            return cached
        exp = self.archive_write.record_verdict(
            experiment_id,
            verdict=Verdict(verdict),
            diagnosis=diagnosis,
            failure_mode_tags=failure_mode_tags,
            failed_scale_regime=failed_scale_regime,
        )
        out = {
            "experiment_id": exp.experiment_id,
            "short_code": exp.short_code,
            "verdict": exp.verdict,
            "diagnosis": exp.diagnosis,
            "failure_mode_tags": exp.failure_mode_tags,
            "decided_at": exp.decided_at.isoformat() if exp.decided_at else None,
        }
        return self._store_idem("archive_record_verdict", idem_key, out)

    def log_error_event(
        self,
        *,
        idempotency_key: str,
        phase: ErrorPhase,
        error_type: str,
        error_message: str,
        stack_trace: str | None = None,
        run_id: str | None = None,
        experiment_id: str | None = None,
        hardware_sku: str | None = None,
        git_sha: str | None = None,
        context_metrics_json: dict[str, Any] | None = None,
        raw_log_uri: str | None = None,
        auto_link_incident: bool = True,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("log_error_event", idem_key)
        if cached is not None:
            return cached
        event, linked_inc = self.incidents_write.log_error_event(
            ErrorEventCreate(
                phase=phase,
                error_type=error_type,
                error_message=error_message,
                stack_trace=stack_trace,
                run_id=run_id,
                experiment_id=experiment_id,
                hardware_sku=hardware_sku,
                git_sha=git_sha,
                context_metrics_json=dict(context_metrics_json or {}),
                raw_log_uri=raw_log_uri,
                auto_link_incident=auto_link_incident,
            )
        )
        out = {
            "event_id": event.event_id,
            "error_fingerprint": event.error_fingerprint,
            "linked_incident_id": linked_inc.incident_id if linked_inc else None,
            "linked_incident_short_code": linked_inc.short_code if linked_inc else None,
        }
        return self._store_idem("log_error_event", idem_key, out)

    def upsert_incident(
        self,
        *,
        idempotency_key: str,
        title: str,
        category: str,
        symptoms_summary: str,
        severity: IncidentSeverity = "medium",
        status: str = "open",
        short_code: str | None = None,
        symptom_metrics_json: dict[str, Any] | None = None,
        exception_type: str | None = None,
        error_signature_regex: str | None = None,
        hardware_skus: list[str] | None = None,
        framework_backends: list[str] | None = None,
        affected_components: list[str] | None = None,
        first_seen_git_sha: str | None = None,
        investigation_notes: str | None = None,
        discovered_by: str = "operator",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("upsert_incident", idem_key)
        if cached is not None:
            return cached
        inc = self.incidents_write.upsert_incident(
            IncidentUpsert(
                title=title,
                category=IncidentCategory(category),
                symptoms_summary=symptoms_summary,
                severity=severity,
                status=IncidentStatus(status),
                short_code=short_code,
                symptom_metrics_json=dict(symptom_metrics_json or {}),
                exception_type=exception_type,
                error_signature_regex=error_signature_regex,
                hardware_skus=list(hardware_skus or []),
                framework_backends=list(framework_backends or []),
                affected_components=list(affected_components or []),
                first_seen_git_sha=first_seen_git_sha,
                investigation_notes=investigation_notes,
                discovered_by=discovered_by,
            )
        )
        out = {
            "incident_id": inc.incident_id,
            "short_code": inc.short_code,
            "status": inc.status,
            "category": inc.category,
            "severity": inc.severity,
            "occurrence_count": inc.occurrence_count,
        }
        return self._store_idem("upsert_incident", idem_key, out)

    def resolve_incident(
        self,
        *,
        idempotency_key: str,
        incident_id: str,
        root_cause: str,
        resolution_summary: str,
        fixed_in_git_sha: str | None = None,
        fix_patch_uri: str | None = None,
        verified_impact_json: dict[str, Any] | None = None,
        prevention_guard: str | None = None,
        resolved_by: str = "operator",
        status: str = "resolved",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("resolve_incident", idem_key)
        if cached is not None:
            return cached
        inc = self.incidents_write.resolve_incident(
            incident_id,
            IncidentResolution(
                root_cause=root_cause,
                resolution_summary=resolution_summary,
                fixed_in_git_sha=fixed_in_git_sha,
                fix_patch_uri=fix_patch_uri,
                verified_impact_json=dict(verified_impact_json or {}),
                prevention_guard=prevention_guard,
                resolved_by=resolved_by,
                status=IncidentStatus(status),
            ),
        )
        out = {
            "incident_id": inc.incident_id,
            "short_code": inc.short_code,
            "status": inc.status,
            "root_cause": inc.root_cause,
            "resolution_summary": inc.resolution_summary,
            "fixed_in_git_sha": inc.fixed_in_git_sha,
            "resolved_at": inc.resolved_at.isoformat() if inc.resolved_at else None,
        }
        return self._store_idem("resolve_incident", idem_key, out)

    def record_journal_entry(
        self,
        *,
        idempotency_key: str,
        session_id: str,
        action_type: str,
        summary: str,
        rationale: str,
        agent_role: str = "orchestrator",
        pending_followups: list[Any] | None = None,
        related_experiment_ids: list[str] | None = None,
        related_run_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("record_journal_entry", idem_key)
        if cached is not None:
            return cached
        entry = self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type=action_type,  # type: ignore[arg-type]
                summary=summary,
                rationale=rationale,
                agent_role=agent_role,  # type: ignore[arg-type]
                pending_followups=list(pending_followups or []),
                related_experiment_ids=list(related_experiment_ids or []),
                related_run_ids=list(related_run_ids or []),
            )
        )
        out = {
            "decision_id": entry.decision_id,
            "session_id": entry.session_id,
            "action_type": entry.action_type,
            "summary": entry.summary,
            "created_at": entry.created_at.isoformat(),
        }
        return self._store_idem("record_journal_entry", idem_key, out)

    def run_zero_cost_probe(
        self,
        *,
        idempotency_key: str,
        n_active_non_embed_params: int,
        n_layers: int,
        d_attn: int,
        effective_context_len: int,
        n_total_params: int | None = None,
        tokens_seen: int = 0,
        precision: str = "bf16",
        optimizer_state_bytes_per_param: float = 8.0,
        loop_recurrence_factor: float = 1.0,
        router_flops_per_token: float = 0.0,
        mtp_flops_per_token: float = 0.0,
        optimizer_flops_per_token: float = 0.0,
        peak_tflops: float = 989.0,
        hbm_bw_gbps: float = 3350.0,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("run_zero_cost_probe", idem_key)
        if cached is not None:
            return cached

        spec = ModelFlopSpec(
            n_active_non_embed_params=n_active_non_embed_params,
            n_layers=n_layers,
            d_attn=d_attn,
            effective_context_len=effective_context_len,
            loop_recurrence_factor=loop_recurrence_factor,
            router_flops_per_token=router_flops_per_token,
            mtp_flops_per_token=mtp_flops_per_token,
            optimizer_flops_per_token=optimizer_flops_per_token,
        )
        flops_per_tok = direct_flops_per_token(spec)
        tot_flops = total_direct_flops(spec, tokens_seen)
        elem_bytes = _PRECISION_BYTES.get(precision.lower(), 2.0)
        tot_params = n_total_params if n_total_params is not None else n_active_non_embed_params
        gib = float(1024**3)
        param_gb = (tot_params * elem_bytes) / gib
        grad_gb = (tot_params * max(elem_bytes, 2.0)) / gib
        opt_gb = (tot_params * optimizer_state_bytes_per_param) / gib
        kv_bytes_per_tok = int(2 * n_layers * d_attn * elem_bytes)
        kv_ctx_gb = (kv_bytes_per_tok * effective_context_len) / gib

        ridge_flops_per_byte = (peak_tflops * 1e12) / (hbm_bw_gbps * 1e9) if hbm_bw_gbps > 0 else 0.0
        # Approximate training arithmetic intensity per token (weight-read amortized at microbatch=1 vs ridge)
        bytes_per_tok_approx = max(1.0, tot_params * elem_bytes)
        arith_intensity = flops_per_tok / bytes_per_tok_approx
        out = {
            "flops_per_token": flops_per_tok,
            "total_direct_flops": tot_flops,
            "tokens_seen": tokens_seen,
            "precision": precision,
            "vram_estimate_gb": {
                "parameters": round(param_gb, 4),
                "gradients": round(grad_gb, 4),
                "optimizer_state": round(opt_gb, 4),
                "kv_cache_per_seq": round(kv_ctx_gb, 4),
                "total_static": round(param_gb + grad_gb + opt_gb, 4),
            },
            "kv_bytes_per_token": kv_bytes_per_tok,
            "roofline": {
                "peak_tflops": peak_tflops,
                "hbm_bw_gbps": hbm_bw_gbps,
                "ridge_point_flops_per_byte": round(ridge_flops_per_byte, 2),
                "batch1_arith_intensity": round(arith_intensity, 4),
                "regime_hint": (
                    "compute_bound" if arith_intensity >= ridge_flops_per_byte else "memory_bound"
                ),
            },
            "gpu_launched": False,
        }
        return self._store_idem("run_zero_cost_probe", idem_key, out)

    def submit_experiment(
        self,
        *,
        idempotency_key: str,
        experiment_id: str,
        fingerprint_hash: str,
        dataset_snapshot_id: str,
        tier: str,
        n_active_params: int,
        n_total_params: int,
        target_tokens: int,
        changed_paths: list[str] | None = None,
        runner_adapter: str | None = None,
        hardware_sku: str | None = None,
        schedule_phase: str = "decayed",
        config_json: dict[str, Any] | None = None,
        run_id: str | None = None,
        session_id: str = "mcp-session",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        zone, matched_paths = classify_code_zone(
            changed_paths or [],
            self.cfg.runner.zone_c_immutable_paths,
            self.cfg.runner.zone_b_replay_paths,
        )
        if zone == CodeZone.ZONE_C_BLOCKED:
            return {
                "accepted": False,
                "blocked_reason": "zone_c_immutable_path",
                "code_zone": zone.value,
                "matched_paths": matched_paths,
            }

        with self.read_db.session() as session:
            exp = session.get(Experiment, experiment_id)
            if exp is None:
                raise LookupError(f"Experiment '{experiment_id}' not found.")
            if session.get(EnvFingerprint, fingerprint_hash) is None:
                raise LookupError(f"EnvFingerprint '{fingerprint_hash}' not found.")
            if session.get(DatasetSnapshot, dataset_snapshot_id) is None:
                raise LookupError(f"DatasetSnapshot '{dataset_snapshot_id}' not found.")
            base_git_sha = exp.base_git_sha
            exp_config_hash = exp.config_hash

        eff_config_hash = (
            compute_config_hash(config_json) if config_json is not None else exp_config_hash
        )
        eff_run_id = (
            run_id
            if run_id
            else f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
        )
        run = self.archive_write.create_run(
            RunCreate(
                run_id=eff_run_id,
                idempotency_key=idem_key,
                experiment_id=experiment_id,
                fingerprint_hash=fingerprint_hash,
                dataset_snapshot_id=dataset_snapshot_id,
                runner_adapter=runner_adapter or self.cfg.runner.adapter,
                hardware_sku=hardware_sku or self.cfg.runner.bare_metal_torchrun.hardware_sku,
                tier=RunTier(tier),
                schedule_phase=SchedulePhase(schedule_phase),
                n_active_params=n_active_params,
                n_total_params=n_total_params,
                target_tokens=target_tokens,
                status=RunStatus.QUEUED,
                preflight_report={
                    "code_zone": zone.value,
                    "matched_paths": matched_paths,
                    "config_hash": eff_config_hash,
                    "base_git_sha": base_git_sha,
                },
            )
        )
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type="run_submitted",
                summary=f"Queued {run.run_id} ({tier}) for experiment {experiment_id}",
                rationale=f"Submitted via MCP under code zone '{zone.value}' (idempotency_key={idem_key}).",
                related_experiment_ids=[experiment_id],
                related_run_ids=[run.run_id],
            )
        )
        return {
            "accepted": True,
            "run_id": run.run_id,
            "experiment_id": run.experiment_id,
            "status": run.status,
            "tier": run.tier,
            "code_zone": zone.value,
            "matched_paths": matched_paths,
            "config_hash": eff_config_hash,
            "base_git_sha": base_git_sha,
        }

    def steer_run(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
        session_id: str = "mcp-session",
        rationale: str = "Issued via MCP steer_run.",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("steer_run", idem_key)
        if cached is not None:
            return cached

        action_enum = SteerActionKind(action)
        cmd_id = f"cmd_{secrets.token_hex(6)}"
        cmd = SteerCommand(
            command_id=cmd_id,
            run_id=run_id,
            action=action_enum,
            payload=dict(payload or {}),
        )
        channel = FileSteeringChannel(
            self.control_dir,
            run_id,
            signal_name=self.cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
        )
        cmd_path = channel.send_command(cmd)
        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type="run_steered",
                summary=f"Steered {run_id}: {action_enum.value}",
                rationale=rationale,
                related_run_ids=[run_id],
            )
        )
        out = {
            "command_id": cmd_id,
            "run_id": run_id,
            "action": action_enum.value,
            "command_path": str(cmd_path),
            "issued_at": cmd.issued_at.isoformat(),
        }
        return self._store_idem("steer_run", idem_key, out)

    def submit_skeptic_review(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        experiment_id: str,
        verdict: Literal["approve_promotion", "request_follow_up", "reject_confounded"],
        checks_json: dict[str, Any],
        summary: str,
        objections: list[str] | None = None,
        operator_version_id: str | None = None,
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("submit_skeptic_review", idem_key)
        if cached is not None:
            return cached
        with self.write_db.session() as session:
            review = AgentReview(
                run_id=run_id,
                experiment_id=experiment_id,
                reviewer_role="skeptic",
                operator_version_id=operator_version_id,
                verdict=verdict,
                checks_json=dict(checks_json),
                objections=list(objections or []),
                summary=summary,
            )
            session.add(review)
            session.flush()
            session.refresh(review)
            review_id = review.review_id
            created_at = review.created_at.isoformat()
        out = {
            "review_id": review_id,
            "run_id": run_id,
            "experiment_id": experiment_id,
            "reviewer_role": "skeptic",
            "verdict": verdict,
            "objections": list(objections or []),
            "created_at": created_at,
        }
        return self._store_idem("submit_skeptic_review", idem_key, out)

    def query_literature_feed(
        self,
        *,
        source_kind: str | None = None,
        axis_tag: str | None = None,
        unprocessed_only: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        with self.read_db.session() as session:
            stmt = sa.select(ExternalLiteratureFeed).order_by(
                ExternalLiteratureFeed.ingested_at.desc()
            )
            if source_kind:
                stmt = stmt.where(ExternalLiteratureFeed.source_kind == source_kind)
            if unprocessed_only:
                stmt = stmt.where(ExternalLiteratureFeed.processed.is_(False))
            rows = list(session.execute(stmt.limit(max(limit * 2, 20))).scalars())
        if axis_tag:
            rows = [r for r in rows if axis_tag in (r.axis_tags or [])]
        rows = rows[:limit]
        return {
            "count": len(rows),
            "items": [
                {
                    "source_id": r.source_id,
                    "source_kind": r.source_kind,
                    "external_url": r.external_url,
                    "title": r.title,
                    "published_at": r.published_at.isoformat() if r.published_at else None,
                    "distilled_hypotheses": r.distilled_hypotheses,
                    "axis_tags": r.axis_tags,
                    "processed": r.processed,
                }
                for r in rows
            ],
        }

    def list_compute_connectors(self) -> dict[str, Any]:
        with self.read_db.session() as session:
            nodes = list(
                session.execute(sa.select(ClusterNode).order_by(ClusterNode.node_id.asc())).scalars()
            )
        return {
            "configured_pools": {
                "bare_metal_torchrun": {
                    "hardware_sku": self.cfg.runner.bare_metal_torchrun.hardware_sku,
                    "allowed_tiers": [t.value for t in self.cfg.runner.bare_metal_torchrun.allowed_tiers],
                    "gpu_cost_per_hour_usd": self.cfg.runner.bare_metal_torchrun.gpu_cost_per_hour_usd,
                },
                "colab": {
                    "enabled": self.cfg.connectors.colab.enabled,
                    "allowed_tiers": [t.value for t in self.cfg.connectors.colab.allowed_tiers],
                },
                "kaggle": {
                    "enabled": self.cfg.connectors.kaggle.enabled,
                    "allowed_tiers": [t.value for t in self.cfg.connectors.kaggle.allowed_tiers],
                    "default_weekly_gpu_quota_hours": self.cfg.connectors.kaggle.default_weekly_gpu_quota_hours,
                },
            },
            "cluster_nodes": [
                {
                    "node_id": n.node_id,
                    "connector_kind": n.connector_kind,
                    "dispatch_mode": n.dispatch_mode,
                    "hardware_sku": n.hardware_sku,
                    "total_gpus": n.total_gpus,
                    "free_gpus": n.free_gpus,
                    "health_status": n.health_status,
                    "free_disk_gb": n.free_disk_gb,
                    "weekly_quota_hours": n.weekly_quota_hours,
                    "weekly_quota_used_hours": n.weekly_quota_used_hours,
                    "session_expires_at": (
                        n.session_expires_at.isoformat() if n.session_expires_at else None
                    ),
                    "active_run_ids": n.active_run_ids,
                }
                for n in nodes
            ],
        }

    def list_model_providers(self) -> dict[str, Any]:
        configured = {
            name: entry.model_dump(mode="json")
            for name, entry in self.cfg.model_providers.providers().items()
        }
        with self.read_db.session() as session:
            db_providers = list(
                session.execute(
                    sa.select(ModelProvider).order_by(ModelProvider.priority.asc())
                ).scalars()
            )
        return {
            "configured_providers": configured,
            "role_routing": dict(self.cfg.model_providers.role_routing),
            "live_providers": [
                {
                    "provider_id": p.provider_id,
                    "provider_kind": p.provider_kind,
                    "default_model": p.default_model,
                    "assigned_roles": p.assigned_roles,
                    "billing_mode": p.billing_mode,
                    "status": p.status,
                    "quota_window_reset_at": (
                        p.quota_window_reset_at.isoformat() if p.quota_window_reset_at else None
                    ),
                }
                for p in db_providers
            ],
        }

    def request_promotion(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        summary: str,
        evidence_json: dict[str, Any] | None = None,
        session_id: str = "mcp-session",
    ) -> dict[str, Any]:
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("request_promotion", idem_key)
        if cached is not None:
            return cached

        with self.read_db.session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            experiment_id = run.experiment_id
            est_gpu_hours = float(run.wallclock_gpu_hours or 0.0)
            approved_review: AgentReview | None = session.execute(
                sa.select(AgentReview)
                .where(
                    AgentReview.run_id == run_id,
                    AgentReview.reviewer_role == "skeptic",
                    AgentReview.verdict == "approve_promotion",
                )
                .order_by(AgentReview.created_at.desc())
            ).scalars().first()

        if self.cfg.rsi.enable_adversarial_skeptic and approved_review is None:
            return {
                "accepted": False,
                "blocked_reason": "missing_skeptic_approval",
                "run_id": run_id,
                "experiment_id": experiment_id,
            }

        with self.write_db.session() as session:
            req = ApprovalRequest(
                request_kind="frontier_promotion",
                experiment_id=experiment_id,
                run_id=run_id,
                estimated_gpu_hours=est_gpu_hours,
                summary=summary,
                evidence_json={
                    **dict(evidence_json or {}),
                    "skeptic_review_id": approved_review.review_id if approved_review else None,
                    "idempotency_key": idem_key,
                },
                status="pending",
            )
            session.add(req)
            session.flush()
            session.refresh(req)
            approval_id = req.approval_id
            status = req.status
            created_at = req.created_at.isoformat()

        self.archive_write.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                action_type="handoff_note",
                summary=f"Requested frontier promotion for {run_id}",
                rationale=summary,
                related_experiment_ids=[experiment_id],
                related_run_ids=[run_id],
            )
        )
        out = {
            "accepted": True,
            "approval_id": approval_id,
            "run_id": run_id,
            "experiment_id": experiment_id,
            "status": status,
            "skeptic_review_id": approved_review.review_id if approved_review else None,
            "created_at": created_at,
        }
        return self._store_idem("request_promotion", idem_key, out)

    def auto_ingest_artifacts(
        self,
        *,
        idempotency_key: str,
        files: list[dict[str, Any]] | None = None,
        scan_path: str | None = None,
        scan_s3: bool = False,
        s3_prefix: str = "runs/",
        sync_error_events: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        axis: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Auto-ingest logs, JSON/JSONL, YAML, TOML, CSV, or remote S3 run logs into archive & Parquet telemetry."""
        idem_key = _require_idempotency_key(idempotency_key)
        cached = self._get_cached_idem("auto_ingest_artifacts", idem_key)
        if cached is not None:
            return cached

        axis_enum = ExperimentAxis(axis) if axis else None
        ingester = UniversalAutoIngester(self.cfg, base_dir=self.base_dir, db=self.write_db)
        if scan_s3:
            report = ingester.scan_s3_artifacts(
                prefix=s3_prefix,
                dry_run=dry_run,
                sync_error_events=sync_error_events,
            )
        elif scan_path:
            report = ingester.scan_path(
                resolve_path(scan_path, self.base_dir),
                dry_run=dry_run,
                eval_suite_id=eval_suite_id,
                axis=axis_enum,
            )
        elif files:
            inputs = [
                IngestArtifactInput(
                    filename=str(item["filename"]),
                    content=str(item["content"]),
                    format=item.get("format", "auto"),
                )
                for item in files
            ]
            report = ingester.ingest_artifacts(
                inputs,
                run_id=run_id,
                eval_suite_id=eval_suite_id,
                axis=axis_enum,
                dry_run=dry_run,
            )
        else:
            report = ingester.scan_configured_watch_dirs(dry_run=dry_run)

        if not dry_run:
            self._refresh_telemetry()
        out = report.model_dump(mode="json")
        return self._store_idem("auto_ingest_artifacts", idem_key, out)

    def export_rsi_dataset(
        self,
        *,
        output_path: str | None = None,
        fmt: ExportFormat = "zip",
        include_positive: bool = True,
        include_negative: bool = True,
        include_neutral: bool = True,
        include_raw: bool = True,
        axis: str | None = None,
        max_raw_rows_per_table: int = 5000,
    ) -> dict[str, Any]:
        """Return live RSI signal counts and optionally export a labelled dataset bundle (excludes sealed_audit)."""
        opts = DatasetExportOptions(
            include_positive=include_positive,
            include_negative=include_negative,
            include_neutral=include_neutral,
            include_raw=include_raw,
            axis=axis,
            max_raw_rows_per_table=max_raw_rows_per_table,
        )
        exporter = RsiDatasetExporter(
            self.cfg,
            base_dir=self.base_dir,
            db=self.read_db,
            telemetry_reader=self.telemetry,
        )
        if not output_path:
            summary = exporter.get_summary(opts)
            return {
                "exported": False,
                "summary": summary.model_dump(mode="json"),
            }
        written_path, summary, sha256 = exporter.write_export_to_path(
            resolve_path(output_path, self.base_dir),
            fmt=fmt,
            options=opts,
        )
        return {
            "exported": True,
            "output_path": str(written_path),
            "format": fmt,
            "sha256": sha256,
            "summary": summary.model_dump(mode="json"),
        }


__all__ = ["ReishiMcpService"]
