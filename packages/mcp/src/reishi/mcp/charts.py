"""Headless, thread-safe server-side chart renderer for ReiShI MCP visual parity.

Uses ``matplotlib.figure.Figure`` and ``FigureCanvasAgg`` directly with zero
``pyplot`` global state so rendering is safe across threads, headless servers,
and Linux/macOS/Windows.
"""

from __future__ import annotations

import base64
import io
import math
import struct
from typing import Any, Literal

import numpy as np
import sqlalchemy as sa
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.flops import PowerLawFrontier
from reishi.storage.database import DatabaseManager
from reishi.storage.models import (
    CapabilityThreshold,
    ExternalReferenceModel,
    FrontierAnchor,
    MultiplierWaterfall,
    Run,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader

ChartView = Literal[
    "bpb_vs_flops",
    "monorepo_log_ppl",
    "multiplier_waterfall",
    "resource_timeline",
]
FrontierXAxis = Literal["direct_flops", "all_in_flops", "wallclock"]

# High-contrast dark theme matching the ReiShI research dashboard
_BG_DARK = "#0d1117"
_AX_BG = "#161b22"
_GRID_COLOR = "#30363d"
_BORDER_COLOR = "#484f58"
_TEXT_PRIMARY = "#e6edf3"
_TEXT_MUTED = "#8b949e"
_PALETTE = [
    "#58a6ff",  # cyan/blue
    "#3fb950",  # green
    "#d29922",  # amber
    "#bc8cff",  # purple
    "#f85149",  # coral/red
    "#39c5cf",  # teal
    "#f778ba",  # pink
    "#ffa657",  # orange
]
_FRONTIER_COLOR = "#3fb950"
_EXT_PUB_COLOR = "#ffa657"
_EXT_EST_COLOR = "#d29922"
_CROSSHAIR_COLOR = "#58a6ff"


class ChartRenderResult(BaseModel):
    """Rendered chart PNG plus structured plotted coordinates and fit metadata."""

    model_config = ConfigDict(extra="forbid")

    view: ChartView
    mime_type: Literal["image/png"] = "image/png"
    png_base64: str
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    empty: bool
    title: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    series: list[dict[str, Any]] = Field(default_factory=list)

    def png_bytes(self) -> bytes:
        """Decode and return the raw PNG bytes."""
        return base64.b64decode(self.png_base64)


def _escape_sql(value: str) -> str:
    return value.replace("'", "''")


def _png_dimensions(raw_png: bytes) -> tuple[int, int]:
    """Read exact pixel (width, height) from a PNG IHDR chunk."""
    if len(raw_png) >= 24 and raw_png[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", raw_png[16:24])
        return int(width), int(height)
    return (1, 1)


def _new_figure(figsize: tuple[float, float], dpi: int) -> tuple[Figure, FigureCanvasAgg]:
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=_BG_DARK)
    canvas = FigureCanvasAgg(fig)
    return fig, canvas


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(_AX_BG)
    ax.grid(True, which="both", color=_GRID_COLOR, linewidth=0.6, alpha=0.75, linestyle="--")
    ax.tick_params(colors=_TEXT_MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(_BORDER_COLOR)
        spine.set_linewidth(0.9)
    ax.title.set_color(_TEXT_PRIMARY)
    ax.xaxis.label.set_color(_TEXT_PRIMARY)
    ax.yaxis.label.set_color(_TEXT_PRIMARY)


def _finalize_chart(
    *,
    fig: Figure,
    canvas: FigureCanvasAgg,
    view: ChartView,
    dpi: int,
    empty: bool,
    title: str,
    metadata: dict[str, Any],
    series: list[dict[str, Any]],
) -> ChartRenderResult:
    buf = io.BytesIO()
    canvas.draw()  # type: ignore[no-untyped-call]
    fig.savefig(buf, format="png", dpi=dpi, facecolor=_BG_DARK, bbox_inches="tight", pad_inches=0.2)
    raw = buf.getvalue()
    width_px, height_px = _png_dimensions(raw)
    return ChartRenderResult(
        view=view,
        mime_type="image/png",
        png_base64=base64.b64encode(raw).decode("ascii"),
        width_px=width_px,
        height_px=height_px,
        empty=empty,
        title=title,
        metadata=metadata,
        series=series,
    )


def _render_empty_result(
    view: ChartView,
    title: str,
    dpi: int,
    metadata: dict[str, Any] | None = None,
) -> ChartRenderResult:
    fig, canvas = _new_figure((9.0, 4.5), dpi)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.text(
        0.5,
        0.54,
        f"No telemetry data recorded yet for {view}",
        transform=ax.transAxes,
        color=_TEXT_PRIMARY,
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0.5,
        0.40,
        "Run an experiment or ingest archived eval/profile records to populate this view.",
        transform=ax.transAxes,
        color=_TEXT_MUTED,
        fontsize=9,
        ha="center",
        va="center",
    )
    return _finalize_chart(
        fig=fig,
        canvas=canvas,
        view=view,
        dpi=dpi,
        empty=True,
        title=title,
        metadata={**(metadata or {}), "reason": "no_data"},
        series=[],
    )


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _build_run_filter_sql(run_ids: list[str] | None, col: str = "run_id") -> str:
    if not run_ids:
        return ""
    quoted = ", ".join(f"'{_escape_sql(r)}'" for r in run_ids if r)
    return f"{col} IN ({quoted})" if quoted else ""


def _render_bpb_vs_flops(
    *,
    telemetry: DuckDBTelemetryReader,
    read_db: DatabaseManager,
    dpi: int,
    run_ids: list[str] | None,
    x_axis: FrontierXAxis,
    eval_suite_id: str | None,
    include_external_models: bool,
) -> ChartRenderResult:
    x_col = "wallclock_gpu_hours" if x_axis == "wallclock" else x_axis
    x_label = {
        "direct_flops": "Direct Pretraining FLOPs (log scale)",
        "all_in_flops": "All-In Amortized FLOPs (log scale)",
        "wallclock": "Wallclock GPU-Hours (log scale)",
    }[x_axis]
    suite_label = eval_suite_id or "all suites"
    title = f"BPB vs {x_axis} ({suite_label})"

    where_clauses = [f"{x_col} > 0", "bpb IS NOT NULL"]
    if eval_suite_id:
        where_clauses.append(f"eval_suite_id = '{_escape_sql(eval_suite_id)}'")
    run_filter = _build_run_filter_sql(run_ids)
    if run_filter:
        where_clauses.append(run_filter)

    sql = (
        f"SELECT run_id, step, eval_suite_id, {x_col} AS x_val, bpb, ci_low, ci_high "
        f"FROM v_frontier_bpb_vs_flops WHERE {' AND '.join(where_clauses)} "
        f"ORDER BY run_id, {x_col} ASC"
    )
    qres = telemetry.query_metrics_sql(sql, limit=500)
    points_by_run: dict[str, list[dict[str, float]]] = {}
    for row in qres.rows:
        rid = str(row[0])
        step_v = _to_finite_float(row[1])
        x_v = _to_finite_float(row[3])
        bpb_v = _to_finite_float(row[4])
        if x_v is None or bpb_v is None or x_v <= 0.0:
            continue
        points_by_run.setdefault(rid, []).append(
            {
                "step": step_v if step_v is not None else 0.0,
                "x": x_v,
                "bpb": bpb_v,
            }
        )

    source_kind = "v_frontier_bpb_vs_flops"
    if not points_by_run:
        sm_where = [f"{x_col} > 0", "val_bpb_overall IS NOT NULL"]
        if run_filter:
            sm_where.append(run_filter)
        sm_res = telemetry.query_metrics_sql(
            f"SELECT run_id, step, {x_col} AS x_val, val_bpb_overall "
            f"FROM step_metrics WHERE {' AND '.join(sm_where)} "
            f"ORDER BY run_id, {x_col} ASC",
            limit=500,
        )
        for row in sm_res.rows:
            rid = str(row[0])
            step_v = _to_finite_float(row[1])
            x_v = _to_finite_float(row[2])
            bpb_v = _to_finite_float(row[3])
            if x_v is None or bpb_v is None or x_v <= 0.0:
                continue
            points_by_run.setdefault(rid, []).append(
                {
                    "step": step_v if step_v is not None else 0.0,
                    "x": x_v,
                    "bpb": bpb_v,
                }
            )
        if points_by_run:
            source_kind = "step_metrics.val_bpb_overall"

    pareto_run_ids: set[str] = set()
    anchor_row: FrontierAnchor | None = None
    ext_models: list[ExternalReferenceModel] = []

    with read_db.session() as session:
        run_stmt = sa.select(Run)
        if run_ids:
            run_stmt = run_stmt.where(Run.run_id.in_(run_ids))
        db_runs = list(session.execute(run_stmt).scalars())
        for r in db_runs:
            if r.is_pareto_frontier:
                pareto_run_ids.add(r.run_id)
        if not points_by_run:
            for r in db_runs:
                x_raw = getattr(r, x_col, None)
                x_v = _to_finite_float(x_raw)
                bpb_v = _to_finite_float(r.final_uncheatable_bpb)
                if x_v is not None and x_v > 0.0 and bpb_v is not None:
                    points_by_run.setdefault(r.run_id, []).append(
                        {"step": 0.0, "x": x_v, "bpb": bpb_v}
                    )
            if points_by_run:
                source_kind = "runs.final_uncheatable_bpb"

        anchor_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
        if eval_suite_id:
            anchor_stmt = anchor_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
        anchor_stmt = anchor_stmt.where(FrontierAnchor.axis_type == x_axis)
        anchor_row = session.execute(
            anchor_stmt.order_by(FrontierAnchor.promoted_at.desc())
        ).scalars().first()
        if anchor_row is None:
            fallback_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
            if eval_suite_id:
                fallback_stmt = fallback_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
            if x_axis == "direct_flops":
                anchor_row = session.execute(
                    fallback_stmt.order_by(FrontierAnchor.promoted_at.desc())
                ).scalars().first()

        if include_external_models:
            ext_stmt = sa.select(ExternalReferenceModel)
            if eval_suite_id:
                ext_stmt = ext_stmt.where(ExternalReferenceModel.eval_suite_id == eval_suite_id)
            ext_models = list(session.execute(ext_stmt).scalars())

    if not points_by_run and anchor_row is None and not ext_models:
        return _render_empty_result(
            "bpb_vs_flops",
            title,
            dpi,
            metadata={"x_axis": x_axis, "eval_suite_id": eval_suite_id},
        )

    fig, canvas = _new_figure((9.8, 5.4), dpi)
    ax = fig.add_subplot(111)
    _style_axes(ax)

    all_x: list[float] = []
    all_bpb: list[float] = []
    series: list[dict[str, Any]] = []
    best_point: tuple[float, float, str] | None = None

    for idx, (rid, pts) in enumerate(sorted(points_by_run.items())):
        pts_sorted = sorted(pts, key=lambda p: p["x"])
        xs = [p["x"] for p in pts_sorted]
        ys = [p["bpb"] for p in pts_sorted]
        all_x.extend(xs)
        all_bpb.extend(ys)
        is_pareto = rid in pareto_run_ids
        color = _FRONTIER_COLOR if is_pareto else _PALETTE[idx % len(_PALETTE)]
        label = f"{rid} (Pareto)" if is_pareto else rid
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2.4 if is_pareto else 1.5,
            marker="o",
            markersize=5.5 if is_pareto else 4.0,
            alpha=0.95 if is_pareto else 0.80,
            label=label,
            zorder=4 if is_pareto else 3,
        )
        for p in pts_sorted:
            if best_point is None or p["bpb"] < best_point[1]:
                best_point = (p["x"], p["bpb"], rid)
        series.append(
            {
                "name": rid,
                "kind": "run",
                "is_pareto": is_pareto,
                "points": pts_sorted,
            }
        )

    ext_plotted: list[dict[str, Any]] = []
    if include_external_models and x_axis in ("direct_flops", "all_in_flops"):
        pub_xs: list[float] = []
        pub_ys: list[float] = []
        est_xs: list[float] = []
        est_ys: list[float] = []
        for ext in ext_models:
            ex = _to_finite_float(ext.estimated_pretraining_flops)
            ey = _to_finite_float(ext.bpb)
            if ex is None or ex <= 0.0 or ey is None:
                continue
            all_x.append(ex)
            all_bpb.append(ey)
            if ext.tokens_provenance == "published":
                pub_xs.append(ex)
                pub_ys.append(ey)
            else:
                est_xs.append(ex)
                est_ys.append(ey)
            ax.annotate(
                ext.display_name,
                xy=(ex, ey),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.2,
                color=_TEXT_MUTED,
            )
            ext_plotted.append(
                {
                    "model_id": ext.model_id,
                    "display_name": ext.display_name,
                    "x": ex,
                    "bpb": ey,
                    "tokens_provenance": ext.tokens_provenance,
                }
            )
        if pub_xs:
            ax.scatter(
                pub_xs,
                pub_ys,
                marker="D",
                s=52,
                color=_EXT_PUB_COLOR,
                edgecolor=_BG_DARK,
                linewidth=0.7,
                label="External (published)",
                zorder=5,
            )
        if est_xs:
            ax.scatter(
                est_xs,
                est_ys,
                marker="^",
                s=56,
                facecolors="none",
                edgecolors=_EXT_EST_COLOR,
                linewidth=1.5,
                label="External (estimated)",
                zorder=5,
            )
        if ext_plotted:
            series.append({"name": "external_reference_models", "kind": "external", "points": ext_plotted})

    frontier_fit: PowerLawFrontier | None = None
    anchor_meta: dict[str, Any] | None = None
    if anchor_row is not None:
        params = anchor_row.curve_fit_params or {}
        e_val = _to_finite_float(_first_present(params, "irreducible_e", "e", "E"))
        a_val = _to_finite_float(_first_present(params, "scale_a", "a", "A"))
        alpha_val = _to_finite_float(params.get("alpha"))
        if e_val is not None and e_val >= 0.0 and a_val is not None and a_val > 0.0 and alpha_val is not None and alpha_val > 0.0:
            frontier_fit = PowerLawFrontier(irreducible_e=e_val, scale_a=a_val, alpha=alpha_val)
            x_min = min(all_x) * 0.7 if all_x else 1e16
            x_max = max(all_x) * 1.4 if all_x else 1e21
            grid_x = np.geomspace(x_min, x_max, 120)
            grid_y = [frontier_fit.predict_bpb(float(xv)) for xv in grid_x]
            ax.plot(
                grid_x,
                grid_y,
                color=_FRONTIER_COLOR,
                linestyle="--",
                linewidth=1.8,
                alpha=0.9,
                label=f"Frontier anchor ({anchor_row.version_tag})",
                zorder=2,
            )
            anchor_meta = {
                "version_tag": anchor_row.version_tag,
                "eval_suite_id": anchor_row.eval_suite_id,
                "axis_type": anchor_row.axis_type,
                "irreducible_e": e_val,
                "scale_a": a_val,
                "alpha": alpha_val,
            }
            series.append(
                {
                    "name": anchor_row.version_tag,
                    "kind": "frontier_anchor",
                    "points": [
                        {"x": float(gx), "bpb": float(gy)}
                        for gx, gy in zip(grid_x[::10], grid_y[::10], strict=True)
                    ],
                }
            )

    crosshair_meta: dict[str, Any] = {}
    if best_point is not None:
        bx, bbpb, brid = best_point
        ax.axhline(bbpb, color=_CROSSHAIR_COLOR, linestyle=":", linewidth=1.2, alpha=0.8)
        crosshair_meta = {"best_run_id": brid, "best_x": bx, "best_bpb": bbpb}
        if frontier_fit is not None and bbpb > frontier_fit.irreducible_e:
            equiv_x = frontier_fit.invert_compute(bbpb)
            m_est = equiv_x / bx if bx > 0.0 else None
            crosshair_meta["equiv_anchor_x"] = equiv_x
            crosshair_meta["m_est_vs_anchor"] = m_est
            if m_est is not None and math.isfinite(m_est):
                ax.annotate(
                    f"Best: {bbpb:.4f} BPB | M~{m_est:.2f}x",
                    xy=(bx, bbpb),
                    xytext=(8, -14),
                    textcoords="offset points",
                    fontsize=8,
                    color=_CROSSHAIR_COLOR,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": _BG_DARK, "edgecolor": _CROSSHAIR_COLOR, "alpha": 0.85},
                )
        else:
            ax.annotate(
                f"Best: {bbpb:.4f} BPB ({brid})",
                xy=(bx, bbpb),
                xytext=(8, -14),
                textcoords="offset points",
                fontsize=8,
                color=_CROSSHAIR_COLOR,
            )

    ax.set_xscale("log")
    ax.set_xlabel(x_label, fontsize=9.5)
    ax.set_ylabel("Bits Per Byte (BPB, lower is better)", fontsize=9.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    legend = ax.legend(
        loc="best",
        fontsize=7.8,
        facecolor=_BG_DARK,
        edgecolor=_BORDER_COLOR,
        labelcolor=_TEXT_PRIMARY,
    )
    if legend is not None:
        legend.get_frame().set_alpha(0.9)

    metadata: dict[str, Any] = {
        "x_axis": x_axis,
        "eval_suite_id": eval_suite_id,
        "source": source_kind,
        "frontier_anchor": anchor_meta,
        "crosshair": crosshair_meta,
        "run_count": len(points_by_run),
        "external_model_count": len(ext_plotted),
    }
    return _finalize_chart(
        fig=fig,
        canvas=canvas,
        view="bpb_vs_flops",
        dpi=dpi,
        empty=False,
        title=title,
        metadata=metadata,
        series=series,
    )


def _render_monorepo_log_ppl(
    *,
    telemetry: DuckDBTelemetryReader,
    read_db: DatabaseManager,
    dpi: int,
    run_ids: list[str] | None,
    eval_suite_id: str | None,
) -> ChartRenderResult:
    title = "Monorepo Pretrain vs Eval Log-PPL"
    run_filter = _build_run_filter_sql(run_ids)
    where = f"WHERE {run_filter}" if run_filter else ""
    sql = (
        "SELECT run_id, step, ts, domain, pretrain_log_ppl, eval_log_ppl, generalization_gap_log_ppl "
        f"FROM v_monorepo_progression {where} ORDER BY ts ASC, step ASC"
    )
    qres = telemetry.query_metrics_sql(sql, limit=500)

    records: list[dict[str, Any]] = []
    for row in qres.rows:
        pt = _to_finite_float(row[4])
        ev = _to_finite_float(row[5])
        if pt is None or ev is None:
            continue
        records.append(
            {
                "run_id": str(row[0]),
                "step": int(row[1]) if row[1] is not None else 0,
                "ts": str(row[2]) if row[2] is not None else "",
                "domain": str(row[3]) if row[3] is not None else "overall",
                "pretrain_log_ppl": pt,
                "eval_log_ppl": ev,
                "generalization_gap_log_ppl": ev - pt,
            }
        )

    with read_db.session() as session:
        ct_stmt = sa.select(CapabilityThreshold).where(CapabilityThreshold.metric_name == "log_ppl")
        if eval_suite_id:
            ct_stmt = ct_stmt.where(CapabilityThreshold.eval_suite_id == eval_suite_id)
        thresholds = list(session.execute(ct_stmt.order_by(CapabilityThreshold.display_order)).scalars())

    if not records:
        return _render_empty_result(
            "monorepo_log_ppl",
            title,
            dpi,
            metadata={"eval_suite_id": eval_suite_id, "threshold_count": len(thresholds)},
        )

    fig, canvas = _new_figure((9.8, 5.2), dpi)
    ax = fig.add_subplot(111)
    _style_axes(ax)

    x_idx = np.arange(len(records))
    pre_vals = np.array([r["pretrain_log_ppl"] for r in records], dtype=np.float64)
    eval_vals = np.array([r["eval_log_ppl"] for r in records], dtype=np.float64)
    labels = [f"{r['run_id']}:{r['step']}" for r in records]

    ax.plot(x_idx, pre_vals, color=_PALETTE[0], linewidth=2.0, marker="o", markersize=4.5, label="Pretrain log-PPL")
    ax.plot(x_idx, eval_vals, color=_PALETTE[2], linewidth=2.0, marker="s", markersize=4.5, label="Held-out eval log-PPL")
    ax.fill_between(
        x_idx,
        pre_vals,
        eval_vals,
        color=_PALETTE[2],
        alpha=0.14,
        label="Generalization gap",
    )

    threshold_meta: list[dict[str, Any]] = []
    for idx, thr in enumerate(thresholds):
        t_val = float(thr.threshold_value)
        t_color = _PALETTE[(idx + 1) % len(_PALETTE)]
        ax.axhline(t_val, color=t_color, linestyle="--", linewidth=1.2, alpha=0.8)
        ax.text(
            0.99,
            t_val,
            f" {thr.label} ({t_val:.3f}) ",
            color=t_color,
            fontsize=7.6,
            va="bottom",
            ha="right",
            transform=ax.get_yaxis_transform(),
            bbox={"boxstyle": "round,pad=0.15", "facecolor": _BG_DARK, "edgecolor": "none", "alpha": 0.8},
        )
        threshold_meta.append({"label": thr.label, "threshold_value": t_val})

    step_stride = max(1, len(labels) // 8)
    ax.set_xticks(x_idx[::step_stride])
    ax.set_xticklabels(labels[::step_stride], rotation=20, ha="right", fontsize=7.5)
    ax.set_xlabel("Chronological checkpoint (run:step)", fontsize=9.5)
    ax.set_ylabel("Log-Perplexity (nats/token, lower is better)", fontsize=9.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(
        loc="best",
        fontsize=8.0,
        facecolor=_BG_DARK,
        edgecolor=_BORDER_COLOR,
        labelcolor=_TEXT_PRIMARY,
    )

    latest = records[-1]
    return _finalize_chart(
        fig=fig,
        canvas=canvas,
        view="monorepo_log_ppl",
        dpi=dpi,
        empty=False,
        title=title,
        metadata={
            "point_count": len(records),
            "latest_generalization_gap": latest["generalization_gap_log_ppl"],
            "thresholds": threshold_meta,
        },
        series=[
            {
                "name": "pretrain_vs_eval",
                "kind": "monorepo_log_ppl",
                "points": records,
            }
        ],
    )


def _render_multiplier_waterfall(
    *,
    read_db: DatabaseManager,
    dpi: int,
) -> ChartRenderResult:
    title = "Compounded Compute Multiplier Waterfall"
    with read_db.session() as session:
        rows = list(
            session.execute(
                sa.select(MultiplierWaterfall).order_by(MultiplierWaterfall.generation_seq.asc())
            ).scalars()
        )

    if not rows:
        return _render_empty_result("multiplier_waterfall", title, dpi)

    fig, canvas = _new_figure((10.0, 5.4), dpi)
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212, sharex=ax1)
    _style_axes(ax1)
    _style_axes(ax2)

    xs = np.arange(len(rows))
    labels = [f"G{r.generation_seq}: {r.axis}\n{r.label[:18]}" for r in rows]
    inc_flop = [float(r.incremental_m_flop) for r in rows]
    inc_wall = [float(r.incremental_m_wallclock) for r in rows]
    cum_flop = [float(r.cumulative_m_flop) for r in rows]
    cum_wall = [float(r.cumulative_m_wallclock) for r in rows]

    bar_w = 0.36
    ax1.bar(xs - bar_w / 2, inc_flop, width=bar_w, color=_PALETTE[0], label="Incremental M_FLOP", alpha=0.9)
    ax1.bar(xs + bar_w / 2, inc_wall, width=bar_w, color=_PALETTE[1], label="Incremental M_wallclock", alpha=0.9)
    ax1.axhline(1.0, color=_TEXT_MUTED, linestyle="--", linewidth=0.9)
    ax1.set_ylabel("Incremental (x)", fontsize=9)
    ax1.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=7.8, facecolor=_BG_DARK, edgecolor=_BORDER_COLOR, labelcolor=_TEXT_PRIMARY)

    ax2.step(xs, cum_flop, where="mid", color=_PALETTE[0], linewidth=2.2, label="Cumulative M_FLOP")
    ax2.scatter(xs, cum_flop, color=_PALETTE[0], s=32, zorder=4)
    ax2.step(xs, cum_wall, where="mid", color=_PALETTE[1], linewidth=2.2, label="Cumulative M_wallclock")
    ax2.scatter(xs, cum_wall, color=_PALETTE[1], s=32, zorder=4)
    ax2.set_ylabel("Cumulative (x)", fontsize=9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.legend(loc="upper left", fontsize=7.8, facecolor=_BG_DARK, edgecolor=_BORDER_COLOR, labelcolor=_TEXT_PRIMARY)

    points = [
        {
            "generation_seq": r.generation_seq,
            "axis": r.axis,
            "label": r.label,
            "promoted_run_id": r.promoted_run_id,
            "incremental_m_flop": float(r.incremental_m_flop),
            "incremental_m_wallclock": float(r.incremental_m_wallclock),
            "cumulative_m_flop": float(r.cumulative_m_flop),
            "cumulative_m_wallclock": float(r.cumulative_m_wallclock),
            "stacking_efficiency": float(r.stacking_efficiency) if r.stacking_efficiency is not None else None,
        }
        for r in rows
    ]
    return _finalize_chart(
        fig=fig,
        canvas=canvas,
        view="multiplier_waterfall",
        dpi=dpi,
        empty=False,
        title=title,
        metadata={
            "generation_count": len(rows),
            "latest_cumulative_m_flop": cum_flop[-1],
            "latest_cumulative_m_wallclock": cum_wall[-1],
        },
        series=[{"name": "multiplier_waterfall", "kind": "waterfall", "points": points}],
    )


def _render_resource_timeline(
    *,
    telemetry: DuckDBTelemetryReader,
    dpi: int,
    run_ids: list[str] | None,
) -> ChartRenderResult:
    title = "Resource Profile Timeline"
    run_filter = _build_run_filter_sql(run_ids)
    where = f"WHERE {run_filter}" if run_filter else ""
    sql = (
        "SELECT run_id, step, gpu_sm_util_pct, mfu, hbm_alloc_gb, step_time_ms "
        f"FROM resource_profiles {where} ORDER BY run_id ASC, step ASC"
    )
    qres = telemetry.query_metrics_sql(sql, limit=500)

    by_run: dict[str, list[dict[str, float]]] = {}
    for row in qres.rows:
        rid = str(row[0])
        step_v = _to_finite_float(row[1])
        if step_v is None:
            continue
        sm = _to_finite_float(row[2])
        mfu_v = _to_finite_float(row[3])
        hbm = _to_finite_float(row[4])
        st_ms = _to_finite_float(row[5])
        pt: dict[str, float] = {"step": step_v}
        if sm is not None:
            pt["gpu_sm_util_pct"] = sm
        if mfu_v is not None:
            pt["mfu_pct"] = mfu_v * 100.0 if mfu_v <= 1.5 else mfu_v
        if hbm is not None:
            pt["hbm_alloc_gb"] = hbm
        if st_ms is not None:
            pt["step_time_ms"] = st_ms
        by_run.setdefault(rid, []).append(pt)

    if not by_run:
        return _render_empty_result("resource_timeline", title, dpi, metadata={"run_ids": run_ids})

    fig, canvas = _new_figure((10.2, 6.2), dpi)
    fig.suptitle(title, color=_TEXT_PRIMARY, fontsize=12, fontweight="bold", y=0.98)
    panels = [
        ("gpu_sm_util_pct", "GPU SM Util (%)"),
        ("mfu_pct", "MFU (%)"),
        ("hbm_alloc_gb", "HBM Allocated (GB)"),
        ("step_time_ms", "Step Time (ms)"),
    ]
    series: list[dict[str, Any]] = []
    for p_idx, (metric_key, ylabel) in enumerate(panels):
        ax = fig.add_subplot(2, 2, p_idx + 1)
        _style_axes(ax)
        for r_idx, (rid, pts) in enumerate(sorted(by_run.items())):
            filtered = [(p["step"], p[metric_key]) for p in pts if metric_key in p]
            if not filtered:
                continue
            xs = [v[0] for v in filtered]
            ys = [v[1] for v in filtered]
            ax.plot(
                xs,
                ys,
                color=_PALETTE[r_idx % len(_PALETTE)],
                linewidth=1.7,
                marker="o",
                markersize=3.2,
                label=rid,
            )
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xlabel("Step", fontsize=8.5)
        if p_idx == 0:
            ax.legend(
                loc="best",
                fontsize=7.2,
                facecolor=_BG_DARK,
                edgecolor=_BORDER_COLOR,
                labelcolor=_TEXT_PRIMARY,
            )

    for rid, pts in sorted(by_run.items()):
        series.append({"name": rid, "kind": "resource_timeline", "points": pts})

    fig.subplots_adjust(hspace=0.35, wspace=0.25)
    return _finalize_chart(
        fig=fig,
        canvas=canvas,
        view="resource_timeline",
        dpi=dpi,
        empty=False,
        title=title,
        metadata={"run_count": len(by_run), "total_samples": len(qres.rows)},
        series=series,
    )


def render_frontier_chart(
    view: ChartView,
    *,
    telemetry: DuckDBTelemetryReader,
    read_db: DatabaseManager,
    dpi: int = 160,
    run_ids: list[str] | None = None,
    x_axis: FrontierXAxis = "direct_flops",
    eval_suite_id: str | None = None,
    include_external_models: bool = True,
) -> ChartRenderResult:
    """Render one of the 4 centerpiece ReiShI visual views to a dark-theme PNG."""
    if view == "bpb_vs_flops":
        return _render_bpb_vs_flops(
            telemetry=telemetry,
            read_db=read_db,
            dpi=dpi,
            run_ids=run_ids,
            x_axis=x_axis,
            eval_suite_id=eval_suite_id,
            include_external_models=include_external_models,
        )
    if view == "monorepo_log_ppl":
        return _render_monorepo_log_ppl(
            telemetry=telemetry,
            read_db=read_db,
            dpi=dpi,
            run_ids=run_ids,
            eval_suite_id=eval_suite_id,
        )
    if view == "multiplier_waterfall":
        return _render_multiplier_waterfall(read_db=read_db, dpi=dpi)
    if view == "resource_timeline":
        return _render_resource_timeline(telemetry=telemetry, dpi=dpi, run_ids=run_ids)
    raise ValueError(f"Unsupported chart view: {view!r}")


__all__ = [
    "ChartRenderResult",
    "ChartView",
    "FrontierXAxis",
    "render_frontier_chart",
]
