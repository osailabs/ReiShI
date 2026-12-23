"""Frontier Headroom Attribution Engine across all 6 ReiShI optimization arenas."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reishi.storage.archive_repo import ArchiveRepository
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_LN2 = math.log(2.0)


class ArenaHeadroom(BaseModel):
    """Quantified optimization headroom estimate for a single research arena."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arena: str
    score: float = Field(ge=0.0, le=1.0)
    evidence: dict[str, Any] = Field(default_factory=dict)
    top_drag: str | None = None
    recommended_action: str | None = None


class HeadroomReport(BaseModel):
    """Cross-arena headroom attribution packet ranking concrete opportunities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    as_of: datetime
    arenas: dict[str, ArenaHeadroom]
    ranked_opportunities: list[str]
    data_sufficient: bool


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _esc(value: str) -> str:
    return value.replace("'", "''")


def _where_run(run_id: str | None) -> str:
    if run_id is None:
        return ""
    return f" WHERE run_id = '{_esc(run_id)}'"


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _analyze_systems_kernels(
    reader: DuckDBTelemetryReader,
    run_id: str | None,
) -> tuple[ArenaHeadroom, bool]:
    where = _where_run(run_id)
    res = reader.query_metrics_sql(
        "SELECT "
        "COUNT(*) AS n_runs, "
        "AVG(avg_mfu) AS avg_mfu, "
        "AVG(comm_wait_frac) AS comm_wait_frac, "
        "AVG(dataloader_stall_frac) AS dl_stall_frac, "
        "AVG(checkpoint_pause_frac) AS ckpt_pause_frac, "
        "AVG(avg_hbm_frag_ratio) AS avg_hbm_frag_ratio, "
        "SUM(total_compile_breaks) AS total_compile_breaks "
        f"FROM v_run_resource_summary{where}",
        limit=1,
    )
    row = res.rows[0] if res.rows else None
    n_runs = int(row[0] or 0) if row is not None else 0
    if n_runs == 0:
        return (
            ArenaHeadroom(
                arena="systems_kernels",
                score=0.0,
                evidence={"profile_runs": 0},
                top_drag=None,
                recommended_action=None,
            ),
            False,
        )

    assert row is not None
    raw_mfu = _to_float(row[1])
    avg_mfu_pct = (raw_mfu * 100.0 if raw_mfu <= 1.0 else raw_mfu) if raw_mfu is not None else None
    comm_wait = _to_float(row[2]) or 0.0
    dl_stall = _to_float(row[3]) or 0.0
    ckpt_pause = _to_float(row[4]) or 0.0
    hbm_frag = _to_float(row[5]) or 0.0
    compile_breaks = int(row[6] or 0)

    regime_sql = (
        "SELECT roofline_regime, COUNT(*) AS n "
        "FROM resource_profiles "
        + (f"WHERE run_id = '{_esc(run_id)}' AND " if run_id is not None else "WHERE ")
        + "roofline_regime IS NOT NULL "
        "GROUP BY roofline_regime ORDER BY n DESC"
    )
    regime_res = reader.query_metrics_sql(regime_sql, limit=5)
    roofline_regime = str(regime_res.rows[0][0]) if regime_res.rows else None

    drags: list[tuple[float, str, str]] = []
    if avg_mfu_pct is not None:
        mfu_gap = _clamp01((70.0 - avg_mfu_pct) / 70.0)
        if mfu_gap > 0.0:
            drags.append(
                (
                    mfu_gap,
                    "low_mfu",
                    f"Profile bottlenecks (avg_mfu_pct={avg_mfu_pct:.1f}%, regime={roofline_regime or 'unknown'}) and fuse hot kernels via T0_kernel_bench.",
                )
            )
    if comm_wait > 0.0:
        drags.append(
            (
                _clamp01(comm_wait * 2.5),
                "comm_wait",
                "Overlap collective communication with compute or tune FSDP/AllReduce bucket sizes.",
            )
        )
    if dl_stall > 0.0:
        drags.append(
            (
                _clamp01(dl_stall * 3.0),
                "dataloader_stall",
                "Increase prefetch depth / shard throughput to eliminate dataloader stalls.",
            )
        )
    if ckpt_pause > 0.05:
        drags.append(
            (
                _clamp01(ckpt_pause * 2.0),
                "checkpoint_pause",
                "Move checkpoint serialization off the critical step path (async writer).",
            )
        )
    if hbm_frag > 0.25:
        drags.append(
            (
                _clamp01(hbm_frag),
                "hbm_fragmentation",
                "Reduce allocator fragmentation via static shapes or fused activation recompute.",
            )
        )

    drags.sort(key=lambda item: item[0], reverse=True)
    score = drags[0][0] if drags else 0.0
    top_drag = drags[0][1] if drags else None
    action = drags[0][2] if drags else None

    return (
        ArenaHeadroom(
            arena="systems_kernels",
            score=score,
            evidence={
                "profile_runs": n_runs,
                "avg_mfu_pct": avg_mfu_pct,
                "comm_wait_frac": comm_wait,
                "dataloader_stall_frac": dl_stall,
                "checkpoint_pause_frac": ckpt_pause,
                "avg_hbm_frag_ratio": hbm_frag,
                "total_compile_breaks": compile_breaks,
                "roofline_regime": roofline_regime,
            },
            top_drag=top_drag,
            recommended_action=action,
        ),
        True,
    )


def _analyze_precision_stability(
    reader: DuckDBTelemetryReader,
    run_id: str | None,
) -> tuple[ArenaHeadroom, bool]:
    where = _where_run(run_id)
    res = reader.query_metrics_sql(
        "SELECT "
        "COUNT(*) AS n_groups, "
        "MIN(min_sqnr_db) AS min_sqnr_db, "
        "MAX(max_clip_frac) AS max_clip_saturation_frac, "
        "MAX(max_underflow_frac) AS max_underflow_frac, "
        "AVG(avg_update_swamping_frac) AS avg_update_swamping_frac, "
        "MAX(max_precision_gap_bpb) AS avg_precision_gap_bpb "
        f"FROM v_precision_health_summary{where}",
        limit=1,
    )
    kurt_res = reader.query_metrics_sql(
        f"SELECT MAX(outlier_kurtosis) AS max_outlier_kurtosis FROM layer_metrics{where}",
        limit=1,
    )
    fmt_res = reader.query_metrics_sql(
        f"SELECT DISTINCT numeric_format FROM v_precision_health_summary{where}",
        limit=20,
    )
    row = res.rows[0] if res.rows else None
    n_groups = int(row[0] or 0) if row is not None else 0
    max_kurt = _to_float(kurt_res.rows[0][0]) if kurt_res.rows else None
    if n_groups == 0 and max_kurt is None:
        return (
            ArenaHeadroom(
                arena="precision_stability",
                score=0.0,
                evidence={"precision_groups": 0},
                top_drag=None,
                recommended_action=None,
            ),
            False,
        )

    assert row is not None
    min_sqnr = _to_float(row[1])
    max_clip = _to_float(row[2]) or 0.0
    max_underflow = _to_float(row[3]) or 0.0
    avg_swamp = _to_float(row[4]) or 0.0
    max_gap_bpb = _to_float(row[5]) or 0.0
    formats = sorted(str(r[0]) for r in fmt_res.rows if r[0] is not None)

    drags: list[tuple[float, str, str]] = []
    if max_clip > 0.005:
        drags.append(
            (
                _clamp01(0.4 + max_clip * 10.0),
                "clip_saturation",
                "Switch affected tensors to finer block scaling (MXFP8/delayed-scaling) or clamp outlier channels.",
            )
        )
    if min_sqnr is not None and min_sqnr < 22.0:
        drags.append(
            (
                _clamp01((22.0 - min_sqnr) / 22.0 + 0.2),
                "low_sqnr",
                "Mitigate quantization noise with higher-precision master weights, stochastic rounding, or Hadamard rotation.",
            )
        )
    if max_kurt is not None and max_kurt > 10.0:
        drags.append(
            (
                _clamp01((max_kurt - 10.0) / 40.0 + 0.25),
                "outlier_kurtosis",
                "Apply QK-norm / z-loss / smooth-quant scaling to suppress activation outliers before FP8/NVFP4.",
            )
        )
    if max_gap_bpb > 0.005:
        drags.append(
            (
                _clamp01(max_gap_bpb * 25.0),
                "precision_gap_bpb",
                "Audit layers with highest precision_gap_bpb and selectively promote sensitive roles to BF16.",
            )
        )
    if avg_swamp > 0.05:
        drags.append(
            (
                _clamp01(avg_swamp * 2.0),
                "update_swamping",
                "Enable stochastic rounding or raise master weight precision to prevent small update loss.",
            )
        )

    high_prec_only = bool(formats) and all(f in {"fp32", "bf16"} for f in formats)
    if high_prec_only and not drags:
        drags.append(
            (
                0.55,
                "fp8_nvfp4_opportunity",
                "Current tensors run in BF16/FP32 with clean stability; benchmark MXFP8/FP8/NVFP4 forward+backward GEMMs.",
            )
        )

    drags.sort(key=lambda item: item[0], reverse=True)
    score = drags[0][0] if drags else 0.0
    top_drag = drags[0][1] if drags else None
    action = drags[0][2] if drags else None

    return (
        ArenaHeadroom(
            arena="precision_stability",
            score=score,
            evidence={
                "precision_groups": n_groups,
                "numeric_formats": formats,
                "min_sqnr_db": min_sqnr,
                "max_clip_saturation_frac": max_clip,
                "max_underflow_frac": max_underflow,
                "avg_update_swamping_frac": avg_swamp,
                "avg_precision_gap_bpb": max_gap_bpb,
                "max_outlier_kurtosis": max_kurt,
            },
            top_drag=top_drag,
            recommended_action=action,
        ),
        True,
    )


def _analyze_optimization(
    reader: DuckDBTelemetryReader,
    run_id: str | None,
) -> tuple[ArenaHeadroom, bool]:
    where = _where_run(run_id)
    res = reader.query_metrics_sql(
        "SELECT "
        "COUNT(*) AS n_groups, "
        "AVG(avg_batch_to_gns) AS avg_batch_to_gns_ratio, "
        "MAX(max_ortho_residual_err) AS max_ortho_residual_err, "
        "AVG(avg_grad_update_cos) AS avg_grad_update_cos_sim, "
        "AVG(avg_momentum_sign_agree) AS avg_momentum_sign_agree, "
        "AVG(avg_opt_step_ms) AS avg_opt_step_ms "
        f"FROM v_optimizer_efficiency_summary{where}",
        limit=1,
    )
    row = res.rows[0] if res.rows else None
    n_groups = int(row[0] or 0) if row is not None else 0
    if n_groups == 0:
        return (
            ArenaHeadroom(
                arena="optimization",
                score=0.0,
                evidence={"optimizer_groups": 0},
                top_drag=None,
                recommended_action=None,
            ),
            False,
        )

    assert row is not None
    batch_gns = _to_float(row[1])
    ortho_err = _to_float(row[2])
    grad_cos = _to_float(row[3])
    mom_agree = _to_float(row[4])
    opt_ms = _to_float(row[5])

    drags: list[tuple[float, str, str]] = []
    if batch_gns is not None:
        if batch_gns > 1.5:
            drags.append(
                (
                    _clamp01((batch_gns - 1.0) / 4.0),
                    "batch_above_gns",
                    "Realized batch exceeds critical batch size (GNS); reduce batch or increase LR/data diversity for higher FLOP efficiency.",
                )
            )
        elif batch_gns < 0.3:
            drags.append(
                (
                    _clamp01((0.3 - batch_gns) / 0.3 * 0.6),
                    "batch_below_gns",
                    "Batch size is far below GNS critical scale; larger batch or gradient accumulation can improve throughput without wasting FLOPs.",
                )
            )
    if ortho_err is not None and ortho_err > 1e-3:
        drags.append(
            (
                _clamp01(0.35 + math.log10(max(ortho_err, 1e-6) / 1e-3) * 0.2),
                "ortho_residual_err",
                "Increase Newton-Schulz iterations or switch orthogonalizer precision to FP32 to tighten ||G^T G - I||_F.",
            )
        )
    if grad_cos is not None and grad_cos < 0.3:
        drags.append(
            (
                _clamp01((0.3 - grad_cos) / 0.6 + 0.15),
                "low_grad_update_alignment",
                "Audit momentum beta/weight-decay schedule and test Muon/SOAP/AdEMAMix via opt_lr_sweep.",
            )
        )

    drags.sort(key=lambda item: item[0], reverse=True)
    score = drags[0][0] if drags else 0.0
    top_drag = drags[0][1] if drags else None
    action = drags[0][2] if drags else None

    return (
        ArenaHeadroom(
            arena="optimization",
            score=score,
            evidence={
                "optimizer_groups": n_groups,
                "avg_batch_to_gns_ratio": batch_gns,
                "max_ortho_residual_err": ortho_err,
                "avg_grad_update_cos_sim": grad_cos,
                "avg_momentum_sign_agree": mom_agree,
                "avg_opt_step_ms": opt_ms,
            },
            top_drag=top_drag,
            recommended_action=action,
        ),
        True,
    )


def _analyze_weight_space(
    reader: DuckDBTelemetryReader,
    run_id: str | None,
) -> tuple[ArenaHeadroom, bool]:
    where = _where_run(run_id)
    res = reader.query_metrics_sql(
        "SELECT "
        "COUNT(*) AS n_steps, "
        "AVG(mean_esd_alpha) AS mean_esd_alpha, "
        "MIN(mean_effective_rank) AS min_effective_rank, "
        "AVG(mean_low_freq_grad_ratio) AS avg_grad_low_freq_energy_ratio, "
        "AVG(mean_delta2_frob_norm) AS mean_delta2_frob_norm, "
        "AVG(train_val_gap_bpb) AS avg_train_val_gap_bpb "
        f"FROM v_weight_grokking_signals{where}",
        limit=1,
    )
    row = res.rows[0] if res.rows else None
    n_steps = int(row[0] or 0) if row is not None else 0
    if n_steps == 0:
        return (
            ArenaHeadroom(
                arena="weight_space",
                score=0.0,
                evidence={"spectrum_points": 0},
                top_drag=None,
                recommended_action=None,
            ),
            False,
        )

    assert row is not None
    esd_alpha = _to_float(row[1])
    min_eff_rank = _to_float(row[2])
    low_freq_ratio = _to_float(row[3])
    delta2_frob = _to_float(row[4])
    gap_bpb = _to_float(row[5])

    drags: list[tuple[float, str, str]] = []
    if low_freq_ratio is not None and low_freq_ratio >= 0.55:
        drags.append(
            (
                _clamp01(low_freq_ratio),
                "grokking_onset_candidate",
                "High low-frequency gradient energy indicates grokking onset; test surgical CPT steering or Grokfast-style filtering with rollback guard.",
            )
        )
    if esd_alpha is not None and (esd_alpha > 4.0 or esd_alpha < 2.0):
        deviation = (esd_alpha - 4.0) / 4.0 if esd_alpha > 4.0 else (2.0 - esd_alpha) / 2.0
        label = "undertrained_esd_alpha" if esd_alpha > 4.0 else "overcorrelated_esd_alpha"
        drags.append(
            (
                _clamp01(0.25 + deviation),
                label,
                "Tune weight decay / spectral clamping on layers deviating from heavy-tailed alpha in [2.0, 4.0].",
            )
        )
    if min_eff_rank is not None and min_eff_rank < 4.0:
        drags.append(
            (
                _clamp01((4.0 - min_eff_rank) / 4.0 * 0.8 + 0.15),
                "low_effective_rank",
                "Investigate rank collapse and apply spectral re-conditioning or orthogonalized updates.",
            )
        )
    if gap_bpb is not None and gap_bpb > 0.05:
        drags.append(
            (
                _clamp01(gap_bpb * 4.0),
                "train_val_gap_bpb",
                "Widening generalization gap; evaluate memorization-subspace pruning or regularization.",
            )
        )

    drags.sort(key=lambda item: item[0], reverse=True)
    score = drags[0][0] if drags else 0.0
    top_drag = drags[0][1] if drags else None
    action = drags[0][2] if drags else None

    return (
        ArenaHeadroom(
            arena="weight_space",
            score=score,
            evidence={
                "spectrum_points": n_steps,
                "mean_esd_alpha": esd_alpha,
                "min_effective_rank": min_eff_rank,
                "avg_grad_low_freq_energy_ratio": low_freq_ratio,
                "mean_delta2_frob_norm": delta2_frob,
                "avg_train_val_gap_bpb": gap_bpb,
            },
            top_drag=top_drag,
            recommended_action=action,
        ),
        True,
    )


def _analyze_data(
    reader: DuckDBTelemetryReader,
    run_id: str | None,
) -> tuple[ArenaHeadroom, bool]:
    where = _where_run(run_id)
    res = reader.query_metrics_sql(
        "SELECT "
        "domain, "
        "AVG(val_loss_slope) AS domain_loss_slope, "
        "MAX(epoch_num) AS repetition_epoch, "
        "AVG(realized_token_share) AS realized_share, "
        "AVG(nominal_token_share) AS nominal_share, "
        "AVG(quality_score_p50) AS quality_p50, "
        "SUM(CASE WHEN cross_doc_leakage_flag THEN 1 ELSE 0 END) AS leakage_windows "
        f"FROM corpus_windows{where} "
        "GROUP BY domain ORDER BY domain ASC",
        limit=100,
    )
    if not res.rows:
        return (
            ArenaHeadroom(
                arena="data",
                score=0.0,
                evidence={"domains": 0},
                top_drag=None,
                recommended_action=None,
            ),
            False,
        )

    domains_info: dict[str, dict[str, Any]] = {}
    slopes: list[tuple[str, float]] = []
    max_epoch = 0.0
    max_epoch_domain: str | None = None
    leakage_total = 0

    for row in res.rows:
        dom = str(row[0])
        slope = _to_float(row[1])
        epoch = _to_float(row[2]) or 0.0
        realized = _to_float(row[3])
        nominal = _to_float(row[4])
        quality = _to_float(row[5])
        leak = int(row[6] or 0)
        leakage_total += leak
        if epoch > max_epoch:
            max_epoch = epoch
            max_epoch_domain = dom
        if slope is not None:
            slopes.append((dom, slope))
        domains_info[dom] = {
            "domain_loss_slope": slope,
            "repetition_epoch": epoch,
            "realized_token_share": realized,
            "nominal_token_share": nominal,
            "quality_score_p50": quality,
            "leakage_windows": leak,
        }

    steepest_dom: str | None = None
    saturating_dom: str | None = None
    slope_spread = 0.0
    if slopes:
        slopes_sorted = sorted(slopes, key=lambda item: item[1])
        steepest_dom = slopes_sorted[0][0]
        saturating_dom = slopes_sorted[-1][0]
        slope_spread = slopes_sorted[-1][1] - slopes_sorted[0][1]

    drags: list[tuple[float, str, str]] = []
    if leakage_total > 0:
        drags.append(
            (
                0.95,
                "cross_doc_leakage",
                "Quarantine offending corpus windows and fix document boundary masking immediately.",
            )
        )
    if saturating_dom is not None and len(slopes) >= 2 and slope_spread > 0.01:
        drags.append(
            (
                _clamp01(0.35 + slope_spread * 4.0),
                f"saturating_domain:{saturating_dom}",
                f"Shift token weight from saturating domain '{saturating_dom}' toward steepest-learning domain '{steepest_dom}'.",
            )
        )
    elif saturating_dom is not None and slopes and max(s for _, s in slopes) >= -0.005:
        drags.append(
            (
                0.45,
                f"flat_loss_slope:{saturating_dom}",
                f"Refresh or upweight higher-quality data for plateauing domain '{saturating_dom}'.",
            )
        )
    if max_epoch > 2.0 and max_epoch_domain is not None:
        drags.append(
            (
                _clamp01(0.25 + (max_epoch - 2.0) * 0.2),
                f"high_repetition:{max_epoch_domain}",
                f"Domain '{max_epoch_domain}' reached epoch {max_epoch:.1f}; expand corpus diversity or lower its mixture share.",
            )
        )

    drags.sort(key=lambda item: item[0], reverse=True)
    score = drags[0][0] if drags else 0.0
    top_drag = drags[0][1] if drags else None
    action = drags[0][2] if drags else None

    return (
        ArenaHeadroom(
            arena="data",
            score=score,
            evidence={
                "domains": len(res.rows),
                "steepest_domain": steepest_dom,
                "saturating_domain": saturating_dom,
                "max_repetition_epoch": max_epoch,
                "leakage_windows": leakage_total,
                "by_domain": domains_info,
            },
            top_drag=top_drag,
            recommended_action=action,
        ),
        True,
    )


def _analyze_architecture_attention(
    reader: DuckDBTelemetryReader,
    run_id: str | None,
) -> tuple[ArenaHeadroom, bool]:
    where = _where_run(run_id)
    res = reader.query_metrics_sql(
        "SELECT "
        "COUNT(*) AS n_steps, "
        "AVG(icl_context_slope) AS avg_icl_context_slope, "
        "AVG(calibration_gap) AS avg_calibration_gap, "
        "AVG(decision_tok_nll) AS avg_decision_tok_nll, "
        "AVG(boilerplate_tok_nll) AS avg_boilerplate_tok_nll, "
        "AVG(logit_z_loss) AS avg_logit_z_loss "
        f"FROM v_nll_information_profile{where}",
        limit=1,
    )
    row = res.rows[0] if res.rows else None
    n_steps = int(row[0] or 0) if row is not None else 0
    if n_steps == 0:
        return (
            ArenaHeadroom(
                arena="architecture_attention",
                score=0.0,
                evidence={"nll_profile_steps": 0},
                top_drag=None,
                recommended_action=None,
            ),
            False,
        )

    assert row is not None
    icl_slope = _to_float(row[1])
    cal_gap = _to_float(row[2])
    dec_nll = _to_float(row[3])
    boil_nll = _to_float(row[4])
    z_loss = _to_float(row[5])
    dec_bpb = dec_nll / _LN2 if dec_nll is not None else None
    boil_bpb = boil_nll / _LN2 if boil_nll is not None else None

    drags: list[tuple[float, str, str]] = []
    if icl_slope is not None and icl_slope > -0.05:
        drags.append(
            (
                _clamp01(0.45 + (icl_slope + 0.05) * 4.0),
                "weak_icl_slope",
                "In-context learning slope is shallow; test attention redesign (full/sliding ratio, RoPE base, gating, or KV capacity).",
            )
        )
    if cal_gap is not None and abs(cal_gap) > 0.35:
        drags.append(
            (
                _clamp01(abs(cal_gap) * 0.7),
                "calibration_gap",
                "Large predictive entropy minus NLL gap; test logit z-loss, QK-norm, or output-head scaling.",
            )
        )
    if dec_bpb is not None and boil_bpb is not None and boil_bpb > 0.0:
        ratio = dec_bpb / boil_bpb
        if ratio > 3.0:
            drags.append(
                (
                    _clamp01((ratio - 2.0) / 5.0),
                    "decision_vs_boilerplate_gap",
                    "High decision-token vs boilerplate BPB ratio; prioritize reasoning capacity, looped depth, or MoE routing.",
                )
            )
    if z_loss is not None and z_loss > 0.05:
        drags.append(
            (
                _clamp01(z_loss * 5.0),
                "logit_z_loss_drift",
                "Elevated logit_z_loss signals unstable output logits; add or strengthen z-loss regularization.",
            )
        )

    drags.sort(key=lambda item: item[0], reverse=True)
    score = drags[0][0] if drags else 0.0
    top_drag = drags[0][1] if drags else None
    action = drags[0][2] if drags else None

    return (
        ArenaHeadroom(
            arena="architecture_attention",
            score=score,
            evidence={
                "nll_profile_steps": n_steps,
                "avg_icl_context_slope": icl_slope,
                "avg_calibration_gap": cal_gap,
                "avg_decision_bpb": dec_bpb,
                "avg_boilerplate_bpb": boil_bpb,
                "avg_logit_z_loss": z_loss,
            },
            top_drag=top_drag,
            recommended_action=action,
        ),
        True,
    )


def compute_headroom_attribution(
    reader: DuckDBTelemetryReader,
    archive: ArchiveRepository | None = None,
    *,
    run_id: str | None = None,
) -> HeadroomReport:
    """Compute cross-arena optimization headroom directly from DuckDB telemetry views."""
    analyzers = (
        _analyze_systems_kernels,
        _analyze_precision_stability,
        _analyze_optimization,
        _analyze_weight_space,
        _analyze_data,
        _analyze_architecture_attention,
    )

    arenas: dict[str, ArenaHeadroom] = {}
    has_data_map: dict[str, bool] = {}
    for fn in analyzers:
        headroom, has_data = fn(reader, run_id)
        arenas[headroom.arena] = headroom
        has_data_map[headroom.arena] = has_data

    data_sufficient = any(has_data_map.values())
    if not data_sufficient:
        return HeadroomReport(
            as_of=datetime.now(UTC),
            arenas=arenas,
            ranked_opportunities=[],
            data_sufficient=False,
        )

    # Optionally incorporate archive metadata into context without mutating scores arbitrarily.
    if archive is not None:
        active_threads = len(archive.list_threads(status="active"))
        for name, item in list(arenas.items()):
            updated_ev = dict(item.evidence)
            updated_ev["archive_active_threads"] = active_threads
            arenas[name] = item.model_copy(update={"evidence": updated_ev})

    ranked = sorted(
        (name for name, item in arenas.items() if has_data_map[name] and item.score > 0.0),
        key=lambda name: (-arenas[name].score, name),
    )

    return HeadroomReport(
        as_of=datetime.now(UTC),
        arenas=arenas,
        ranked_opportunities=ranked,
        data_sufficient=True,
    )


__all__ = [
    "ArenaHeadroom",
    "HeadroomReport",
    "compute_headroom_attribution",
]
