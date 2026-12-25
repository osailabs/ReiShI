"""Layer 0 decision-ready research context builder (`get_research_context`).

Implements the schema in `docs/MCP_SPEC.md` Section 2 with honest empty/bootstrap
semantics and token-budget trimming.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psutil
import sqlalchemy as sa

from reishi.common.config import ReishiConfig
from reishi.common.enums import RunStatus, Verdict
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.recursion import (
    detect_cpt_checkpoint_gains,
    load_active_harness_guidance,
)
from reishi.orchestrator.surrogate import compute_thread_saturation
from reishi.orchestrator.sweep_runner import SweepCoordinator
from reishi.storage.database import DatabaseManager
from reishi.storage.harness_store import ZoneBHarnessStore
from reishi.storage.incident_repo import IncidentRepository
from reishi.storage.models import (
    ApprovalRequest,
    BudgetPolicy,
    CapabilityThreshold,
    ClusterNode,
    EnvFingerprint,
    Experiment,
    ExternalReferenceModel,
    FrontierAnchor,
    IdeaInbox,
    Incident,
    MetaEfficiencySnapshot,
    MultiplierWaterfall,
    OperatorEval,
    OperatorJournal,
    ResearchThread,
    Run,
    TransferDriftCheck,
)
from reishi.storage.recursion_store import RecursionCycleStore
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_DECIDED_VERDICTS = (
    Verdict.CONFIRMED.value,
    Verdict.REFUTED.value,
    Verdict.INCONCLUSIVE.value,
    Verdict.INVALID.value,
    Verdict.SUPERSEDED.value,
)


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _rows_as_dicts(columns: list[str], rows: list[list[Any]]) -> list[dict[str, Any]]:
    return [dict(zip(columns, row, strict=True)) for row in rows]


def _escape_sql(value: str) -> str:
    return value.replace("'", "''")


def _build_headroom_attribution(telemetry: DuckDBTelemetryReader) -> dict[str, Any]:
    opportunities: list[str] = []

    res_q = telemetry.query_metrics_sql(
        "SELECT run_id, avg_mfu, comm_wait_frac, dataloader_stall_frac, p95_straggler_skew_ms, "
        "avg_hbm_total_gbps, avg_tflops_per_watt FROM v_run_resource_summary LIMIT 50",
        limit=50,
    )
    res_rows = _rows_as_dicts(res_q.columns, res_q.rows)
    systems_kernels: dict[str, Any] | None = None
    if res_rows:
        mfus = [v for r in res_rows if (v := _finite(r.get("avg_mfu"))) is not None]
        comm_waits = [v for r in res_rows if (v := _finite(r.get("comm_wait_frac"))) is not None]
        dl_stalls = [v for r in res_rows if (v := _finite(r.get("dataloader_stall_frac"))) is not None]
        avg_mfu = sum(mfus) / len(mfus) if mfus else None
        avg_comm = sum(comm_waits) / len(comm_waits) if comm_waits else None
        avg_dl = sum(dl_stalls) / len(dl_stalls) if dl_stalls else None
        drags: list[str] = []
        if avg_comm is not None and avg_comm > 0.05:
            drags.append(f"comm_wait {avg_comm * 100:.1f}%")
        if avg_dl is not None and avg_dl > 0.03:
            drags.append(f"dataloader_stall {avg_dl * 100:.1f}%")
        if avg_mfu is not None and avg_mfu < 0.50:
            opportunities.append(f"kernels: lift MFU from {avg_mfu * 100:.1f}%")
        systems_kernels = {
            "avg_mfu": avg_mfu,
            "avg_comm_wait_frac": avg_comm,
            "avg_dataloader_stall_frac": avg_dl,
            "top_drag": ", ".join(drags) if drags else None,
            "sampled_runs": len(res_rows),
        }

    prec_q = telemetry.query_metrics_sql(
        "SELECT numeric_format, tensor_role, min_sqnr_db, max_clip_frac, max_precision_gap_bpb "
        "FROM v_precision_health_summary LIMIT 50",
        limit=50,
    )
    prec_rows = _rows_as_dicts(prec_q.columns, prec_q.rows)
    precision_stability: dict[str, Any] | None = None
    if prec_rows:
        formats = sorted({str(r["numeric_format"]) for r in prec_rows if r.get("numeric_format")})
        outlier_roles = sorted(
            {
                str(r["tensor_role"])
                for r in prec_rows
                if (_finite(r.get("max_clip_frac")) or 0.0) > 0.01
                or ((sq := _finite(r.get("min_sqnr_db"))) is not None and sq < 20.0)
            }
        )
        max_gap = max(
            (v for r in prec_rows if (v := _finite(r.get("max_precision_gap_bpb"))) is not None),
            default=None,
        )
        if outlier_roles:
            opportunities.append(f"precision: inspect outlier roles {', '.join(outlier_roles[:3])}")
        precision_stability = {
            "formats_observed": formats,
            "outlier_roles": outlier_roles,
            "max_precision_gap_bpb": max_gap,
        }

    opt_q = telemetry.query_metrics_sql(
        "SELECT optimizer_name, param_group, avg_batch_to_gns, avg_grad_update_cos, "
        "max_ortho_residual_err FROM v_optimizer_efficiency_summary LIMIT 50",
        limit=50,
    )
    opt_rows = _rows_as_dicts(opt_q.columns, opt_q.rows)
    optimization: dict[str, Any] | None = None
    if opt_rows:
        b_gns = [v for r in opt_rows if (v := _finite(r.get("avg_batch_to_gns"))) is not None]
        mean_b_gns = sum(b_gns) / len(b_gns) if b_gns else None
        low_cos_groups = [
            str(r["param_group"])
            for r in opt_rows
            if (c := _finite(r.get("avg_grad_update_cos"))) is not None and c < 0.2
        ]
        if mean_b_gns is not None and mean_b_gns < 0.5:
            opportunities.append(f"optimization: batch/GNS={mean_b_gns:.2f}, headroom to scale batch")
        optimization = {
            "optimizers": sorted({str(r["optimizer_name"]) for r in opt_rows if r.get("optimizer_name")}),
            "batch_to_gns": mean_b_gns,
            "low_alignment_groups": low_cos_groups,
        }

    ws_q = telemetry.query_metrics_sql(
        "SELECT run_id, step, mean_esd_alpha, mean_effective_rank, train_val_gap_bpb "
        "FROM v_weight_grokking_signals ORDER BY step DESC LIMIT 50",
        limit=50,
    )
    ws_rows = _rows_as_dicts(ws_q.columns, ws_q.rows)
    weight_space: dict[str, Any] | None = None
    if ws_rows:
        alphas = [v for r in ws_rows if (v := _finite(r.get("mean_esd_alpha"))) is not None]
        ranks = [v for r in ws_rows if (v := _finite(r.get("mean_effective_rank"))) is not None]
        gaps = [v for r in ws_rows if (v := _finite(r.get("train_val_gap_bpb"))) is not None]
        weight_space = {
            "mean_esd_alpha": sum(alphas) / len(alphas) if alphas else None,
            "mean_effective_rank": sum(ranks) / len(ranks) if ranks else None,
            "latest_train_val_gap_bpb": gaps[0] if gaps else None,
            "samples": len(ws_rows),
        }

    corpus_q = telemetry.query_metrics_sql(
        "SELECT domain, realized_token_share, epoch_num, val_loss_slope "
        "FROM corpus_windows ORDER BY step_end DESC LIMIT 100",
        limit=100,
    )
    corpus_rows = _rows_as_dicts(corpus_q.columns, corpus_q.rows)
    data_headroom: dict[str, Any] | None = None
    if corpus_rows:
        steep = sorted(
            [r for r in corpus_rows if _finite(r.get("val_loss_slope")) is not None],
            key=lambda r: float(r["val_loss_slope"]),
        )
        steepest_domains = list(dict.fromkeys(str(r["domain"]) for r in steep[:3]))
        saturating_domains = list(
            dict.fromkeys(
                f"{r['domain']} (epoch {float(r['epoch_num']):.2f})"
                for r in corpus_rows
                if (_finite(r.get("epoch_num")) or 0.0) >= 2.0
            )
        )
        if steepest_domains:
            opportunities.append(f"data: consider upweighting {steepest_domains[0]}")
        data_headroom = {
            "steepest_domains": steepest_domains,
            "saturating_domains": saturating_domains,
        }

    nll_q = telemetry.query_metrics_sql(
        "SELECT run_id, step, train_bpb, val_bpb_overall, pred_entropy, calibration_gap, "
        "decision_tok_nll, boilerplate_tok_nll, icl_context_slope, logit_z_loss "
        "FROM v_nll_information_profile ORDER BY step DESC LIMIT 25",
        limit=25,
    )
    nll_rows = _rows_as_dicts(nll_q.columns, nll_q.rows)
    architecture_attention: dict[str, Any] | None = None
    if nll_rows:
        latest = nll_rows[0]
        architecture_attention = {
            "pred_entropy": _finite(latest.get("pred_entropy")),
            "calibration_gap": _finite(latest.get("calibration_gap")),
            "decision_tok_nll": _finite(latest.get("decision_tok_nll")),
            "boilerplate_tok_nll": _finite(latest.get("boilerplate_tok_nll")),
            "icl_context_slope": _finite(latest.get("icl_context_slope")),
            "logit_z_loss": _finite(latest.get("logit_z_loss")),
        }

    return {
        "systems_kernels": systems_kernels,
        "precision_stability": precision_stability,
        "optimization": optimization,
        "weight_space": weight_space,
        "data": data_headroom,
        "architecture_attention": architecture_attention,
        "ranked_opportunities": opportunities,
    }


def _trim_to_token_budget(payload: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    budget_chars = max(256, max_tokens * 4)

    def _encoded_len() -> int:
        return len(json.dumps(payload, default=str, separators=(",", ":")))

    if _encoded_len() <= budget_chars:
        return payload

    trim_plan: list[tuple[list[str], int]] = [
        (["idea_inbox"], 3),
        (["recent_verdicts"], 3),
        (["momentum_and_continuity", "recent_journal_notes"], 3),
        (["active_incidents_and_matches"], 3),
        (["active_sweeps"], 2),
        (["north_star_frontier", "external_equivalents"], 2),
        (["headroom_attribution", "ranked_opportunities"], 2),
        (["integrity_guard", "active_custom_rules"], 5),
        (["integrity_guard", "top_unresolved_findings"], 3),
        (["integrity_guard", "operator_reliability"], 3),
        (["pending_approvals", "items"], 3),
        (["thread_saturation", "saturated_threads"], 3),
        (["momentum_and_continuity", "active_threads"], 3),
        (["active_runs"], 3),
        (["idea_inbox"], 0),
        (["recent_verdicts"], 0),
        (["momentum_and_continuity", "recent_journal_notes"], 0),
        (["active_incidents_and_matches"], 0),
        (["active_sweeps"], 0),
        (["north_star_frontier", "external_equivalents"], 0),
        (["momentum_and_continuity", "saturation_warnings"], 0),
        (["headroom_attribution", "ranked_opportunities"], 0),
        (["integrity_guard", "operator_reliability"], 0),
        (["integrity_guard", "active_custom_rules"], 0),
        (["integrity_guard", "top_unresolved_findings"], 0),
        (["pending_approvals", "items"], 0),
        (["thread_saturation", "saturated_threads"], 0),
    ]

    trimmed = False
    for path, keep in trim_plan:
        if _encoded_len() <= budget_chars:
            break
        target: Any = payload
        for key in path[:-1]:
            if isinstance(target, dict):
                target = target.get(key)
            else:
                target = None
                break
        if isinstance(target, dict) and isinstance(target.get(path[-1]), list):
            current = target[path[-1]]
            if len(current) > keep:
                target[path[-1]] = current[:keep]
                trimmed = True

    if trimmed:
        payload["context_truncated"] = True
    return payload


def build_research_context(
    cfg: ReishiConfig,
    read_db: DatabaseManager,
    telemetry: DuckDBTelemetryReader,
    *,
    eval_suite_id: str | None = None,
    max_tokens: int | None = None,
    disk_probe_path: Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble the Layer 0 decision-ready JSON research snapshot."""
    now = datetime.now(UTC)
    eff_max_tokens = max_tokens if max_tokens is not None else cfg.mcp.default_context_max_tokens
    incident_repo = IncidentRepository(read_db)

    with read_db.session() as session:
        completed_runs = list(
            session.execute(
                sa.select(Run).where(Run.status == RunStatus.COMPLETED.value)
            ).scalars()
        )
        bootstrap_mode = len(completed_runs) < cfg.scaling.bootstrap_min_historical_runs

        # North star frontier
        anchor_stmt = sa.select(FrontierAnchor).where(FrontierAnchor.is_active.is_(True))
        if eval_suite_id:
            anchor_stmt = anchor_stmt.where(FrontierAnchor.eval_suite_id == eval_suite_id)
        active_anchor = session.execute(
            anchor_stmt.order_by(FrontierAnchor.promoted_at.desc())
        ).scalars().first()

        latest_wf = session.execute(
            sa.select(MultiplierWaterfall).order_by(MultiplierWaterfall.generation_seq.desc())
        ).scalars().first()

        frontier_run: Run | None = None
        if active_anchor is not None:
            frontier_run = session.get(Run, active_anchor.promoted_from_run_id)
        if frontier_run is None and completed_runs:
            pareto = [r for r in completed_runs if r.is_pareto_frontier and r.final_uncheatable_bpb is not None]
            pool = pareto or [r for r in completed_runs if r.final_uncheatable_bpb is not None]
            if pool:
                frontier_run = min(pool, key=lambda r: float(r.final_uncheatable_bpb or math.inf))

        ext_stmt = sa.select(ExternalReferenceModel)
        if eval_suite_id:
            ext_stmt = ext_stmt.where(ExternalReferenceModel.eval_suite_id == eval_suite_id)
        ext_rows = list(session.execute(ext_stmt).scalars())
        external_equivalents: list[dict[str, Any]] = []
        ref_flops = frontier_run.direct_flops if frontier_run and frontier_run.direct_flops > 0 else None
        for ext in ext_rows:
            rel_flops = (
                float(ext.estimated_pretraining_flops) / ref_flops
                if ref_flops is not None and ref_flops > 0
                else None
            )
            external_equivalents.append(
                {
                    "model_id": ext.model_id,
                    "model": ext.display_name,
                    "organization": ext.organization,
                    "bpb": float(ext.bpb),
                    "estimated_pretraining_flops": float(ext.estimated_pretraining_flops),
                    "tokens_provenance": ext.tokens_provenance,
                    "relative_flops": rel_flops,
                }
            )

        north_star_frontier: dict[str, Any] = {
            "version_tag": active_anchor.version_tag if active_anchor else None,
            "run_id": frontier_run.run_id if frontier_run else None,
            "bpb": frontier_run.final_uncheatable_bpb if frontier_run else None,
            "direct_flops": frontier_run.direct_flops if frontier_run else None,
            "all_in_flops": frontier_run.all_in_flops if frontier_run else None,
            "wallclock_gpu_hours": frontier_run.wallclock_gpu_hours if frontier_run else None,
            "cumulative_m_flop_vs_day1": float(latest_wf.cumulative_m_flop) if latest_wf else None,
            "cumulative_m_wallclock_vs_day1": (
                float(latest_wf.cumulative_m_wallclock) if latest_wf else None
            ),
            "external_equivalents": external_equivalents,
        }

        # Monorepo thresholds (live on monorepo_eval suite, so fall back to all log_ppl thresholds
        # when eval_suite_id refers to the uncheatable frontier suite)
        ct_base = sa.select(CapabilityThreshold).where(CapabilityThreshold.metric_name == "log_ppl")
        thresholds: list[CapabilityThreshold] = []
        if eval_suite_id:
            thresholds = list(
                session.execute(
                    ct_base.where(CapabilityThreshold.eval_suite_id == eval_suite_id).order_by(
                        CapabilityThreshold.threshold_value.desc()
                    )
                ).scalars()
            )
        if not thresholds:
            thresholds = list(
                session.execute(
                    ct_base.order_by(CapabilityThreshold.threshold_value.desc())
                ).scalars()
            )

        # RSI velocity
        latest_meta = session.execute(
            sa.select(MetaEfficiencySnapshot).order_by(MetaEfficiencySnapshot.generated_at.desc())
        ).scalars().first()
        latest_op_eval = session.execute(
            sa.select(OperatorEval).order_by(OperatorEval.evaluated_at.desc())
        ).scalars().first()
        latest_drift = session.execute(
            sa.select(TransferDriftCheck).order_by(TransferDriftCheck.checked_at.desc())
        ).scalars().first()
        rsi_velocity: dict[str, Any] = {
            "rsi_log_m_flop_per_week": (
                latest_meta.rsi_log_m_flop_per_week if latest_meta else None
            ),
            "research_overhead_ratio": (
                latest_meta.research_overhead_ratio if latest_meta else None
            ),
            "operator_hit_rate": latest_op_eval.frontier_hit_rate if latest_op_eval else None,
            "transfer_drift_ok": (not latest_drift.drift_detected) if latest_drift else None,
        }

        # Active runs
        active_run_rows = list(
            session.execute(
                sa.select(Run)
                .where(Run.status.in_([RunStatus.RUNNING.value, RunStatus.PREFLIGHT.value]))
                .order_by(Run.started_at.desc(), Run.created_at.desc())
            ).scalars()
        )
        exp_map = {
            e.experiment_id: e
            for e in session.execute(sa.select(Experiment)).scalars()
        }

        # Cluster & budget
        nodes = list(session.execute(sa.select(ClusterNode)).scalars())
        total_gpus = sum(n.total_gpus for n in nodes)
        free_gpus = sum(n.free_gpus for n in nodes)
        node_disks = [float(n.free_disk_gb) for n in nodes if n.free_disk_gb is not None]
        probe_target = disk_probe_path if disk_probe_path is not None else Path.cwd()
        host_disk_free_gb: float | None = None
        try:
            host_disk_free_gb = psutil.disk_usage(str(probe_target)).free / (1024.0**3)
        except OSError:
            host_disk_free_gb = None
        if node_disks:
            min_node_free_disk_gb: float | None = min(node_disks)
        else:
            min_node_free_disk_gb = host_disk_free_gb

        active_policy = session.execute(
            sa.select(BudgetPolicy).where(BudgetPolicy.is_active.is_(True))
        ).scalars().first()
        max_daily = (
            float(active_policy.max_daily_gpu_hours)
            if active_policy
            else float(cfg.budget.max_daily_gpu_hours)
        )
        max_weekly = (
            float(active_policy.max_weekly_gpu_hours)
            if active_policy
            else float(cfg.budget.max_weekly_gpu_hours)
        )
        day_cutoff = now - timedelta(days=1)
        week_cutoff = now - timedelta(days=7)
        all_runs = list(session.execute(sa.select(Run)).scalars())
        daily_used = sum(
            float(r.wallclock_gpu_hours or 0.0)
            for r in all_runs
            if (r.started_at or r.created_at) >= day_cutoff
        )
        weekly_used = sum(
            float(r.wallclock_gpu_hours or 0.0)
            for r in all_runs
            if (r.started_at or r.created_at) >= week_cutoff
        )
        calibrated_fp_count = int(
            session.execute(
                sa.select(sa.func.count())
                .select_from(EnvFingerprint)
                .where(EnvFingerprint.is_calibrated.is_(True))
            ).scalar_one()
        )
        cluster_and_budget: dict[str, Any] = {
            "total_gpus": total_gpus,
            "free_gpus": free_gpus,
            "min_node_free_disk_gb": round(min_node_free_disk_gb, 2)
            if min_node_free_disk_gb is not None
            else None,
            "host_cpu_count": psutil.cpu_count(logical=True),
            "host_cpu_util_pct": psutil.cpu_percent(interval=None),
            "daily_gpu_hours_used": round(daily_used, 3),
            "daily_gpu_hours_remaining": round(max(0.0, max_daily - daily_used), 3),
            "weekly_gpu_hours_used": round(weekly_used, 3),
            "weekly_gpu_hours_remaining": round(max(0.0, max_weekly - weekly_used), 3),
            "env_fingerprint_calibrated": calibrated_fp_count > 0,
            "autonomous_mode": cfg.profile.autonomous_mode,
        }

        # Idea inbox
        inbox_rows = list(
            session.execute(
                sa.select(IdeaInbox)
                .where(IdeaInbox.status == "queued")
                .order_by(IdeaInbox.priority.desc(), IdeaInbox.created_at.asc())
                .limit(20)
            ).scalars()
        )
        idea_inbox = [
            {
                "idea_id": i.idea_id,
                "source": i.source,
                "axis": i.axis,
                "title": i.title,
                "priority": i.priority,
            }
            for i in inbox_rows
        ]

        # Momentum & continuity
        threads = list(
            session.execute(
                sa.select(ResearchThread)
                .where(ResearchThread.status.in_(["active", "saturated"]))
                .order_by(ResearchThread.priority_rank.asc())
            ).scalars()
        )
        active_threads = [
            {
                "thread_id": t.thread_id,
                "title": t.title,
                "axis": t.axis,
                "status": t.status,
                "marginal_gain_per_gpu_hr": t.marginal_gain_per_gpu_hr,
                "saturation_score": t.saturation_score,
            }
            for t in threads
            if t.status == "active"
        ]
        saturation_warnings = [
            f"{t.axis} thread '{t.title}': saturation_score={t.saturation_score:.2f} — consider pivoting"
            if t.saturation_score is not None
            else f"{t.axis} thread '{t.title}' marked saturated — consider pivoting"
            for t in threads
            if t.status == "saturated" or (t.saturation_score is not None and t.saturation_score >= 0.7)
        ]
        journal_rows = list(
            session.execute(
                sa.select(OperatorJournal)
                .order_by(OperatorJournal.created_at.desc())
                .limit(10)
            ).scalars()
        )
        recent_journal_notes = [
            {
                "at": j.created_at.isoformat(),
                "action": j.action_type,
                "agent_role": j.agent_role,
                "summary": j.summary,
                "pending_followups": j.pending_followups,
            }
            for j in journal_rows
        ]

        # Recent verdicts
        decided_exps = list(
            session.execute(
                sa.select(Experiment)
                .where(Experiment.verdict.in_(_DECIDED_VERDICTS))
                .order_by(Experiment.decided_at.desc(), Experiment.created_at.desc())
                .limit(10)
            ).scalars()
        )
        best_run_by_exp: dict[str, Run] = {}
        for r in all_runs:
            prev = best_run_by_exp.get(r.experiment_id)
            if prev is None or (r.m_flop or -1.0) > (prev.m_flop or -1.0):
                best_run_by_exp[r.experiment_id] = r
        recent_verdicts = []
        for e in decided_exps:
            br = best_run_by_exp.get(e.experiment_id)
            recent_verdicts.append(
                {
                    "experiment_id": e.experiment_id,
                    "short_code": e.short_code,
                    "verdict": e.verdict,
                    "m_flop": br.m_flop if br else None,
                    "m_wallclock": br.m_wallclock if br else None,
                    "diagnosis": e.diagnosis,
                }
            )

        # Open incidents baseline
        open_incidents = list(
            session.execute(
                sa.select(Incident)
                .where(Incident.status.in_(["open", "investigating", "regressed"]))
                .order_by(Incident.last_seen_at.desc())
                .limit(10)
            ).scalars()
        )

        # Pending approval requests
        pending_count = int(
            session.execute(
                sa.select(sa.func.count())
                .select_from(ApprovalRequest)
                .where(ApprovalRequest.status == "pending")
            ).scalar_one()
        )
        pending_rows = list(
            session.execute(
                sa.select(ApprovalRequest)
                .where(ApprovalRequest.status == "pending")
                .order_by(ApprovalRequest.created_at.desc())
                .limit(5)
            ).scalars()
        )
        pending_approvals: dict[str, Any] = {
            "pending_count": pending_count,
            "items": [
                {
                    "approval_id": a.approval_id,
                    "request_kind": a.request_kind,
                    "run_id": a.run_id,
                    "experiment_id": a.experiment_id,
                    "summary": a.summary,
                    "integrity_blocked": bool((a.evidence_json or {}).get("integrity_blocked")),
                    "created_at": a.created_at.isoformat(),
                }
                for a in pending_rows
            ],
        }

    # Telemetry queries outside ORM session
    mono_q = telemetry.query_metrics_sql(
        "SELECT run_id, step, pretrain_log_ppl, eval_log_ppl, generalization_gap_log_ppl, "
        "eval_bpb FROM v_monorepo_progression ORDER BY ts DESC, step DESC LIMIT 1",
        limit=1,
    )
    monorepo_frontier: dict[str, Any] = {
        "pretrain_log_ppl": None,
        "eval_log_ppl": None,
        "eval_bpb": None,
        "generalization_gap_log_ppl": None,
        "next_capability_threshold": None,
    }
    if mono_q.rows:
        mr = dict(zip(mono_q.columns, mono_q.rows[0], strict=True))
        ev_lp = _finite(mr.get("eval_log_ppl"))
        next_thr = None
        if ev_lp is not None:
            for thr in thresholds:
                if float(thr.threshold_value) < ev_lp:
                    next_thr = {
                        "label": thr.label,
                        "target_log_ppl": float(thr.threshold_value),
                    }
        elif thresholds:
            next_thr = {
                "label": thresholds[0].label,
                "target_log_ppl": float(thresholds[0].threshold_value),
            }
        monorepo_frontier = {
            "pretrain_log_ppl": _finite(mr.get("pretrain_log_ppl")),
            "eval_log_ppl": ev_lp,
            "eval_bpb": _finite(mr.get("eval_bpb")),
            "generalization_gap_log_ppl": _finite(mr.get("generalization_gap_log_ppl")),
            "next_capability_threshold": next_thr,
        }
    elif thresholds:
        monorepo_frontier["next_capability_threshold"] = {
            "label": thresholds[0].label,
            "target_log_ppl": float(thresholds[0].threshold_value),
        }

    headroom_attribution = _build_headroom_attribution(telemetry)

    # Enrich active runs with live telemetry and match incidents
    active_runs_out: list[dict[str, Any]] = []
    matched_incidents: dict[str, dict[str, Any]] = {}
    for run in active_run_rows:
        esc = _escape_sql(run.run_id)
        step_q = telemetry.query_metrics_sql(
            f"SELECT step, tokens_seen, mfu, frontier_delta_bpb, frontier_delta_slope, "
            f"frontier_z_score, live_m_flop_est, tokens_per_sec_per_gpu "
            f"FROM step_metrics WHERE run_id = '{esc}' ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        res_q = telemetry.query_metrics_sql(
            f"SELECT gpu_sm_util_pct, mfu, cpu_util_pct, roofline_regime, straggler_skew_ms, "
            f"hardware_validity_flag FROM resource_profiles WHERE run_id = '{esc}' "
            "ORDER BY step DESC LIMIT 1",
            limit=1,
        )
        live_metrics: dict[str, float | int | bool] = {}
        latest_step: dict[str, Any] = {}
        if step_q.rows:
            latest_step = dict(zip(step_q.columns, step_q.rows[0], strict=True))
            for k in ("mfu", "frontier_z_score", "frontier_delta_bpb", "tokens_per_sec_per_gpu"):
                fv = _finite(latest_step.get(k))
                if fv is not None:
                    live_metrics[k] = fv
        latest_res: dict[str, Any] = {}
        if res_q.rows:
            latest_res = dict(zip(res_q.columns, res_q.rows[0], strict=True))
            for k in ("gpu_sm_util_pct", "mfu", "cpu_util_pct", "straggler_skew_ms"):
                fv = _finite(latest_res.get(k))
                if fv is not None:
                    live_metrics[k] = fv

        tokens_seen = _finite(latest_step.get("tokens_seen")) or float(run.realized_tokens or 0)
        progress_pct = (
            min(100.0, (tokens_seen / float(run.target_tokens)) * 100.0)
            if run.target_tokens > 0
            else 0.0
        )
        z_score = _finite(latest_step.get("frontier_z_score"))
        slope = _finite(latest_step.get("frontier_delta_slope"))
        suggested = "monitor"
        if z_score is not None and slope is not None:
            if progress_pct / 100.0 >= run.grace_period_pct and z_score > 2.0 and slope >= 0.0:
                suggested = "consider_prune"
            elif z_score < -2.0:
                suggested = "continue_or_extend"
            else:
                suggested = "continue"

        res_parts: list[str] = []
        if (mfu_v := _finite(latest_res.get("mfu") or latest_step.get("mfu"))) is not None:
            res_parts.append(f"{mfu_v * 100:.1f}% MFU")
        if latest_res.get("roofline_regime"):
            res_parts.append(str(latest_res["roofline_regime"]))
        if latest_res.get("straggler_skew_ms") is not None:
            res_parts.append(f"skew={float(latest_res['straggler_skew_ms']):.1f}ms")

        exp = exp_map.get(run.experiment_id)
        active_runs_out.append(
            {
                "run_id": run.run_id,
                "experiment": exp.short_code if exp else run.experiment_id,
                "tier": run.tier,
                "status": run.status,
                "schedule_phase": run.schedule_phase,
                "progress_pct": round(progress_pct, 2),
                "frontier_delta_bpb": _finite(latest_step.get("frontier_delta_bpb")),
                "frontier_delta_slope": slope,
                "frontier_z_score": z_score,
                "live_m_flop_est": _finite(latest_step.get("live_m_flop_est")),
                "hardware_validity_flag": str(
                    latest_res.get("hardware_validity_flag") or run.hardware_validity_flag
                ),
                "resource_summary": ", ".join(res_parts) if res_parts else None,
                "suggested_action": suggested,
            }
        )

        if live_metrics:
            for match in incident_repo.match_live_telemetry_symptoms(
                live_metrics, hardware_sku=run.hardware_sku, limit=3
            ):
                matched_incidents[match.short_code] = {
                    "incident_id": match.incident_id,
                    "short_code": match.short_code,
                    "status": match.status,
                    "matched_on": f"{run.run_id} ({', '.join(match.matched_by)})",
                    "resolution_hint": match.resolution_summary,
                }

    active_incidents_and_matches = list(matched_incidents.values())
    for inc in open_incidents:
        if inc.short_code not in matched_incidents:
            active_incidents_and_matches.append(
                {
                    "incident_id": inc.incident_id,
                    "short_code": inc.short_code,
                    "status": inc.status,
                    "matched_on": f"open incident ({inc.category})",
                    "resolution_hint": inc.resolution_summary,
                }
            )

    active_sweeps: list[dict[str, Any]] = []
    try:
        sweep_coord = SweepCoordinator(cfg, read_db, base_dir=base_dir)
        for sw in sweep_coord.list_sweeps(status="active")[:5]:
            active_sweeps.append(
                {
                    "sweep_id": sw.sweep_id,
                    "experiment_id": sw.experiment_id,
                    "title": sw.title,
                    "status": sw.status,
                    "n_arms": len(sw.arms),
                    "best_arm_id": sw.best_arm_id,
                    "best_loss": sw.best_loss,
                }
            )
    except Exception:
        active_sweeps = []

    integrity_guard: dict[str, Any] | None = None
    try:
        auditor = IntegrityAuditor(
            read_db,
            telemetry_reader=telemetry,
            cfg=cfg,
            base_dir=base_dir,
        )
        try:
            report = auditor.audit_archive(
                include_info=False,
                persist_alerts=False,
                learn=False,
                log_events=False,
                limit_findings=10,
            )
            evidence = {
                rid: summary.telemetry_evidence for rid, summary in report.run_summaries.items()
                if summary.telemetry_evidence is not None
            }
            integrity_guard = {
                "telemetry": {
                    "runs_with_eval_conflicts": sum(ev.has_eval_conflicts for ev in evidence.values()),
                    "runs_missing_eval_totals": sum(bool(ev.eval_missing_totals) for ev in evidence.values()),
                    "runs_without_evals": sum(not ev.rows_by_table["eval_results"] for ev in evidence.values()),
                    "inspect_with": "get_run_evidence",
                    "conflict_run_ids": [rid for rid, ev in evidence.items() if ev.has_eval_conflicts][:5],
                },
                "overall_trust_score": report.overall_trust_score,
                "critical_count": report.critical_count,
                "warning_count": report.warning_count,
                "strict_verdict_gate": bool(cfg.rsi.strict_integrity_verdict_gate),
                "active_custom_rules": [
                    {
                        "rule_id": r.rule_id,
                        "target": r.target,
                        "field_name": r.field_name,
                        "operator": r.operator,
                        "threshold_value": r.threshold_value,
                        "severity": r.severity,
                        "when_axis": r.when_axis,
                    }
                    for r in report.learned_model.custom_rules
                    if r.enabled
                ][:12],
                "top_unresolved_findings": [
                    {
                        "finding_id": f.finding_id,
                        "rule_id": f.rule_id,
                        "severity": f.severity,
                        "entity_type": f.entity_type,
                        "entity_id": f.entity_id,
                        "short_code": f.short_code,
                        "title": f.title,
                    }
                    for f in report.findings[:5]
                ],
                "operator_reliability": [
                    {
                        "actor": op.actor,
                        "mean_trust_score": op.mean_trust_score,
                        "critical_findings": op.critical_findings,
                        "warning_findings": op.warning_findings,
                    }
                    for op in report.operator_reliability[:5]
                ],
            }
        finally:
            auditor.close()
    except Exception as exc:
        integrity_guard = {"trust_status": "unavailable", "error_type": type(exc).__name__}

    thread_saturation: dict[str, Any] | None = None
    try:
        sat_report = compute_thread_saturation(read_db)
        thread_saturation = {
            "exploration_ratio": round(sat_report.exploration_ratio, 4),
            "axis_entropy_bits": round(sat_report.axis_entropy_bits, 4),
            "saturated_threads": [
                {
                    "thread_id": st.thread_id,
                    "title": st.title,
                    "axis": st.axis,
                    "saturation_score": round(st.saturation_score, 4),
                    "consecutive_zero_gain_runs": st.consecutive_zero_gain_runs,
                    "reason": st.reason,
                }
                for st in sat_report.saturated_threads
                if st.should_pivot
            ],
            "recommended_pivot_axes": list(sat_report.recommended_pivot_axes),
        }
    except Exception:
        thread_saturation = None

    active_harness: dict[str, Any] | None = None
    try:
        h_store = ZoneBHarnessStore(cfg, base_dir=base_dir)
        guidance = load_active_harness_guidance(
            h_store, max_memory_bullets=6, max_guardrail_bullets=5
        )
        r_store = RecursionCycleStore(cfg, base_dir=base_dir)
        latest_cycles = r_store.list_recent(limit=1)
        cpt_gains = detect_cpt_checkpoint_gains(read_db, telemetry)
        active_harness = {
            "version_id": guidance.version_id,
            "digest": guidance.digest[:16],
            "scope": guidance.scope,
            "distilled_memory": guidance.distilled_memory,
            "guardrails": guidance.guardrails,
            "cpt_lineage_gains": [
                {
                    "base_checkpoint_id": g.base_checkpoint_id,
                    "winning_run_id": g.winning_run_id,
                    "baseline_run_id": g.baseline_run_id,
                    "stage_m_flop": g.stage_m_flop,
                    "best_bpb": g.best_bpb,
                }
                for g in cpt_gains[:3]
            ],
            "latest_recursion_cycle": (
                {
                    "cycle_id": latest_cycles[0].cycle_id,
                    "completed_at": latest_cycles[0].completed_at,
                    "harness_transition": (
                        f"{latest_cycles[0].harness_version_before}->"
                        f"{latest_cycles[0].harness_version_after}"
                    ),
                    "ideas_synthesized": latest_cycles[0].ideas_synthesized,
                    "runs_skeptic_audited": latest_cycles[0].runs_skeptic_audited,
                }
                if latest_cycles
                else None
            ),
        }
    except Exception:
        active_harness = None

    payload: dict[str, Any] = {
        "as_of": now.isoformat(),
        "bootstrap_mode": bootstrap_mode,
        "north_star_frontier": north_star_frontier,
        "monorepo_frontier": monorepo_frontier,
        "headroom_attribution": headroom_attribution,
        "rsi_velocity": rsi_velocity,
        "active_runs": active_runs_out,
        "active_sweeps": active_sweeps,
        "cluster_and_budget": cluster_and_budget,
        "store_lifecycle": telemetry.get_lifecycle_stats(),
        "idea_inbox": idea_inbox,
        "momentum_and_continuity": {
            "active_threads": active_threads,
            "saturation_warnings": saturation_warnings,
            "recent_journal_notes": recent_journal_notes,
        },
        "recent_verdicts": recent_verdicts,
        "active_incidents_and_matches": active_incidents_and_matches,
        "integrity_guard": integrity_guard,
        "pending_approvals": pending_approvals,
        "thread_saturation": thread_saturation,
        "active_harness": active_harness,
    }
    return _trim_to_token_budget(payload, eff_max_tokens)


__all__ = ["build_research_context"]
