"""Comprehensive CPU-only tests for the ReiShI Layer 3 MCP server & chart renderer."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from mcp import types

from reishi.common.config import load_config
from reishi.common.enums import (
    ExperimentAxis,
    IncidentCategory,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.common.flops import ModelFlopSpec, direct_flops_per_token
from reishi.mcp import (
    ChartRenderResult,
    ReishiMcpService,
    create_mcp_server,
)
from reishi.sdk.session import TrainingTelemetrySession
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    ExternalModelUpsert,
    FrontierAnchorCreate,
    IdeaCreate,
    JournalEntryCreate,
    RunCreate,
    RunSummaryUpdate,
    WaterfallEntryCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.incident_repo import IncidentRepository, IncidentResolution, IncidentUpsert
from reishi.storage.models import (
    CapabilityThreshold,
    ClusterNode,
    ExternalLiteratureFeed,
    FrontierAnchor,
    MetaEfficiencySnapshot,
    ModelProvider,
    MultiplierWaterfall,
    ResearchThread,
    Run,
    TransferDriftCheck,
    WeightIntervention,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.telemetry_query import SqlSandboxError

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CFG_PATH = REPO_ROOT / "config" / "reishi.example.toml"

EXPECTED_TOOLS = {
    "get_research_context",
    "get_frontier_state",
    "get_run_digest",
    "check_idea_prior_art",
    "search_archive",
    "search_incidents",
    "render_frontier_chart",
    "compare_runs",
    "inspect_resource_profile",
    "inspect_inference_ptq",
    "inspect_kernel_benchmark",
    "inspect_precision_health",
    "inspect_weight_space",
    "inspect_optimizer_dynamics",
    "inspect_anomaly",
    "query_corpus",
    "evaluate_scaling_decision",
    "query_metrics_sql",
    "archive_create_experiment",
    "archive_update_experiment",
    "archive_record_verdict",
    "log_error_event",
    "upsert_incident",
    "resolve_incident",
    "record_journal_entry",
    "run_zero_cost_probe",
    "submit_experiment",
    "steer_run",
    "submit_skeptic_review",
    "query_literature_feed",
    "list_compute_connectors",
    "list_model_providers",
    "request_promotion",
}


def _make_env(tmp_path: Path) -> tuple[Any, Path, DatabaseManager]:
    cfg = load_config(EXAMPLE_CFG_PATH)
    orch_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    orch_db.create_schema()
    return cfg, tmp_path, orch_db


def _seed_populated_env(tmp_path: Path) -> dict[str, Any]:
    cfg, base_dir, orch_db = _make_env(tmp_path)
    archive = ArchiveRepository(orch_db)
    incidents = IncidentRepository(orch_db)
    now = datetime.now(UTC)

    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="uncheatable_code_v1",
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
        )
    )
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="monorepo_pretrain_v1",
            suite_kind="monorepo_pretrain",
            manifest_sha256="b" * 64,
        )
    )
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="monorepo_eval_v1",
            suite_kind="monorepo_eval",
            manifest_sha256="c" * 64,
        )
    )
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="ds_v1",
            name="Core Code + Math v1",
            tokenizer_id="tok_v1",
            tokenizer_hash="d" * 64,
            total_tokens=10_000_000_000,
            mixture_spec={"rust_repos": 0.5, "web_general": 0.5},
        )
    )
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="fp_h100_v1",
            hardware_sku="8xH100-SXM5-80GB",
            gpu_count=8,
            interconnect="nvlink4",
            container_digest="sha256:123",
            framework_version="torch-2.6",
            driver_or_runtime_version="cuda-12.6",
            dataset_snapshot_id="ds_v1",
            tokenizer_hash="d" * 64,
            eval_harness_sha="e" * 64,
            dataloader_seed=42,
            is_calibrated=True,
        )
    )

    thread = archive.create_thread(
        title="Attention scaling",
        axis=ExperimentAxis.ATTENTION,
        conjecture="Sliding window + sinks improve long-context BPB.",
    )
    with orch_db.session() as session:
        t_row = session.get(ResearchThread, thread.thread_id)
        assert t_row is not None
        t_row.saturation_score = 0.82
    exp_base, _ = archive.create_experiment(
        ExperimentCreate(
            title="Baseline transformer",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Baseline reference model.",
            minimal_diff_summary="Baseline config",
            base_git_sha="deadbeef",
            config_json={"lr": 3e-4, "layers": 12},
            thread_id=thread.thread_id,
            diff_categories=["arch.baseline"],
        )
    )
    exp_cand, _ = archive.create_experiment(
        ExperimentCreate(
            title="QK-Norm + Muon optimizer",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="QK-Norm stabilizes Muon attention logits.",
            minimal_diff_summary="Add QK-Norm and switch to Muon",
            base_git_sha="deadbeef",
            config_json={"lr": 1.5e-3, "qk_norm": True, "optimizer": "muon"},
            thread_id=thread.thread_id,
            diff_categories=["opt.muon", "arch.qk_norm"],
        )
    )
    archive.record_verdict(
        exp_base.experiment_id,
        verdict=Verdict.CONFIRMED,
        diagnosis="Strong calibrated baseline.",
    )

    base_run = archive.create_run(
        RunCreate(
            run_id="run_base_001",
            experiment_id=exp_base.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=RunTier.T3_VALIDATION,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=1_000_000_000,
            status=RunStatus.COMPLETED,
        )
    )
    archive.update_run(
        base_run.run_id,
        RunSummaryUpdate(
            realized_tokens=1_000_000_000,
            direct_flops=1e18,
            all_in_flops=1.05e18,
            wallclock_gpu_hours=4.0,
            final_uncheatable_bpb=0.60,
            m_flop=1.0,
            m_wallclock=1.0,
            is_pareto_frontier=True,
        ),
    )

    active_run = archive.create_run(
        RunCreate(
            run_id="run_active_002",
            experiment_id=exp_cand.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=2_000_000_000,
            status=RunStatus.RUNNING,
        )
    )
    archive.update_run(
        active_run.run_id,
        RunSummaryUpdate(
            realized_tokens=800_000_000,
            direct_flops=1e18,
            all_in_flops=1.1e18,
            wallclock_gpu_hours=2.0,
            final_uncheatable_bpb=0.55,
            started_at=now,
        ),
    )

    anchor = archive.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v001",
            fingerprint_hash="fp_h100_v1",
            hardware_sku="8xH100-SXM5-80GB",
            eval_suite_id="uncheatable_code_v1",
            axis_type="direct_flops",
            schedule_phase="decayed",
            promoted_from_run_id=base_run.run_id,
            contributing_run_ids=[base_run.run_id],
            curve_fit_params={"irreducible_e": 0.25, "scale_a": 12.0, "alpha": 0.084},
            interpolated_surface={"points": []},
            noise_model_params={"prior_var": 1e-4},
        )
    )
    archive.append_waterfall_entry(
        WaterfallEntryCreate(
            promoted_run_id=base_run.run_id,
            experiment_id=exp_base.experiment_id,
            axis=ExperimentAxis.ARCHITECTURE,
            label="Baseline v1",
            incremental_m_flop=1.25,
            incremental_m_wallclock=1.18,
            cumulative_m_flop=1.25,
            cumulative_m_wallclock=1.18,
            stacking_efficiency=1.0,
        )
    )
    archive.append_waterfall_entry(
        WaterfallEntryCreate(
            promoted_run_id=active_run.run_id,
            experiment_id=exp_cand.experiment_id,
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            label="Muon + QK-Norm",
            incremental_m_flop=1.40,
            incremental_m_wallclock=1.30,
            cumulative_m_flop=1.75,
            cumulative_m_wallclock=1.534,
            stacking_efficiency=1.0,
        )
    )
    archive.upsert_external_model(
        ExternalModelUpsert(
            model_id="ext_ref_1",
            eval_suite_id="uncheatable_code_v1",
            display_name="RefModel-7B",
            organization="OpenLab",
            tokens_provenance="published",
            estimated_pretraining_flops=5e18,
            bpb=0.52,
        )
    )
    archive.enqueue_idea(
        IdeaCreate(
            title="Test RoPE scaling at 32k",
            description="Check NTK-aware RoPE.",
            source="human",
            axis=ExperimentAxis.ATTENTION,
            priority=95,
        )
    )
    archive.record_journal_entry(
        JournalEntryCreate(
            session_id="sess-1",
            action_type="run_submitted",
            summary="Launched QK-Norm + Muon proxy run",
            rationale="Testing stabilization hypothesis.",
            pending_followups=["Fork cooldown if z < -2.0"],
            related_experiment_ids=[exp_cand.experiment_id],
            related_run_ids=[active_run.run_id],
        )
    )

    inc = incidents.upsert_incident(
        IncidentUpsert(
            title="High CPU + low throughput during dataloader",
            category=IncidentCategory.PERF_DEGRADATION,
            symptoms_summary="cpu_util_pct spikes above 85 while mfu drops",
            symptom_metrics_json={"cpu_util_pct": ">85", "mfu": "<0.45"},
            affected_components=["packages/data"],
            hardware_skus=["8xH100-SXM5-80GB"],
        )
    )
    incidents.resolve_incident(
        inc.incident_id,
        IncidentResolution(
            root_cause="Triton JIT lock contention",
            resolution_summary="Disable JIT cache sharing across dataloader workers.",
            fixed_in_git_sha="abc123",
            prevention_guard="test_worker_jit_isolation",
        ),
    )

    with orch_db.session() as session:
        session.add(
            CapabilityThreshold(
                eval_suite_id="monorepo_eval_v1",
                label="Single-file edit",
                metric_name="log_ppl",
                threshold_value=0.90,
                display_order=1,
            )
        )
        session.add(
            CapabilityThreshold(
                eval_suite_id="monorepo_eval_v1",
                label="Repo-wide refactor",
                metric_name="log_ppl",
                threshold_value=0.72,
                display_order=2,
            )
        )
        session.add(
            ClusterNode(
                node_id="gpu-node-0",
                connector_kind="bare_metal",
                dispatch_mode="push",
                hardware_sku="8xH100-SXM5-80GB",
                total_gpus=8,
                free_gpus=4,
                free_disk_gb=512.0,
                health_status="healthy",
            )
        )
        session.add(
            ModelProvider(
                provider_id="acp_agy",
                provider_kind="acp_agy",
                endpoint_or_command="agy",
                default_model="default",
                assigned_roles=["architect"],
                billing_mode="subscription",
                status="healthy",
            )
        )
        session.add(
            ExternalLiteratureFeed(
                source_kind="arxiv",
                external_url="https://arxiv.org/abs/2601.00001",
                title="Muon Stabilizers",
                distilled_hypotheses=["QK-Norm prevents Muon logit spikes"],
                axis_tags=["optimizer_schedule"],
                processed=False,
            )
        )
        session.add(
            MetaEfficiencySnapshot(
                window_start=now,
                window_end=now,
                rsi_log_m_flop_per_week=0.31,
                research_overhead_ratio=0.22,
            )
        )
        session.add(
            TransferDriftCheck(
                frontier_run_id=base_run.run_id,
                proxy_suite_id="uncheatable_code_v1",
                downstream_suite_id="monorepo_eval_v1",
                spearman_corr_window=0.91,
                regression_matrix_json={},
                drift_detected=False,
            )
        )
        session.add(
            WeightIntervention(
                run_id=active_run.run_id,
                step=100,
                intervention_kind="spectral_clamp_edit",
                opt_state_policy="damp_momentum",
                nudge_rel_norm=0.02,
                pre_val_bpb=0.58,
                post_0step_val_bpb=0.56,
                post_kstep_val_bpb=0.565,
                survived_opt_washout=True,
                rolled_back=False,
            )
        )

    # Write Parquet telemetry across ALL 12 tables
    parquet_root = (base_dir / cfg.analytics_db.local_parquet_root).resolve()
    pw = ParquetTelemetryWriter(parquet_root)
    pw.write_rows(
        "step_metrics",
        [
            {
                "run_id": base_run.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 1_000_000_000,
                "direct_flops": 1e18,
                "all_in_flops": 1.05e18,
                "wallclock_gpu_hours": 4.0,
                "schedule_phase": "decayed",
                "train_loss": 0.42,
                "train_bpb": 0.60,
                "val_bpb_overall": 0.60,
                "pred_entropy": 1.1,
                "calibration_gap": 0.02,
                "decision_tok_nll": 0.9,
                "boilerplate_tok_nll": 0.2,
                "icl_context_slope": -0.05,
                "logit_z_loss": 0.01,
                "lr": 3e-4,
                "grad_norm_global": 1.2,
                "mfu": 0.52,
            },
            {
                "run_id": active_run.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 800_000_000,
                "direct_flops": 1e18,
                "all_in_flops": 1.1e18,
                "wallclock_gpu_hours": 2.0,
                "schedule_phase": "decayed",
                "train_loss": 0.38,
                "train_bpb": 0.54,
                "val_bpb_overall": 0.55,
                "lr": 1.5e-3,
                "grad_norm_global": 0.9,
                "mfu": 0.38,
                "frontier_ref_bpb": 0.60,
                "frontier_delta_bpb": -0.05,
                "frontier_delta_slope": -0.01,
                "frontier_z_score": -2.5,
                "live_m_flop_est": 1.45,
                "tokens_per_sec_per_gpu": 12000.0,
            },
        ],
    )
    pw.write_rows(
        "eval_results",
        [
            {
                "run_id": base_run.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 1_000_000_000,
                "direct_flops": 1e18,
                "all_in_flops": 1.05e18,
                "wallclock_gpu_hours": 4.0,
                "schedule_phase": "decayed",
                "eval_suite_id": "uncheatable_code_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 0.60,
            },
            {
                "run_id": active_run.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 800_000_000,
                "direct_flops": 1e18,
                "all_in_flops": 1.1e18,
                "wallclock_gpu_hours": 2.0,
                "schedule_phase": "decayed",
                "eval_suite_id": "uncheatable_code_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 0.55,
            },
            {
                "run_id": base_run.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 1_000_000_000,
                "direct_flops": 1e18,
                "all_in_flops": 1.05e18,
                "wallclock_gpu_hours": 4.0,
                "schedule_phase": "decayed",
                "eval_suite_id": "monorepo_pretrain_v1",
                "domain": "overall",
                "metric_name": "log_ppl",
                "context_mode": "file",
                "value": 0.78,
                "nll_sum": 780.0,
                "byte_count": 2000,
                "token_count": 1000,
            },
            {
                "run_id": base_run.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 1_000_000_000,
                "direct_flops": 1e18,
                "all_in_flops": 1.05e18,
                "wallclock_gpu_hours": 4.0,
                "schedule_phase": "decayed",
                "eval_suite_id": "monorepo_eval_v1",
                "domain": "overall",
                "metric_name": "log_ppl",
                "context_mode": "file",
                "value": 0.84,
                "nll_sum": 840.0,
                "byte_count": 2000,
                "token_count": 1000,
            },
        ],
    )
    pw.write_row(
        "resource_profiles",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "ts": now,
            "node_id": "gpu-node-0",
            "hardware_sku": "8xH100-SXM5-80GB",
            "rank": 0,
            "gpu_sm_util_pct": 88.5,
            "tensor_core_util_pct": 72.0,
            "mfu": 0.38,
            "hbm_alloc_gb": 54.2,
            "step_time_ms": 420.0,
            "comm_wait_ms": 45.0,
            "dataloader_stall_ms": 20.0,
            "straggler_skew_ms": 8.0,
            "cpu_util_pct": 92.0,
            "roofline_regime": "compute",
        },
    )
    pw.write_row(
        "layer_metrics",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "layer_idx": 3,
            "component": "attn",
            "grad_norm": 4.2,
            "act_max": 12.5,
            "outlier_kurtosis": 9.1,
            "max_attn_logit": 28.0,
        },
    )
    pw.write_row(
        "weight_spectrum_metrics",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "layer_idx": 3,
            "component": "mlp",
            "effective_rank": 64.0,
            "esd_powerlaw_alpha": 2.7,
        },
    )
    pw.write_row(
        "optimizer_metrics",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "param_group": "trunk",
            "optimizer_name": "muon",
            "effective_lr": 1.5e-3,
            "grad_update_cos_sim": 0.65,
            "batch_to_gns_ratio": 0.42,
            "ortho_residual_err": 1e-4,
        },
    )
    pw.write_row(
        "precision_metrics",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "layer_idx": 3,
            "tensor_role": "mlp_fc1",
            "numeric_format": "fp8",
            "sqnr_db": 18.5,
            "clip_saturation_frac": 0.02,
            "precision_gap_bpb": 0.003,
        },
    )
    pw.write_row(
        "kernel_benchmarks",
        {
            "run_id": active_run.run_id,
            "ts": now,
            "kernel_name": "fused_ce",
            "backend": "triton",
            "hardware_sku": "8xH100-SXM5-80GB",
            "shape_signature": "B8_T2048_V65536",
            "fwd_latency_us": 180.0,
            "bwd_latency_us": 310.0,
            "speedup_vs_baseline": 1.8,
            "sanitizer_passed": True,
            "equiv_passed": True,
        },
    )
    pw.write_row(
        "loss_anomalies",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "ts": now,
            "anomaly_type": "grad_spike",
            "delta_loss": 0.25,
            "suspected_cause": "bad shard",
            "first_bad_tensor": "layer_3.attn",
            "batch_hash": "deadbeef01",
        },
    )
    pw.write_row(
        "corpus_windows",
        {
            "run_id": active_run.run_id,
            "dataset_snapshot_id": "ds_v1",
            "step_start": 0,
            "step_end": 100,
            "domain": "rust_repos",
            "realized_token_share": 0.52,
            "nominal_token_share": 0.50,
            "epoch_num": 2.3,
            "quality_score_p50": 0.87,
            "val_loss_slope": -0.015,
        },
    )
    pw.write_row(
        "inference_benchmarks",
        {
            "run_id": active_run.run_id,
            "step": 100,
            "ts": now,
            "hardware_sku": "8xH100-SXM5-80GB",
            "serving_engine": "vllm",
            "batch_size": 1,
            "context_len": 4096,
            "prefill_ttft_ms": 42.0,
            "decode_tpot_ms": 8.5,
            "decode_tok_per_s": 117.6,
            "ptq_format": "fp8",
            "ptq_bpb_delta": 0.002,
        },
    )
    pw.write_row(
        "cluster_goodput_windows",
        {
            "window_start": now,
            "window_end": now,
            "node_id": "gpu-node-0",
            "hardware_sku": "8xH100-SXM5-80GB",
            "useful_train_frac": 0.84,
            "effective_goodput_pct": 84.0,
        },
    )
    pw.flush()

    return {
        "cfg": cfg,
        "base_dir": base_dir,
        "orch_db": orch_db,
        "base_run_id": base_run.run_id,
        "active_run_id": active_run.run_id,
        "exp_base_id": exp_base.experiment_id,
        "exp_cand_id": exp_cand.experiment_id,
        "anchor_id": anchor.anchor_id,
        "incident_id": inc.incident_id,
    }


def _assert_valid_png(raw: bytes) -> None:
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 200


def test_mcp_server_registers_all_tools(tmp_path: Path) -> None:
    cfg, base_dir, orch_db = _make_env(tmp_path)
    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as service:
            server = create_mcp_server(cfg, base_dir=base_dir, service=service)
            tools = asyncio.run(server.list_tools())
            names = {t.name for t in tools}
            assert EXPECTED_TOOLS.issubset(names), f"Missing tools: {EXPECTED_TOOLS - names}"

            # Exercise MCPServer.call_tool returning ImageContent + TextContent
            res = asyncio.run(
                server.call_tool(
                    "get_research_context",
                    {"include_frontier_chart": True},
                )
            )
            content = res.content if hasattr(res, "content") else res
            img_blocks = [b for b in content if isinstance(b, types.ImageContent)]
            txt_blocks = [b for b in content if isinstance(b, types.TextContent)]
            assert len(img_blocks) == 1
            assert len(txt_blocks) == 1
            _assert_valid_png(base64.b64decode(img_blocks[0].data))
            parsed = json.loads(txt_blocks[0].text)
            assert parsed["bootstrap_mode"] is True
    finally:
        orch_db.dispose()


def test_empty_store_honest_bootstrap_and_empty_charts(tmp_path: Path) -> None:
    cfg, base_dir, orch_db = _make_env(tmp_path)
    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            ctx, chart = svc.get_research_context(include_frontier_chart=True)
            assert ctx["bootstrap_mode"] is True
            assert ctx["north_star_frontier"]["version_tag"] is None
            assert ctx["north_star_frontier"]["external_equivalents"] == []
            assert ctx["active_runs"] == []
            assert ctx["idea_inbox"] == []
            assert ctx["recent_verdicts"] == []
            assert ctx["active_incidents_and_matches"] == []
            assert chart is not None
            assert chart.empty is True
            assert chart.series == []
            _assert_valid_png(chart.png_bytes())

            for view in ("bpb_vs_flops", "monorepo_log_ppl", "multiplier_waterfall", "resource_timeline"):
                rendered = svc.render_frontier_chart(view=view)
                assert isinstance(rendered, ChartRenderResult)
                assert rendered.empty is True
                assert rendered.series == []
                assert rendered.width_px > 0 and rendered.height_px > 0
                _assert_valid_png(rendered.png_bytes())
    finally:
        orch_db.dispose()


def test_populated_context_charts_and_layer1_layer2_tools(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    base_run_id = env["base_run_id"]
    active_run_id = env["active_run_id"]

    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            ctx, chart = svc.get_research_context(
                eval_suite_id="uncheatable_code_v1", include_frontier_chart=True
            )
            assert ctx["bootstrap_mode"] is True  # 1 completed < 10
            assert ctx["north_star_frontier"]["version_tag"] == "frontier-v001"
            assert ctx["north_star_frontier"]["cumulative_m_flop_vs_day1"] == pytest.approx(1.75)
            assert len(ctx["north_star_frontier"]["external_equivalents"]) == 1
            assert ctx["monorepo_frontier"]["pretrain_log_ppl"] == pytest.approx(0.78)
            assert ctx["monorepo_frontier"]["eval_log_ppl"] == pytest.approx(0.84)
            assert ctx["monorepo_frontier"]["next_capability_threshold"]["label"] == "Repo-wide refactor"
            assert ctx["headroom_attribution"]["systems_kernels"]["avg_mfu"] == pytest.approx(0.38)
            assert len(ctx["active_runs"]) == 1
            assert ctx["active_runs"][0]["run_id"] == active_run_id
            assert ctx["active_runs"][0]["live_m_flop_est"] == pytest.approx(1.45)
            assert len(ctx["idea_inbox"]) == 1
            assert len(ctx["momentum_and_continuity"]["saturation_warnings"]) == 1
            assert len(ctx["momentum_and_continuity"]["recent_journal_notes"]) == 1
            assert len(ctx["recent_verdicts"]) == 1
            assert any(
                m["short_code"].startswith("INC-") for m in ctx["active_incidents_and_matches"]
            )
            assert chart is not None and chart.empty is False
            _assert_valid_png(chart.png_bytes())

            # Test max_tokens trimming produces valid smaller JSON
            tight_ctx, _ = svc.get_research_context(max_tokens=150)
            assert tight_ctx.get("context_truncated") is True

            # Test all 4 populated charts
            c1 = svc.render_frontier_chart(view="bpb_vs_flops", eval_suite_id="uncheatable_code_v1")
            assert c1.empty is False
            assert c1.metadata["crosshair"]["best_run_id"] == active_run_id
            assert c1.metadata["crosshair"]["m_est_vs_anchor"] > 1.0
            _assert_valid_png(c1.png_bytes())

            c2 = svc.render_frontier_chart(view="monorepo_log_ppl")
            assert c2.empty is False
            assert c2.metadata["point_count"] == 1
            _assert_valid_png(c2.png_bytes())

            c3 = svc.render_frontier_chart(view="multiplier_waterfall")
            assert c3.empty is False
            assert c3.metadata["generation_count"] == 2
            _assert_valid_png(c3.png_bytes())

            c4 = svc.render_frontier_chart(view="resource_timeline", run_ids=[active_run_id])
            assert c4.empty is False
            assert c4.metadata["run_count"] == 1
            _assert_valid_png(c4.png_bytes())

            # Layer 1 tools
            fstate = svc.get_frontier_state(eval_suite_id="uncheatable_code_v1")
            assert len(fstate["active_anchors"]) == 1
            assert len(fstate["multiplier_waterfall"]) == 2

            digest = svc.get_run_digest(active_run_id)
            assert digest["provenance"]["env_fingerprint_match"] is True
            assert len(digest["top_anomalies"]) == 1

            prior = svc.check_idea_prior_art(
                title="QK-Norm + Muon optimizer",
                hypothesis="QK-Norm stabilizes Muon attention logits.",
                axis="optimizer_schedule",
                diff_categories=["opt.muon", "arch.qk_norm"],
                config_diff={"lr": 1.5e-3, "qk_norm": True, "optimizer": "muon"},
            )
            assert prior["duplicate_warning"] is True

            arch_res = svc.search_archive(query="Muon", include_negative_results=True)
            assert arch_res["count"] >= 1

            inc_res = svc.search_incidents(query="Triton dataloader CPU")
            assert inc_res["count"] >= 1

            # Layer 2 tools
            cmp = svc.compare_runs(
                run_ids=[base_run_id, active_run_id],
                eval_suite_id="uncheatable_code_v1",
            )
            assert cmp["phase_fairness_ok"] is True
            assert len(cmp["aligned_points"]) == 2

            rp = svc.inspect_resource_profile(active_run_id, group_by="node")
            assert rp["summary"]["avg_mfu"] == pytest.approx(0.38)
            assert len(rp["cluster_goodput"]) == 1

            inf = svc.inspect_inference_ptq(active_run_id, serving_engine="vllm", context_len=4096)
            assert len(inf["summary"]) == 1

            kb = svc.inspect_kernel_benchmark(active_run_id, kernel_name="fused_ce")
            assert kb["count"] == 1

            ph = svc.inspect_precision_health(active_run_id, step_range=[50, 150])
            assert len(ph["summary"]) == 1

            ws = svc.inspect_weight_space(active_run_id, layers=[3])
            assert len(ws["layer_spectra"]) == 1
            assert len(ws["interventions"]) == 1

            od = svc.inspect_optimizer_dynamics(active_run_id, param_group="trunk")
            assert len(od["summary"]) == 1

            anom = svc.inspect_anomaly(active_run_id, 100)
            assert len(anom["anomalies"]) == 1
            assert len(anom["layer_state"]) == 1

            corp = svc.query_corpus(dataset_snapshot_id="ds_v1", breakdown="loss_attribution")
            assert len(corp["rows"]) == 1
            assert corp["snapshot"]["snapshot_id"] == "ds_v1"

            dec = svc.evaluate_scaling_decision(active_run_id)
            assert dec["recommendation"] == "extend_in_flight"
            assert dec["m_flop"]["point"] > 1.0

            # Layer 3 SQL sandbox
            ok_sql = svc.query_metrics_sql(
                "SELECT run_id, step, val_bpb_overall FROM step_metrics ORDER BY run_id"
            )
            assert ok_sql["row_count"] == 2
            for bad_sql in (
                "COPY step_metrics TO '/tmp/x.parquet'",
                "ATTACH '/tmp/evil.db' AS evil",
                "SELECT * FROM sealed_audit.eval_results",
                "INSTALL httpfs",
                "LOAD httpfs",
            ):
                with pytest.raises(SqlSandboxError):
                    svc.query_metrics_sql(bad_sql)
    finally:
        orch_db.dispose()


def test_write_control_tools_and_security_isolation(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    active_run_id = env["active_run_id"]
    exp_cand_id = env["exp_cand_id"]

    try:
        # Structural check: MCP service rejects privileged roles
        with pytest.raises(RolePermissionError):
            ReishiMcpService(cfg, base_dir=base_dir, read_db=orch_db)
        with pytest.raises(RolePermissionError):
            ReishiMcpService(cfg, base_dir=base_dir, write_db=orch_db)

        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            # Missing idempotency_key rejected
            with pytest.raises(ValueError, match="idempotency_key"):
                svc.record_journal_entry(
                    idempotency_key="   ",
                    session_id="s1",
                    action_type="handoff_note",
                    summary="x",
                    rationale="y",
                )

            # Experiment create idempotency + duplicate warning
            c1 = svc.archive_create_experiment(
                idempotency_key="exp-key-1",
                title="QK-Norm + Muon optimizer",
                axis="optimizer_schedule",
                hypothesis="QK-Norm stabilizes Muon attention logits.",
                minimal_diff_summary="Retry QK-Norm Muon",
                base_git_sha="deadbeef",
                config_json={"lr": 1.5e-3, "qk_norm": True, "optimizer": "muon"},
                diff_categories=["opt.muon", "arch.qk_norm"],
            )
            assert c1["duplicate_warning"] is True
            c2 = svc.archive_create_experiment(
                idempotency_key="exp-key-1",
                title="QK-Norm + Muon optimizer",
                axis="optimizer_schedule",
                hypothesis="QK-Norm stabilizes Muon attention logits.",
                minimal_diff_summary="Retry QK-Norm Muon",
                base_git_sha="deadbeef",
                config_json={"lr": 1.5e-3, "qk_norm": True, "optimizer": "muon"},
                diff_categories=["opt.muon", "arch.qk_norm"],
            )
            assert c1["experiment_id"] == c2["experiment_id"]

            upd = svc.archive_update_experiment(
                idempotency_key="upd-1",
                experiment_id=c1["experiment_id"],
                human_notes="Looks promising.",
            )
            assert upd["experiment_id"] == c1["experiment_id"]

            verd = svc.archive_record_verdict(
                idempotency_key="verd-1",
                experiment_id=c1["experiment_id"],
                verdict="inconclusive",
                diagnosis="Needs more seeds.",
            )
            assert verd["verdict"] == "inconclusive"

            # Incident CRUD
            ev = svc.log_error_event(
                idempotency_key="err-1",
                phase="training",
                error_type="RuntimeError",
                error_message="CUDA out of memory at step 42",
                run_id=active_run_id,
            )
            assert len(ev["error_fingerprint"]) == 64

            new_inc = svc.upsert_incident(
                idempotency_key="inc-1",
                title="OOM under checkpoint save",
                category="oom_memory",
                symptoms_summary="Memory spikes during async save",
            )
            res_inc = svc.resolve_incident(
                idempotency_key="inc-res-1",
                incident_id=new_inc["incident_id"],
                root_cause="Unpinned copy buffer",
                resolution_summary="Stream checkpoint save",
                fixed_in_git_sha="ff0011",
            )
            assert res_inc["status"] == "resolved"

            # Zero-cost probe matches canonical FLOPs formula
            probe = svc.run_zero_cost_probe(
                idempotency_key="probe-1",
                n_active_non_embed_params=100_000_000,
                n_layers=12,
                d_attn=768,
                effective_context_len=2048,
                tokens_seen=1_000_000,
            )
            expected_fpt = direct_flops_per_token(
                ModelFlopSpec(
                    n_active_non_embed_params=100_000_000,
                    n_layers=12,
                    d_attn=768,
                    effective_context_len=2048,
                )
            )
            assert probe["flops_per_token"] == pytest.approx(expected_fpt)
            assert probe["gpu_launched"] is False

            # submit_experiment blocks Zone C paths
            blocked = svc.submit_experiment(
                idempotency_key="sub-blocked",
                experiment_id=exp_cand_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="ds_v1",
                tier="T1_proxy",
                n_active_params=150_000_000,
                n_total_params=150_000_000,
                target_tokens=1_000_000,
                changed_paths=["packages/common/src/reishi/common/flops.py"],
            )
            assert blocked["accepted"] is False
            assert blocked["blocked_reason"] == "zone_c_immutable_path"

            # submit_experiment queues valid Zone A run
            queued = svc.submit_experiment(
                idempotency_key="sub-ok-1",
                experiment_id=exp_cand_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="ds_v1",
                tier="T1_proxy",
                n_active_params=150_000_000,
                n_total_params=150_000_000,
                target_tokens=1_000_000,
                changed_paths=["experiments/exp_cand/train.py"],
            )
            assert queued["accepted"] is True
            assert queued["status"] == "queued"

            # steer_run writes real FileSteeringChannel command
            steered = svc.steer_run(
                idempotency_key="steer-1",
                run_id=active_run_id,
                action="extend_tokens",
                payload={"extra_tokens": 500_000_000},
            )
            channel = FileSteeringChannel(svc.control_dir, active_run_id)
            polled = channel.poll_commands()
            assert len(polled) == 1
            assert polled[0].command_id == steered["command_id"]
            assert polled[0].action == SteerActionKind.EXTEND_TOKENS

            # request_promotion blocked until Skeptic approves
            promo_blocked = svc.request_promotion(
                idempotency_key="promo-1",
                run_id=active_run_id,
                summary="Promote candidate",
            )
            assert promo_blocked["accepted"] is False
            assert promo_blocked["blocked_reason"] == "missing_skeptic_approval"

            review = svc.submit_skeptic_review(
                idempotency_key="rev-1",
                run_id=active_run_id,
                experiment_id=exp_cand_id,
                verdict="approve_promotion",
                checks_json={"no_hidden_flops": True, "no_leakage": True},
                summary="Verified clean.",
            )
            assert review["reviewer_role"] == "skeptic"

            promo_ok = svc.request_promotion(
                idempotency_key="promo-2",
                run_id=active_run_id,
                summary="Promote verified candidate",
            )
            assert promo_ok["accepted"] is True
            assert promo_ok["status"] == "pending"
            assert promo_ok["skeptic_review_id"] == review["review_id"]

            # Literature, connectors, providers
            lit = svc.query_literature_feed(axis_tag="optimizer_schedule")
            assert lit["count"] == 1
            conns = svc.list_compute_connectors()
            assert len(conns["cluster_nodes"]) == 1
            provs = svc.list_model_providers()
            assert "acp_agy" in provs["configured_providers"]
            assert len(provs["live_providers"]) == 1

            # 3-tier DB role isolation checks
            with pytest.raises(RolePermissionError), svc.read_db.sealed_session():
                pass
            with pytest.raises(RolePermissionError), svc.write_db.sealed_session():
                pass
            with pytest.raises(RolePermissionError), svc.read_db.session() as s:
                s.execute(sa.text("SELECT * FROM sealed_audit.eval_results"))
            with pytest.raises(RolePermissionError), svc.write_db.session() as s:
                s.execute(sa.text("SELECT * FROM sealed_audit.divergence_alerts"))
            with pytest.raises(RolePermissionError), svc.write_db.session() as s:
                s.add(
                    FrontierAnchor(
                        version_tag="illegal",
                        fingerprint_hash="fp_h100_v1",
                        hardware_sku="8xH100-SXM5-80GB",
                        eval_suite_id="uncheatable_code_v1",
                        axis_type="direct_flops",
                        schedule_phase="decayed",
                        promoted_from_run_id=active_run_id,
                        curve_fit_params={},
                        interpolated_surface={},
                        noise_model_params={},
                    )
                )
                s.flush()
            with pytest.raises(RolePermissionError), svc.write_db.session() as s:
                s.add(
                    MultiplierWaterfall(
                        promoted_run_id=active_run_id,
                        experiment_id=exp_cand_id,
                        axis="architecture",
                        label="illegal",
                        incremental_m_flop=2.0,
                        incremental_m_wallclock=2.0,
                        cumulative_m_flop=2.0,
                        cumulative_m_wallclock=2.0,
                    )
                )
                s.flush()
            with pytest.raises(RolePermissionError), svc.write_db.session() as s:
                run_obj = s.get(Run, active_run_id)
                assert run_obj is not None
                s.delete(run_obj)
                s.flush()
            with pytest.raises(RolePermissionError), svc.read_db.session() as s:
                s.execute(
                    sa.text(
                        "UPDATE runs SET status='cancelled' WHERE run_id = :rid"
                    ),
                    {"rid": active_run_id},
                )
    finally:
        orch_db.dispose()


def test_steering_control_dir_alignment_and_short_curve_fit_keys(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    base_run_id = env["base_run_id"]
    active_run_id = env["active_run_id"]

    try:
        # Promote a new active anchor using short curve_fit_params keys ("e", "a", "alpha")
        archive = ArchiveRepository(orch_db)
        archive.promote_frontier_anchor(
            FrontierAnchorCreate(
                version_tag="frontier-v002-short-keys",
                fingerprint_hash="fp_h100_v1",
                hardware_sku="8xH100-SXM5-80GB",
                eval_suite_id="uncheatable_code_v1",
                axis_type="direct_flops",
                schedule_phase="decayed",
                promoted_from_run_id=base_run_id,
                contributing_run_ids=[base_run_id],
                curve_fit_params={"e": 0.25, "a": 15.0, "alpha": 0.08},
                interpolated_surface={"points": []},
                noise_model_params={"prior_var": 1e-4},
            )
        )

        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            expected_control_dir = (
                (base_dir / cfg.telemetry_sync.spool_dir).resolve().parent / "control"
            )
            assert svc.control_dir == expected_control_dir

            # steer_run command is consumed directly by TrainingTelemetrySession with default control_dir
            steered = svc.steer_run(
                idempotency_key="steer-session-compat-1",
                run_id=active_run_id,
                action="extend_tokens",
                payload={"extra_tokens": 250_000_000},
            )
            with TrainingTelemetrySession(
                cfg,
                run_id=active_run_id,
                base_dir=base_dir,
                auto_flush=False,
                probe_gpu=False,
                register_wakeup=False,
            ) as telemetry_session:
                cmds = telemetry_session.poll_steering()
            assert len(cmds) == 1
            assert cmds[0].command_id == steered["command_id"]
            assert cmds[0].action == SteerActionKind.EXTEND_TOKENS
            assert cmds[0].payload == {"extra_tokens": 250_000_000}

            # Short curve_fit_params keys render fitted anchor curve and score cleanly
            chart = svc.render_frontier_chart(
                view="bpb_vs_flops",
                eval_suite_id="uncheatable_code_v1",
            )
            assert chart.empty is False
            assert chart.metadata["frontier_anchor"] is not None
            assert chart.metadata["frontier_anchor"]["version_tag"] == "frontier-v002-short-keys"
            assert chart.metadata["frontier_anchor"]["irreducible_e"] == pytest.approx(0.25)
            assert chart.metadata["frontier_anchor"]["scale_a"] == pytest.approx(15.0)
            assert chart.metadata["frontier_anchor"]["alpha"] == pytest.approx(0.08)
            assert any(s["kind"] == "frontier_anchor" for s in chart.series)
            assert chart.metadata["crosshair"]["m_est_vs_anchor"] > 0.0
            _assert_valid_png(chart.png_bytes())

            decision = svc.evaluate_scaling_decision(active_run_id)
            assert decision["m_flop"]["point"] is not None
            assert decision["m_flop"]["point"] > 1.0
    finally:
        orch_db.dispose()
