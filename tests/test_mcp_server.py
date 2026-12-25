"""Comprehensive CPU-only tests for the ReiShI Layer 3 MCP server & chart renderer."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
from mcp import types

from reishi.common.config import RemoteSshHostConfig, load_config
from reishi.common.enums import (
    ExperimentAxis,
    IncidentCategory,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.common.flops import ModelFlopSpec, direct_flops_per_token
from reishi.connectors.colab_cli import ColabCliManager
from reishi.connectors.lightning_cli import (
    _LK_END_MARKER,
    _LK_START_MARKER,
    LightningCliManager,
)
from reishi.connectors.literature_feed import ExternalLiteratureIngester
from reishi.connectors.ssh_host import RemoteSshHostManager
from reishi.mcp import (
    ChartRenderResult,
    ReishiMcpService,
    create_mcp_server,
)
from reishi.orchestrator.operator_eval import OperatorEvaluationEngine, OperatorVersionCreate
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
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.incident_repo import IncidentRepository, IncidentResolution, IncidentUpsert
from reishi.storage.mcp_traces import McpTraceLogger, read_mcp_traces
from reishi.storage.models import (
    ApprovalRequest,
    CapabilityThreshold,
    ClusterNode,
    ExternalLiteratureFeed,
    FrontierAnchor,
    MetaEfficiencySnapshot,
    ModelProvider,
    MultiplierWaterfall,
    Notebook,
    OperatorEval,
    OperatorJournal,
    ResearchThread,
    Run,
    TransferDriftCheck,
    WeightIntervention,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.telemetry_query import DuckDBTelemetryReader, SqlSandboxError

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CFG_PATH = REPO_ROOT / "config" / "reishi.example.toml"

EXPECTED_TOOLS = {
    # Original 35 tools
    "get_research_context",
    "get_frontier_state",
    "get_run_digest",
    "get_run_evidence",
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
    "auto_ingest_artifacts",
    "export_rsi_dataset",
    # Track D — 25 new agent control tools
    "enqueue_idea",
    "list_ideas",
    "update_idea_status",
    "create_research_thread",
    "list_research_threads",
    "check_thread_saturation",
    "get_headroom_attribution",
    "get_budget_and_pool_status",
    "list_runs",
    "update_run_summary",
    "register_cluster_node",
    "check_calibration_canary",
    "check_code_zone_and_preflight",
    "predict_with_surrogate",
    "plan_sweep",
    "list_sweeps",
    "advance_sweep",
    "plan_wsd_cooldown_fork",
    "run_daemon_tick",
    "run_autopilot_cycle",
    "run_skeptic_audit",
    "sync_literature_feed",
    "search_arxiv_papers",
    "fetch_arxiv_paper_details",
    "recommend_from_literature",
    "synthesize_paper_combo",
    "check_transfer_drift",
    "evaluate_operator_metrics",
    "refresh_telemetry_cache",
    # Google Colab CLI agent control — 7 tools
    "colab_auth_status",
    "colab_start_session",
    "colab_list_sessions",
    "colab_run_cell",
    "colab_ssh_exec",
    "colab_sync_files",
    "colab_stop_session",
    # Tailscale / OpenSSH remote accelerator & notebook hosts — 7 tools
    "remote_host_probe",
    "remote_host_list_sessions",
    "remote_host_start_session",
    "remote_host_run_cell",
    "remote_host_ssh_exec",
    "remote_host_sync_files",
    "remote_host_stop_session",
    # Lightning.ai Studios CLI & persistent notebook kernels — 8 tools
    "lightning_auth_status",
    "lightning_list_studios",
    "lightning_start_studio",
    "lightning_switch_machine",
    "lightning_run_cell",
    "lightning_exec",
    "lightning_sync_files",
    "lightning_stop_studio",
    # Deterministic Integrity Linter & Adaptive Learning Engine — 5 tools
    "audit_archive_integrity",
    "audit_run_integrity",
    "audit_experiment_integrity",
    "record_integrity_feedback",
    "teach_integrity_rule",
    # Closed-Loop Approvals, Graduation PRs & Push Webhooks — 4 tools
    "list_approval_requests",
    "decide_approval_request",
    "open_graduation_pr",
    "send_notification_webhook",
    # Zone-B Recursive Self-Improving Harness, Guard, Replay & Protocols — 9 tools
    "get_harness_state",
    "package_harness_evidence",
    "propose_harness_edit",
    "replay_harness_candidate",
    "promote_harness_branch",
    "rollback_harness_version",
    "graft_harness_branches",
    "freeze_campaign_protocol",
    "check_lookahead_budget",
    # Closed-Loop Recursion & Feedback Engine — 2 tools
    "get_recursion_status",
    "run_recursion_cycle",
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
            assert len(tools) == 107
            assert names == EXPECTED_TOOLS, (
                f"Missing: {EXPECTED_TOOLS - names}; Unexpected: {names - EXPECTED_TOOLS}"
            )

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
            assert "store_lifecycle" in parsed
            assert parsed["store_lifecycle"]["storage_mode"] == "local_parquet"
            assert parsed["active_sweeps"] == []

            # Exercise newly wired MCP tools over MCPServer.call_tool
            zone_res = asyncio.run(
                server.call_tool(
                    "check_code_zone_and_preflight",
                    {
                        "changed_paths": ["packages/common/src/reishi/common/flops.py"],
                        "tier": "T1_proxy",
                    },
                )
            )
            zone_blocks = zone_res.content if hasattr(zone_res, "content") else zone_res
            zone_txt = [b for b in zone_blocks if isinstance(b, types.TextContent)]
            zone_parsed = json.loads(zone_txt[0].text)
            assert zone_parsed["code_zone"] == "zone_c_blocked"
            assert zone_parsed["allowed_autonomous_edit"] is False

            cache_res = asyncio.run(
                server.call_tool("refresh_telemetry_cache", {"force": True})
            )
            cache_blocks = cache_res.content if hasattr(cache_res, "content") else cache_res
            cache_txt = [b for b in cache_blocks if isinstance(b, types.TextContent)]
            cache_parsed = json.loads(cache_txt[0].text)
            assert cache_parsed["refreshed"] is True
            assert cache_parsed["refresh_count"] >= 2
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

            # A newer objection supersedes an earlier approval for subsequent requests.
            svc.submit_skeptic_review(
                idempotency_key="rev-2",
                run_id=active_run_id,
                experiment_id=exp_cand_id,
                verdict="request_follow_up",
                checks_json={},
                summary="Repeat on a second seed.",
            )
            superseded = svc.request_promotion(
                idempotency_key="promo-3", run_id=active_run_id, summary="Recheck candidate"
            )
            assert superseded["accepted"] is False
            assert superseded["blocked_reason"] == "skeptic_objection"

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


def test_idea_inbox_threads_autopilot_and_saturation(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]

    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            # Missing idempotency_key is rejected on new mutating tools
            with pytest.raises(ValueError, match="idempotency_key"):
                svc.enqueue_idea(
                    idempotency_key="",
                    title="Missing key",
                    description="Should fail.",
                )

            # Enqueue novel high-priority idea (source="agent" maps cleanly to canonical DB source)
            enq1 = svc.enqueue_idea(
                idempotency_key="idea-enq-1",
                title="FP8 delayed scaling with Hadamard rotations",
                description="Apply Walsh-Hadamard transform before FP8 GEMMs to eliminate activation outliers.",
                axis="precision_stability",
                priority=99,
                source="agent",
                check_prior_art=True,
            )
            assert enq1["status"] == "queued"
            assert enq1["axis"] == "precision_stability"
            assert enq1["priority"] == 99
            assert enq1["prior_art_report"]["classification"] in {
                "novel",
                "closest_precedent_found",
            }
            # Idempotent replay returns identical idea_id without duplicating rows
            enq2 = svc.enqueue_idea(
                idempotency_key="idea-enq-1",
                title="FP8 delayed scaling with Hadamard rotations",
                description="Apply Walsh-Hadamard transform before FP8 GEMMs to eliminate activation outliers.",
                axis="precision_stability",
                priority=99,
            )
            assert enq2["idea_id"] == enq1["idea_id"]

            listed_prec = svc.list_ideas(status="queued", axis="precision_stability")
            assert listed_prec["count"] == 1
            assert listed_prec["ideas"][0]["idea_id"] == enq1["idea_id"]

            # Run autonomous autopilot cycle: picks highest-priority queued idea -> spawns experiment
            cycle1 = svc.run_autopilot_cycle(
                idempotency_key="autopilot-1",
                base_git_sha="a" * 40,
                session_id="mcp-test-autopilot",
            )
            assert cycle1["action_taken"] in {"queued_experiment", "refined_precedent"}
            assert cycle1["experiment_id"] is not None
            assert cycle1["proposal"]["source"] == "idea_inbox"
            assert cycle1["proposal"]["title"] == enq1["title"]
            # Idempotent replay
            cycle2 = svc.run_autopilot_cycle(idempotency_key="autopilot-1")
            assert cycle2["experiment_id"] == cycle1["experiment_id"]

            # Update another idea's status explicitly
            enq_defer = svc.enqueue_idea(
                idempotency_key="idea-enq-2",
                title="Try stochastic depth on deep layers",
                description="Drop residual branches with probability 0.05 during warmup.",
                axis="architecture",
                priority=40,
            )
            upd_idea = svc.update_idea_status(
                idempotency_key="idea-upd-1",
                idea_id=enq_defer["idea_id"],
                status="deferred",
                prior_art_report={"note": "deferred until next milestone"},
            )
            assert upd_idea["status"] == "deferred"
            assert upd_idea["processed_at"] is not None

            # Create research thread, list it, attach 3 zero-gain runs, and detect saturation
            thread = svc.create_research_thread(
                idempotency_key="thread-1",
                title="Kernel fusion micro-optimizations",
                axis="kernels",
                goal_description="Explore fused LayerNorm + SwiGLU Triton kernels.",
            )
            assert thread["axis"] == "kernels"
            assert thread["status"] == "active"
            assert thread["goal_description"] == "Explore fused LayerNorm + SwiGLU Triton kernels."
            thread_replay = svc.create_research_thread(
                idempotency_key="thread-1",
                title="Kernel fusion micro-optimizations",
                axis="kernels",
                goal_description="Explore fused LayerNorm + SwiGLU Triton kernels.",
            )
            assert thread_replay["thread_id"] == thread["thread_id"]

            threads_res = svc.list_research_threads(status="active", axis="kernels")
            assert threads_res["count"] == 1
            assert threads_res["threads"][0]["thread_id"] == thread["thread_id"]

            exp = svc.archive_create_experiment(
                idempotency_key="exp-sat-1",
                title="Fused RMSNorm kernel v1",
                axis="kernels",
                hypothesis="Fuse RMSNorm backward for higher MFU.",
                minimal_diff_summary="Triton fused RMSNorm kernel.",
                base_git_sha="deadbeef",
                config_json={"kernel": "fused_rmsnorm", "block_size": 1024},
                thread_id=thread["thread_id"],
            )
            for idx in range(3):
                sub = svc.submit_experiment(
                    idempotency_key=f"sat-sub-{idx}",
                    experiment_id=exp["experiment_id"],
                    fingerprint_hash="fp_h100_v1",
                    dataset_snapshot_id="ds_v1",
                    tier="T1_proxy",
                    n_active_params=150_000_000,
                    n_total_params=150_000_000,
                    target_tokens=500_000,
                    run_id=f"run_sat_{idx}",
                )
                assert sub["accepted"] is True
                svc.update_run_summary(
                    idempotency_key=f"sat-upd-{idx}",
                    run_id=f"run_sat_{idx}",
                    status="completed",
                    realized_tokens=500_000,
                    direct_flops=1e17,
                    all_in_flops=1.02e17,
                    wallclock_gpu_hours=1.5,
                    m_flop=1.005,
                    m_wallclock=1.002,
                )

            sat = svc.check_thread_saturation(zero_gain_threshold=1.02, streak_limit=3)
            matched = [
                t for t in sat["saturated_threads"] if t["thread_id"] == thread["thread_id"]
            ]
            assert len(matched) == 1
            assert matched[0]["consecutive_zero_gain_runs"] == 3
            assert matched[0]["should_pivot"] is True
            assert len(sat["recommended_pivot_axes"]) >= 1
    finally:
        orch_db.dispose()


def test_headroom_budget_pool_runs_canary_and_preflight(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    active_run_id = env["active_run_id"]
    exp_cand_id = env["exp_cand_id"]

    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            # Headroom attribution
            headroom = svc.get_headroom_attribution()
            assert headroom["data_sufficient"] is True
            assert "systems_kernels" in headroom["arenas"]
            assert len(headroom["ranked_opportunities"]) >= 1
            headroom_run = svc.get_headroom_attribution(run_id=active_run_id)
            assert headroom_run["data_sufficient"] is True

            # Register / upsert a cluster node and query budget + pool routing
            node_created = svc.register_cluster_node(
                idempotency_key="node-reg-1",
                node_id="colab-a100-01",
                connector_kind="colab_pull",
                dispatch_mode="pull_ephemeral",
                hardware_sku="1xA100-80GB",
                total_gpus=1,
                free_gpus=1,
                allowed_tiers=["T0_probe", "opt_lr_sweep", "T1_proxy"],
                gpu_cost_per_hour_usd=1.25,
                free_disk_gb=200.0,
            )
            assert node_created["created"] is True
            assert node_created["node_id"] == "colab-a100-01"

            node_updated = svc.register_cluster_node(
                idempotency_key="node-reg-2",
                node_id="colab-a100-01",
                connector_kind="colab_pull",
                dispatch_mode="pull_ephemeral",
                hardware_sku="1xA100-80GB",
                total_gpus=1,
                free_gpus=1,
                allowed_tiers=["T0_probe", "opt_lr_sweep", "T1_proxy"],
                gpu_cost_per_hour_usd=1.10,
                free_disk_gb=240.0,
            )
            assert node_updated["created"] is False
            assert node_updated["gpu_cost_per_hour_usd"] == pytest.approx(1.10)

            pool_status = svc.get_budget_and_pool_status(
                requested_gpu_hours=1.5,
                requested_arms=1,
                tier="T1_proxy",
                requested_gpus=1,
            )
            assert pool_status["budget"]["allowed"] is True
            assert pool_status["routing_decision"]["assigned"] is True
            # Exploratory tier prefers cheap pull_ephemeral node
            assert pool_status["routing_decision"]["node_id"] == "colab-a100-01"
            assert pool_status["cluster_summary"]["node_count"] == 2
            assert pool_status["cluster_summary"]["free_gpus"] == 5

            # list_runs and update_run_summary
            runs_before = svc.list_runs(experiment_id=exp_cand_id, status="running")
            assert runs_before["count"] == 1
            assert runs_before["runs"][0]["run_id"] == active_run_id

            upd_run = svc.update_run_summary(
                idempotency_key="run-upd-1",
                run_id=active_run_id,
                realized_tokens=1_200_000_000,
                final_uncheatable_bpb=0.54,
                final_monorepo_pretrain_log_ppl=0.75,
                final_monorepo_eval_log_ppl=0.80,
                m_flop=1.42,
                m_wallclock=1.31,
                checkpoint_uri="s3://reishi/ckpts/run_active_002.pt",
                checkpoint_sha256="f" * 64,
                hardware_validity_flag="clean",
            )
            assert upd_run["realized_tokens"] == 1_200_000_000
            assert upd_run["m_flop"] == pytest.approx(1.42)
            assert upd_run["checkpoint_uri"] == "s3://reishi/ckpts/run_active_002.pt"
            assert upd_run["is_pareto_frontier"] is False

            # Calibration canary check
            canary_ok = svc.check_calibration_canary(
                fingerprint_hash="fp_h100_v1",
                hardware_sku="8xH100-SXM5-80GB",
            )
            assert canary_ok["canary_required"] is False

            canary_drift = svc.check_calibration_canary(
                fingerprint_hash="fp_h100_v1",
                hardware_sku="8xB200-SXM6",
            )
            assert canary_drift["canary_required"] is True

            canary_unknown = svc.check_calibration_canary(fingerprint_hash="fp_unknown_999")
            assert canary_unknown["canary_required"] is True

            # Three-zone governance & preflight lane planning
            zone_a = svc.check_code_zone_and_preflight(
                changed_paths=["experiments/exp_001/model.py"],
                tier="T3_validation",
                has_kernel_changes=True,
            )
            assert zone_a["code_zone"] == "zone_a"
            assert zone_a["allowed_autonomous_edit"] is True
            assert zone_a["execution_lane_plan"]["lane"] == "promotion"
            assert zone_a["execution_lane_plan"]["require_skeptic_audit"] is True
            assert "T0_kernel_bench" in zone_a["required_preflight_checks"]

            zone_b = svc.check_code_zone_and_preflight(
                changed_paths=["packages/mcp/prompts/architect.md"],
            )
            assert zone_b["code_zone"] == "zone_b"
            assert zone_b["allowed_autonomous_edit"] is True
            assert zone_b["requires_zone_b_replay"] is True
            assert "zone_b_replay" in zone_b["required_preflight_checks"]

            zone_c = svc.check_code_zone_and_preflight(
                changed_paths=["packages/common/src/reishi/common/flops.py"],
            )
            assert zone_c["code_zone"] == "zone_c_blocked"
            assert zone_c["allowed_autonomous_edit"] is False
            assert zone_c["blocked_reason"] == "zone_c_immutable_path"
    finally:
        orch_db.dispose()


def test_surrogate_sweeps_wsd_fork_and_context_active_sweeps(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id = env["exp_cand_id"]
    active_run_id = env["active_run_id"]

    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            # Cold-start surrogate (only 1 completed run < 3)
            cold_pred = svc.predict_with_surrogate(
                axis="optimizer_schedule",
                direct_flops=1e18,
                n_active_params=150_000_000,
                config_features={"lr": 1e-3},
            )
            assert cold_pred["is_fitted"] is False
            assert cold_pred["predicted_m_flop"] is None

            # Add 3 completed runs with distinct LRs + M_FLOP so surrogate fits cleanly
            for idx, (lr_val, m_val) in enumerate([(5e-4, 1.05), (1e-3, 1.25), (2e-3, 1.15)]):
                e = svc.archive_create_experiment(
                    idempotency_key=f"surr-exp-{idx}",
                    title=f"Surrogate LR probe {idx}",
                    axis="optimizer_schedule",
                    hypothesis=f"Test lr={lr_val}.",
                    minimal_diff_summary=f"Set lr={lr_val}",
                    base_git_sha="deadbeef",
                    config_json={"lr": lr_val, "weight_decay": 0.1},
                )
                svc.submit_experiment(
                    idempotency_key=f"surr-sub-{idx}",
                    experiment_id=e["experiment_id"],
                    fingerprint_hash="fp_h100_v1",
                    dataset_snapshot_id="ds_v1",
                    tier="T1_proxy",
                    n_active_params=150_000_000,
                    n_total_params=150_000_000,
                    target_tokens=1_000_000,
                    run_id=f"run_surr_{idx}",
                )
                svc.update_run_summary(
                    idempotency_key=f"surr-upd-{idx}",
                    run_id=f"run_surr_{idx}",
                    status="completed",
                    realized_tokens=1_000_000,
                    direct_flops=1e18 * (idx + 1),
                    all_in_flops=1.05e18 * (idx + 1),
                    wallclock_gpu_hours=1.0,
                    m_flop=m_val,
                )

            warm_pred = svc.predict_with_surrogate(
                axis="optimizer_schedule",
                direct_flops=1.5e18,
                n_active_params=150_000_000,
                config_features={"lr": 1.2e-3, "weight_decay": 0.1},
                incumbent_best_m_flop=1.20,
            )
            assert warm_pred["is_fitted"] is True
            assert warm_pred["predicted_m_flop"] is not None
            assert warm_pred["predicted_m_flop"] > 0.0
            assert warm_pred["expected_improvement"] is not None

            # Plan BO/ASHA sweep
            sweep = svc.plan_sweep(
                idempotency_key="sweep-plan-1",
                experiment_id=exp_cand_id,
                dimensions=[
                    {"name": "lr", "low": 1e-4, "high": 5e-3, "log_scale": True},
                    {"name": "weight_decay", "low": 0.01, "high": 0.2, "log_scale": False},
                ],
                n_arms=3,
                min_resource=100_000.0,
                max_resource=900_000.0,
                reduction_factor=3,
                budget_cap_gpu_hours=6.0,
                title="Muon LR + WD sweep",
            )
            sweep_id = sweep["sweep_id"]
            assert sweep["status"] == "active"
            assert len(sweep["arms"]) == 3
            assert all(arm["run_id"] is not None for arm in sweep["arms"])

            # Idempotent replay
            sweep_replay = svc.plan_sweep(
                idempotency_key="sweep-plan-1",
                experiment_id=exp_cand_id,
                dimensions=[{"name": "lr", "low": 1e-4, "high": 5e-3, "log_scale": True}],
            )
            assert sweep_replay["sweep_id"] == sweep_id

            listed = svc.list_sweeps(status="active")
            assert listed["count"] == 1
            assert listed["sweeps"][0]["sweep_id"] == sweep_id

            # Verify get_research_context surfaces active_sweeps + store_lifecycle
            ctx, _ = svc.get_research_context(eval_suite_id="uncheatable_code_v1")
            assert "store_lifecycle" in ctx
            assert len(ctx["active_sweeps"]) == 1
            assert ctx["active_sweeps"][0]["sweep_id"] == sweep_id
            assert ctx["active_sweeps"][0]["n_arms"] == 3

            # Advance sweep at rung 0 -> promotes top 1/3 arm, prunes bottom 2 arms & sends PRUNE steering
            adv = svc.advance_sweep(
                idempotency_key="sweep-adv-1",
                sweep_id=sweep_id,
                observations={
                    "arm_00": [100_000.0, 0.52],
                    "arm_01": [100_000.0, 0.68],
                    "arm_02": [100_000.0, 0.74],
                },
                issue_prune_commands=True,
            )
            assert adv["decisions"]["arm_00"] == "promote"
            assert adv["decisions"]["arm_01"] == "prune"
            assert adv["decisions"]["arm_02"] == "prune"
            assert set(adv["newly_pruned_arms"]) == {"arm_01", "arm_02"}
            assert len(adv["steering_commands_sent"]) == 2
            assert adv["best_arm_id"] == "arm_00"
            assert adv["best_loss"] == pytest.approx(0.52)

            pruned_run_id = sweep["arms"][1]["run_id"]
            prune_cmds = FileSteeringChannel(svc.control_dir, pruned_run_id).poll_commands()
            assert len(prune_cmds) == 1
            assert prune_cmds[0].action == SteerActionKind.PRUNE

            # WSD cooldown fork with steering trigger
            fork = svc.plan_wsd_cooldown_fork(
                idempotency_key="wsd-fork-1",
                parent_run_id=active_run_id,
                fork_step=2500,
                checkpoint_uri="s3://reishi/ckpts/trunk_s2500.pt",
                total_trunk_tokens=1_000_000_000,
                cooldown_frac=0.12,
                decay_schedule="linear",
                trigger_steering=True,
                session_id="mcp-wsd-session",
            )
            assert fork["steering_triggered"] is True
            assert fork["cooldown_tokens"] == 120_000_000
            assert fork["command_path"] is not None
            wsd_cmds = FileSteeringChannel(svc.control_dir, active_run_id).poll_commands()
            assert any(c.action == SteerActionKind.FORK_WSD_COOLDOWN for c in wsd_cmds)
    finally:
        orch_db.dispose()


def test_daemon_tick_skeptic_literature_drift_operator_eval_and_cache(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id = env["exp_cand_id"]
    base_run_id = env["base_run_id"]

    try:
        # Register an operator version for evaluate_operator_metrics
        op_ver = OperatorEvaluationEngine(orch_db).register_operator_version(
            OperatorVersionCreate(
                label="mcp-operator-v1",
                model_provider="acp_agy",
                model_name="gemini-pro",
                prompt_hash="p" * 64,
                code_git_sha="c" * 40,
            )
        )
        # Seed an experiment & completed winning run linked to op_ver
        orch_archive = ArchiveRepository(orch_db)
        win_exp, _ = orch_archive.create_experiment(
            ExperimentCreate(
                title="SwiGLU + QK-Norm clean winner",
                axis=ExperimentAxis.ARCHITECTURE,
                hypothesis="Improves BPB with lower FLOPs.",
                minimal_diff_summary="Add QK-Norm to SwiGLU blocks",
                base_git_sha="deadbeef",
                config_json={"qk_norm": True, "swiglu": True},
                operator_version_id=op_ver.operator_version_id,
                quantitative_prediction={"m_flop": 1.30},
            )
        )
        orch_archive.create_run(
            RunCreate(
                run_id="run_clean_winner_001",
                experiment_id=win_exp.experiment_id,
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
        orch_archive.update_run(
            "run_clean_winner_001",
            RunSummaryUpdate(
                realized_tokens=1_000_000_000,
                direct_flops=1e18,
                all_in_flops=1.05e18,
                wallclock_gpu_hours=3.0,
                final_uncheatable_bpb=0.52,
                m_flop=1.35,
                m_wallclock=1.25,
                is_pareto_frontier=False,
            ),
        )

        # Use a DuckDBTelemetryReader with a non-zero TTL to verify refresh & invalidation behavior
        parquet_root = (base_dir / cfg.analytics_db.local_parquet_root).resolve()
        ttl_reader = DuckDBTelemetryReader(parquet_root=parquet_root, refresh_ttl_sec=60.0)
        try:
            with ReishiMcpService(cfg, base_dir=base_dir, telemetry=ttl_reader) as svc:
                # 1. Skeptic audit via MCP tool
                audit = svc.run_skeptic_audit(
                    idempotency_key="skeptic-1",
                    run_id="run_clean_winner_001",
                    min_sqnr_db=18.0,
                    use_llm_review=False,
                )
                assert audit["verdict"] == "approve_promotion"
                assert audit["checks_json"]["no_hidden_flops"] is True
                assert audit["checks_json"]["hardware_clean"] is True

                # 2. run_daemon_tick under MCP_OPERATOR: auto_promote_winners creates ApprovalRequest,
                #    NEVER mutates frontier_anchors or multiplier_waterfall!
                with orch_db.session() as sess:
                    anchors_before = int(
                        sess.execute(
                            sa.select(sa.func.count()).select_from(FrontierAnchor)
                        ).scalar_one()
                    )
                    wf_before = int(
                        sess.execute(
                            sa.select(sa.func.count()).select_from(MultiplierWaterfall)
                        ).scalar_one()
                    )

                tick = svc.run_daemon_tick(
                    idempotency_key="daemon-tick-1",
                    auto_promote_winners=True,
                )
                assert tick["errors"] == []
                assert tick["promoted_runs"] == []
                assert len(tick["promotion_requests_created"]) == 1

                with orch_db.session() as sess:
                    anchors_after = int(
                        sess.execute(
                            sa.select(sa.func.count()).select_from(FrontierAnchor)
                        ).scalar_one()
                    )
                    wf_after = int(
                        sess.execute(
                            sa.select(sa.func.count()).select_from(MultiplierWaterfall)
                        ).scalar_one()
                    )
                    approval = sess.get(ApprovalRequest, tick["promotion_requests_created"][0])
                    assert approval is not None
                    assert approval.request_kind == "frontier_promotion"
                    assert approval.run_id == "run_clean_winner_001"
                    assert approval.status == "pending"
                assert anchors_after == anchors_before
                assert wf_after == wf_before

                # 3. sync_literature_feed with mocked HTTP transport (no live network)
                sample_atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2602.12345v1</id>
    <title>MuonClip: Bounding Attention Logits for Stable FP8 Pretraining</title>
    <summary>We combine Muon orthogonalized updates with QK clipping to prevent FP8 loss spikes.</summary>
    <published>2026-02-10T00:00:00Z</published>
    <author><name>Jane Researcher</name></author>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2602.12345"/>
  </entry>
</feed>"""

                def _mock_handler(_request: httpx.Request) -> httpx.Response:
                    return httpx.Response(200, text=sample_atom_xml)

                with ExternalLiteratureIngester(
                    transport=httpx.MockTransport(_mock_handler)
                ) as mock_ingester:
                    lit_sync = svc.sync_literature_feed(
                        idempotency_key="lit-sync-1",
                        queries=["cat:cs.LG AND muon"],
                        max_results_per_query=5,
                        _ingester=mock_ingester,
                    )
                assert lit_sync["items_fetched"] == 1
                assert lit_sync["feed_items_stored"] == 1
                assert lit_sync["ideas_enqueued"] == 1
                lit_replay = svc.sync_literature_feed(idempotency_key="lit-sync-1")
                assert lit_replay == lit_sync

                # 4. check_transfer_drift (healthy + Goodhart drift alert)
                healthy_drift = svc.check_transfer_drift(
                    idempotency_key="drift-ok-1",
                    proxy_values=[0.80, 0.72, 0.65, 0.58],
                    downstream_values=[0.30, 0.45, 0.60, 0.78],
                    frontier_run_id=base_run_id,
                    persist=True,
                )
                assert healthy_drift["drift_detected"] is False
                assert healthy_drift["alert_id"] is None

                bad_drift = svc.check_transfer_drift(
                    idempotency_key="drift-bad-1",
                    proxy_values=[0.80, 0.72, 0.65, 0.58],
                    downstream_values=[0.78, 0.60, 0.45, 0.30],
                    frontier_run_id=base_run_id,
                    persist=True,
                )
                assert bad_drift["drift_detected"] is True
                assert bad_drift["alert_id"] is not None

                # 5. evaluate_operator_metrics
                op_metrics = svc.evaluate_operator_metrics(
                    idempotency_key="op-eval-1",
                    operator_version_id=op_ver.operator_version_id,
                    api_cost_usd=1.50,
                    persist=True,
                )
                assert op_metrics["total_experiments"] == 1
                assert op_metrics["frontier_hit_rate"] == pytest.approx(1.0)
                assert op_metrics["prediction_mae"] == pytest.approx(0.05)
                with orch_db.session() as sess:
                    eval_rows = list(
                        sess.execute(
                            sa.select(OperatorEval).where(
                                OperatorEval.operator_version_id == op_ver.operator_version_id
                            )
                        ).scalars()
                    )
                    assert len(eval_rows) == 1

                # 6. refresh_telemetry_cache (TTL respected vs forced invalidation)
                no_force = svc.refresh_telemetry_cache(force=False)
                assert no_force["refreshed"] is False
                prev_count = no_force["refresh_count"]

                forced = svc.refresh_telemetry_cache(force=True)
                assert forced["refreshed"] is True
                assert forced["refresh_count"] == prev_count + 1

                # 7. auto_ingest_artifacts invalidates & forces telemetry refresh immediately even under TTL
                ingest_res = svc.auto_ingest_artifacts(
                    idempotency_key="ingest-ttl-1",
                    files=[
                        {
                            "filename": "run_ingested_ttl.jsonl",
                            "content": json.dumps(
                                {
                                    "run_id": "run_ingested_ttl",
                                    "step": 10,
                                    "tokens_seen": 100_000,
                                    "train_bpb": 0.61,
                                    "val_bpb_overall": 0.62,
                                }
                            )
                            + "\n",
                            "format": "jsonl",
                        }
                    ],
                    run_id="run_ingested_ttl",
                    dry_run=False,
                )
                assert ingest_res["files_processed"] == 1
                stats_after = svc.telemetry.get_lifecycle_stats()
                assert stats_after["refresh_count"] > forced["refresh_count"]
                q = svc.query_metrics_sql(
                    "SELECT run_id, step, val_bpb_overall FROM step_metrics "
                    "WHERE run_id = 'run_ingested_ttl'"
                )
                assert q["row_count"] == 1
                assert q["rows"][0][2] == pytest.approx(0.62)
                _ = exp_cand_id
        finally:
            ttl_reader.close()
    finally:
        orch_db.dispose()


def test_role_isolation_idempotency_and_mcp_protocol_wiring(tmp_path: Path) -> None:
    # 1. Verify packages/mcp source never opens ORCHESTRATOR or HUMAN_ADMIN sessions
    mcp_src_dir = REPO_ROOT / "packages" / "mcp" / "src" / "reishi" / "mcp"
    for py_file in sorted(mcp_src_dir.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        assert "DatabaseRole.ORCHESTRATOR" not in source, f"Forbidden role in {py_file}"
        assert "DatabaseRole.HUMAN_ADMIN" not in source, f"Forbidden role in {py_file}"

    # 2. Verify all new mutating MCP tools enforce non-empty idempotency_key and wire cleanly
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id = env["exp_cand_id"]
    active_run_id = env["active_run_id"]

    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            # Verify ColabCliManager is lazily instantiated only on first use and uses MCP_OPERATOR write_db
            assert svc._colab_manager is None
            lazy_mgr = svc._get_colab_manager()
            assert isinstance(lazy_mgr, ColabCliManager)
            assert lazy_mgr._db is svc.write_db
            assert svc.write_db.role == DatabaseRole.MCP_OPERATOR
            assert svc._get_colab_manager() is lazy_mgr

            # Verify RemoteSshHostManager is lazily instantiated only on first use and uses MCP_OPERATOR write_db
            assert svc._ssh_host_manager is None
            lazy_ssh_mgr = svc._get_ssh_host_manager()
            assert isinstance(lazy_ssh_mgr, RemoteSshHostManager)
            assert lazy_ssh_mgr._db is svc.write_db
            assert svc._get_ssh_host_manager() is lazy_ssh_mgr

            # Verify LightningCliManager is lazily instantiated only on first use and uses MCP_OPERATOR write_db
            assert svc._lightning_manager is None
            lazy_lightning_mgr = svc._get_lightning_manager()
            assert isinstance(lazy_lightning_mgr, LightningCliManager)
            assert lazy_lightning_mgr._db is svc.write_db
            assert svc._get_lightning_manager() is lazy_lightning_mgr

            mutating_calls: list[tuple[str, Any]] = [
                ("enqueue_idea", lambda: svc.enqueue_idea(" ", "t", "d")),
                ("update_idea_status", lambda: svc.update_idea_status("", "id", "deferred")),
                ("create_research_thread", lambda: svc.create_research_thread("", "t", "kernels", "g")),
                ("update_run_summary", lambda: svc.update_run_summary("", active_run_id)),
                (
                    "register_cluster_node",
                    lambda: svc.register_cluster_node("", "n1", "bare_metal", "push", "H100", 1),
                ),
                (
                    "plan_sweep",
                    lambda: svc.plan_sweep(
                        "", exp_cand_id, [{"name": "lr", "low": 1e-4, "high": 1e-3}]
                    ),
                ),
                ("advance_sweep", lambda: svc.advance_sweep("", "sweep_x")),
                (
                    "plan_wsd_cooldown_fork",
                    lambda: svc.plan_wsd_cooldown_fork("", active_run_id, 10, "s3://c", 1000),
                ),
                ("run_daemon_tick", lambda: svc.run_daemon_tick("")),
                ("run_autopilot_cycle", lambda: svc.run_autopilot_cycle("")),
                ("run_skeptic_audit", lambda: svc.run_skeptic_audit("", active_run_id)),
                ("sync_literature_feed", lambda: svc.sync_literature_feed("")),
                (
                    "check_transfer_drift",
                    lambda: svc.check_transfer_drift("", [0.5, 0.4, 0.3], [0.5, 0.6, 0.7]),
                ),
                ("evaluate_operator_metrics", lambda: svc.evaluate_operator_metrics("", "op-1")),
                (
                    "colab_start_session",
                    lambda: svc.colab_start_session(idempotency_key="", session_name="s1"),
                ),
                (
                    "colab_run_cell",
                    lambda: svc.colab_run_cell(
                        idempotency_key="", session_name="s1", code="print(1)"
                    ),
                ),
                (
                    "colab_ssh_exec",
                    lambda: svc.colab_ssh_exec(
                        idempotency_key="", session_name="s1", command="nvidia-smi"
                    ),
                ),
                (
                    "colab_sync_files",
                    lambda: svc.colab_sync_files(
                        idempotency_key="",
                        session_name="s1",
                        direction="upload",
                        local_path="/tmp/a.py",
                        remote_path="/content/a.py",
                    ),
                ),
                (
                    "colab_stop_session",
                    lambda: svc.colab_stop_session(idempotency_key="", session_name="s1"),
                ),
                (
                    "remote_host_start_session",
                    lambda: svc.remote_host_start_session(
                        idempotency_key="", host_id="tt_p150", session_name="s1"
                    ),
                ),
                (
                    "remote_host_run_cell",
                    lambda: svc.remote_host_run_cell(
                        idempotency_key="", host_id="tt_p150", session_name="s1", code="print(1)"
                    ),
                ),
                (
                    "remote_host_ssh_exec",
                    lambda: svc.remote_host_ssh_exec(
                        idempotency_key="", host_id="tt_p150", session_name="s1", command="uptime"
                    ),
                ),
                (
                    "remote_host_sync_files",
                    lambda: svc.remote_host_sync_files(
                        idempotency_key="",
                        host_id="tt_p150",
                        direction="upload",
                        local_path="/tmp/a.py",
                        remote_path="/home/user/a.py",
                    ),
                ),
                (
                    "remote_host_stop_session",
                    lambda: svc.remote_host_stop_session(
                        idempotency_key="", host_id="tt_p150", session_name="s1"
                    ),
                ),
                (
                    "lightning_start_studio",
                    lambda: svc.lightning_start_studio(idempotency_key="", studio_name="exp-l4"),
                ),
                (
                    "lightning_switch_machine",
                    lambda: svc.lightning_switch_machine(
                        idempotency_key="", studio_name="exp-l4", machine="H100"
                    ),
                ),
                (
                    "lightning_run_cell",
                    lambda: svc.lightning_run_cell(
                        idempotency_key="", studio_name="exp-l4", code="print(1)"
                    ),
                ),
                (
                    "lightning_exec",
                    lambda: svc.lightning_exec(
                        idempotency_key="", studio_name="exp-l4", command="nvidia-smi"
                    ),
                ),
                (
                    "lightning_sync_files",
                    lambda: svc.lightning_sync_files(
                        idempotency_key="",
                        studio_name="exp-l4",
                        direction="upload",
                        local_path="/tmp/a.py",
                        remote_path="a.py",
                    ),
                ),
                (
                    "lightning_stop_studio",
                    lambda: svc.lightning_stop_studio(idempotency_key="", studio_name="exp-l4"),
                ),
                (
                    "record_integrity_feedback",
                    lambda: svc.record_integrity_feedback(
                        idempotency_key="",
                        finding_id="int_abc",
                        rule_id="M_FLOP_OVERSTATED_VS_ANCHOR",
                        entity_type="run",
                        entity_id=active_run_id,
                        verdict="confirmed_catch",
                    ),
                ),
                (
                    "teach_integrity_rule",
                    lambda: svc.teach_integrity_rule(
                        idempotency_key="",
                        rule_id="min_wallclock",
                        title="Require positive wallclock",
                        field_name="wallclock_gpu_hours",
                        operator="gt",
                        threshold_value=0.0,
                    ),
                ),
            ]
            for tool_name, fn in mutating_calls:
                with pytest.raises(ValueError, match="idempotency_key"):
                    fn()
                _ = tool_name

            # 3. Exercise new tools directly through MCPServer.call_tool JSON protocol
            server = create_mcp_server(cfg, base_dir=base_dir, service=svc)

            def _call_json(name: str, args: dict[str, Any]) -> dict[str, Any]:
                res = asyncio.run(server.call_tool(name, args))
                blocks = res.content if hasattr(res, "content") else res
                txt = [b for b in blocks if isinstance(b, types.TextContent)]
                assert len(txt) == 1
                parsed = json.loads(txt[0].text)
                assert isinstance(parsed, dict)
                return parsed

            idea = _call_json(
                "enqueue_idea",
                {
                    "idempotency_key": "proto-idea-1",
                    "title": "Protocol-enqueued idea",
                    "description": "Test idea via MCPServer.call_tool.",
                    "axis": "attention",
                    "priority": 77,
                },
            )
            assert idea["priority"] == 77
            ideas_list = _call_json("list_ideas", {"axis": "attention"})
            assert ideas_list["count"] >= 1

            th = _call_json(
                "create_research_thread",
                {
                    "idempotency_key": "proto-thread-1",
                    "title": "Protocol thread",
                    "axis": "corpus",
                    "goal_description": "Optimize corpus weighting.",
                },
            )
            assert th["axis"] == "corpus"
            assert _call_json("list_research_threads", {"axis": "corpus"})["count"] == 1
            assert "axis_counts" in _call_json("check_thread_saturation", {})
            assert _call_json("get_headroom_attribution", {})["data_sufficient"] is True
            assert _call_json("get_budget_and_pool_status", {"tier": "T1_proxy"})["budget"]["allowed"] is True
            assert _call_json("list_runs", {"limit": 10})["count"] >= 2
            assert _call_json("check_calibration_canary", {"fingerprint_hash": "fp_h100_v1"})["canary_required"] is False
            assert _call_json(
                "predict_with_surrogate",
                {"axis": "architecture", "direct_flops": 1e18, "n_active_params": 150_000_000},
            )["axis"] == "architecture"
            assert _call_json("list_sweeps", {})["count"] == 0
    finally:
        orch_db.dispose()


_TINY_COLAB_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_colab_mcp_tools_end_to_end_and_trace_logging(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id: str = env["exp_cand_id"]
    active_run_id: str = env["active_run_id"]

    ssh_cfg = tmp_path / ".ssh" / "config"
    ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
    ssh_cfg.write_text("Host keep-existing\n    HostName 10.0.0.2\n", encoding="utf-8")
    (ssh_cfg.parent / "id_ed25519.pub").write_text("ssh-ed25519 AAAAMCPTEST\n", encoding="utf-8")

    store = LocalArtifactStore(tmp_path / "colab_artifacts")
    write_db = DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_OPERATOR, base_dir=base_dir)
    parquet_root = (base_dir / cfg.analytics_db.local_parquet_root).resolve()
    ttl_reader = DuckDBTelemetryReader(parquet_root=parquet_root, refresh_ttl_sec=60.0)
    trace_logger = McpTraceLogger(cfg, base_dir=base_dir, session_id="sess_colab_mcp_e2e")

    recorded_cmds: list[tuple[list[str], str | None]] = []

    def mock_runner(
        cmd: list[str],
        *,
        input: str | None = None,
        **_kw: Any,
    ) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append((list(cmd), input))
        if cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="google-colab-cli 0.8.5\n", stderr="")
        sub = cmd[2]
        if sub == "whoami":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "Authenticated as colab-agent@osailabs.org\n"
                    "Scopes: https://www.googleapis.com/auth/colaboratory\n"
                ),
                stderr="",
            )
        if sub == "usage":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Compute units remaining: 77.5 (Pro+)\n", stderr=""
            )
        if sub == "new":
            return subprocess.CompletedProcess(cmd, 0, stdout="Created session t4_mcp (T4)\n", stderr="")
        if sub == "url":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="https://colab.research.google.com/drive/mcpSession01\n", stderr=""
            )
        if sub == "sessions":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="NAME    HARDWARE  STATUS\nt4_mcp  T4        running\n",
                stderr="",
            )
        if sub == "exec":
            if "--output-image" in cmd:
                img_idx = cmd.index("--output-image") + 1
                Path(cmd[img_idx]).write_bytes(_TINY_COLAB_PNG)
            if input and "REISHI_COLAB_BRIDGE_READY" in input:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=(
                        "Device: Tesla T4 (15.0GB)\n"
                        "REISHI_COLAB_BRIDGE_READY session=t4_mcp gpu=Tesla T4 (15.0GB) run_id=colab_mcp_run_1\n"
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "Device: Tesla T4 (15.0GB)\n"
                    "step=10 | loss=2.50 | val_bpb=1.22 | lr=0.0003 | tokens=262144 | flops=7.5e13 | mfu=0.39 | step_ms=110.0\n"
                    "step=20 | loss=2.18 | val_bpb=1.09 | lr=0.0003 | tokens=524288 | flops=1.5e14 | mfu=0.41 | step_ms=105.0\n"
                ),
                stderr="",
            )
        if sub == "ssh":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "Tesla T4, 15360 MiB\n"
                    "step=30 | loss=1.98 | val_bpb=1.01 | lr=0.0003 | tokens=786432 | flops=2.25e14 | mfu=0.42 | step_ms=102.0\n"
                ),
                stderr="",
            )
        if sub in {"upload", "download", "restart-kernel", "stop"}:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{sub} ok\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected cmd: {cmd}")

    mgr = ColabCliManager(
        cfg,
        base_dir=base_dir,
        db=write_db,
        artifact_store=store,
        binary="/usr/local/bin/colab",
        ssh_config_path=ssh_cfg,
        subprocess_runner=mock_runner,
    )

    try:
        with ReishiMcpService(
            cfg,
            base_dir=base_dir,
            write_db=write_db,
            telemetry=ttl_reader,
            colab_manager=mgr,
        ) as svc:
            server = create_mcp_server(
                cfg,
                base_dir=base_dir,
                service=svc,
                trace_logger=trace_logger,
            )

            def _call(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[types.ImageContent]]:
                res = asyncio.run(server.call_tool(name, args))
                blocks = res.content if hasattr(res, "content") else res
                txt = [b for b in blocks if isinstance(b, types.TextContent)]
                imgs = [b for b in blocks if isinstance(b, types.ImageContent)]
                assert len(txt) == 1
                parsed = json.loads(txt[0].text)
                assert isinstance(parsed, dict)
                return parsed, imgs

            # 1. colab_auth_status
            auth_data, _ = _call("colab_auth_status", {"include_usage": True})
            assert auth_data["cli_installed"] is True
            assert auth_data["authenticated"] is True
            assert auth_data["email"] == "colab-agent@osailabs.org"
            assert auth_data["keychain_backed"] is True
            assert auth_data["usage_summary"] == "Compute units remaining: 77.5 (Pro+)"

            # 2. colab_start_session -> .ipynb + ReiShI export cell + ~/.ssh/config + ClusterNode + Journal
            started, _ = _call(
                "colab_start_session",
                {
                    "idempotency_key": "colab-start-1",
                    "session_name": "t4_mcp",
                    "gpu": "T4",
                    "experiment_id": exp_cand_id,
                    "run_id": active_run_id,
                    "configure_ssh": True,
                    "bootstrap_export_cell": True,
                    "create_notebook": True,
                    "session_id": "mcp-colab-test",
                },
            )
            assert started["session_name"] == "t4_mcp"
            assert started["hardware"] == "T4"
            assert started["gpu"] == "T4"
            assert started["ssh_host_alias"] == "reishi-colab-t4_mcp"
            assert started["ssh_command"] == "ssh reishi-colab-t4_mcp"
            assert started["ssh_key_available"] is True
            assert started["bootstrap_ok"] is True
            nb_id = started["notebook_id"]
            assert isinstance(nb_id, str) and nb_id

            # Idempotent replay does not invoke subprocess_runner again
            cmd_count_after_start = len(recorded_cmds)
            started_replay, _ = _call(
                "colab_start_session",
                {
                    "idempotency_key": "colab-start-1",
                    "session_name": "t4_mcp",
                    "gpu": "T4",
                },
            )
            assert started_replay == started
            assert len(recorded_cmds) == cmd_count_after_start

            # Verify ~/.ssh/config block written while preserving existing Host
            ssh_text = ssh_cfg.read_text(encoding="utf-8")
            assert "Host keep-existing" in ssh_text
            assert "# >>> reishi-colab-t4_mcp >>>" in ssh_text
            assert "ProxyCommand /usr/local/bin/colab --auth=oauth2 ssh --proxy-mode -s t4_mcp --gpu T4" in ssh_text

            # Verify ClusterNode upserted, Notebook created with ReiShI export cell, and OperatorJournal logged
            with orch_db.session() as sess:
                node = sess.get(ClusterNode, "colab:t4_mcp")
                assert node is not None
                assert node.connector_kind == "colab_pull"
                assert node.hardware_sku == "Colab-T4"
                assert node.health_status == "healthy"
                assert node.free_gpus == 1

                nb = sess.get(Notebook, nb_id)
                assert nb is not None
                assert nb.kernel_target == "colab:t4_mcp"
                nb_doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
                assert len(nb_doc["cells"]) == 2
                assert "reishi_log_step" in "".join(nb_doc["cells"][1]["source"])
                assert "REISHI_COLAB_BRIDGE_READY" in "".join(nb_doc["cells"][1]["outputs"][0]["text"])

                journals = list(
                    sess.execute(
                        sa.select(OperatorJournal).where(
                            OperatorJournal.session_id == "mcp-colab-test"
                        )
                    ).scalars()
                )
                assert len(journals) == 1
                assert journals[0].action_type == "handoff_note"
                assert "t4_mcp" in journals[0].summary

            # 3. colab_list_sessions
            listed, _ = _call("colab_list_sessions", {})
            assert listed["cli_installed"] is True
            assert listed["authenticated"] is True
            assert listed["usage_summary"] == "Compute units remaining: 77.5 (Pro+)"
            assert len(listed["sessions"]) == 1
            assert listed["sessions"][0]["session_name"] == "t4_mcp"
            assert listed["sessions"][0]["notebook_id"] == nb_id
            assert listed["sessions"][0]["ssh_host_alias"] == "reishi-colab-t4_mcp"

            # 4. colab_run_cell -> Parquet telemetry ingested + TTL DuckDB refreshed + .ipynb cell appended + PNG block
            prev_refresh_count = svc.telemetry.get_lifecycle_stats()["refresh_count"]
            cell_res, cell_imgs = _call(
                "colab_run_cell",
                {
                    "idempotency_key": "colab-cell-1",
                    "session_name": "t4_mcp",
                    "code": "reishi_log_step(10, 2.50, val_bpb=1.22)\nreishi_log_step(20, 2.18, val_bpb=1.09)",
                    "run_id": "colab_mcp_run_1",
                    "env": {"REISHI_RUN_ID": "colab_mcp_run_1"},
                    "capture_image": True,
                },
            )
            assert cell_res["mode"] == "kernel_exec"
            assert cell_res["returncode"] == 0
            assert cell_res["ingested_steps"] == 2
            assert cell_res["ingested_evals"] >= 1
            assert cell_res["notebook_id"] == nb_id
            assert cell_res["cell_index"] == 2
            assert len(cell_imgs) == 1
            assert base64.b64decode(cell_imgs[0].data) == _TINY_COLAB_PNG

            # DuckDB telemetry cache must be invalidated & refreshed immediately despite 60s TTL
            assert svc.telemetry.get_lifecycle_stats()["refresh_count"] > prev_refresh_count
            q_steps = svc.query_metrics_sql(
                "SELECT step, train_loss FROM step_metrics "
                "WHERE run_id = 'colab_mcp_run_1' ORDER BY step"
            )
            assert [int(r[0]) for r in q_steps["rows"]] == [10, 20]

            # 5. colab_ssh_exec -> executes SSH command, ingests step 30, refreshes DuckDB, appends cell 3
            ssh_res, _ = _call(
                "colab_ssh_exec",
                {
                    "idempotency_key": "colab-ssh-1",
                    "session_name": "t4_mcp",
                    "command": "nvidia-smi && python train.py --step 30",
                    "run_id": "colab_mcp_run_1",
                },
            )
            assert ssh_res["mode"] == "ssh_exec"
            assert ssh_res["returncode"] == 0
            assert ssh_res["ingested_steps"] == 1
            assert ssh_res["notebook_id"] == nb_id
            assert ssh_res["cell_index"] == 3

            q_steps_after_ssh = svc.query_metrics_sql(
                "SELECT step FROM step_metrics WHERE run_id = 'colab_mcp_run_1' ORDER BY step"
            )
            assert [int(r[0]) for r in q_steps_after_ssh["rows"]] == [10, 20, 30]

            # Verify .ipynb now has 4 cells (md header, export bridge, kernel cell, ssh cell)
            with orch_db.session() as sess:
                nb_updated = sess.get(Notebook, nb_id)
                assert nb_updated is not None
                nb_doc2 = json.loads(store.get_bytes(nb_updated.notebook_uri).decode("utf-8"))
                assert len(nb_doc2["cells"]) == 4
                assert "reishi_log_step(10" in "".join(nb_doc2["cells"][2]["source"])
                assert any(
                    o.get("output_type") == "display_data" for o in nb_doc2["cells"][2]["outputs"]
                )
                assert "".join(nb_doc2["cells"][3]["source"]).startswith("# %% [ssh] nvidia-smi")

            # 6. colab_sync_files (upload + download)
            local_script = tmp_path / "train_colab.py"
            local_script.write_text("print('train')\n", encoding="utf-8")
            up_res, _ = _call(
                "colab_sync_files",
                {
                    "idempotency_key": "colab-up-1",
                    "session_name": "t4_mcp",
                    "direction": "upload",
                    "local_path": str(local_script),
                    "remote_path": "/content/train_colab.py",
                },
            )
            assert up_res["ok"] is True
            assert up_res["direction"] == "upload"

            local_ckpt = tmp_path / "downloaded.pt"
            down_res, _ = _call(
                "colab_sync_files",
                {
                    "idempotency_key": "colab-down-1",
                    "session_name": "t4_mcp",
                    "direction": "download",
                    "local_path": str(local_ckpt),
                    "remote_path": "/content/model.pt",
                },
            )
            assert down_res["ok"] is True
            assert down_res["direction"] == "download"

            # 7. colab_stop_session (restart_only=True, then full stop)
            restart_res, _ = _call(
                "colab_stop_session",
                {
                    "idempotency_key": "colab-restart-1",
                    "session_name": "t4_mcp",
                    "restart_only": True,
                    "session_id": "mcp-colab-test",
                },
            )
            assert restart_res["restarted"] is True

            stop_res, _ = _call(
                "colab_stop_session",
                {
                    "idempotency_key": "colab-stop-1",
                    "session_name": "t4_mcp",
                    "restart_only": False,
                    "remove_ssh_config": True,
                    "session_id": "mcp-colab-test",
                },
            )
            assert stop_res["stopped"] is True
            assert stop_res["ssh_config_removed"] is True
            assert stop_res["cluster_node_offline"] is True

            # Verify ~/.ssh/config entry cleaned up while keeping unrelated Host
            ssh_after = ssh_cfg.read_text(encoding="utf-8")
            assert "reishi-colab-t4_mcp" not in ssh_after
            assert "Host keep-existing" in ssh_after

            # Verify ClusterNode marked offline and OperatorJournal recorded stop + restart
            with orch_db.session() as sess:
                node_after = sess.get(ClusterNode, "colab:t4_mcp")
                assert node_after is not None
                assert node_after.health_status == "offline"
                assert node_after.free_gpus == 0

                journals_after = list(
                    sess.execute(
                        sa.select(OperatorJournal).where(
                            OperatorJournal.session_id == "mcp-colab-test"
                        )
                    ).scalars()
                )
                assert len(journals_after) == 3
                assert any("Stopped Google Colab session" in j.summary for j in journals_after)
    finally:
        trace_logger.close()
        ttl_reader.close()
        write_db.dispose()
        orch_db.dispose()

    # Verify all 7 Colab MCP tools were automatically trace-logged with proper categories & stripped PNG
    traces = read_mcp_traces(cfg, base_dir=base_dir, include_remote=False)
    by_tool: dict[str, list[Any]] = {}
    for rec in traces:
        by_tool.setdefault(rec.tool_name, []).append(rec)

    assert by_tool["colab_auth_status"][0].tool_category == "observe"
    assert by_tool["colab_list_sessions"][0].tool_category == "observe"
    for exec_tool in (
        "colab_start_session",
        "colab_run_cell",
        "colab_ssh_exec",
        "colab_sync_files",
        "colab_stop_session",
    ):
        assert by_tool[exec_tool][0].tool_category == "execution"
        assert by_tool[exec_tool][0].status == "ok"
        assert by_tool[exec_tool][0].idempotency_key is not None

    # Base64 PNG blob from colab_run_cell must be stripped in trace log
    run_cell_trace_resp = by_tool["colab_run_cell"][0].response
    assert isinstance(run_cell_trace_resp, list)
    assert run_cell_trace_resp[0]["type"] == "image"
    assert run_cell_trace_resp[0]["omitted_base64_chars"] == len(
        base64.b64encode(_TINY_COLAB_PNG).decode("ascii")
    )


def test_remote_ssh_host_mcp_tools_end_to_end_and_trace_logging(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    base_cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id: str = env["exp_cand_id"]
    active_run_id: str = env["active_run_id"]

    ssh_hosts = {
        "tt_p150": RemoteSshHostConfig(
            enabled=True,
            ssh_target="devbox@tt-blackhole.tailnet.ts.net",
            label="Tenstorrent Blackhole p150a",
            hardware_sku="1xTT-Blackhole-p150a",
            accelerator_family="tenstorrent",
            gpu_count=1,
            work_dir="~/reishi_work",
            default_runtime_mode="docker",
            docker_image="ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest",
            docker_extra_args=["--device=/dev/tenstorrent"],
            tt_smi_bin="~/.tenstorrent-venv/bin/tt-smi",
        ),
        "cpu_dev": RemoteSshHostConfig(
            enabled=True,
            ssh_target="devbox@cpu-worker.tailnet.ts.net",
            label="Tailscale CPU Worker",
            hardware_sku="1xCPU-32c",
            accelerator_family="cpu",
            gpu_count=1,
            work_dir="~/reishi_work",
            default_runtime_mode="host",
        ),
    }
    cfg = base_cfg.model_copy(
        update={
            "connectors": base_cfg.connectors.model_copy(update={"ssh_hosts": ssh_hosts}),
        }
    )

    store = LocalArtifactStore(tmp_path / "ssh_host_artifacts")
    write_db = DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_OPERATOR, base_dir=base_dir)
    parquet_root = (base_dir / cfg.analytics_db.local_parquet_root).resolve()
    ttl_reader = DuckDBTelemetryReader(parquet_root=parquet_root, refresh_ttl_sec=60.0)
    trace_logger = McpTraceLogger(cfg, base_dir=base_dir, session_id="sess_remote_ssh_mcp_e2e")

    expected_png_b64 = base64.b64encode(_TINY_COLAB_PNG).decode("ascii")
    recorded_cmds: list[tuple[list[str], str | None]] = []
    active_remote_meta: dict[str, list[dict[str, Any]]] = {
        "devbox@tt-blackhole.tailnet.ts.net": [],
        "devbox@cpu-worker.tailnet.ts.net": [],
    }
    pid_counter = 5000

    def mock_runner(
        cmd: list[str],
        *,
        input: str | None = None,
        **_kw: Any,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal pid_counter
        recorded_cmds.append((list(cmd), input))

        if cmd[0] == "scp":
            return subprocess.CompletedProcess(cmd, 0, stdout="scp transfer complete\n", stderr="")

        assert cmd[0] == "ssh"
        target = cmd[-2]
        remote_cmd = cmd[-1]

        # 1. Host probe
        if "exec(base64.b64decode(sys.argv[1]).decode())" in remote_cmd:
            if "tt-blackhole" in target:
                probe_payload: dict[str, Any] = {
                    "hostname": "tt-blackhole-01",
                    "tailscale_ip": "100.64.0.15",
                    "os_pretty": "Ubuntu 24.04.1 LTS",
                    "kernel": "6.8.0-generic",
                    "cpu_model": "AMD EPYC 9354P",
                    "cpu_cores": 32,
                    "ram_total_gb": 128.0,
                    "ram_available_gb": 112.5,
                    "disk_total_gb": 2000.0,
                    "disk_free_gb": 1450.25,
                    "docker_available": True,
                    "docker_image_present": True,
                    "tenstorrent_devices": ["/dev/tenstorrent/0"],
                    "tt_smi_json": {
                        "host_info": {"Driver": "TT-KMD 1.31.0"},
                        "device_info": [
                            {
                                "smbus_telem": {
                                    "BOARD_ID_HIGH": "0x1",
                                    "BOARD_ID_LOW": "0x0000abcd",
                                    "AICLK": "0x0546",
                                    "TDP": "0x0078",
                                    "TDC": "0x0032",
                                    "ASIC_TEMPERATURE": "0x0320",
                                    "FAN_RPM": "0x0bb8",
                                }
                            }
                        ],
                    },
                    "nvidia_gpus": [],
                    "active_sessions": active_remote_meta[target],
                }
            else:
                probe_payload = {
                    "hostname": "cpu-worker-01",
                    "tailscale_ip": "100.64.0.22",
                    "os_pretty": "Ubuntu 24.04.1 LTS",
                    "kernel": "6.8.0-generic",
                    "cpu_model": "Intel Xeon",
                    "cpu_cores": 32,
                    "ram_total_gb": 64.0,
                    "ram_available_gb": 50.0,
                    "disk_total_gb": 500.0,
                    "disk_free_gb": 320.0,
                    "docker_available": False,
                    "docker_image_present": False,
                    "tenstorrent_devices": [],
                    "tt_smi_json": None,
                    "nvidia_gpus": [],
                    "active_sessions": active_remote_meta[target],
                }
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(probe_payload) + "\n", stderr=""
            )

        # 2. Deploy kernel.py / client.py / meta.json
        if 'base64 -d > "$KDIR/kernel.py"' in remote_cmd:
            active_remote_meta[target] = [
                {
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "runtime_mode": "docker",
                    "docker_container": "reishi-ssh-tt_p150-tt_exp1",
                    "docker_image": ssh_hosts["tt_p150"].docker_image,
                    "work_dir": "/home/user/reishi_work/tt_exp1",
                    "created_at": datetime.now(UTC).isoformat(),
                }
            ]
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # 3. Launch docker or host daemon
        if "docker run -d" in remote_cmd or "nohup" in remote_cmd:
            pid_counter += 1
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # 4. Persistent Unix-socket kernel client call (ping / exec / shutdown)
        if "client.py" in remote_cmd and input is not None:
            req = json.loads(input)
            action = req.get("action")
            if action == "ping":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps(
                        {
                            "ok": True,
                            "pong": True,
                            "pid": pid_counter,
                            "cwd": "/home/user/reishi_work/tt_exp1",
                        }
                    ),
                    stderr="",
                )
            if action == "shutdown":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"ok": True, "shutdown": True, "pid": pid_counter}),
                    stderr="",
                )
            if action == "exec":
                code = str(req.get("code") or "")
                if "REISHI_REMOTE_SSH_BRIDGE_READY" in code:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=json.dumps(
                            {
                                "ok": True,
                                "stdout": (
                                    "Host: tt-blackhole-01 | Python: /opt/venv/bin/python3 (3.12.3)\n"
                                    "Device: 1xTT-Blackhole-p150a (1 TT device(s), ttnn-ready)\n"
                                    "REISHI_REMOTE_SSH_BRIDGE_READY host=tt_p150 session=tt_exp1 mode=docker run_id=tt_mcp_run_1\n"
                                ),
                                "stderr": "",
                                "returncode": 0,
                                "elapsed_ms": 14.2,
                                "image_png_base64": None,
                            }
                        ),
                        stderr="",
                    )
                img_val = expected_png_b64 if req.get("capture_image", True) else None
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps(
                        {
                            "ok": True,
                            "stdout": (
                                "step=10 | loss=2.45 | val_bpb=1.20 | lr=0.0003 | tokens=262144 | flops=7.5e13 | mfu=0.41 | step_ms=98.0\n"
                                "step=20 | loss=2.12 | val_bpb=1.06 | lr=0.0003 | tokens=524288 | flops=1.5e14 | mfu=0.44 | step_ms=94.0\n"
                            ),
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 42.5,
                            "image_png_base64": img_val,
                        }
                    ),
                    stderr="",
                )

        # 5. List sessions via ~/.reishi_kernels/*/meta.json
        if ".reishi_kernels/*/meta.json" in remote_cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(active_remote_meta[target]) + "\n",
                stderr="",
            )

        # 6. Docker / SSH one-shot exec_shell
        if "docker exec " in remote_cmd and "/bin/bash -lc" in remote_cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "TT Blackhole p150a ok\n"
                    "step=30 | loss=1.94 | val_bpb=0.99 | lr=0.0003 | tokens=786432 | flops=2.25e14 | mfu=0.46 | step_ms=91.0\n"
                ),
                stderr="",
            )

        # 7. Cleanup on stop_session
        if 'rm -rf "$KDIR"' in remote_cmd:
            active_remote_meta[target] = []
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected cmd: {cmd}")

    mgr = RemoteSshHostManager(
        cfg,
        base_dir=base_dir,
        db=write_db,
        artifact_store=store,
        subprocess_runner=mock_runner,
    )

    try:
        with ReishiMcpService(
            cfg,
            base_dir=base_dir,
            write_db=write_db,
            telemetry=ttl_reader,
            ssh_host_manager=mgr,
        ) as svc:
            server = create_mcp_server(
                cfg,
                base_dir=base_dir,
                service=svc,
                trace_logger=trace_logger,
            )

            def _call(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[types.ImageContent]]:
                res = asyncio.run(server.call_tool(name, args))
                blocks = res.content if hasattr(res, "content") else res
                txt = [b for b in blocks if isinstance(b, types.TextContent)]
                imgs = [b for b in blocks if isinstance(b, types.ImageContent)]
                assert len(txt) == 1
                parsed = json.loads(txt[0].text)
                assert isinstance(parsed, dict)
                return parsed, imgs

            # 1a. remote_host_probe(host_id="tt_p150")
            single_probe, _ = _call("remote_host_probe", {"host_id": "tt_p150"})
            assert single_probe["host_id"] == "tt_p150"
            assert single_probe["reachable"] is True
            assert single_probe["tailscale_ip"] == "100.64.0.15"
            assert single_probe["docker_available"] is True
            assert single_probe["docker_image_present"] is True
            assert single_probe["tenstorrent_driver"] == "TT-KMD 1.31.0"
            assert len(single_probe["tenstorrent_telemetry"]) == 1
            assert single_probe["tenstorrent_telemetry"][0]["asic_temp_c"] == pytest.approx(50.0)

            # 1b. remote_host_probe() with host_id=None probes all configured hosts
            all_probes, _ = _call("remote_host_probe", {})
            assert all_probes["count"] == 2
            assert [h["host_id"] for h in all_probes["hosts"]] == ["cpu_dev", "tt_p150"]

            # 2. remote_host_start_session -> Docker kernel + .ipynb + bridge cell + ClusterNode + Journal
            started, _ = _call(
                "remote_host_start_session",
                {
                    "idempotency_key": "ssh-start-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "runtime_mode": "auto",
                    "experiment_id": exp_cand_id,
                    "run_id": active_run_id,
                    "bootstrap_export_cell": True,
                    "create_notebook": True,
                    "session_id": "mcp-remote-ssh-test",
                },
            )
            assert started["host_id"] == "tt_p150"
            assert started["session_name"] == "tt_exp1"
            assert started["runtime_mode"] == "docker"
            assert started["docker_container"] == "reishi-ssh-tt_p150-tt_exp1"
            assert started["kernel_target"] == "ssh:tt_p150:tt_exp1"
            assert started["bootstrap_ok"] is True
            nb_id = started["notebook_id"]
            assert isinstance(nb_id, str) and nb_id

            # Idempotency deduplication: replay must not execute subprocess_runner again
            cmds_after_start = len(recorded_cmds)
            started_replay, _ = _call(
                "remote_host_start_session",
                {
                    "idempotency_key": "ssh-start-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                },
            )
            assert started_replay == started
            assert len(recorded_cmds) == cmds_after_start

            # Verify ClusterNode, Notebook, and OperatorJournal entry
            with orch_db.session() as sess:
                node = sess.get(ClusterNode, "ssh-tt_p150")
                assert node is not None
                assert node.hardware_sku == "1xTT-Blackhole-p150a"
                assert node.health_status == "healthy"

                nb = sess.get(Notebook, nb_id)
                assert nb is not None
                assert nb.kernel_target == "ssh:tt_p150:tt_exp1"
                nb_doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
                assert len(nb_doc["cells"]) == 2
                assert "REISHI_REMOTE_SSH_BRIDGE_READY" in "".join(
                    nb_doc["cells"][1]["outputs"][0]["text"]
                )

                journals = list(
                    sess.execute(
                        sa.select(OperatorJournal).where(
                            OperatorJournal.session_id == "mcp-remote-ssh-test"
                        )
                    ).scalars()
                )
                assert len(journals) == 1
                assert journals[0].action_type == "handoff_note"
                assert "tt_p150:tt_exp1" in journals[0].summary

            # 3. remote_host_list_sessions
            listed, _ = _call("remote_host_list_sessions", {"host_id": "tt_p150"})
            assert len(listed["configured_hosts"]) == 1
            assert listed["configured_hosts"][0]["host_id"] == "tt_p150"
            assert len(listed["sessions"]) == 1
            assert listed["sessions"][0]["session_name"] == "tt_exp1"
            assert listed["sessions"][0]["notebook_id"] == nb_id

            # 4. remote_host_run_cell -> PNG ImageContent + redacted text field + telemetry refresh + .ipynb cell
            prev_refresh = svc.telemetry.get_lifecycle_stats()["refresh_count"]
            cell_res, cell_imgs = _call(
                "remote_host_run_cell",
                {
                    "idempotency_key": "ssh-cell-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "code": "reishi_log_step(10, 2.45, val_bpb=1.20)\nreishi_log_step(20, 2.12, val_bpb=1.06)",
                    "run_id": "tt_mcp_run_1",
                    "env": {"REISHI_RUN_ID": "tt_mcp_run_1"},
                    "capture_image": True,
                },
            )
            assert cell_res["mode"] == "kernel_exec"
            assert cell_res["returncode"] == 0
            assert cell_res["ingested_steps"] == 2
            assert cell_res["ingested_evals"] >= 1
            assert cell_res["notebook_id"] == nb_id
            assert cell_res["cell_index"] == 2
            assert cell_res["image_png_base64"] == (
                f"<image_content:{len(expected_png_b64)}_base64_chars>"
            )
            assert len(cell_imgs) == 1
            assert cell_imgs[0].mime_type == "image/png"
            assert base64.b64decode(cell_imgs[0].data) == _TINY_COLAB_PNG

            # Idempotent replay of remote_host_run_cell still returns ImageContent without re-running subprocess
            cmds_after_cell = len(recorded_cmds)
            cell_replay, cell_replay_imgs = _call(
                "remote_host_run_cell",
                {
                    "idempotency_key": "ssh-cell-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "code": "reishi_log_step(10, 2.45, val_bpb=1.20)\nreishi_log_step(20, 2.12, val_bpb=1.06)",
                },
            )
            assert cell_replay == cell_res
            assert len(cell_replay_imgs) == 1
            assert base64.b64decode(cell_replay_imgs[0].data) == _TINY_COLAB_PNG
            assert len(recorded_cmds) == cmds_after_cell

            # DuckDB telemetry cache must have been invalidated & refreshed despite 60s TTL
            assert svc.telemetry.get_lifecycle_stats()["refresh_count"] > prev_refresh
            q_steps = svc.query_metrics_sql(
                "SELECT step, train_loss FROM step_metrics "
                "WHERE run_id = 'tt_mcp_run_1' ORDER BY step"
            )
            assert [int(r[0]) for r in q_steps["rows"]] == [10, 20]

            # 5. remote_host_ssh_exec -> docker_exec + ingests step 30 + refreshes DuckDB + appends cell 3
            prev_refresh_ssh = svc.telemetry.get_lifecycle_stats()["refresh_count"]
            ssh_res, _ = _call(
                "remote_host_ssh_exec",
                {
                    "idempotency_key": "ssh-exec-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "command": "python3 train_tt.py --step 30",
                    "run_id": "tt_mcp_run_1",
                },
            )
            assert ssh_res["mode"] == "docker_exec"
            assert ssh_res["returncode"] == 0
            assert ssh_res["ingested_steps"] == 1
            assert ssh_res["notebook_id"] == nb_id
            assert ssh_res["cell_index"] == 3
            assert svc.telemetry.get_lifecycle_stats()["refresh_count"] > prev_refresh_ssh

            cmds_after_exec = len(recorded_cmds)
            ssh_replay, _ = _call(
                "remote_host_ssh_exec",
                {
                    "idempotency_key": "ssh-exec-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "command": "python3 train_tt.py --step 30",
                },
            )
            assert ssh_replay == ssh_res
            assert len(recorded_cmds) == cmds_after_exec

            q_steps_after_ssh = svc.query_metrics_sql(
                "SELECT step FROM step_metrics WHERE run_id = 'tt_mcp_run_1' ORDER BY step"
            )
            assert [int(r[0]) for r in q_steps_after_ssh["rows"]] == [10, 20, 30]

            # Verify .ipynb now has 4 cells (header, bridge, cell with display_data PNG, docker exec cell)
            with orch_db.session() as sess:
                nb_updated = sess.get(Notebook, nb_id)
                assert nb_updated is not None
                nb_doc2 = json.loads(store.get_bytes(nb_updated.notebook_uri).decode("utf-8"))
                assert len(nb_doc2["cells"]) == 4
                assert any(
                    o.get("output_type") == "display_data" for o in nb_doc2["cells"][2]["outputs"]
                )
                assert "".join(nb_doc2["cells"][3]["source"]).startswith(
                    "# %% [docker:reishi-ssh-tt_p150-tt_exp1]"
                )

            # 6. remote_host_sync_files (upload + download + idempotency replay)
            local_script = tmp_path / "train_tt.py"
            local_script.write_text("print('ttnn')\n", encoding="utf-8")
            up_res, _ = _call(
                "remote_host_sync_files",
                {
                    "idempotency_key": "ssh-up-1",
                    "host_id": "tt_p150",
                    "direction": "upload",
                    "local_path": str(local_script),
                    "remote_path": "~/reishi_work/tt_exp1/train_tt.py",
                },
            )
            assert up_res["ok"] is True
            assert up_res["direction"] == "upload"
            assert up_res["host_id"] == "tt_p150"

            cmds_after_up = len(recorded_cmds)
            up_replay, _ = _call(
                "remote_host_sync_files",
                {
                    "idempotency_key": "ssh-up-1",
                    "host_id": "tt_p150",
                    "direction": "upload",
                    "local_path": str(local_script),
                    "remote_path": "~/reishi_work/tt_exp1/train_tt.py",
                },
            )
            assert up_replay == up_res
            assert len(recorded_cmds) == cmds_after_up

            local_ckpt = tmp_path / "tt_model.pt"
            down_res, _ = _call(
                "remote_host_sync_files",
                {
                    "idempotency_key": "ssh-down-1",
                    "host_id": "tt_p150",
                    "direction": "download",
                    "local_path": str(local_ckpt),
                    "remote_path": "~/reishi_work/tt_exp1/model.pt",
                },
            )
            assert down_res["ok"] is True
            assert down_res["direction"] == "download"

            # 7. remote_host_stop_session (restart_only=True, then restart_only=False + idempotency)
            restart_res, _ = _call(
                "remote_host_stop_session",
                {
                    "idempotency_key": "ssh-restart-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "restart_only": True,
                    "session_id": "mcp-remote-ssh-test",
                },
            )
            assert restart_res["restarted"] is True
            assert restart_res["runtime_mode"] == "docker"

            stop_res, _ = _call(
                "remote_host_stop_session",
                {
                    "idempotency_key": "ssh-stop-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "restart_only": False,
                    "session_id": "mcp-remote-ssh-test",
                },
            )
            assert stop_res["stopped"] is True
            assert stop_res["docker_container_removed"] is True

            cmds_after_stop = len(recorded_cmds)
            stop_replay, _ = _call(
                "remote_host_stop_session",
                {
                    "idempotency_key": "ssh-stop-1",
                    "host_id": "tt_p150",
                    "session_name": "tt_exp1",
                    "restart_only": False,
                },
            )
            assert stop_replay == stop_res
            assert len(recorded_cmds) == cmds_after_stop

            with orch_db.session() as sess:
                journals_after = list(
                    sess.execute(
                        sa.select(OperatorJournal).where(
                            OperatorJournal.session_id == "mcp-remote-ssh-test"
                        )
                    ).scalars()
                )
                assert len(journals_after) == 3
                assert any("Restarted kernel for remote SSH session" in j.summary for j in journals_after)
                assert any("Stopped remote SSH session" in j.summary for j in journals_after)
    finally:
        trace_logger.close()
        ttl_reader.close()
        write_db.dispose()
        orch_db.dispose()

    # Verify all 7 remote_host_* MCP tools were trace-logged with exact categories & stripped PNG
    traces = read_mcp_traces(cfg, base_dir=base_dir, include_remote=False)
    by_tool: dict[str, list[Any]] = {}
    for rec in traces:
        by_tool.setdefault(rec.tool_name, []).append(rec)

    assert by_tool["remote_host_probe"][0].tool_category == "observe"
    assert by_tool["remote_host_list_sessions"][0].tool_category == "observe"
    for exec_tool in (
        "remote_host_start_session",
        "remote_host_run_cell",
        "remote_host_ssh_exec",
        "remote_host_sync_files",
        "remote_host_stop_session",
    ):
        assert by_tool[exec_tool][0].tool_category == "execution"
        assert by_tool[exec_tool][0].status == "ok"
        assert by_tool[exec_tool][0].idempotency_key is not None

    run_cell_trace_resp = by_tool["remote_host_run_cell"][0].response
    assert isinstance(run_cell_trace_resp, list)
    assert run_cell_trace_resp[0]["type"] == "image"
    assert run_cell_trace_resp[0]["omitted_base64_chars"] == len(expected_png_b64)


def test_lightning_studio_mcp_tools_end_to_end_and_trace_logging(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    base_cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id: str = env["exp_cand_id"]
    active_run_id: str = env["active_run_id"]

    fake_cli = tmp_path / "lightning"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    ssh_cfg = tmp_path / ".ssh" / "config"
    ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
    ssh_cfg.write_text("Host keep-lightning-existing\n    HostName 10.0.0.9\n", encoding="utf-8")

    cfg = base_cfg.model_copy(
        update={
            "connectors": base_cfg.connectors.model_copy(
                update={
                    "lightning": base_cfg.connectors.lightning.model_copy(
                        update={
                            "cli_binary": str(fake_cli),
                            "default_machine": "L4",
                            "ssh_config_path": str(ssh_cfg),
                        }
                    )
                }
            )
        }
    )

    store = LocalArtifactStore(tmp_path / "lightning_artifacts")
    write_db = DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_OPERATOR, base_dir=base_dir)
    parquet_root = (base_dir / cfg.analytics_db.local_parquet_root).resolve()
    ttl_reader = DuckDBTelemetryReader(parquet_root=parquet_root, refresh_ttl_sec=60.0)
    trace_logger = McpTraceLogger(cfg, base_dir=base_dir, session_id="sess_lightning_mcp_e2e")

    expected_png_b64 = base64.b64encode(_TINY_COLAB_PNG).decode("ascii")
    state: dict[str, Any] = {"machine": "L4", "interruptible": True}
    recorded_cmds: list[list[str]] = []

    def mock_runner(
        cmd: list[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        timeout: float = 60.0,
        env: dict[str, str] | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (capture_output, text, timeout, env, check)
        recorded_cmds.append(list(cmd))
        args = cmd[1:]
        if args == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="lightning 2026.12.24\n", stderr="")
        if args[:2] == ["auth", "status"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "username": "lightning-agent",
                        "email": "lightning-agent@osailabs.org",
                        "user_id": "usr_ln_01",
                        "source": "keychain",
                        "teamspace": "osailabs/pretrain",
                    }
                ),
                stderr="",
            )
        if args[:2] == ["studio", "create"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"id": "st_mcp_01", "name": "exp-l4"}),
                stderr="",
            )
        if args[:2] == ["studio", "start"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "id": "st_mcp_01",
                        "name": "exp-l4",
                        "machine": state["machine"],
                        "status": "running",
                        "public_ip": "34.55.66.77",
                    }
                ),
                stderr="",
            )
        if args[:2] == ["ssh", "generate"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "Host exp-l4\n"
                    "    HostName ssh.lightning.ai\n"
                    "    User s_st_mcp_01\n"
                    "    IdentityFile ~/.ssh/lightning_ed25519\n"
                ),
                stderr="",
            )
        if args[:2] == ["studio", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    [
                        {
                            "id": "st_mcp_01",
                            "name": "exp-l4",
                            "machine": state["machine"],
                            "status": "running",
                            "interruptible": state["interruptible"],
                            "teamspace": "osailabs/pretrain",
                        }
                    ]
                ),
                stderr="",
            )
        if args[:2] == ["studio", "switch-machine"]:
            state["machine"] = args[3]
            if "--interruptible" in args:
                idx = args.index("--interruptible") + 1
                state["interruptible"] = args[idx].lower() == "true"
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {"id": "st_mcp_01", "name": "exp-l4", "machine": state["machine"]}
                ),
                stderr="",
            )
        if args[:2] == ["studio", "stop"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"status": "stopped"}), stderr=""
            )
        if args[:2] == ["studio", "files"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="lightning file sync ok\n", stderr="")
        if args[:2] == ["studio", "run-with-exit-code"]:
            remote = args[-1]
            if _LK_START_MARKER in remote:
                marker_idx = remote.find("printf %s ", remote.find(_LK_START_MARKER) + 1)
                b64_token = remote[marker_idx + len("printf %s ") :].split(" |", 1)[0].strip("'\"")
                req = json.loads(base64.b64decode(b64_token).decode("utf-8"))
                act = req.get("action")
                payload: dict[str, Any]
                if act == "ping":
                    payload = {"ok": True, "pong": True, "pid": 888}
                elif act == "shutdown":
                    payload = {"ok": True, "shutdown": True}
                else:
                    code = str(req.get("code") or "")
                    if "REISHI_LIGHTNING_BRIDGE_READY" in code:
                        payload = {
                            "ok": True,
                            "stdout": (
                                "Device: NVIDIA L4 (24.0GB)\n"
                                "REISHI_LIGHTNING_BRIDGE_READY studio=exp-l4 machine=L4 run_id=ln_mcp_run_1\n"
                            ),
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 12.0,
                            "image_png_base64": None,
                        }
                    else:
                        img_val = expected_png_b64 if req.get("capture_image", True) else None
                        payload = {
                            "ok": True,
                            "stdout": (
                                "step=10 | loss=2.40 | val_bpb=1.18 | lr=0.0003 | tokens=262144 | flops=7.5e13 | mfu=0.43 | step_ms=95.0\n"
                                "step=20 | loss=2.08 | val_bpb=1.04 | lr=0.0003 | tokens=524288 | flops=1.5e14 | mfu=0.45 | step_ms=92.0\n"
                            ),
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 38.4,
                            "image_png_base64": img_val,
                        }
                wrapped = f"{_LK_START_MARKER}{json.dumps(payload)}{_LK_END_MARKER}"
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"output": wrapped, "exit_code": 0}),
                    stderr="",
                )
            if 'base64 -d > "$KDIR/kernel.py"' in remote:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"output": "", "exit_code": 0}), stderr=""
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "output": (
                            "2x H100 80GB ok\n"
                            "step=30 | loss=1.91 | val_bpb=0.97 | lr=0.0003 | tokens=786432 | flops=2.25e14 | mfu=0.51 | step_ms=78.0\n"
                        ),
                        "exit_code": 0,
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected cmd: {cmd}")

    mgr = LightningCliManager(
        cfg,
        base_dir=base_dir,
        db=write_db,
        artifact_store=store,
        subprocess_runner=mock_runner,
    )

    try:
        with ReishiMcpService(
            cfg,
            base_dir=base_dir,
            write_db=write_db,
            telemetry=ttl_reader,
            lightning_manager=mgr,
        ) as svc:
            server = create_mcp_server(
                cfg,
                base_dir=base_dir,
                service=svc,
                trace_logger=trace_logger,
            )

            def _call(
                name: str, args: dict[str, Any]
            ) -> tuple[dict[str, Any], list[types.ImageContent]]:
                res = asyncio.run(server.call_tool(name, args))
                blocks = res.content if hasattr(res, "content") else res
                txt = [b for b in blocks if isinstance(b, types.TextContent)]
                imgs = [b for b in blocks if isinstance(b, types.ImageContent)]
                assert len(txt) == 1
                parsed = json.loads(txt[0].text)
                assert isinstance(parsed, dict)
                return parsed, imgs

            # 1. lightning_auth_status
            auth_data, _ = _call("lightning_auth_status", {})
            assert auth_data["cli_installed"] is True
            assert auth_data["authenticated"] is True
            assert auth_data["username"] == "lightning-agent"
            assert auth_data["email"] == "lightning-agent@osailabs.org"
            assert auth_data["keychain_backed"] is True
            assert auth_data["teamspace"] == "osailabs/pretrain"

            # 2. lightning_start_studio -> SSH config + kernel + .ipynb + ClusterNode + Journal
            started, _ = _call(
                "lightning_start_studio",
                {
                    "idempotency_key": "ln-start-1",
                    "studio_name": "exp-l4",
                    "machine": "L4",
                    "teamspace": "osailabs/pretrain",
                    "interruptible": True,
                    "experiment_id": exp_cand_id,
                    "run_id": active_run_id,
                    "configure_ssh": True,
                    "bootstrap_export_cell": True,
                    "create_notebook": True,
                    "session_id": "mcp-lightning-test",
                },
            )
            assert started["studio_name"] == "exp-l4"
            assert started["machine"] == "L4"
            assert started["interruptible"] is True
            assert started["ssh_host_alias"] == "reishi-lightning-exp-l4"
            assert started["ssh_command"] == "ssh reishi-lightning-exp-l4"
            assert started["bootstrap_ok"] is True
            nb_id = started["notebook_id"]
            assert isinstance(nb_id, str) and nb_id

            # Idempotent replay must not invoke subprocess_runner again
            cmds_after_start = len(recorded_cmds)
            started_replay, _ = _call(
                "lightning_start_studio",
                {
                    "idempotency_key": "ln-start-1",
                    "studio_name": "exp-l4",
                    "machine": "L4",
                },
            )
            assert started_replay == started
            assert len(recorded_cmds) == cmds_after_start

            # Verify ~/.ssh/config entry written while preserving unrelated Host
            ssh_text = ssh_cfg.read_text(encoding="utf-8")
            assert "Host keep-lightning-existing" in ssh_text
            assert "# >>> reishi-lightning-exp-l4 >>>" in ssh_text
            assert "Host reishi-lightning-exp-l4" in ssh_text

            # Verify ClusterNode, Notebook (.ipynb), and OperatorJournal entry
            with orch_db.session() as sess:
                node = sess.get(ClusterNode, "lightning-exp-l4")
                assert node is not None
                assert node.hardware_sku == "Lightning-L4"
                assert node.total_gpus == 1
                assert node.health_status == "healthy"

                nb = sess.get(Notebook, nb_id)
                assert nb is not None
                assert nb.kernel_target == "lightning:exp-l4"
                nb_doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
                assert len(nb_doc["cells"]) == 2
                assert "reishi_log_step" in "".join(nb_doc["cells"][1]["source"])
                assert "REISHI_LIGHTNING_BRIDGE_READY" in "".join(
                    nb_doc["cells"][1]["outputs"][0]["text"]
                )

                journals = list(
                    sess.execute(
                        sa.select(OperatorJournal).where(
                            OperatorJournal.session_id == "mcp-lightning-test"
                        )
                    ).scalars()
                )
                assert len(journals) == 1
                assert journals[0].action_type == "handoff_note"
                assert "exp-l4" in journals[0].summary

            # 3. lightning_list_studios
            listed, _ = _call("lightning_list_studios", {"teamspace": "osailabs/pretrain"})
            assert listed["cli_installed"] is True
            assert listed["authenticated"] is True
            assert len(listed["studios"]) == 1
            assert listed["studios"][0]["studio_name"] == "exp-l4"
            assert listed["studios"][0]["notebook_id"] == nb_id
            assert listed["studios"][0]["ssh_host_alias"] == "reishi-lightning-exp-l4"

            # 4. lightning_run_cell -> ImageContent PNG + redacted text + TTL refresh + .ipynb cell
            prev_refresh = svc.telemetry.get_lifecycle_stats()["refresh_count"]
            cell_res, cell_imgs = _call(
                "lightning_run_cell",
                {
                    "idempotency_key": "ln-cell-1",
                    "studio_name": "exp-l4",
                    "code": "reishi_log_step(10, 2.40, val_bpb=1.18)\nreishi_log_step(20, 2.08, val_bpb=1.04)",
                    "run_id": "ln_mcp_run_1",
                    "env": {"REISHI_RUN_ID": "ln_mcp_run_1"},
                    "capture_image": True,
                },
            )
            assert cell_res["mode"] == "kernel_exec"
            assert cell_res["returncode"] == 0
            assert cell_res["ingested_steps"] == 2
            assert cell_res["ingested_evals"] >= 1
            assert cell_res["notebook_id"] == nb_id
            assert cell_res["cell_index"] == 2
            assert cell_res["image_png_base64"] == (
                f"<image_content:{len(expected_png_b64)}_base64_chars>"
            )
            assert len(cell_imgs) == 1
            assert cell_imgs[0].mime_type == "image/png"
            assert base64.b64decode(cell_imgs[0].data) == _TINY_COLAB_PNG

            # Idempotent replay still returns ImageContent without mutating cached dict or re-running CLI
            cmds_after_cell = len(recorded_cmds)
            cell_replay, cell_replay_imgs = _call(
                "lightning_run_cell",
                {
                    "idempotency_key": "ln-cell-1",
                    "studio_name": "exp-l4",
                    "code": "reishi_log_step(10, 2.40, val_bpb=1.18)\nreishi_log_step(20, 2.08, val_bpb=1.04)",
                },
            )
            assert cell_replay == cell_res
            assert len(cell_replay_imgs) == 1
            assert base64.b64decode(cell_replay_imgs[0].data) == _TINY_COLAB_PNG
            assert len(recorded_cmds) == cmds_after_cell

            # DuckDB telemetry cache invalidated & refreshed immediately despite 60s TTL
            assert svc.telemetry.get_lifecycle_stats()["refresh_count"] > prev_refresh
            q_steps = svc.query_metrics_sql(
                "SELECT step, train_loss FROM step_metrics "
                "WHERE run_id = 'ln_mcp_run_1' ORDER BY step"
            )
            assert [int(r[0]) for r in q_steps["rows"]] == [10, 20]

            # 5. lightning_switch_machine -> L4 -> H100_X_2 + ClusterNode update + Journal + idempotency
            switched, _ = _call(
                "lightning_switch_machine",
                {
                    "idempotency_key": "ln-switch-1",
                    "studio_name": "exp-l4",
                    "machine": "H100_X_2",
                    "interruptible": False,
                    "session_id": "mcp-lightning-test",
                },
            )
            assert switched["studio_name"] == "exp-l4"
            assert switched["machine"] == "H100_X_2"
            assert switched["interruptible"] is False

            cmds_after_switch = len(recorded_cmds)
            switched_replay, _ = _call(
                "lightning_switch_machine",
                {
                    "idempotency_key": "ln-switch-1",
                    "studio_name": "exp-l4",
                    "machine": "H100_X_2",
                    "interruptible": False,
                },
            )
            assert switched_replay == switched
            assert len(recorded_cmds) == cmds_after_switch

            with orch_db.session() as sess:
                node_switched = sess.get(ClusterNode, "lightning-exp-l4")
                assert node_switched is not None
                assert node_switched.hardware_sku == "Lightning-H100_X_2"
                assert node_switched.total_gpus == 2

            # 6. lightning_exec -> shell command + ingests step 30 + refreshes DuckDB + appends cell 3
            prev_refresh_exec = svc.telemetry.get_lifecycle_stats()["refresh_count"]
            exec_res, _ = _call(
                "lightning_exec",
                {
                    "idempotency_key": "ln-exec-1",
                    "studio_name": "exp-l4",
                    "command": "python train_lightning.py --step 30",
                    "run_id": "ln_mcp_run_1",
                },
            )
            assert exec_res["mode"] == "studio_run"
            assert exec_res["returncode"] == 0
            assert exec_res["ingested_steps"] == 1
            assert exec_res["notebook_id"] == nb_id
            assert exec_res["cell_index"] == 3
            assert svc.telemetry.get_lifecycle_stats()["refresh_count"] > prev_refresh_exec

            cmds_after_exec = len(recorded_cmds)
            exec_replay, _ = _call(
                "lightning_exec",
                {
                    "idempotency_key": "ln-exec-1",
                    "studio_name": "exp-l4",
                    "command": "python train_lightning.py --step 30",
                },
            )
            assert exec_replay == exec_res
            assert len(recorded_cmds) == cmds_after_exec

            q_steps_after_exec = svc.query_metrics_sql(
                "SELECT step FROM step_metrics WHERE run_id = 'ln_mcp_run_1' ORDER BY step"
            )
            assert [int(r[0]) for r in q_steps_after_exec["rows"]] == [10, 20, 30]

            # Verify .ipynb now has 4 cells (header, bridge, cell with display_data PNG, shell cell)
            with orch_db.session() as sess:
                nb_updated = sess.get(Notebook, nb_id)
                assert nb_updated is not None
                nb_doc2 = json.loads(store.get_bytes(nb_updated.notebook_uri).decode("utf-8"))
                assert len(nb_doc2["cells"]) == 4
                assert any(
                    o.get("output_type") == "display_data" for o in nb_doc2["cells"][2]["outputs"]
                )
                assert "".join(nb_doc2["cells"][3]["source"]).startswith("# %% [lightning:exp-l4]")

            # 7. lightning_sync_files (upload + idempotency + download)
            local_script = tmp_path / "train_lightning.py"
            local_script.write_text("print('lightning')\n", encoding="utf-8")
            up_res, _ = _call(
                "lightning_sync_files",
                {
                    "idempotency_key": "ln-up-1",
                    "studio_name": "exp-l4",
                    "direction": "upload",
                    "local_path": str(local_script),
                    "remote_path": "train_lightning.py",
                    "teamspace": "osailabs/pretrain",
                },
            )
            assert up_res["ok"] is True
            assert up_res["direction"] == "upload"
            assert up_res["studio_name"] == "exp-l4"

            cmds_after_up = len(recorded_cmds)
            up_replay, _ = _call(
                "lightning_sync_files",
                {
                    "idempotency_key": "ln-up-1",
                    "studio_name": "exp-l4",
                    "direction": "upload",
                    "local_path": str(local_script),
                    "remote_path": "train_lightning.py",
                },
            )
            assert up_replay == up_res
            assert len(recorded_cmds) == cmds_after_up

            local_ckpt = tmp_path / "ln_model.pt"
            down_res, _ = _call(
                "lightning_sync_files",
                {
                    "idempotency_key": "ln-down-1",
                    "studio_name": "exp-l4",
                    "direction": "download",
                    "local_path": str(local_ckpt),
                    "remote_path": "checkpoints/model.pt",
                },
            )
            assert down_res["ok"] is True
            assert down_res["direction"] == "download"

            # 8. lightning_stop_studio (restart_only=True, then full stop + idempotency)
            restart_res, _ = _call(
                "lightning_stop_studio",
                {
                    "idempotency_key": "ln-restart-1",
                    "studio_name": "exp-l4",
                    "restart_only": True,
                    "session_id": "mcp-lightning-test",
                },
            )
            assert restart_res["restarted"] is True

            stop_res, _ = _call(
                "lightning_stop_studio",
                {
                    "idempotency_key": "ln-stop-1",
                    "studio_name": "exp-l4",
                    "restart_only": False,
                    "remove_ssh_config": True,
                    "session_id": "mcp-lightning-test",
                },
            )
            assert stop_res["stopped"] is True
            assert stop_res["ssh_config_removed"] is True
            assert stop_res["cluster_node_offline"] is True

            cmds_after_stop = len(recorded_cmds)
            stop_replay, _ = _call(
                "lightning_stop_studio",
                {
                    "idempotency_key": "ln-stop-1",
                    "studio_name": "exp-l4",
                    "restart_only": False,
                },
            )
            assert stop_replay == stop_res
            assert len(recorded_cmds) == cmds_after_stop

            # Verify ~/.ssh/config block removed while keeping unrelated Host
            ssh_after = ssh_cfg.read_text(encoding="utf-8")
            assert "reishi-lightning-exp-l4" not in ssh_after
            assert "Host keep-lightning-existing" in ssh_after

            # Verify ClusterNode marked offline and all 4 OperatorJournal entries recorded
            with orch_db.session() as sess:
                node_after = sess.get(ClusterNode, "lightning-exp-l4")
                assert node_after is not None
                assert node_after.health_status == "offline"
                assert node_after.free_gpus == 0

                journals_after = list(
                    sess.execute(
                        sa.select(OperatorJournal).where(
                            OperatorJournal.session_id == "mcp-lightning-test"
                        )
                    ).scalars()
                )
                assert len(journals_after) == 4
                assert any("Started Lightning.ai Studio" in j.summary for j in journals_after)
                assert any("Switched Lightning.ai Studio" in j.summary for j in journals_after)
                assert any(
                    "Restarted kernel for Lightning.ai Studio" in j.summary for j in journals_after
                )
                assert any("Stopped Lightning.ai Studio" in j.summary for j in journals_after)
    finally:
        trace_logger.close()
        ttl_reader.close()
        write_db.dispose()
        orch_db.dispose()

    # Verify all 8 lightning_* MCP tools were trace-logged with exact categories & stripped PNG
    traces = read_mcp_traces(cfg, base_dir=base_dir, include_remote=False)
    by_tool: dict[str, list[Any]] = {}
    for rec in traces:
        by_tool.setdefault(rec.tool_name, []).append(rec)

    assert by_tool["lightning_auth_status"][0].tool_category == "observe"
    assert by_tool["lightning_list_studios"][0].tool_category == "observe"
    for exec_tool in (
        "lightning_start_studio",
        "lightning_switch_machine",
        "lightning_run_cell",
        "lightning_exec",
        "lightning_sync_files",
        "lightning_stop_studio",
    ):
        assert by_tool[exec_tool][0].tool_category == "execution"
        assert by_tool[exec_tool][0].status == "ok"
        assert by_tool[exec_tool][0].idempotency_key is not None

    run_cell_trace_resp = by_tool["lightning_run_cell"][0].response
    assert isinstance(run_cell_trace_resp, list)
    assert run_cell_trace_resp[0]["type"] == "image"
    assert run_cell_trace_resp[0]["omitted_base64_chars"] == len(expected_png_b64)


def test_integrity_linter_and_learning_mcp_tools(tmp_path: Path) -> None:
    env = _seed_populated_env(tmp_path)
    cfg = env["cfg"]
    base_dir = env["base_dir"]
    orch_db: DatabaseManager = env["orch_db"]
    exp_cand_id: str = env["exp_cand_id"]
    active_run_id: str = env["active_run_id"]
    trace_logger = McpTraceLogger(cfg, base_dir=base_dir, session_id="sess_integrity_mcp")

    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as svc:
            server = create_mcp_server(
                cfg,
                base_dir=base_dir,
                service=svc,
                trace_logger=trace_logger,
            )

            def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
                res = asyncio.run(server.call_tool(name, args))
                blocks = res.content if hasattr(res, "content") else res
                txt = [b for b in blocks if isinstance(b, types.TextContent)]
                assert len(txt) == 1
                parsed = json.loads(txt[0].text)
                assert isinstance(parsed, dict)
                return parsed

            # 1. Inline self-check hook on update_run_summary automatically catches overstated M_FLOP
            #    and impossible all_in_flops < direct_flops!
            upd_run = _call(
                "update_run_summary",
                {
                    "idempotency_key": "int-upd-bogus-1",
                    "run_id": active_run_id,
                    "status": "completed",
                    "realized_tokens": 1_800_000_000,
                    "direct_flops": 1.6e18,
                    "all_in_flops": 1.2e18,  # impossible: < direct_flops
                    "wallclock_gpu_hours": 2.5,
                    "final_uncheatable_bpb": 0.58,
                    "m_flop": 9.5,  # grossly overstated vs active FrontierAnchor
                },
            )
            assert "integrity_audit" in upd_run
            run_inline = upd_run["integrity_audit"]
            assert run_inline["trust_status"] == "suspect"
            assert run_inline["critical_count"] >= 2
            run_inline_rules = {f["rule_id"] for f in run_inline["top_findings"]}
            assert "PHYS_ALL_IN_LT_DIRECT_FLOPS" in run_inline_rules
            assert "M_FLOP_OVERSTATED_VS_ANCHOR" in run_inline_rules

            # 2. Inline self-check hook on get_run_digest surfaces the integrity summary
            digest = _call("get_run_digest", {"run_id": active_run_id})
            assert "integrity_audit" in digest
            assert digest["integrity_audit"]["trust_status"] == "suspect"
            assert digest["integrity_audit"]["critical_count"] >= 2

            # 3. Inline self-check hook on archive_record_verdict catches bogus prose claims
            #    ("zero NaNs" despite recorded loss_anomaly + overstated M_FLOP=25.0x vs 9.5x)
            verdict_res = _call(
                "archive_record_verdict",
                {
                    "idempotency_key": "int-verdict-bogus-1",
                    "experiment_id": exp_cand_id,
                    "verdict": "confirmed",
                    "diagnosis": (
                        "Completely stable training with zero NaNs and achieved M_FLOP=25.0x!"
                    ),
                },
            )
            assert "integrity_audit" in verdict_res
            exp_inline = verdict_res["integrity_audit"]
            assert exp_inline["trust_status"] == "suspect"
            assert exp_inline["critical_count"] >= 2
            exp_inline_rules = {f["rule_id"] for f in exp_inline["top_findings"]}
            assert "CLAIM_ZERO_NAN_CONTRADICTION" in exp_inline_rules
            assert "CLAIM_MULTIPLIER_CONTRADICTS_RUNS" in exp_inline_rules

            # 4. audit_run_integrity & audit_experiment_integrity (by UUID and short_code)
            run_audit = _call(
                "audit_run_integrity",
                {"run_id": active_run_id, "include_info": True},
            )
            assert run_audit["entity_type"] == "run"
            assert run_audit["entity_id"] == active_run_id
            assert run_audit["trust_status"] == "suspect"
            assert run_audit["critical_count"] >= 2
            overstated_finding = next(
                f for f in run_audit["findings"] if f["rule_id"] == "M_FLOP_OVERSTATED_VS_ANCHOR"
            )

            exp_short_code = verdict_res["short_code"]
            exp_audit = _call(
                "audit_experiment_integrity",
                {"experiment_id_or_code": exp_short_code, "include_info": True},
            )
            assert exp_audit["entity_type"] == "experiment"
            assert exp_audit["entity_id"] == exp_cand_id
            assert exp_audit["trust_status"] == "suspect"
            zero_nan_finding = next(
                f for f in exp_audit["findings"] if f["rule_id"] == "CLAIM_ZERO_NAN_CONTRADICTION"
            )

            # 5. audit_archive_integrity with learn=True and persist_alerts=True
            arch_report = _call(
                "audit_archive_integrity",
                {
                    "include_info": False,
                    "include_dismissed": False,
                    "persist_alerts": True,
                    "learn": True,
                    "limit_findings": 100,
                },
            )
            assert arch_report["total_experiments_audited"] >= 2
            assert arch_report["total_runs_audited"] >= 2
            assert arch_report["critical_count"] >= 4
            assert arch_report["suspect_count"] >= 2
            assert arch_report["overall_trust_score"] < 100.0
            assert len(arch_report["persisted_alert_ids"]) >= 1
            assert arch_report["learned_model"]["total_scans_learned"] >= 1

            # 6. record_integrity_feedback: confirmed_catch boosts precision; false_positive dismisses
            fb_tp = _call(
                "record_integrity_feedback",
                {
                    "idempotency_key": "int-fb-tp-1",
                    "finding_id": overstated_finding["finding_id"],
                    "rule_id": overstated_finding["rule_id"],
                    "entity_type": "run",
                    "entity_id": active_run_id,
                    "verdict": "confirmed_catch",
                    "note": "Verified overstated multiplier against anchor.",
                    "recorded_by": "skeptic-agent",
                },
            )
            assert fb_tp["feedback"]["verdict"] == "confirmed_catch"
            assert fb_tp["rule_calibration"]["true_positives"] == 1
            assert fb_tp["rule_calibration"]["precision"] > 0.75
            assert fb_tp["dismissed_findings_count"] == 0

            # Idempotent replay returns identical record without incrementing TP again
            fb_tp_replay = _call(
                "record_integrity_feedback",
                {
                    "idempotency_key": "int-fb-tp-1",
                    "finding_id": overstated_finding["finding_id"],
                    "rule_id": overstated_finding["rule_id"],
                    "entity_type": "run",
                    "entity_id": active_run_id,
                    "verdict": "confirmed_catch",
                },
            )
            assert fb_tp_replay == fb_tp

            fb_fp = _call(
                "record_integrity_feedback",
                {
                    "idempotency_key": "int-fb-fp-1",
                    "finding_id": zero_nan_finding["finding_id"],
                    "rule_id": zero_nan_finding["rule_id"],
                    "entity_type": "experiment",
                    "entity_id": exp_cand_id,
                    "verdict": "false_positive",
                    "note": "Intentional test dismissal.",
                },
            )
            assert fb_fp["rule_calibration"]["false_positives"] == 1
            assert fb_fp["rule_calibration"]["precision"] < 0.75
            assert fb_fp["dismissed_findings_count"] == 1

            arch_after_dismiss = _call(
                "audit_archive_integrity",
                {"include_dismissed": False, "learn": False},
            )
            assert arch_after_dismiss["dismissed_count"] == 1
            assert all(
                f["finding_id"] != zero_nan_finding["finding_id"]
                for f in arch_after_dismiss["findings"]
            )
            arch_with_dismissed = _call(
                "audit_archive_integrity",
                {"include_dismissed": True, "learn": False},
            )
            dismissed_entry = next(
                f
                for f in arch_with_dismissed["findings"]
                if f["finding_id"] == zero_nan_finding["finding_id"]
            )
            assert dismissed_entry["dismissed_as"] == "false_positive"

            # 7. teach_integrity_rule: teach a project-specific rule and verify immediate enforcement
            taught = _call(
                "teach_integrity_rule",
                {
                    "idempotency_key": "int-rule-1",
                    "rule_id": "require_min_wallclock_10h",
                    "title": "Completed T1 runs must exceed 10 GPU-hours",
                    "field_name": "wallclock_gpu_hours",
                    "operator": "gte",
                    "threshold_value": 10.0,
                    "target": "run",
                    "severity": "warning",
                    "when_tier": "T1_proxy",
                    "rationale": "Prevent under-cooked proxy claims.",
                    "created_by": "lead-scientist",
                },
            )
            assert taught["rule"]["rule_id"] == "require_min_wallclock_10h"
            assert taught["total_custom_rules"] == 1

            taught_replay = _call(
                "teach_integrity_rule",
                {
                    "idempotency_key": "int-rule-1",
                    "rule_id": "require_min_wallclock_10h",
                    "title": "Completed T1 runs must exceed 10 GPU-hours",
                    "field_name": "wallclock_gpu_hours",
                    "operator": "gte",
                    "threshold_value": 10.0,
                },
            )
            assert taught_replay == taught

            run_audit_after_rule = _call(
                "audit_run_integrity",
                {"run_id": active_run_id, "include_info": False},
            )
            custom_matches = [
                f
                for f in run_audit_after_rule["findings"]
                if f["rule_id"] == "CUSTOM_require_min_wallclock_10h"
            ]
            assert len(custom_matches) == 1
            assert custom_matches[0]["category"] == "custom_rule"
            assert custom_matches[0]["layer"] == "learned"
    finally:
        trace_logger.close()
        orch_db.dispose()

    # Verify MCP trace classification for all 5 new integrity tools
    traces = read_mcp_traces(cfg, base_dir=base_dir, include_remote=False)
    by_tool: dict[str, list[Any]] = {}
    for rec in traces:
        by_tool.setdefault(rec.tool_name, []).append(rec)

    for obs_tool in (
        "audit_archive_integrity",
        "audit_run_integrity",
        "audit_experiment_integrity",
    ):
        assert by_tool[obs_tool][0].tool_category == "observe"
        assert by_tool[obs_tool][0].status == "ok"

    for auto_tool in ("record_integrity_feedback", "teach_integrity_rule"):
        assert by_tool[auto_tool][0].tool_category == "autopilot"
        assert by_tool[auto_tool][0].status == "ok"
        assert by_tool[auto_tool][0].idempotency_key is not None
