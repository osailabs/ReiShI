"""Wave 4 end-to-end full-loop RSI integration test spanning all 10 packages."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient

from reishi.api import create_app
from reishi.common import (
    RunStatus,
    RunTier,
    load_config,
)
from reishi.connectors import (
    ExternalLiteratureIngester,
    GitHubConnector,
    HFArtifactPublisher,
    HFModelCardMetadata,
    parse_arxiv_atom_xml,
)
from reishi.corpus import BadBatchForensicsIndex, BatchDocumentRef
from reishi.eval import (
    AttentionLengthBucket,
    audit_multi_length_attention_parity,
    compute_kv_bytes_per_token,
    evaluate_micro_probes,
    evaluate_ptq_sensitivity,
    generate_micro_probe_suite,
    plan_suite_rotation_back_evals,
    run_inference_benchmark,
)
from reishi.orchestrator import (
    ArchiveDecisionPoint,
    ArchiveSurrogatePrior,
    AsyncSuccessiveHalvingScheduler,
    CalibrationCanaryManager,
    HeterogeneousPoolRouter,
    MultiAgentOrchestrator,
    OperatorEvaluationEngine,
    OperatorVersionCreate,
    OptLrSweepController,
    PortfolioCoordinator,
    PromotionPipeline,
    SearchDimension,
    TransferDriftMonitor,
    audit_baseline_fairness,
    compute_thread_saturation,
    evaluate_zone_b_replay,
    ingest_literature_batch_to_archive,
    plan_capability_lifecycle_stage,
    plan_execution_lane,
)
from reishi.sdk import JaxStepHookAdapter, TorchStepHookAdapter, TrainingTelemetrySession
from reishi.storage import (
    ArchiveRepository,
    ClusterNode,
    DatabaseManager,
    DatabaseRole,
    DatasetSnapshotCreate,
    DuckDBTelemetryReader,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ParquetTelemetryWriter,
    RunCreate,
    RunSummaryUpdate,
    TelemetrySpoolFlusher,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

_SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2612.01234v1</id>
    <title>Muon-QK: Orthogonalized Updates with QK-Norm for Stable FP8 Pretraining</title>
    <summary>Combining Muon orthogonalized updates with QK-norm eliminates attention logit spikes in FP8.</summary>
    <author><name>OSAI Research</name></author>
    <published>2026-12-20T00:00:00Z</published>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2612.01234"/>
  </entry>
</feed>
"""


def test_wave4_closed_loop_two_level_rsi_e2e(tmp_path: Path) -> None:
    """Exercise Literature -> Prior-Art -> Autonomous Cycle -> Routing -> Hooks -> Evals -> Skeptic -> Promotion -> Transfer Drift -> Operator Replay -> GitHub/HF -> Web API."""
    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    # 1. External literature ingestion -> distilled hypothesis -> persisted feed + idea_inbox
    lit_items = parse_arxiv_atom_xml(_SAMPLE_ARXIV_ATOM)
    assert len(lit_items) == 1
    with ExternalLiteratureIngester() as ingester:
        lit_batch = ingester.distill_items(lit_items, use_llm=False)
    assert len(lit_batch.distilled_hypotheses) == 1

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        db.create_schema()
        archive = ArchiveRepository(db)

        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="uncheatable_v1",
                suite_kind="uncheatable",
                manifest_sha256="a" * 64,
            )
        )
        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="uncheatable_v2_rotated",
                suite_kind="uncheatable",
                manifest_sha256="b" * 64,
            )
        )
        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="exec_code_math_v1",
                suite_kind="execution_verified",
                manifest_sha256="c" * 64,
            )
        )
        archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id="ds_wave4_v1",
                name="Wave 4 Pretrain Mix",
                tokenizer_id="osai-tok-v1",
                tokenizer_hash="d" * 64,
                total_tokens=1_000_000_000,
                mixture_spec={"code": 0.6, "math": 0.4},
            )
        )
        archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash="fp_wave4_001",
                hardware_sku="8xH100-SXM5-80GB",
                gpu_count=8,
                interconnect="nvlink",
                container_digest="sha256:wave4",
                framework_version="jax-0.5",
                driver_or_runtime_version="cuda-12.6",
                dataset_snapshot_id="ds_wave4_v1",
                tokenizer_hash="d" * 64,
                eval_harness_sha="e" * 64,
                dataloader_seed=42,
                is_calibrated=False,
            )
        )

        # Calibration canary detects uncalibrated fingerprint, then clears after calibration
        canary = CalibrationCanaryManager(db)
        assert canary.check_fingerprint("fp_wave4_001").canary_required is True
        canary.mark_calibrated("fp_wave4_001")
        assert canary.check_fingerprint("fp_wave4_001").canary_required is False

        # Register heterogeneous nodes (Colab T4 + Flagship H100) and verify routing
        with db.session() as sess:
            sess.add(
                ClusterNode(
                    node_id="colab-t4-01",
                    connector_kind="colab_pull",
                    dispatch_mode="pull_ephemeral",
                    hardware_sku="1xT4-16GB",
                    allowed_tiers=["T0_probe", "opt_lr_sweep", "T1_proxy"],
                    total_gpus=1,
                    free_gpus=1,
                    gpu_cost_per_hour_usd=0.25,
                    free_disk_gb=200.0,
                    session_expires_at=now + timedelta(hours=6),
                    health_status="healthy",
                    last_heartbeat_at=now,
                )
            )
            sess.add(
                ClusterNode(
                    node_id="h100-flagship-01",
                    connector_kind="bare_metal",
                    dispatch_mode="push",
                    hardware_sku="8xH100-SXM5-80GB",
                    allowed_tiers=["T0_probe", "T2_sweep", "T3_validation"],
                    total_gpus=8,
                    free_gpus=8,
                    gpu_cost_per_hour_usd=2.50,
                    free_disk_gb=800.0,
                    health_status="healthy",
                    last_heartbeat_at=now,
                )
            )

        router = HeterogeneousPoolRouter(cfg, db)
        assert router.select_node(RunTier.T0_PROBE, now=now).node_id == "colab-t4-01"
        assert router.select_node(RunTier.T3_VALIDATION, now=now).node_id == "h100-flagship-01"

        # Persist literature batch -> idea_inbox -> run autonomous MultiAgentOrchestrator cycle
        persisted = ingest_literature_batch_to_archive(db, archive, lit_batch)
        assert persisted.feed_items_stored == 1
        assert persisted.ideas_enqueued == 1

        # 2. Inner-loop opt_lr_sweep + ASHA + Portfolio + Lifecycle Fairness + Flywheel
        sweep = OptLrSweepController([SearchDimension(name="lr", low=1e-4, high=1e-2, log_scale=True)], seed=7)
        suggested = sweep.suggest_configs(3)
        assert len(suggested) == 3
        asha = AsyncSuccessiveHalvingScheduler(min_resource=100.0, max_resource=900.0, reduction_factor=3)
        asha.record_observation("a1", 100.0, 2.5)
        asha.record_observation("a2", 100.0, 1.8)
        asha.record_observation("a3", 100.0, 2.2)
        assert asha.decide_arm("a2") == "promote"
        assert asha.decide_arm("a1") == "prune"

        portfolio = PortfolioCoordinator(cfg).plan_portfolio(
            [{"arm": i, "estimated_gpu_hours": 2.0} for i in range(4)],
            min_tokens=1_000_000,
            max_tokens=9_000_000,
        )
        assert len(portfolio.arms) == 4
        fairness = audit_baseline_fairness(
            candidate_tokens=10_000_000,
            reference_tokens=10_000_000,
            candidate_n_active=500_000,
            candidate_schedule_phase="decayed",
            reference_schedule_phase="decayed",
            lr_tuned=True,
        )
        lane_plan = plan_execution_lane(
            RunTier.T3_VALIDATION,
            is_attention_or_arch_change=True,
            fairness_audit=fairness,
            cfg=cfg,
        )
        assert lane_plan.require_skeptic_audit is True
        assert lane_plan.require_multi_length_audit is True

        stage_plan = plan_capability_lifecycle_stage(
            "posttrain_rlvr",
            base_run_id="run_wave4_001",
            direct_flops=1.0e19,
            upstream_prep_flops=5.0e17,
            target_tokens=50_000_000,
            target_context_len=32768,
            recursion_depth=1,
            verifier_type="execution_verified",
            real_token_frac=0.5,
            cfg=cfg,
        )
        assert stage_plan.flywheel_passed is True
        assert stage_plan.amortized_all_in_flops > 1.0e19

        # 3. Autonomous cycle spawns experiment from literature idea_inbox
        with DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path) as reader:
            orchestrator = MultiAgentOrchestrator(cfg, db, archive)
            cycle = orchestrator.run_autonomous_cycle(reader)
        assert cycle.action_taken == "queued_experiment"
        assert cycle.experiment_id is not None

        run_id = "run_wave4_001"
        archive.create_run(
            RunCreate(
                run_id=run_id,
                experiment_id=cycle.experiment_id,
                fingerprint_hash="fp_wave4_001",
                dataset_snapshot_id="ds_wave4_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="8xH100-SXM5-80GB",
                tier=RunTier.T3_VALIDATION,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=10_000_000,
                status=RunStatus.RUNNING,
            )
        )

        # 4. SDK Lazy PyTorch & JAX Hooks + Micro-Probes + Inference/PTQ + Multi-Length Audit
        class _DuckTensor:
            def __init__(self, arr: np.ndarray[Any, Any]) -> None:
                self._arr = arr

            def detach(self) -> _DuckTensor:
                return self

            def cpu(self) -> _DuckTensor:
                return self

            def numpy(self) -> np.ndarray[Any, Any]:
                return self._arr

        with TrainingTelemetrySession(
            cfg,
            run_id=run_id,
            base_dir=tmp_path,
            auto_flush=False,
            probe_gpu=False,
            register_wakeup=False,
        ) as sdk_sess:
            sdk_sess.log_step(
                10,
                tokens_seen=10_000_000,
                direct_flops=6.0e18,
                all_in_flops=6.2e18,
                wallclock_gpu_hours=2.0,
                lr=1.0e-3,
                train_loss=1.9,
                train_bpb=0.45,
                val_bpb_overall=0.46,
            )
            w = np.eye(4, dtype=np.float64) * 0.5
            g = np.eye(4, dtype=np.float64) * 0.05
            torch_adapter = TorchStepHookAdapter(sdk_sess, precision_every_n=10, spectrum_every_n=10)
            t_counts = torch_adapter.log_module_step(
                10,
                [("blocks.0.attn.q_proj.weight", _DuckTensor(w))],
                named_grads={"blocks.0.attn.q_proj.weight": _DuckTensor(g)},
                optimizer_name="muon",
                effective_lr=1.0e-3,
            )
            assert t_counts["weight_spectrum_metrics"] == 1
            assert t_counts["precision_metrics"] == 1

            jax_adapter = JaxStepHookAdapter(sdk_sess, precision_every_n=10, spectrum_every_n=10)
            j_counts = jax_adapter.log_pytree_step(
                10,
                {"blocks": {"1": {"mlp": {"kernel": w}}}},
                {"blocks": {"1": {"mlp": {"kernel": g}}}},
            )
            assert j_counts["layer_metrics"] == 1

        # Micro-probes, Inference/PTQ benchmark, and Attention Multi-Length Parity
        probes = generate_micro_probe_suite(examples_per_kind=4, seed=42)
        with ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path) as writer:
            probe_report = evaluate_micro_probes(
                probes,
                lambda _prompt, _tok: (-0.05, True),
                run_id=run_id,
                step=10,
                telemetry_writer=writer,
            )
            assert probe_report.overall_accuracy == 1.0

            kv_bytes = compute_kv_bytes_per_token(n_layers=12, n_kv_heads=4, head_dim=64)
            ptq = evaluate_ptq_sensitivity(
                np.random.default_rng(42).standard_normal((32, 32)),
                lambda wq: (400.0 + float(np.sum((wq - wq.mean()) ** 2)) * 1e-4, 1000),
            )
            assert len(ptq) == 4
            inf_res = run_inference_benchmark(
                run_id=run_id,
                hardware_sku="8xH100-SXM5-80GB",
                serving_engine="vllm",
                batch_size=4,
                context_len=4096,
                prefill_fn=lambda: None,
                decode_step_fn=lambda: None,
                model_active_params=100_000_000,
                kv_bytes_per_token=kv_bytes,
                quant_scheme="fp8_e4m3",
                ptq_bpb_delta=ptq[0].ptq_bpb_delta,
                telemetry_writer=writer,
            )
            assert inf_res.kv_cache_gb is not None and inf_res.kv_cache_gb > 0.0
        TelemetrySpoolFlusher.from_config(cfg, base_dir=tmp_path).flush_once()

        attn_audit = audit_multi_length_attention_parity(
            [
                AttentionLengthBucket(context_len=4096, bpb=0.46, retrieval_acc=0.95),
                AttentionLengthBucket(context_len=16384, bpb=0.47, retrieval_acc=0.92),
                AttentionLengthBucket(context_len=32768, bpb=0.48, retrieval_acc=0.89),
                AttentionLengthBucket(context_len=65536, bpb=0.49, retrieval_acc=0.86),
            ],
            kv_or_state_bytes_per_token=kv_bytes,
            max_kv_bytes_per_token=kv_bytes * 2,
        )
        assert attn_audit.passed is True

        # Complete run -> Skeptic audit -> Promotion -> Suite Rotation Back-Eval check
        archive.update_run(
            run_id,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=10_000_000,
                direct_flops=6.0e18,
                all_in_flops=6.2e18,
                wallclock_gpu_hours=2.0,
                final_uncheatable_bpb=0.46,
                checkpoint_uri="local://checkpoints/run_wave4_001.bin",
            ),
        )
        with DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path) as reader:
            skeptic = orchestrator.run_adversarial_skeptic_audit(
                run_id, telemetry_reader=reader
            )
            assert skeptic.verdict == "approve_promotion"

            promo = PromotionPipeline(
                cfg, db, archive, trajectory_dir=tmp_path / "trajectories"
            ).promote_candidate(
                run_id,
                eval_suite_id="uncheatable_v1",
                curve_fit_params={"e": 0.25, "a": 15.0, "alpha": 0.08},
                interpolated_surface={"6e18": 0.46},
                noise_model_params={"stderr": 0.005},
                incremental_m_flop=1.30,
                incremental_m_wallclock=1.25,
            )
            assert promo.promoted is True

            back_eval = plan_suite_rotation_back_evals(db, reader, suite_kind="uncheatable")
            missing_suites = {j.missing_eval_suite_id for j in back_eval.jobs}
            assert "uncheatable_v2_rotated" in missing_suites

        # 5. Transfer Drift + Meta-Efficiency + Operator Replay + Zone B Replay + Saturation + Surrogate
        monitor = TransferDriftMonitor(db)
        drift = monitor.evaluate_transfer_drift(
            proxy_values=[0.55, 0.50, 0.46, 0.42],
            downstream_values=[0.40, 0.52, 0.65, 0.78],
            proxy_metric="uncheatable_v1",
            downstream_suite="exec_code_math_v1",
        )
        assert drift.drift_detected is False
        reg_matrix = monitor.check_capability_regression_matrix(
            {"code": 0.70, "math": 0.60}, {"code": 0.74, "math": 0.61}
        )
        assert reg_matrix.passed is True
        meta_eff = monitor.compute_meta_efficiency_snapshot(cfg, operator_api_cost_usd=5.0)
        assert meta_eff.rsi_log_m_flop_per_week > 0.0

        op_engine = OperatorEvaluationEngine(db)
        op_v1 = op_engine.register_operator_version(
            OperatorVersionCreate(
                label="op-v1",
                model_provider="acp_agy",
                model_name="helium",
                prompt_hash="h1",
                code_git_sha="1" * 40,
            )
        )
        op_v2 = op_engine.register_operator_version(
            OperatorVersionCreate(
                label="op-v2",
                model_provider="acp_agy",
                model_name="neon",
                prompt_hash="h2",
                code_git_sha="2" * 40,
                parent_operator_id=op_v1.operator_version_id,
            )
        )
        replay = op_engine.run_offline_archive_replay(
            [
                ArchiveDecisionPoint(
                    snapshot_id="s1",
                    candidate_actions=["a", "b"],
                    ground_truth_best_action="b",
                    action_rewards={"a": 0.1, "b": 0.9},
                )
            ],
            candidate_policy=lambda dp: dp.ground_truth_best_action,
            incumbent_policy=lambda _dp: "a",
            candidate_operator_id=op_v2.operator_version_id,
            incumbent_operator_id=op_v1.operator_version_id,
        )
        assert replay.promote_operator is True

        z_b = evaluate_zone_b_replay(
            ["packages/orchestrator/surrogates/prior.py"],
            cfg,
            baseline_scores=[0.70, 0.72],
            candidate_scores=[0.80, 0.82],
        )
        assert z_b.passed is True

        sat = compute_thread_saturation(db)
        assert sat.axis_entropy_bits >= 0.0
        surrogate = ArchiveSurrogatePrior(min_runs_to_fit=1).fit_from_archive(db)
        assert surrogate.is_fitted is True

        # 6. GitHub graduation PR & HF dry-run publish plan
        def _gh_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/pulls"):
                return httpx.Response(
                    201,
                    json={"number": 42, "title": "Graduate Muon-QK", "html_url": "https://github.com/osailabs/model1-recipe/pull/42", "state": "open"},
                )
            return httpx.Response(404, json={})

        with GitHubConnector(token="tok", transport=httpx.MockTransport(_gh_handler)) as gh:
            body = gh.format_graduation_pr_body(
                experiment_short_code="EXP-0001",
                run_id=run_id,
                axis="optimizer_schedule",
                m_flop=1.30,
                m_wallclock=1.25,
                bpb=0.46,
                summary="Promoted Muon-QK",
                skeptic_summary=skeptic.summary,
            )
            pr = gh.open_graduation_pr(title="Graduate Muon-QK", head_branch="exp/muon-qk", body=body)
            assert pr.number == 42

        ckpt_file = tmp_path / "weights.safetensors"
        ckpt_file.write_bytes(b"safetensors-header-wave4")
        with HFArtifactPublisher() as pub:
            plan = pub.build_publish_plan(
                "OSAILABS/model1-wave4",
                [ckpt_file],
                card_meta=HFModelCardMetadata(
                    model_name="Model1 Wave4",
                    repo_id="OSAILABS/model1-wave4",
                    base_git_sha="1" * 40,
                    run_id=run_id,
                    experiment_short_code="EXP-0001",
                    eval_suite_id="uncheatable_v1",
                    bpb=0.46,
                    m_flop=1.30,
                    m_wallclock=1.25,
                ),
            )
            receipt = pub.publish(plan, dry_run=True)
            assert receipt.dry_run is True
            assert "README.md" in receipt.sha256_by_file

        # 7. FastAPI Wave 4 drill-down endpoints (/api/views/headroom, /api/views/compare, /api/runs/.../anomalies/...)
        with BadBatchForensicsIndex(tmp_path / "data" / "forensics") as f_idx:
            f_idx.record_batch(
                run_id,
                10,
                [BatchDocumentRef(doc_id="doc_spike_1", shard_uri="s3://b/s1", domain="code", token_count=512, mean_nll=9.9)],
            )

    app = create_app(cfg, base_dir=tmp_path)
    with TestClient(app) as client:
        h_resp = client.get("/api/views/headroom")
        assert h_resp.status_code == 200
        assert h_resp.json()["latest_meta_efficiency"] is not None
        assert h_resp.json()["latest_transfer_drift"] is not None

        c_resp = client.get(f"/api/views/compare?run_ids={run_id}&x_axis=tokens")
        assert c_resp.status_code == 200
        assert len(c_resp.json()["series"]) == 1

        a_resp = client.get(f"/api/runs/{run_id}/anomalies/10")
        assert a_resp.status_code == 200
        assert a_resp.json()["suspect_documents"][0]["doc_id"] == "doc_spike_1"
