"""Wave 3 end-to-end full-stack integration test spanning all 10 packages + compiled web SPA."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient

from reishi.api import create_app
from reishi.cli.ingest import run_warm_start_ingest
from reishi.common import (
    RunStatus,
    load_config,
)
from reishi.connectors import HuggingFaceConnector
from reishi.eval import SealedAuditWorker
from reishi.mcp import ReishiMcpService, create_mcp_server
from reishi.orchestrator import (
    PromotionPipeline,
    ReishiDaemon,
    compute_headroom_attribution,
    run_kernel_benchmark,
)
from reishi.sdk import TrainingTelemetrySession
from reishi.storage import (
    ArchiveRepository,
    DatabaseManager,
    DatabaseRole,
    DatasetSnapshotCreate,
    DuckDBTelemetryReader,
    EnvFingerprintCreate,
    ParquetTelemetryWriter,
    RunSummaryUpdate,
    TelemetrySpoolFlusher,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _seed_mock_recipe_repo(recipe_dir: Path) -> None:
    exp_dir = recipe_dir / "experiments" / "muon_qknorm_v1"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "README.md").write_text(
        "# Muon + QK-Norm Trunk\n\nImproves pretraining BPB per FLOP via orthogonal updates.\n",
        encoding="utf-8",
    )
    (exp_dir / "config.toml").write_text("optimizer = 'muon'\nqk_norm = true\n", encoding="utf-8")

    baselines_dir = recipe_dir / "evals" / "pretrain-eval" / "results" / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    (baselines_dir / "ext_baselines.json").write_text(
        json.dumps(
            {
                "model_id": "deepseek_v3_ref",
                "display_name": "DeepSeek-V3 Ref",
                "organization": "DeepSeek",
                "eval_suite_id": "uncheatable_code_v1",
                "tokens_provenance": "published",
                "estimated_pretraining_flops": 2.0e20,
                "bpb": 0.42,
            }
        ),
        encoding="utf-8",
    )


def _mock_hf_connector() -> HuggingFaceConnector:
    def _handler(request: httpx.Request) -> httpx.Response:
        if "/api/models" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "OSAILABS/model1-quality-classifier-v1",
                        "sha": "a" * 40,
                        "tags": ["classifier", "text-classification"],
                        "pipeline_tag": "text-classification",
                    }
                ],
            )
        if "/api/datasets" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "OSAILABS/model1-pretrain-code",
                        "sha": "b" * 40,
                        "tags": ["code"],
                        "cardData": {"total_tokens": 50_000_000},
                    }
                ],
            )
        return httpx.Response(404, json={})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    return HuggingFaceConnector(org="OSAILABS", client=client)


def test_wave3_full_platform_e2e(tmp_path: Path) -> None:
    """Verify Ingest -> MCP -> Relay -> Kernel Bench -> Headroom -> Promotion -> Daemon -> API -> Web SPA."""
    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    recipe_dir = tmp_path / "model1-recipe"
    _seed_mock_recipe_repo(recipe_dir)

    # 1. Warm-Start Ingest (CLI + Connectors + Archive)
    with _mock_hf_connector() as hf_conn:
        ingest_report = run_warm_start_ingest(
            cfg,
            recipe_path=recipe_dir,
            include_hf=True,
            hf_connector=hf_conn,
            base_dir=tmp_path,
        )
    assert ingest_report.experiments_created == 1
    assert ingest_report.external_models_upserted == 1
    assert ingest_report.hf_assets_upserted == 2
    assert ingest_report.dataset_snapshots_upserted == 1

    # Seed an env fingerprint and dataset snapshot for live MCP run submission
    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as orch_db:
        archive = ArchiveRepository(orch_db)
        archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id="ds_wave3_live",
                name="Wave 3 Live Mix",
                tokenizer_id="osai-tok-v1",
                tokenizer_hash="1" * 64,
                total_tokens=1_000_000_000,
                mixture_spec={"code": 0.7, "math": 0.3},
            )
        )
        archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash="2" * 64,
                hardware_sku="colab-T4",
                gpu_count=1,
                interconnect="PCIe",
                container_digest="sha256:wave3",
                framework_version="numpy-2",
                driver_or_runtime_version="cuda-12.4",
                dataset_snapshot_id="ds_wave3_live",
                tokenizer_hash="1" * 64,
                eval_harness_sha="3" * 64,
                dataloader_seed=7,
                is_calibrated=True,
            )
        )

    # 2. Autonomous MCP Operator Session (Layer 0 context + PNG + create/submit/steer/skeptic)
    run_id = "run_wave3_e2e_001"
    with ReishiMcpService(cfg, base_dir=tmp_path) as mcp_svc:
        mcp_server = create_mcp_server(cfg, base_dir=tmp_path, service=mcp_svc)
        assert mcp_server is not None

        ctx, chart = mcp_svc.get_research_context(include_frontier_chart=True)
        assert ctx["bootstrap_mode"] is True
        assert chart is not None and chart.png_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        prior = mcp_svc.check_idea_prior_art(
            title="Fused Triton FlashAttention-3 with FP8 KV Cache",
            hypothesis="Cuts memory bandwidth and improves M_wallclock at 32k context",
            axis="kernels",
        )
        assert prior["classification"] == "novel"

        created = mcp_svc.archive_create_experiment(
            idempotency_key="w3-exp-1",
            title="Fused Triton FlashAttention-3 with FP8 KV Cache",
            axis="kernels",
            hypothesis="Cuts memory bandwidth and improves M_wallclock at 32k context",
            minimal_diff_summary="Add fused Triton attention kernel + FP8 KV scaling",
            base_git_sha="4" * 40,
            config_json={"kernel": "flash3_fp8", "ctx": 32768},
            diff_categories=["kernels", "attention"],
        )
        exp_id = str(created["experiment_id"])

        submitted = mcp_svc.submit_experiment(
            idempotency_key="w3-run-1",
            experiment_id=exp_id,
            fingerprint_hash="2" * 64,
            dataset_snapshot_id="ds_wave3_live",
            tier="T1_proxy",
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=10_000_000,
            changed_paths=["experiments/flash3_fp8/kernel.py"],
            hardware_sku="colab-T4",
            run_id=run_id,
        )
        assert submitted["accepted"] is True

        # MCP steer_run writes to the exact shared control_dir polled by TrainingTelemetrySession
        mcp_svc.steer_run(
            idempotency_key="w3-steer-1",
            run_id=run_id,
            action="extend_tokens",
            payload={"extra_tokens": 5_000_000},
        )
        with TrainingTelemetrySession(
            cfg,
            run_id=run_id,
            base_dir=tmp_path,
            auto_flush=False,
            probe_gpu=False,
            register_wakeup=False,
        ) as sdk_sess:
            cmds = sdk_sess.poll_steering()
            assert len(cmds) == 1
            assert cmds[0].action.value == "extend_tokens"

    # 3. FastAPI Ephemeral Worker Relay + Notebook Workbench + Centerpiece Views + Compiled Web SPA
    admin_secret = "wave3-human-secret"
    web_dist = REPO_ROOT / "web" / "dist"
    app = create_app(
        cfg,
        base_dir=tmp_path,
        enable_human_admin=True,
        admin_token=admin_secret,
        relay_secret="wave3-relay-secret",
        static_dist_dir=web_dist if web_dist.is_dir() else None,
    )

    with TestClient(app) as client:
        # Colab worker registers, leases the MCP-queued run, streams telemetry & checkpoint
        reg = client.post(
            "/api/relay/register",
            json={
                "worker_id": "colab-t4-01",
                "connector_kind": "colab_pull",
                "hardware_sku": "colab-T4",
                "total_gpus": 1,
                "allowed_tiers": ["T1_proxy"],
                "session_ttl_sec": 3600,
            },
        )
        assert reg.status_code == 200
        bearer = {"Authorization": f"Bearer {reg.json()['token']}"}

        polled = client.post(
            "/api/relay/jobs/poll",
            json={"allowed_tiers": ["T1_proxy"]},
            headers=bearer,
        )
        assert polled.status_code == 200
        assert polled.json()["assigned"] is True
        assert polled.json()["job"]["run_id"] == run_id

        now_iso = datetime(2026, 12, 23, 12, 0, tzinfo=UTC).isoformat()
        tel_step = client.post(
            f"/api/relay/runs/{run_id}/telemetry",
            json={
                "table_name": "step_metrics",
                "rows": [
                    {
                        "step": 100,
                        "ts": now_iso,
                        "tokens_seen": 10_000_000,
                        "direct_flops": 6.0e18,
                        "all_in_flops": 6.2e18,
                        "wallclock_gpu_hours": 1.2,
                        "lr": 1.0e-3,
                        "train_loss": 1.85,
                        "train_bpb": 0.44,
                        "val_bpb_overall": 0.45,
                    }
                ],
            },
            headers=bearer,
        )
        assert tel_step.status_code == 200

        tel_eval = client.post(
            f"/api/relay/runs/{run_id}/telemetry",
            json={
                "table_name": "eval_results",
                "rows": [
                    {
                        "step": 100,
                        "ts": now_iso,
                        "tokens_seen": 10_000_000,
                        "direct_flops": 6.0e18,
                        "all_in_flops": 6.2e18,
                        "wallclock_gpu_hours": 1.2,
                        "schedule_phase": "decayed",
                        "is_wsd_cooldown": False,
                        "eval_suite_id": "uncheatable_code_v1",
                        "domain": "code",
                        "metric_name": "bpb",
                        "context_mode": "file",
                        "value": 0.45,
                    }
                ],
            },
            headers=bearer,
        )
        assert tel_eval.status_code == 200

        tel_res = client.post(
            f"/api/relay/runs/{run_id}/telemetry",
            json={
                "table_name": "resource_profiles",
                "rows": [
                    {
                        "step": 100,
                        "ts": now_iso,
                        "node_id": "colab-t4-01",
                        "hardware_sku": "colab-T4",
                        "rank": 0,
                        "gpu_sm_util_pct": 84.0,
                        "mfu": 0.41,
                        "hbm_alloc_gb": 12.4,
                        "step_time_ms": 140.0,
                        "comm_wait_ms": 18.0,
                        "dataloader_stall_ms": 4.0,
                        "roofline_regime": "memory",
                    }
                ],
            },
            headers=bearer,
        )
        assert tel_res.status_code == 200

        ckpt = client.post(
            f"/api/relay/runs/{run_id}/checkpoint",
            json={
                "step": 100,
                "payload_base64": base64.b64encode(b"wave3-checkpoint-bytes").decode("ascii"),
                "retention_policy": "milestone",
            },
            headers=bearer,
        )
        assert ckpt.status_code == 200
        assert ckpt.json()["size_bytes"] == len(b"wave3-checkpoint-bytes")

        # 4. T0_kernel_bench + Headroom Attribution + Skeptic Review + Autonomous Promotion + Daemon
        with ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path) as writer:
            x = np.linspace(-1.0, 1.0, 64, dtype=np.float64)
            kb = run_kernel_benchmark(
                run_id=run_id,
                kernel_name="flash3_fp8",
                backend="triton",
                hardware_sku="colab-T4",
                shape_signature="B=4,T=16",
                reference_fn=lambda arr: arr * 2.0 + 0.5,
                candidate_fn=lambda arr: arr * 2.0 + 0.5,
                inputs=(x,),
                flops_per_call=128.0,
                bytes_moved_per_call=1024.0,
                peak_tflops=65.0,
                peak_hbm_gbps=300.0,
                telemetry_writer=writer,
            )
            assert kb.passed is True
        TelemetrySpoolFlusher.from_config(cfg, base_dir=tmp_path).flush_once()

        with DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path) as reader:
            headroom = compute_headroom_attribution(reader)
            assert headroom.data_sufficient is True
            assert "systems_kernels" in headroom.ranked_opportunities

        # Mark run completed + submit Adversarial Skeptic approval via MCP -> promote via Orchestrator
        with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as orch_db:
            orch_archive = ArchiveRepository(orch_db)
            orch_archive.update_run(
                run_id,
                RunSummaryUpdate(
                    status=RunStatus.COMPLETED,
                    realized_tokens=10_000_000,
                    direct_flops=6.0e18,
                    all_in_flops=6.2e18,
                    wallclock_gpu_hours=1.2,
                    final_uncheatable_bpb=0.45,
                ),
            )
            with ReishiMcpService(cfg, base_dir=tmp_path) as mcp_svc:
                mcp_svc.submit_skeptic_review(
                    idempotency_key="w3-skeptic-1",
                    run_id=run_id,
                    experiment_id=exp_id,
                    verdict="approve_promotion",
                    checks_json={"causality": True, "no_hidden_flops": True},
                    summary="Clean kernel speedup with verified parity.",
                )
                req = mcp_svc.request_promotion(
                    idempotency_key="w3-promo-req-1",
                    run_id=run_id,
                    summary="Ready for frontier-v001",
                )
                assert req["accepted"] is True

            promo = PromotionPipeline(
                cfg,
                orch_db,
                orch_archive,
                trajectory_dir=tmp_path / "trajectories",
            ).promote_candidate(
                run_id,
                eval_suite_id="uncheatable_code_v1",
                curve_fit_params={"e": 0.25, "a": 15.0, "alpha": 0.08},
                interpolated_surface={"6e18": 0.45},
                noise_model_params={"stderr": 0.005},
                incremental_m_flop=1.25,
                incremental_m_wallclock=1.35,
            )
            assert promo.promoted is True
            assert promo.new_version_tag == "frontier-v001"
            assert promo.trajectory_path is not None
            assert Path(promo.trajectory_path).is_file()

            daemon = ReishiDaemon(cfg, base_dir=tmp_path, db=orch_db)
            tick = daemon.run_once(current_free_disk_gb=500.0)
            assert tick.errors == []

        # 5. Sealed Audit isolated write + API 403/200 verification
        with DatabaseManager.from_config(cfg, role=DatabaseRole.HUMAN_ADMIN, base_dir=tmp_path) as admin_db:
            admin_db.create_schema()
            SealedAuditWorker(admin_db, warning_gap_bpb=0.02, critical_gap_bpb=0.05).record_sealed_eval(
                run_id=run_id,
                step=100,
                sealed_suite_id="sealed_holdout_v1",
                eval_harness_sha="3" * 64,
                trigger_reason="promotion_candidate",
                nll_sum=360.0,
                byte_count=1000,
                token_count=250,
                dev_bpb=0.45,
            )

        assert client.get("/api/sealed-audit/results").status_code == 403
        sealed_ok = client.get(
            "/api/sealed-audit/results",
            headers={"X-Reishi-Admin-Token": admin_secret},
        )
        assert sealed_ok.status_code == 200
        assert len(sealed_ok.json()["items"]) == 1

        # 6. Centerpiece Views + Notebook Execution + Compiled React SPA
        frontier_resp = client.get("/api/views/frontier")
        assert frontier_resp.status_code == 200
        f_data: dict[str, Any] = frontier_resp.json()
        assert f_data["active_anchor"]["version_tag"] == "frontier-v001"
        assert len(f_data["internal_series"]) == 1
        assert len(f_data["external_models"]) == 1
        assert len(f_data["waterfall"]) == 1

        nb_create = client.post(
            "/api/notebooks",
            json={
                "title": "Wave 3 E2E Probe",
                "cells": [{"cell_type": "code", "source": "print('wave3_ok', 6 * 7)"}],
            },
        )
        assert nb_create.status_code == 201
        nb_id = nb_create.json()["notebook_id"]
        nb_exec = client.post(
            f"/api/notebooks/{nb_id}/execute",
            json={"cell_index": 0},
        )
        assert nb_exec.status_code == 200
        assert "wave3_ok 42" in nb_exec.json()["stdout"]

        # Verify compiled Vite SPA index.html serves at `/` if built
        if (web_dist / "index.html").is_file():
            spa_resp = client.get("/")
            assert spa_resp.status_code == 200
            assert "<!doctype html>" in spa_resp.text.lower()
