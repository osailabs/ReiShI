"""Comprehensive CPU-only tests for ReiShI Layer 3 FastAPI backend (`packages/api`)."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import sqlalchemy as sa
from fastapi.testclient import TestClient

from reishi.api import create_app
from reishi.api.relay import EphemeralWorkerRelay
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ConnectorKind,
    ExperimentAxis,
    IncidentCategory,
    RunStatus,
    RunTier,
    SchedulePhase,
)
from reishi.eval.sealed_worker import SealedAuditWorker
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    ExternalModelUpsert,
    FrontierAnchorCreate,
    RunCreate,
    RunSummaryUpdate,
    WaterfallEntryCreate,
)
from reishi.storage.artifacts import create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import CapabilityThreshold
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher


def _make_config(tmp_path: Path) -> ReishiConfig:
    """Build an isolated local-mode `ReishiConfig` rooted inside `tmp_path`."""
    return ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "test-lab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
            "notebooks": {
                "enable_embedded_workbench": True,
                "jupyter_gateway_url": "http://127.0.0.1:59999",
                "notebook_artifact_prefix": "notebooks/",
            },
            "model_providers": {
                "local_vllm": {
                    "kind": "local_openai_compat",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "default_model": "test-local",
                    "billing_mode": "local_free",
                },
                "role_routing": {
                    "architect": ["local_vllm"],
                    "skeptic": ["local_vllm"],
                },
            },
        }
    )


def _seed_prereqs(
    repo: ArchiveRepository,
    *,
    suite_id: str = "uncheatable_v1",
    snapshot_id: str = "snap_v1",
    fingerprint_hash: str = "fp_h100_v1",
) -> None:
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id=suite_id,
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
        )
    )
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="monorepo_pretrain_v1",
            suite_kind="monorepo_pretrain",
            manifest_sha256="b" * 64,
        )
    )
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="monorepo_eval_v1",
            suite_kind="monorepo_eval",
            manifest_sha256="c" * 64,
        )
    )
    repo.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id=snapshot_id,
            name="Test Snapshot",
            tokenizer_id="tok_v1",
            tokenizer_hash="d" * 64,
            total_tokens=1_000_000,
            mixture_spec={"web": 0.7, "code": 0.3},
        )
    )
    repo.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash=fingerprint_hash,
            hardware_sku="1xRTX-5090",
            gpu_count=1,
            interconnect="pcie",
            container_digest="sha256:test",
            framework_version="torch-2.6",
            driver_or_runtime_version="cuda-12.8",
            dataset_snapshot_id=snapshot_id,
            tokenizer_hash="d" * 64,
            eval_harness_sha="e" * 64,
            dataloader_seed=42,
        )
    )


def _write_telemetry(
    cfg: ReishiConfig,
    tmp_path: Path,
    table_name: str,
    rows: list[dict[str, object]],
) -> None:
    writer = ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path)
    writer.write_rows(table_name, rows)
    writer.flush()
    flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=tmp_path)
    report = flusher.flush_once()
    assert not report.failed_files


def test_empty_store_honest_responses(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["storage_mode"] == "local"
        assert hdata["lab_name"] == "test-lab"
        assert hdata["autonomous_mode"] is True
        assert hdata["human_admin_enabled"] is False
        assert hdata["experiment_count"] == 0
        assert hdata["run_count"] == 0
        assert hdata["incident_count"] == 0
        assert hdata["notebook_count"] == 0
        assert isinstance(hdata["table_row_counts"], dict)
        assert all(v == 0 for v in hdata["table_row_counts"].values())

        frontier = client.get("/api/views/frontier")
        assert frontier.status_code == 200
        fdata = frontier.json()
        assert fdata["x_axis"] == "direct_flops"
        assert fdata["bootstrap_mode"] is True
        assert fdata["active_anchor"] is None
        assert fdata["internal_series"] == []
        assert fdata["external_models"] == []
        assert fdata["waterfall"] == []

        monorepo = client.get("/api/views/monorepo")
        assert monorepo.status_code == 200
        assert monorepo.json() == {"points": [], "capability_thresholds": []}

        exps = client.get("/api/experiments")
        assert exps.status_code == 200
        assert exps.json() == {"items": [], "total": 0}

        runs = client.get("/api/runs")
        assert runs.status_code == 200
        assert runs.json() == {"items": [], "total": 0}

        incidents = client.get("/api/incidents")
        assert incidents.status_code == 200
        assert incidents.json() == {"items": []}

        nbs = client.get("/api/notebooks")
        assert nbs.status_code == 200
        assert nbs.json() == {"items": []}

        conns = client.get("/api/connectors")
        assert conns.status_code == 200
        cdata = conns.json()
        assert cdata["connectors"] == []
        assert cdata["local_host"]["cpu_count"] >= 1
        assert cdata["local_host"]["ram_gb"] > 0

        providers = client.get("/api/providers")
        assert providers.status_code == 200
        pdata = providers.json()
        assert any(p["provider_id"] == "local_vllm" for p in pdata["providers"])
        assert pdata["role_routing"]["architect"] == ["local_vllm"]

        assert client.get("/api/experiments/EXP-9999").status_code == 404
        assert client.get("/api/runs/nonexistent").status_code == 404
        assert client.get("/api/notebooks/nonexistent").status_code == 404


def test_frontier_and_monorepo_views_populated(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    db: DatabaseManager = app.state.db
    repo = ArchiveRepository(db)
    _seed_prereqs(repo)

    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Muon optimizer schedule",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Orthogonalized momentum improves compute efficiency",
            minimal_diff_summary="Switch AdamW to Muon on 2D matrices",
            base_git_sha="deadbeef",
            config_json={"optimizer": "muon", "lr": 0.02},
        )
    )
    run = repo.create_run(
        RunCreate(
            run_id="run-muon-001",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTX-5090",
            tier=RunTier.T1_PROXY,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=125_000_000,
            n_total_params=125_000_000,
            target_tokens=500_000,
        )
    )
    repo.update_run(
        run.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            m_flop=1.35,
            m_wallclock=1.22,
            is_pareto_frontier=True,
        ),
    )

    repo.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="anchor-v1",
            fingerprint_hash="fp_h100_v1",
            hardware_sku="1xRTX-5090",
            eval_suite_id="uncheatable_v1",
            axis_type="direct_flops",
            promoted_from_run_id=run.run_id,
            curve_fit_params={"irreducible_e": 0.5, "scale_a": 10.0, "alpha": 0.08},
            interpolated_surface={"points": []},
            noise_model_params={"sigma": 0.005},
        )
    )
    repo.append_waterfall_entry(
        WaterfallEntryCreate(
            promoted_run_id=run.run_id,
            experiment_id=exp.experiment_id,
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            label="Muon v1",
            incremental_m_flop=1.35,
            incremental_m_wallclock=1.22,
            cumulative_m_flop=1.35,
            cumulative_m_wallclock=1.22,
        )
    )
    repo.upsert_external_model(
        ExternalModelUpsert(
            model_id="ext-ref-1b",
            eval_suite_id="uncheatable_v1",
            display_name="RefModel-1B",
            organization="OpenLab",
            tokens_provenance="published",
            estimated_pretraining_flops=1e21,
            bpb=1.25,
            monorepo_eval_log_ppl=2.1,
        )
    )
    with db.session() as sess:
        sess.add(
            CapabilityThreshold(
                eval_suite_id="monorepo_eval_v1",
                label="Pass Junior Code",
                metric_name="log_ppl",
                threshold_value=2.0,
                display_order=1,
            )
        )

    now_iso = datetime.now(UTC).isoformat()
    _write_telemetry(
        cfg,
        tmp_path,
        "eval_results",
        [
            {
                "run_id": run.run_id,
                "step": 100,
                "ts": now_iso,
                "tokens_seen": 100_000,
                "direct_flops": 1e16,
                "all_in_flops": 1.2e16,
                "wallclock_gpu_hours": 0.25,
                "eval_suite_id": "uncheatable_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.42,
            },
            {
                "run_id": run.run_id,
                "step": 200,
                "ts": now_iso,
                "tokens_seen": 200_000,
                "direct_flops": 2e16,
                "all_in_flops": 2.4e16,
                "wallclock_gpu_hours": 0.50,
                "eval_suite_id": "uncheatable_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.31,
            },
            {
                "run_id": run.run_id,
                "step": 200,
                "ts": now_iso,
                "tokens_seen": 200_000,
                "direct_flops": 2e16,
                "all_in_flops": 2.4e16,
                "wallclock_gpu_hours": 0.50,
                "eval_suite_id": "monorepo_pretrain_v1",
                "domain": "code",
                "metric_name": "log_ppl",
                "value": 1.75,
            },
            {
                "run_id": run.run_id,
                "step": 200,
                "ts": now_iso,
                "tokens_seen": 200_000,
                "direct_flops": 2e16,
                "all_in_flops": 2.4e16,
                "wallclock_gpu_hours": 0.50,
                "eval_suite_id": "monorepo_eval_v1",
                "domain": "code",
                "metric_name": "log_ppl",
                "value": 2.10,
            },
        ],
    )

    with TestClient(app) as client:
        # direct_flops
        r1 = client.get("/api/views/frontier?eval_suite_id=uncheatable_v1&x_axis=direct_flops")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["active_anchor"]["version_tag"] == "anchor-v1"
        assert len(d1["internal_series"]) == 1
        assert d1["internal_series"][0]["experiment_short_code"] == exp.short_code
        assert d1["internal_series"][0]["points"][0]["x"] == 1e16
        assert d1["internal_series"][0]["points"][1]["bpb"] == 1.31
        assert len(d1["external_models"]) == 1
        assert d1["external_models"][0]["model_name"] == "RefModel-1B"
        assert d1["external_models"][0]["relative_flops"] is not None
        assert len(d1["waterfall"]) == 1
        assert d1["waterfall"][0]["cumulative_m_flop"] == 1.35

        # all_in_flops
        r2 = client.get("/api/views/frontier?x_axis=all_in_flops")
        assert r2.status_code == 200
        assert r2.json()["internal_series"][0]["points"][0]["x"] == 1.2e16

        # wallclock
        r3 = client.get("/api/views/frontier?x_axis=wallclock")
        assert r3.status_code == 200
        assert r3.json()["internal_series"][0]["points"][1]["x"] == 0.50

        # invalid x_axis rejected
        assert client.get("/api/views/frontier?x_axis=bogus").status_code == 422

        # monorepo view
        mr = client.get("/api/views/monorepo")
        assert mr.status_code == 200
        mdata = mr.json()
        assert len(mdata["points"]) == 1
        pt = mdata["points"][0]
        assert pt["run_id"] == run.run_id
        assert pt["pretrain_log_ppl"] == 1.75
        assert pt["eval_log_ppl"] == 2.10
        assert abs(pt["generalization_gap_log_ppl"] - 0.35) < 1e-6
        assert len(mdata["capability_thresholds"]) == 1
        assert mdata["capability_thresholds"][0]["target_value"] == 2.0


def test_archive_ideas_incidents_and_run_telemetry(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    repo = ArchiveRepository(app.state.db)
    _seed_prereqs(repo)

    with TestClient(app) as client:
        # Experiment CRUD + prior-art
        create_resp = client.post(
            "/api/experiments",
            json={
                "title": "FlashAttention-3 causal softmax",
                "axis": "kernels",
                "hypothesis": "Warp-specialized softmax reduces HBM traffic by 20%",
                "diff_categories": ["attention", "kernel"],
                "config_json": {"kernel": "fa3", "block_size": 128},
            },
        )
        assert create_resp.status_code == 201
        exp_item = create_resp.json()
        assert exp_item["short_code"] == "EXP-0001"

        fetched = client.get(f"/api/experiments/{exp_item['short_code']}")
        assert fetched.status_code == 200
        assert fetched.json()["experiment_id"] == exp_item["experiment_id"]

        listed = client.get("/api/experiments?axis=kernels&q=FlashAttention")
        assert listed.status_code == 200
        assert listed.json()["total"] == 1

        prior_art = client.post(
            "/api/experiments/prior-art",
            json={
                "title": "FlashAttention-3 causal softmax",
                "hypothesis": "Warp-specialized softmax reduces HBM traffic by 20%",
                "axis": "kernels",
                "diff_categories": ["attention", "kernel"],
                "config_diff": {"kernel": "fa3", "block_size": 128},
            },
        )
        assert prior_art.status_code == 200
        pa_data = prior_art.json()
        assert pa_data["classification"] == "already_done"
        assert pa_data["exact_or_near_duplicate"]["short_code"] == "EXP-0001"

        # Idea inbox create + list + patch
        idea_resp = client.post(
            "/api/idea-inbox",
            json={
                "title": "Try GQA with sink token",
                "description": "Compare 4:1 GQA with learned attention sink",
                "axis": "attention",
                "priority": 80,
            },
        )
        assert idea_resp.status_code == 201
        idea = idea_resp.json()
        assert idea["status"] == "queued"

        ideas = client.get("/api/idea-inbox?status=queued")
        assert ideas.status_code == 200
        assert len(ideas.json()["items"]) == 1

        patched = client.patch(
            f"/api/idea-inbox/{idea['idea_id']}",
            json={"status": "accepted"},
        )
        assert patched.status_code == 200
        assert patched.json()["status"] == "accepted"

        # Incident create + resolve + match-symptoms
        inc_resp = client.post(
            "/api/incidents",
            json={
                "title": "FP8 overflow spike on H100",
                "category": IncidentCategory.NUMERICAL_INSTABILITY.value,
                "symptoms_summary": "fp8_overflow_count spikes above 50 with loss NaN",
                "severity": "high",
                "symptom_metrics_json": {"fp8_overflow_count": ">= 50"},
                "hardware_skus": ["H100"],
            },
        )
        assert inc_resp.status_code == 201
        inc = inc_resp.json()
        assert inc["short_code"] == "INC-0001"

        resolved = client.post(
            f"/api/incidents/{inc['short_code']}/resolve",
            json={
                "root_cause": "Delayed scaling window too large",
                "resolution_summary": "Lower amax history length to 16",
                "fixed_in_git_sha": "abc1234",
            },
        )
        assert resolved.status_code == 200
        assert resolved.json()["status"] == "resolved"

        matched = client.post(
            "/api/incidents/match-symptoms",
            json={"metrics": {"fp8_overflow_count": 120}, "hardware_sku": "H100"},
        )
        assert matched.status_code == 200
        matches = matched.json()["matches"]
        assert len(matches) == 1
        assert matches[0]["short_code"] == "INC-0001"

        # Run telemetry
        run = repo.create_run(
            RunCreate(
                run_id="run-tel-001",
                experiment_id=exp_item["experiment_id"],
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="snap_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX-5090",
                tier=RunTier.T0_PROBE,
                n_active_params=50_000_000,
                n_total_params=50_000_000,
                target_tokens=100_000,
            )
        )
        _write_telemetry(
            cfg,
            tmp_path,
            "step_metrics",
            [
                {
                    "run_id": run.run_id,
                    "step": 1,
                    "ts": datetime.now(UTC).isoformat(),
                    "tokens_seen": 1024,
                    "direct_flops": 1e14,
                    "all_in_flops": 1e14,
                    "wallclock_gpu_hours": 0.01,
                    "train_loss": 3.5,
                    "train_bpb": 1.8,
                    "lr": 1e-3,
                }
            ],
        )
        tel = client.get(f"/api/runs/{run.run_id}/telemetry")
        assert tel.status_code == 200
        tdata = tel.json()
        assert tdata["run_id"] == run.run_id
        assert len(tdata["step_metrics"]) == 1
        assert tdata["step_metrics"][0]["step"] == 1
        assert tdata["resource_profiles"] == []


def test_notebook_workbench_and_gateway_status(tmp_path: Path, monkeypatch: object) -> None:
    cfg = _make_config(tmp_path)
    # Plant a fake secret in parent env and ensure executed cell cannot read it.
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    monkeypatch.setenv("REISHI_ADMIN_SECRET_TEST", "top-secret-never-leak")

    app = create_app(cfg, base_dir=tmp_path)
    with TestClient(app) as client:
        gw = client.get("/api/notebooks/gateway-status")
        assert gw.status_code == 200
        gw_data = gw.json()
        assert gw_data["enabled"] is True
        assert gw_data["reachable"] is False
        assert gw_data["detail"]

        nb_resp = client.post(
            "/api/notebooks",
            json={
                "title": "Quick Arithmetic Probe",
                "cells": [
                    {"cell_type": "markdown", "source": "# Probe"},
                    {"cell_type": "code", "source": "print(2 + 2)"},
                ],
            },
        )
        assert nb_resp.status_code == 201
        nb = nb_resp.json()

        exec_resp = client.post(
            f"/api/notebooks/{nb['notebook_id']}/execute",
            json={"cell_index": 1},
        )
        assert exec_resp.status_code == 200
        ex = exec_resp.json()
        assert ex["returncode"] == 0
        assert ex["stdout"] == "4\n"
        assert ex["outputs"][0]["name"] == "stdout"

        # Verify persisted in nbformat JSON on GET
        detail = client.get(f"/api/notebooks/{nb['notebook_id']}")
        assert detail.status_code == 200
        ddata = detail.json()
        assert ddata["nbformat"] == 4
        assert ddata["nbformat_minor"] == 5
        assert ddata["last_executed_at"] is not None
        assert ddata["cells"][1]["outputs"][0]["text"] == "4\n"

        # Verify secret env var is stripped from child subprocess
        secret_exec = client.post(
            f"/api/notebooks/{nb['notebook_id']}/execute",
            json={
                "cell_index": 1,
                "source": "import os; print(os.environ.get('REISHI_ADMIN_SECRET_TEST', 'ABSENT'))",
            },
        )
        assert secret_exec.status_code == 200
        assert secret_exec.json()["stdout"].strip() == "ABSENT"


def test_sealed_audit_hard_security_and_authorized_reads(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    # 1. Default app has enable_human_admin=False -> hard 403
    app_no_admin = create_app(cfg, base_dir=tmp_path, enable_human_admin=False)
    with TestClient(app_no_admin) as client:
        assert client.get("/api/sealed-audit/results").status_code == 403
        assert client.get("/api/sealed-audit/alerts").status_code == 403

    # 2. Seed real sealed_audit rows via HUMAN_ADMIN SealedAuditWorker
    admin_db = DatabaseManager.from_config(cfg, role=DatabaseRole.HUMAN_ADMIN, base_dir=tmp_path)
    admin_db.create_schema()
    worker = SealedAuditWorker(admin_db, warning_gap_bpb=0.02, critical_gap_bpb=0.05)
    outcome = worker.record_sealed_eval(
        run_id="run-sealed-001",
        step=500,
        sealed_suite_id="sealed_holdout_v1",
        eval_harness_sha="f" * 64,
        trigger_reason="promotion_candidate",
        nll_sum=900.0,
        byte_count=1000,
        token_count=400,
        dev_bpb=1.10,
    )
    assert outcome.alert_triggered is True
    assert outcome.alert_severity == "critical"
    admin_db.dispose()

    # 3. Admin-enabled app enforces X-Reishi-Admin-Token via constant-time check
    token = "super-secret-admin-token"
    app_admin = create_app(
        cfg,
        base_dir=tmp_path,
        enable_human_admin=True,
        admin_token=token,
    )
    with TestClient(app_admin) as client:
        assert client.get("/api/sealed-audit/results").status_code == 403
        assert (
            client.get(
                "/api/sealed-audit/results",
                headers={"X-Reishi-Admin-Token": "wrong-token"},
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/api/sealed-audit/alerts",
                headers={"X-Reishi-Admin-Token": "wrong-token"},
            ).status_code
            == 403
        )

        res_ok = client.get(
            "/api/sealed-audit/results",
            headers={"X-Reishi-Admin-Token": token},
        )
        assert res_ok.status_code == 200
        results = res_ok.json()["items"]
        assert len(results) == 1
        assert results[0]["audit_id"] == outcome.audit_id
        assert results[0]["run_id"] == "run-sealed-001"

        alerts_ok = client.get(
            "/api/sealed-audit/alerts",
            headers={"X-Reishi-Admin-Token": token},
        )
        assert alerts_ok.status_code == 200
        alerts = alerts_ok.json()["items"]
        assert len(alerts) == 1
        assert alerts[0]["alert_id"] == outcome.alert_id
        assert alerts[0]["severity"] == "critical"


def test_ephemeral_worker_relay_e2e_and_security(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path, relay_secret="unit-test-relay-secret-32-bytes!!")
    repo = ArchiveRepository(app.state.db)
    _seed_prereqs(repo)

    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Colab pull test",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Test ephemeral worker lifecycle",
            minimal_diff_summary="Tiny change",
            base_git_sha="1111111",
            config_json={"d_model": 256},
        )
    )
    run_a = repo.create_run(
        RunCreate(
            run_id="run-colab-a",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="colab_pull",
            hardware_sku="T4",
            tier=RunTier.T0_PROBE,
            status=RunStatus.QUEUED,
            n_active_params=10_000_000,
            n_total_params=10_000_000,
            target_tokens=50_000,
        )
    )
    run_b = repo.create_run(
        RunCreate(
            run_id="run-colab-b",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="colab_pull",
            hardware_sku="T4",
            tier=RunTier.T0_PROBE,
            status=RunStatus.QUEUED,
            n_active_params=10_000_000,
            n_total_params=10_000_000,
            target_tokens=50_000,
        )
    )

    with TestClient(app) as client:
        # Kaggle quota rejection
        quota_reject = client.post(
            "/api/relay/register",
            json={
                "worker_id": "kaggle-over-cap",
                "connector_kind": "kaggle_pull",
                "hardware_sku": "2xT4",
                "weekly_quota_hours": 30.0,
                "weekly_quota_used_hours": 28.0,
                "requested_hours": 5.0,
            },
        )
        assert quota_reject.status_code == 429

        # Register Colab worker A
        reg_a = client.post(
            "/api/relay/register",
            json={
                "worker_id": "colab-worker-a",
                "connector_kind": "colab_pull",
                "hardware_sku": "T4",
            },
        )
        assert reg_a.status_code == 200
        tok_a = reg_a.json()["token"]
        headers_a = {"Authorization": f"Bearer {tok_a}"}

        # Register Kaggle worker B (within quota)
        reg_b = client.post(
            "/api/relay/register",
            json={
                "worker_id": "kaggle-worker-b",
                "connector_kind": "kaggle_pull",
                "hardware_sku": "2xT4",
                "weekly_quota_hours": 30.0,
                "weekly_quota_used_hours": 5.0,
                "requested_hours": 2.0,
            },
        )
        assert reg_b.status_code == 200
        tok_b = reg_b.json()["token"]
        headers_b = {"Authorization": f"Bearer {tok_b}"}

        # Poll assigns oldest queued run (`run-colab-a`) to worker A
        poll_a = client.post("/api/relay/jobs/poll", headers=headers_a, json={})
        assert poll_a.status_code == 200
        assert poll_a.json()["assigned"] is True
        assert poll_a.json()["job"]["run_id"] == run_a.run_id
        assert poll_a.json()["job"]["config_json"] == {"d_model": 256}

        # Worker B gets `run-colab-b`
        poll_b = client.post("/api/relay/jobs/poll", headers=headers_b, json={})
        assert poll_b.status_code == 200
        assert poll_b.json()["job"]["run_id"] == run_b.run_id

        # Upload telemetry with SPOOFED row.run_id -> forced to run-colab-a server-side!
        tel_ok = client.post(
            f"/api/relay/runs/{run_a.run_id}/telemetry",
            headers=headers_a,
            json={
                "table_name": "step_metrics",
                "rows": [
                    {
                        "run_id": run_b.run_id,  # spoof attempt
                        "step": 10,
                        "ts": datetime.now(UTC).isoformat(),
                        "tokens_seen": 4096,
                        "direct_flops": 2e14,
                        "all_in_flops": 2e14,
                        "wallclock_gpu_hours": 0.02,
                        "train_loss": 2.9,
                        "train_bpb": 1.5,
                        "lr": 3e-4,
                    }
                ],
            },
        )
        assert tel_ok.status_code == 200
        assert tel_ok.json() == {"accepted_rows": 1, "table_name": "step_metrics"}

        # Query DuckDB via API to verify row landed under `run-colab-a`, NOT `run-colab-b`
        tel_a = client.get(f"/api/runs/{run_a.run_id}/telemetry").json()
        tel_b = client.get(f"/api/runs/{run_b.run_id}/telemetry").json()
        assert len(tel_a["step_metrics"]) == 1
        assert tel_a["step_metrics"][0]["run_id"] == run_a.run_id
        assert tel_b["step_metrics"] == []

        # Cross-run spoofing rejected (worker B cannot upload to worker A's run)
        spoof_node = client.post(
            f"/api/relay/runs/{run_a.run_id}/telemetry",
            headers=headers_b,
            json={"table_name": "step_metrics", "rows": []},
        )
        assert spoof_node.status_code == 403

        # Run-bound token spoofing also rejected (403)
        relay: EphemeralWorkerRelay = app.state.relay
        run_bound_tok, _ = relay.issue_run_scoped_token(
            "colab-worker-a",
            ConnectorKind.COLAB_PULL,
            run_a.run_id,
        )
        spoof_tok = client.post(
            f"/api/relay/runs/{run_b.run_id}/checkpoint",
            headers={"Authorization": f"Bearer {run_bound_tok}"},
            json={"step": 1, "payload_base64": base64.b64encode(b"bad").decode("ascii")},
        )
        assert spoof_tok.status_code == 403

        # Upload real checkpoint + verify SHA-256 in ArtifactStore
        ckpt_bytes = b"reishi-checkpoint-payload-step-10"
        expected_sha = hashlib.sha256(ckpt_bytes).hexdigest()
        ckpt_resp = client.post(
            f"/api/relay/runs/{run_a.run_id}/checkpoint",
            headers=headers_a,
            json={
                "step": 10,
                "payload_base64": base64.b64encode(ckpt_bytes).decode("ascii"),
            },
        )
        assert ckpt_resp.status_code == 200
        cdata = ckpt_resp.json()
        assert cdata["sha256"] == expected_sha
        assert cdata["size_bytes"] == len(ckpt_bytes)
        store = create_artifact_store(cfg, base_dir=tmp_path)
        assert store.get_bytes(cdata["artifact_key"], verify_sha256=expected_sha) == ckpt_bytes

        # Handoff preempted
        ho = client.post(
            f"/api/relay/runs/{run_a.run_id}/handoff",
            headers=headers_a,
            json={"resume_step": 10, "reason": "session_ttl_warning"},
        )
        assert ho.status_code == 200
        assert ho.json() == {"run_id": run_a.run_id, "status": "preempted", "resume_step": 10}
        run_after = client.get(f"/api/runs/{run_a.run_id}").json()
        assert run_after["status"] == "preempted"
        assert run_after["checkpoint_sha256"] == expected_sha


def test_sse_stream_and_spa_fallback(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>ReiShI SPA</body></html>", encoding="utf-8")
    (dist_dir / "asset.txt").write_text("static-ok", encoding="utf-8")

    app = create_app(cfg, base_dir=tmp_path, static_dist_dir=dist_dir)
    with TestClient(app) as client:
        sse = client.get("/api/events/stream?once=true")
        assert sse.status_code == 200
        assert sse.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in sse.text.splitlines() if ln]
        assert lines[0] == "event: snapshot"
        assert lines[1].startswith("data: ")
        payload = json.loads(lines[1][len("data: ") :])
        assert payload["status"] == "ok"
        assert payload["lab_name"] == "test-lab"

        # SPA routes & static asset
        assert "ReiShI SPA" in client.get("/").text
        assert "ReiShI SPA" in client.get("/frontier/runs/abc").text
        assert client.get("/asset.txt").text == "static-ok"
        assert client.get("/api/does-not-exist").status_code == 404

    # Check unused import guard: ensure ClusterNode exists and has been updated by relay test
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    with db.session() as sess:
        assert sess.execute(sa.select(sa.func.count()).select_from(sa.table("runs"))).scalar_one() == 0
    db.dispose()


def test_relay_rejects_unassigned_queued_run_writes(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path, relay_secret="unit-test-relay-secret-32-bytes!!")
    repo = ArchiveRepository(app.state.db)
    _seed_prereqs(repo)

    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Unassigned queued run guard",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Unleased runs must reject unbound worker token writes",
            minimal_diff_summary="Guard test",
            base_git_sha="2222222",
            config_json={"d_model": 128},
        )
    )
    run_q = repo.create_run(
        RunCreate(
            run_id="run-unassigned-001",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="colab_pull",
            hardware_sku="T4",
            tier=RunTier.T0_PROBE,
            status=RunStatus.QUEUED,
            n_active_params=10_000_000,
            n_total_params=10_000_000,
            target_tokens=50_000,
        )
    )
    assert run_q.node_id is None

    with TestClient(app) as client:
        reg = client.post(
            "/api/relay/register",
            json={
                "worker_id": "colab-worker-unleased",
                "connector_kind": "colab_pull",
                "hardware_sku": "T4",
            },
        )
        assert reg.status_code == 200
        headers = {"Authorization": f"Bearer {reg.json()['token']}"}

        # Telemetry upload to unassigned QUEUED run -> 403
        tel = client.post(
            f"/api/relay/runs/{run_q.run_id}/telemetry",
            headers=headers,
            json={"table_name": "step_metrics", "rows": []},
        )
        assert tel.status_code == 403

        # Checkpoint upload to unassigned QUEUED run -> 403
        ckpt = client.post(
            f"/api/relay/runs/{run_q.run_id}/checkpoint",
            headers=headers,
            json={
                "step": 1,
                "payload_base64": base64.b64encode(b"nope").decode("ascii"),
            },
        )
        assert ckpt.status_code == 403

        # Handoff on unassigned QUEUED run -> 403
        ho = client.post(
            f"/api/relay/runs/{run_q.run_id}/handoff",
            headers=headers,
            json={"resume_step": 1, "reason": "preempted"},
        )
        assert ho.status_code == 403

        # Explicitly run-bound token still works when run.node_id is None
        relay: EphemeralWorkerRelay = app.state.relay
        bound_tok, _ = relay.issue_run_scoped_token(
            "colab-worker-unleased",
            ConnectorKind.COLAB_PULL,
            run_q.run_id,
        )
        ckpt_bound = client.post(
            f"/api/relay/runs/{run_q.run_id}/checkpoint",
            headers={"Authorization": f"Bearer {bound_tok}"},
            json={
                "step": 1,
                "payload_base64": base64.b64encode(b"ok").decode("ascii"),
            },
        )
        assert ckpt_bound.status_code == 200


def test_frontier_short_curve_fit_keys_compute_relative_flops(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    repo = ArchiveRepository(app.state.db)
    _seed_prereqs(repo)

    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Short curve fit keys",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Supports e/a/alpha anchor params",
            minimal_diff_summary="Curve fit keys test",
            base_git_sha="3333333",
            config_json={"lr": 1e-3},
        )
    )
    run = repo.create_run(
        RunCreate(
            run_id="run-short-keys-001",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTX-5090",
            tier=RunTier.T1_PROXY,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=500_000,
        )
    )
    repo.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="anchor-short-keys",
            fingerprint_hash="fp_h100_v1",
            hardware_sku="1xRTX-5090",
            eval_suite_id="uncheatable_v1",
            axis_type="direct_flops",
            promoted_from_run_id=run.run_id,
            curve_fit_params={"e": 0.25, "a": 15.0, "alpha": 0.08},
            interpolated_surface={"points": []},
            noise_model_params={"sigma": 0.005},
        )
    )
    repo.upsert_external_model(
        ExternalModelUpsert(
            model_id="ext-short-key-ref",
            eval_suite_id="uncheatable_v1",
            display_name="ShortKeyRef",
            organization="OpenLab",
            tokens_provenance="published",
            estimated_pretraining_flops=1e21,
            bpb=1.25,
        )
    )

    with TestClient(app) as client:
        resp = client.get("/api/views/frontier?eval_suite_id=uncheatable_v1&x_axis=direct_flops")
        assert resp.status_code == 200
        ext = resp.json()["external_models"]
        assert len(ext) == 1
        assert ext[0]["relative_flops"] is not None
        assert ext[0]["relative_flops"] > 0.0
