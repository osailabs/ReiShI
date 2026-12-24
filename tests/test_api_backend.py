"""Comprehensive CPU-only tests for ReiShI Layer 3 FastAPI backend (`packages/api`)."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from reishi.api import NotebookValidationError, NotebookWorkbenchService, create_app
from reishi.api.relay import EphemeralWorkerRelay
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ConnectorKind,
    ExperimentAxis,
    IncidentCategory,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.connectors.colab_cli import ColabCliManager
from reishi.connectors.lightning_cli import LightningCliManager
from reishi.connectors.ssh_host import RemoteSshHostManager
from reishi.corpus.forensics import BadBatchForensicsIndex, BatchDocumentRef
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
from reishi.storage.models import (
    CapabilityThreshold,
    MetaEfficiencySnapshot,
    TransferDriftCheck,
)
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
                        "step_time_ms": 125.5,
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
        assert tel_a["step_metrics"][0]["train_bpb"] is None
        assert len(tel_a["resource_profiles"]) == 1
        timing = tel_a["resource_profiles"][0]
        assert timing["step_time_ms"] == 125.5 and timing["step"] == 10
        assert timing["node_id"] == "colab-worker-a"
        assert timing["hardware_sku"] == run_a.hardware_sku
        assert tel_b["step_metrics"] == tel_b["resource_profiles"] == []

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


def test_anomaly_forensics_endpoint_with_bad_batch_index(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    repo = ArchiveRepository(app.state.db)
    _seed_prereqs(repo)

    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Forensics spike run",
            axis=ExperimentAxis.PRECISION_STABILITY,
            hypothesis="Catch bad batch documents on loss spike",
            minimal_diff_summary="Spike test",
            base_git_sha="4444444",
            config_json={"precision": "bf16"},
        )
    )
    run = repo.create_run(
        RunCreate(
            run_id="run-spike-001",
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

    now_iso = datetime.now(UTC).isoformat()
    _write_telemetry(
        cfg,
        tmp_path,
        "loss_anomalies",
        [
            {
                "run_id": run.run_id,
                "step": 42,
                "ts": now_iso,
                "anomaly_type": "loss_spike",
                "delta_loss": 4.2,
                "recovery_steps": 3,
                "suspected_cause": "bad_batch",
                "first_bad_tensor": "layers.7.mlp.down_proj",
            }
        ],
    )
    _write_telemetry(
        cfg,
        tmp_path,
        "step_metrics",
        [
            {
                "run_id": run.run_id,
                "step": s,
                "ts": now_iso,
                "tokens_seen": s * 1024,
                "direct_flops": float(s) * 1e14,
                "all_in_flops": float(s) * 1.1e14,
                "wallclock_gpu_hours": float(s) * 0.001,
                "train_loss": 6.5 if s == 42 else 2.3,
                "train_bpb": 2.9 if s == 42 else 1.1,
                "val_bpb_overall": 1.2 if s in (40, 42) else None,
                "lr": 1e-3,
            }
            for s in (36, 37, 42, 47, 48)
        ],
    )
    _write_telemetry(
        cfg,
        tmp_path,
        "layer_metrics",
        [
            {
                "run_id": run.run_id,
                "step": 42,
                "layer_idx": 3,
                "component": "attn.qkv",
                "grad_norm": 1.5,
                "param_norm": 10.0,
            },
            {
                "run_id": run.run_id,
                "step": 42,
                "layer_idx": 7,
                "component": "mlp.down_proj",
                "grad_norm": 48.0,
                "param_norm": 12.0,
            },
        ],
    )
    _write_telemetry(
        cfg,
        tmp_path,
        "resource_profiles",
        [
            {
                "run_id": run.run_id,
                "step": 42,
                "ts": now_iso,
                "node_id": "node-0",
                "hardware_sku": "1xRTX-5090",
                "rank": 0,
                "gpu_sm_util_pct": 94.0,
                "hbm_alloc_gb": 22.5,
                "step_time_ms": 180.0,
                "mfu": 0.48,
            }
        ],
    )

    with TestClient(app) as client:
        # Honest empty forensics when batch_forensics.db does not exist yet
        empty_fx = client.get(f"/api/runs/{run.run_id}/anomalies/42")
        assert empty_fx.status_code == 200
        ef = empty_fx.json()
        assert ef["bad_batch_hash"] is None
        assert ef["suspect_documents"] == []
        assert len(ef["anomalies"]) == 1
        assert [row["step"] for row in ef["step_window"]] == [37, 42, 47]
        assert [row["layer_idx"] for row in ef["layer_metrics"]] == [7, 3]
        assert len(ef["resource_profiles"]) == 1
        assert ef["resource_profiles"][0]["hbm_alloc_gb"] == 22.5

        # Negative step rejected
        assert client.get(f"/api/runs/{run.run_id}/anomalies/-1").status_code == 422

        # Populate real BadBatchForensicsIndex under tmp_path/data/forensics
        forensics_dir = tmp_path / "data" / "forensics"
        with BadBatchForensicsIndex(forensics_dir) as idx:
            manifest = idx.record_batch(
                run.run_id,
                42,
                [
                    BatchDocumentRef(
                        doc_id="doc-clean-01",
                        shard_uri="s3://corpus/shard-0.jsonl",
                        domain="web",
                        token_count=512,
                        quality_score=0.92,
                        mean_nll=2.1,
                    ),
                    BatchDocumentRef(
                        doc_id="doc-corrupt-99",
                        shard_uri="s3://corpus/shard-9.jsonl",
                        domain="code",
                        token_count=2048,
                        quality_score=0.15,
                        mean_nll=14.8,
                    ),
                    BatchDocumentRef(
                        doc_id="doc-nan-77",
                        shard_uri="s3://corpus/shard-7.jsonl",
                        domain="math",
                        token_count=1024,
                        quality_score=0.30,
                        has_nonfinite_nll=True,
                    ),
                ],
            )

        fx = client.get(f"/api/runs/{run.run_id}/anomalies/42")
        assert fx.status_code == 200
        data = fx.json()
        assert data["bad_batch_hash"] == manifest.batch_hash
        doc_ids = [d["doc_id"] for d in data["suspect_documents"]]
        assert doc_ids == ["doc-nan-77", "doc-corrupt-99", "doc-clean-01"]


def test_compare_runs_endpoint_axes(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    repo = ArchiveRepository(app.state.db)
    _seed_prereqs(repo)

    exp1, _ = repo.create_experiment(
        ExperimentCreate(
            title="Baseline AdamW",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Baseline schedule",
            minimal_diff_summary="Base",
            base_git_sha="5555555",
            config_json={"opt": "adamw"},
        )
    )
    exp2, _ = repo.create_experiment(
        ExperimentCreate(
            title="Muon Candidate",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Faster token efficiency",
            minimal_diff_summary="Muon",
            base_git_sha="6666666",
            config_json={"opt": "muon"},
        )
    )
    r1 = repo.create_run(
        RunCreate(
            run_id="run-cmp-1",
            experiment_id=exp1.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xB200",
            tier=RunTier.T1_PROXY,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000,
        )
    )
    r2 = repo.create_run(
        RunCreate(
            run_id="run-cmp-2",
            experiment_id=exp2.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xB200",
            tier=RunTier.T1_PROXY,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000,
        )
    )

    now_iso = datetime.now(UTC).isoformat()
    _write_telemetry(
        cfg,
        tmp_path,
        "step_metrics",
        [
            {
                "run_id": r1.run_id,
                "step": 10,
                "ts": now_iso,
                "tokens_seen": 10_000,
                "direct_flops": 1e15,
                "all_in_flops": 1.2e15,
                "wallclock_gpu_hours": 0.1,
                "train_loss": 3.0,
                "train_bpb": 1.4,
                "val_bpb_overall": 1.45,
                "lr": 1e-3,
            },
            {
                "run_id": r2.run_id,
                "step": 10,
                "ts": now_iso,
                "tokens_seen": 20_000,
                "direct_flops": 2e15,
                "all_in_flops": 2.3e15,
                "wallclock_gpu_hours": 0.15,
                "train_loss": 2.6,
                "train_bpb": 1.2,
                "val_bpb_overall": 1.25,
                "lr": 2e-3,
            },
        ],
    )

    with TestClient(app) as client:
        empty = client.get("/api/views/compare?run_ids=&x_axis=step")
        assert empty.status_code == 200
        assert empty.json() == {"x_axis": "step", "series": []}

        by_step = client.get(f"/api/views/compare?run_ids={r1.run_id},{r2.run_id}&x_axis=step")
        assert by_step.status_code == 200
        s_data = by_step.json()
        assert s_data["x_axis"] == "step"
        assert len(s_data["series"]) == 2
        assert s_data["series"][0]["experiment_short_code"] == exp1.short_code
        assert s_data["series"][0]["points"][0]["x"] == 10.0
        assert s_data["series"][1]["points"][0]["x"] == 10.0
        assert s_data["series"][1]["points"][0]["train_bpb"] == 1.2

        by_tokens = client.get(f"/api/views/compare?run_ids={r1.run_id},{r2.run_id}&x_axis=tokens")
        assert by_tokens.status_code == 200
        t_data = by_tokens.json()
        assert t_data["x_axis"] == "tokens"
        assert t_data["series"][0]["points"][0]["x"] == 10_000.0
        assert t_data["series"][1]["points"][0]["x"] == 20_000.0
        assert t_data["series"][1]["points"][0]["val_bpb_overall"] == 1.25

        assert client.get(f"/api/views/compare?run_ids={r1.run_id}&x_axis=invalid").status_code == 422


def test_headroom_overview_empty_and_populated(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    db: DatabaseManager = app.state.db
    repo = ArchiveRepository(db)
    _seed_prereqs(repo)

    with TestClient(app) as client:
        empty = client.get("/api/views/headroom")
        assert empty.status_code == 200
        edata = empty.json()
        assert edata["latest_meta_efficiency"] is None
        assert edata["meta_efficiency_history"] == []
        assert edata["latest_transfer_drift"] is None
        assert edata["transfer_drift_checks"] == []
        assert edata["resource_summary"] == []
        assert edata["precision_health_summary"] == []
        assert edata["optimizer_efficiency_summary"] == []
        assert edata["corpus_windows"] == []

        exp, _ = repo.create_experiment(
            ExperimentCreate(
                title="Headroom probe",
                axis=ExperimentAxis.SYSTEMS_DISTRIBUTED,
                hypothesis="Measure MFU and transfer drift",
                minimal_diff_summary="Headroom test",
                base_git_sha="7777777",
                config_json={},
            )
        )
        run = repo.create_run(
            RunCreate(
                run_id="run-headroom-001",
                experiment_id=exp.experiment_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="snap_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="8xB200",
                tier=RunTier.T2_SWEEP,
                n_active_params=1_000_000_000,
                n_total_params=1_000_000_000,
                target_tokens=5_000_000,
            )
        )
        now = datetime.now(UTC)
        with db.session() as sess:
            sess.add(
                MetaEfficiencySnapshot(
                    window_start=now,
                    window_end=now,
                    rsi_log_m_flop_per_week=0.22,
                    rsi_log_m_wallclock_per_week=0.18,
                    rsi_log_m_per_1k_usd=0.09,
                    research_overhead_ratio=0.15,
                    total_gpu_cost_usd=2400.0,
                    operator_api_cost_usd=120.0,
                )
            )
            sess.add(
                TransferDriftCheck(
                    frontier_run_id=run.run_id,
                    proxy_suite_id="uncheatable_v1",
                    downstream_suite_id="monorepo_eval_v1",
                    spearman_corr_window=0.91,
                    regression_matrix_json={"code": 0.02},
                    drift_detected=False,
                )
            )

        now_iso = now.isoformat()
        _write_telemetry(
            cfg,
            tmp_path,
            "resource_profiles",
            [
                {
                    "run_id": run.run_id,
                    "step": 100,
                    "ts": now_iso,
                    "node_id": "node-0",
                    "hardware_sku": "8xB200",
                    "rank": 0,
                    "gpu_sm_util_pct": 92.0,
                    "tensor_core_util_pct": 81.0,
                    "mfu": 0.56,
                    "hbm_alloc_gb": 120.0,
                }
            ],
        )
        _write_telemetry(
            cfg,
            tmp_path,
            "precision_metrics",
            [
                {
                    "run_id": run.run_id,
                    "step": 100,
                    "layer_idx": 0,
                    "tensor_role": "weights",
                    "numeric_format": "fp8_e4m3",
                    "sqnr_db": 28.5,
                    "clip_saturation_frac": 0.001,
                    "underflow_zero_frac": 0.02,
                }
            ],
        )
        _write_telemetry(
            cfg,
            tmp_path,
            "optimizer_metrics",
            [
                {
                    "run_id": run.run_id,
                    "step": 100,
                    "param_group": "2d_hidden",
                    "optimizer_name": "muon",
                    "effective_lr": 0.02,
                    "rms_update_norm": 0.04,
                    "update_effective_rank": 64.0,
                    "grad_update_cos_sim": 0.72,
                    "momentum_sign_agreement": 0.65,
                }
            ],
        )
        _write_telemetry(
            cfg,
            tmp_path,
            "corpus_windows",
            [
                {
                    "run_id": run.run_id,
                    "dataset_snapshot_id": "snap_v1",
                    "step_start": 0,
                    "step_end": 100,
                    "domain": "code",
                    "realized_token_share": 0.4,
                    "nominal_token_share": 0.4,
                    "epoch_num": 1.0,
                    "quality_score_p50": 0.88,
                }
            ],
        )

        pop = client.get("/api/views/headroom")
        assert pop.status_code == 200
        pdata = pop.json()
        assert pdata["latest_meta_efficiency"] is not None
        assert pdata["latest_meta_efficiency"]["rsi_log_m_flop_per_week"] == 0.22
        assert len(pdata["meta_efficiency_history"]) == 1
        assert pdata["latest_transfer_drift"] is not None
        assert pdata["latest_transfer_drift"]["spearman_corr_window"] == 0.91
        assert pdata["latest_transfer_drift"]["drift_detected"] is False
        assert len(pdata["resource_summary"]) == 1
        assert pdata["resource_summary"][0]["run_id"] == run.run_id
        assert len(pdata["precision_health_summary"]) == 1
        assert len(pdata["optimizer_efficiency_summary"]) == 1
        assert len(pdata["corpus_windows"]) == 1


def test_frontier_isolates_eval_suites_and_separates_all_suites(tmp_path: Path) -> None:
    """Incompatible eval suites must never merge into one vertical spike line on /api/views/frontier."""
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    repo = ArchiveRepository(app.state.db)

    _seed_prereqs(repo, suite_id="suite_dev", snapshot_id="snap_multi", fingerprint_hash="fp_multi")
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="suite_zeroshot",
            suite_kind="continuous_downstream",
            manifest_sha256="f" * 64,
        )
    )
    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Multi-suite eval run",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Test multi-suite separation",
            minimal_diff_summary="Eval on dev + zeroshot suites",
            base_git_sha="d" * 40,
            config_json={"lr": 1e-3},
        )
    )
    run = repo.create_run(
        RunCreate(
            run_id="run-multi-suite",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_multi",
            dataset_snapshot_id="snap_multi",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xB200",
            tier=RunTier.T1_PROXY,
            n_active_params=50_000_000,
            n_total_params=50_000_000,
            target_tokens=5_000_000,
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
                "step": 1000,
                "ts": now_iso,
                "eval_suite_id": "suite_dev",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 0.62,
                "direct_flops": 1e16,
                "all_in_flops": 1.1e16,
                "wallclock_gpu_hours": 0.5,
                "tokens_seen": 1_000_000,
            },
            {
                "run_id": run.run_id,
                "step": 2000,
                "ts": now_iso,
                "eval_suite_id": "suite_dev",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 0.54,
                "direct_flops": 2e16,
                "all_in_flops": 2.2e16,
                "wallclock_gpu_hours": 1.0,
                "tokens_seen": 2_000_000,
            },
            {
                "run_id": run.run_id,
                "step": 2000,
                "ts": now_iso,
                "eval_suite_id": "suite_zeroshot",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 4.25,
                "direct_flops": 2e16,
                "all_in_flops": 2.2e16,
                "wallclock_gpu_hours": 1.0,
                "tokens_seen": 2_000_000,
            },
        ],
    )

    with TestClient(app) as client:
        # Default frontier isolates the resolved uncheatable suite (no 4.25 vertical spike!)
        default_resp = client.get("/api/views/frontier")
        assert default_resp.status_code == 200
        d = default_resp.json()
        assert d["eval_suite_id"] == "suite_dev"
        assert set(d["available_eval_suites"]) >= {"suite_dev", "suite_zeroshot"}
        assert len(d["internal_series"]) == 1
        assert [p["bpb"] for p in d["internal_series"][0]["points"]] == [0.62, 0.54]

        # Explicit `__all__` keeps suites as separate trajectories (never merged into 1 line!)
        all_resp = client.get("/api/views/frontier?eval_suite_id=__all__")
        assert all_resp.status_code == 200
        a = all_resp.json()
        assert len(a["internal_series"]) == 2
        suites_returned = {s["eval_suite_id"]: [p["bpb"] for p in s["points"]] for s in a["internal_series"]}
        assert suites_returned == {"suite_dev": [0.62, 0.54], "suite_zeroshot": [4.25]}


def test_frontier_isolates_domains_and_prevents_vertical_spikes(tmp_path: Path) -> None:
    """Multi-domain eval_results (code/math/web/science/overall) at identical FLOPs must never merge into vertical spikes."""
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    repo = ArchiveRepository(app.state.db)

    _seed_prereqs(
        repo,
        suite_id="osai_stem_4dom_v1",
        snapshot_id="snap_dom",
        fingerprint_hash="fp_dom",
    )
    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Multi-domain stem eval",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Per-domain BPB isolation prevents vertical sawtooth spikes.",
            minimal_diff_summary="test",
            base_git_sha="e" * 40,
            config_json={"lr": 1e-3},
        )
    )
    run = repo.create_run(
        RunCreate(
            run_id="exp0008-e1-r1-stem50m",
            experiment_id=exp.experiment_id,
            fingerprint_hash="fp_dom",
            dataset_snapshot_id="snap_dom",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTX-PRO-6000",
            tier=RunTier.T2_SWEEP,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=50_000_000,
        )
    )
    now_iso = datetime.now(UTC).isoformat()
    rows = []
    for step, flops, vals in [
        (381, 2.202e16, {"overall": 1.0936, "code": 0.4753, "math": 1.2905, "science": 1.2389, "web": 1.3695}),
        (763, 4.410e16, {"overall": 1.0337, "code": 0.4340, "math": 1.2256, "science": 1.1342, "web": 1.3411}),
    ]:
        for dom, bpb_val in vals.items():
            rows.append(
                {
                    "run_id": run.run_id,
                    "step": step,
                    "ts": now_iso,
                    "eval_suite_id": "osai_stem_4dom_v1",
                    "domain": dom,
                    "metric_name": "bpb",
                    "value": bpb_val,
                    "direct_flops": flops,
                    "all_in_flops": flops,
                    "wallclock_gpu_hours": 0.25 if step == 381 else 0.50,
                    "tokens_seen": 25_000_000 if step == 381 else 50_000_000,
                }
            )
    _write_telemetry(cfg, tmp_path, "eval_results", rows)

    with TestClient(app) as client:
        # Default resolves strictly to `overall` — NO 0.43 code / 1.37 web vertical spike!
        default_resp = client.get("/api/views/frontier")
        assert default_resp.status_code == 200
        d = default_resp.json()
        assert d["domain"] == "overall"
        assert d["available_domains"][0] == "overall"
        assert set(d["available_domains"]) == {"overall", "code", "math", "science", "web"}
        assert len(d["internal_series"]) == 1
        assert d["internal_series"][0]["domain"] == "overall"
        assert [p["bpb"] for p in d["internal_series"][0]["points"]] == [1.0936, 1.0337]

        # Explicit domain=code isolates strictly to code
        code_resp = client.get("/api/views/frontier?domain=code")
        assert code_resp.status_code == 200
        c = code_resp.json()
        assert c["domain"] == "code"
        assert len(c["internal_series"]) == 1
        assert [p["bpb"] for p in c["internal_series"][0]["points"]] == [0.4753, 0.4340]

        # Explicit domain=__all__ separates each domain into its own clean series (5 series, 2 pts each)
        all_dom_resp = client.get("/api/views/frontier?domain=__all__")
        assert all_dom_resp.status_code == 200
        ad = all_dom_resp.json()
        assert len(ad["internal_series"]) == 5
        by_dom = {s["domain"]: [p["bpb"] for p in s["points"]] for s in ad["internal_series"]}
        assert by_dom["overall"] == [1.0936, 1.0337]
        assert by_dom["code"] == [0.4753, 0.4340]
        assert by_dom["web"] == [1.3695, 1.3411]


# ---------------------------------------------------------------------------
# Google Colab CLI OAuth, Sessions, Exec, & Live `colab:<session>` Notebook Dispatch
# ---------------------------------------------------------------------------

_COLAB_TEST_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _FakeColabOAuthProcess:
    """Thread-safe fake Popen that yields a Google OAuth URL and waits on an Event."""

    def __init__(
        self,
        *,
        auth_url: str,
        release_event: threading.Event,
        final_lines: list[str],
        returncode: int = 0,
    ) -> None:
        self._auth_url = auth_url
        self._release = release_event
        self._final_lines = final_lines
        self._returncode = returncode
        self._done = False
        self.stdout: Iterator[str] = self._line_stream()

    def _line_stream(self) -> Iterator[str]:
        yield f"Open this URL in your browser to authorize: {self._auth_url}\n"
        self._release.wait(timeout=5.0)
        yield from self._final_lines
        self._done = True

    def poll(self) -> int | None:
        return self._returncode if self._done else None

    def wait(self, timeout: float | None = None) -> int:
        self._release.wait(timeout=timeout or 5.0)
        self._done = True
        return self._returncode


def test_colab_rest_oauth_sessions_exec_notebook_dispatch_and_stop(tmp_path: Path) -> None:
    """End-to-end offline TestClient test covering all 6 /api/colab/* routes & live notebook dispatch."""
    ssh_cfg_path = tmp_path / ".ssh" / "config"
    cfg = ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "colab-test-lab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
            "notebooks": {
                "enable_embedded_workbench": True,
                "jupyter_gateway_url": "http://127.0.0.1:59999",
                "notebook_artifact_prefix": "notebooks/",
            },
            "connectors": {
                "colab": {
                    "cli_binary": "colab",
                    "auth_strategy": "oauth2",
                    "auto_configure_ssh": True,
                    "auto_ingest_logs": True,
                    "ssh_config_path": ssh_cfg_path.as_posix(),
                }
            },
        }
    )

    mgr_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    mgr_db.create_schema()
    mgr_store = create_artifact_store(cfg, base_dir=tmp_path)

    oauth_url = "https://accounts.google.com/o/oauth2/auth?client_id=reishi-test&state=abc123"
    oauth_release = threading.Event()
    state: dict[str, Any] = {
        "authenticated": False,
        "sessions": {},
        "cli_calls": [],
        "fail_next_exec": False,
        "fail_new_session": None,
    }

    def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeColabOAuthProcess:
        state["cli_calls"].append(("popen", list(cmd), None))
        return _FakeColabOAuthProcess(
            auth_url=oauth_url,
            release_event=oauth_release,
            final_lines=[
                "Authenticated as researcher@lab.org\n",
                "Scopes: https://www.googleapis.com/auth/colaboratory\n",
            ],
            returncode=0,
        )

    def fake_subprocess_runner(
        cmd: list[str],
        *,
        input: str | None = None,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        state["cli_calls"].append(("run", list(cmd), input))
        # Strip leading binary and optional --auth=... flag
        args = cmd[1:]
        if args and args[0].startswith("--auth="):
            args = args[1:]
        subcmd = args[0] if args else ""

        if subcmd == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="google-colab-cli 0.8.2\n", stderr="")

        if subcmd == "whoami":
            if state["authenticated"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=(
                        "Email: researcher@lab.org\n"
                        "Scopes: https://www.googleapis.com/auth/colaboratory\n"
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Not authenticated. Run colab auth.\n")

        if subcmd == "usage":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="42.5 compute units remaining\n", stderr=""
            )

        if subcmd == "sessions":
            if not state["authenticated"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Not authenticated\n")
            payload = {"sessions": list(state["sessions"].values())}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if subcmd == "new":
            sess_idx = args.index("-s") + 1
            sess_name = args[sess_idx]
            if state["fail_new_session"] == sess_name:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Quota exhausted for requested accelerator\n"
                )
            gpu = args[args.index("--gpu") + 1] if "--gpu" in args else None
            tpu = args[args.index("--tpu") + 1] if "--tpu" in args else None
            high_mem = "--high-mem" in args
            hw = gpu or tpu or "CPU"
            state["sessions"][sess_name] = {
                "session_name": sess_name,
                "hardware": hw,
                "gpu": gpu,
                "tpu": tpu,
                "high_mem": high_mem,
                "status": "running",
                "colab_url": f"https://colab.research.google.com/drive/mock-{sess_name}",
            }
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"Session {sess_name} started ({hw})\n", stderr=""
            )

        if subcmd == "url":
            sess_name = args[args.index("-s") + 1]
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"https://colab.research.google.com/drive/mock-{sess_name}\n",
                stderr="",
            )

        if subcmd == "exec":
            sess_name = args[args.index("-s") + 1]
            if state["fail_next_exec"]:
                state["fail_next_exec"] = False
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
            if "--output-image" in args:
                img_path = Path(args[args.index("--output-image") + 1])
                img_path.write_bytes(_COLAB_TEST_PNG)
            code = input or ""
            if "REISHI_COLAB_BRIDGE_READY" in code:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=(
                        "Device: Tesla T4 (15.0GB)\n"
                        f"REISHI_COLAB_BRIDGE_READY session={sess_name} gpu=Tesla T4 (15.0GB) run_id=auto\n"
                    ),
                    stderr="",
                )
            if "reishi_log_step(" in code:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=(
                        "step=10 | loss=2.340000 | val_bpb=1.180000 | lr=0.001 | "
                        "tokens=10240 | flops=1.500000e+15\n"
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=f"REMOTE_COLAB_KERNEL[{sess_name}]: {code.strip()}\n",
                stderr="",
            )

        if subcmd == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout="Tesla T4\n", stderr="")

        if subcmd == "restart-kernel":
            sess_name = args[args.index("-s") + 1]
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"Restarted kernel for {sess_name}\n", stderr=""
            )

        if subcmd == "stop":
            sess_name = args[args.index("-s") + 1]
            state["sessions"].pop(sess_name, None)
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"Stopped session {sess_name}\n", stderr=""
            )

        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"Unexpected subcmd: {subcmd}\n")

    colab_mgr = ColabCliManager(
        cfg,
        base_dir=tmp_path,
        db=mgr_db,
        artifact_store=mgr_store,
        binary="/usr/local/bin/colab",
        ssh_config_path=ssh_cfg_path,
        subprocess_runner=fake_subprocess_runner,
        popen_factory=fake_popen,
    )
    app = create_app(cfg, base_dir=tmp_path, colab_manager=colab_mgr)
    assert app.state.colab_manager is colab_mgr

    try:
        with TestClient(app) as client:
            # 1. Auth status (unauthenticated) -> start OAuth -> pending_consent -> authenticated
            st0 = client.get("/api/colab/auth/status")
            assert st0.status_code == 200
            d0 = st0.json()
            assert d0["cli_installed"] is True
            assert d0["cli_version"] == "google-colab-cli 0.8.2"
            assert d0["authenticated"] is False
            assert d0["oauth_flow_state"] == "idle"

            oauth_resp = client.post("/api/colab/auth/oauth/start")
            assert oauth_resp.status_code == 200
            od = oauth_resp.json()
            assert od["started"] is True
            assert od["already_authenticated"] is False
            assert od["state"] == "pending_consent"
            assert od["auth_url"] == oauth_url

            st_pending = client.get("/api/colab/auth/status")
            assert st_pending.status_code == 200
            dp = st_pending.json()
            assert dp["authenticated"] is False
            assert dp["oauth_flow_state"] == "pending_consent"
            assert dp["oauth_auth_url"] == oauth_url

            # Complete OAuth consent and transition mock CLI to authenticated
            state["authenticated"] = True
            oauth_release.set()
            if colab_mgr._oauth_thread is not None:
                colab_mgr._oauth_thread.join(timeout=5.0)

            st_authed = client.get("/api/colab/auth/status")
            assert st_authed.status_code == 200
            da = st_authed.json()
            assert da["authenticated"] is True
            assert da["email"] == "researcher@lab.org"
            assert da["keychain_backed"] is True
            assert da["oauth_flow_state"] == "authenticated"
            assert da["oauth_auth_url"] is None
            assert da["usage_summary"] == "42.5 compute units remaining"

            oauth_again = client.post("/api/colab/auth/oauth/start")
            assert oauth_again.status_code == 200
            assert oauth_again.json()["already_authenticated"] is True
            assert oauth_again.json()["state"] == "authenticated"

            # 2. Validation & error mapping on POST /api/colab/sessions
            assert (
                client.post(
                    "/api/colab/sessions",
                    json={"session_name": "bad-gpu", "gpu": "V100"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/colab/sessions",
                    json={"session_name": "../escape", "gpu": "T4"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/colab/sessions",
                    json={"session_name": "extra-field", "unknown_flag": True},
                ).status_code
                == 422
            )
            state["fail_new_session"] = "quota-fail"
            fail_resp = client.post(
                "/api/colab/sessions",
                json={"session_name": "quota-fail", "gpu": "A100"},
            )
            assert fail_resp.status_code == 502
            assert "Quota exhausted" in fail_resp.json()["detail"]

            # 3. Start session -> list sessions -> inspect auto-created .ipynb notebook
            start_resp = client.post(
                "/api/colab/sessions",
                json={
                    "session_name": "t4-probe",
                    "gpu": "T4",
                    "bootstrap_export_cell": True,
                    "create_notebook": True,
                },
            )
            assert start_resp.status_code == 201
            sess_item = start_resp.json()
            assert sess_item["session_name"] == "t4-probe"
            assert sess_item["hardware"] == "T4"
            assert sess_item["gpu"] == "T4"
            assert sess_item["status"] == "running"
            assert sess_item["ssh_host_alias"] == "reishi-colab-t4-probe"
            assert sess_item["ssh_command"] == "ssh reishi-colab-t4-probe"
            assert sess_item["colab_url"] == "https://colab.research.google.com/drive/mock-t4-probe"
            assert sess_item["bootstrap_ok"] is True
            nb_id = sess_item["notebook_id"]
            assert isinstance(nb_id, str) and len(nb_id) == 36
            assert ssh_cfg_path.is_file()
            assert "Host reishi-colab-t4-probe" in ssh_cfg_path.read_text(encoding="utf-8")

            list_resp = client.get("/api/colab/sessions")
            assert list_resp.status_code == 200
            ldata = list_resp.json()
            assert ldata["cli_installed"] is True
            assert ldata["authenticated"] is True
            assert ldata["usage_summary"] == "42.5 compute units remaining"
            assert len(ldata["sessions"]) == 1
            assert ldata["sessions"][0]["session_name"] == "t4-probe"
            assert ldata["sessions"][0]["notebook_id"] == nb_id

            nb_resp = client.get(f"/api/notebooks/{nb_id}")
            assert nb_resp.status_code == 200
            nb_detail = nb_resp.json()
            assert nb_detail["kernel_target"] == "colab:t4-probe"
            assert nb_detail["notebook_kind"] == "colab_worker"
            assert len(nb_detail["cells"]) == 2
            assert nb_detail["cells"][0]["cell_type"] == "markdown"
            assert "colab:t4-probe" in nb_detail["cells"][0]["source"]
            assert nb_detail["cells"][1]["cell_type"] == "code"
            assert "def reishi_log_step" in nb_detail["cells"][1]["source"]
            assert "REISHI_COLAB_BRIDGE_READY" in nb_detail["cells"][1]["source"]

            # 4. Exec (kernel mode): appends Cell 2, captures PNG, ingests Parquet & refreshes DuckDB reader
            exec_k = client.post(
                "/api/colab/sessions/t4-probe/exec",
                json={
                    "mode": "kernel",
                    "code_or_command": (
                        "reishi_log_step(10, 2.34, val_bpb=1.18, lr=1e-3, tokens=10240, flops=1.5e15)"
                    ),
                    "run_id": "run-colab-live-1",
                    "append_to_notebook": True,
                    "capture_image": True,
                },
            )
            assert exec_k.status_code == 200
            ek = exec_k.json()
            assert ek["session_name"] == "t4-probe"
            assert ek["mode"] == "kernel_exec"
            assert ek["returncode"] == 0
            assert ek["ingested_steps"] >= 1
            assert ek["ingested_evals"] >= 1
            assert ek["notebook_id"] == nb_id
            assert ek["cell_index"] == 2
            assert ek["image_png_base64"] == base64.b64encode(_COLAB_TEST_PNG).decode("ascii")

            # Verify DuckDB reader was invalidated & force-refreshed immediately
            tel_resp = client.get("/api/runs/run-colab-live-1/telemetry")
            assert tel_resp.status_code == 200
            step_rows = tel_resp.json()["step_metrics"]
            assert len(step_rows) == 1
            assert step_rows[0]["step"] == 10
            assert abs(float(step_rows[0]["train_loss"]) - 2.34) < 1e-6

            health_after = client.get("/api/health").json()
            assert health_after["table_row_counts"]["step_metrics"] >= 1
            assert health_after["table_row_counts"]["eval_results"] >= 1

            # 5. Exec (ssh mode): appends Cell 3
            exec_s = client.post(
                "/api/colab/sessions/t4-probe/exec",
                json={
                    "mode": "ssh",
                    "code_or_command": "nvidia-smi --query-gpu=name --format=csv,noheader",
                    "append_to_notebook": True,
                },
            )
            assert exec_s.status_code == 200
            es = exec_s.json()
            assert es["mode"] == "ssh_exec"
            assert es["stdout"] == "Tesla T4\n"
            assert es["returncode"] == 0
            assert es["notebook_id"] == nb_id
            assert es["cell_index"] == 3

            nb_after_exec = client.get(f"/api/notebooks/{nb_id}").json()
            assert len(nb_after_exec["cells"]) == 4
            assert any(
                out.get("output_type") == "display_data"
                and out.get("data", {}).get("image/png") == ek["image_png_base64"]
                for out in nb_after_exec["cells"][2]["outputs"]
            )
            assert nb_after_exec["cells"][3]["source"].startswith("# %% [ssh] ")

            # 6. Live `colab:<name>` dispatch via POST /api/notebooks/{notebook_id}/execute
            calls_before = len(state["cli_calls"])
            nb_exec = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={
                    "cell_index": 2,
                    "source": "print('live_workbench_dispatch')",
                },
            )
            assert nb_exec.status_code == 200
            ned = nb_exec.json()
            assert ned["returncode"] == 0
            assert ned["stdout"] == "REMOTE_COLAB_KERNEL[t4-probe]: print('live_workbench_dispatch')\n"
            assert ned["outputs"][0]["output_type"] == "stream"
            assert ned["outputs"][0]["name"] == "stdout"

            # Verify exact `colab --auth=oauth2 exec -s t4-probe ...` call was dispatched (not local python)
            new_calls = state["cli_calls"][calls_before:]
            assert any(
                kind == "run"
                and "exec" in argv
                and "-s" in argv
                and "t4-probe" in argv
                and stdin_text == "print('live_workbench_dispatch')"
                for kind, argv, stdin_text in new_calls
            )

            # Verify updated source, execution_count, and outputs persisted in .ipynb
            nb_after_dispatch = client.get(f"/api/notebooks/{nb_id}").json()
            assert nb_after_dispatch["cells"][2]["source"] == "print('live_workbench_dispatch')"
            assert nb_after_dispatch["cells"][2]["execution_count"] >= 2
            assert nb_after_dispatch["cells"][2]["outputs"][0]["text"] == ned["stdout"]

            # Verify ColabCliError during workbench execute returns UI-friendly returncode=1 + stderr
            state["fail_next_exec"] = True
            nb_exec_err = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={"cell_index": 2, "source": "import time; time.sleep(999)"},
            )
            assert nb_exec_err.status_code == 200
            err_body = nb_exec_err.json()
            assert err_body["returncode"] == 1
            assert "timed out" in err_body["stderr"].lower()

            # Verify subsequent /api/colab/sessions/{name}/exec still appends cleanly after workbench execute
            exec_k2 = client.post(
                "/api/colab/sessions/t4-probe/exec",
                json={"mode": "kernel", "code_or_command": "x = 42", "append_to_notebook": True},
            )
            assert exec_k2.status_code == 200
            assert exec_k2.json()["cell_index"] == 4

            # Verify NotebookWorkbenchService without colab_manager rejects colab:<session> cleanly
            unconfigured_svc = NotebookWorkbenchService(
                app.state.db,
                cfg,
                artifact_store=mgr_store,
                base_dir=tmp_path,
                colab_manager=None,
            )
            with pytest.raises(NotebookValidationError, match="Colab CLI manager is not configured"):
                unconfigured_svc.execute_cell(nb_id, 2)

            # 7. Stop session: restart_only=True first, then full stop
            restart_resp = client.post(
                "/api/colab/sessions/t4-probe/stop",
                json={"restart_only": True},
            )
            assert restart_resp.status_code == 200
            rr = restart_resp.json()
            assert rr["session_name"] == "t4-probe"
            assert rr["action"] == "restart_kernel"
            assert rr["ok"] is True
            assert len(client.get("/api/colab/sessions").json()["sessions"]) == 1
            assert "Host reishi-colab-t4-probe" in ssh_cfg_path.read_text(encoding="utf-8")

            stop_resp = client.post("/api/colab/sessions/t4-probe/stop")
            assert stop_resp.status_code == 200
            sr = stop_resp.json()
            assert sr["session_name"] == "t4-probe"
            assert sr["action"] == "stop"
            assert sr["ok"] is True
            assert client.get("/api/colab/sessions").json()["sessions"] == []
            assert "Host reishi-colab-t4-probe" not in ssh_cfg_path.read_text(encoding="utf-8")
    finally:
        mgr_db.dispose()


# ---------------------------------------------------------------------------
# Tailscale SSH / Tenstorrent Remote Hosts & Live `ssh:<host>:<session>` Dispatch
# ---------------------------------------------------------------------------


def test_remote_ssh_hosts_probe_sessions_exec_notebook_dispatch_and_stop(tmp_path: Path) -> None:
    """End-to-end offline TestClient test covering all 6 /api/remote-hosts/* routes & ssh: dispatch."""
    tt_image = "ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest-rc"
    cfg = ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "ssh-tt-test-lab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
            "notebooks": {
                "enable_embedded_workbench": True,
                "jupyter_gateway_url": "http://127.0.0.1:59999",
                "notebook_artifact_prefix": "notebooks/",
            },
            "connectors": {
                "ssh_hosts": {
                    "devbox": {
                        "enabled": True,
                        "ssh_target": "devbox@100.64.0.42",
                        "port": 22,
                        "label": "Devbox Blackhole p150a",
                        "hardware_sku": "1xTT-Blackhole-p150a",
                        "accelerator_family": "tenstorrent",
                        "connector_kind": "tenstorrent",
                        "gpu_count": 1,
                        "work_dir": "~/reishi_work",
                        "default_runtime_mode": "docker",
                        "docker_image": tt_image,
                        "docker_extra_args": [
                            "--device=/dev/tenstorrent",
                            "-v",
                            "/dev/hugepages-1G:/dev/hugepages-1G",
                        ],
                        "tt_smi_bin": "~/.tenstorrent-venv/bin/tt-smi",
                        "auto_ingest_logs": True,
                    }
                }
            },
        }
    )

    mgr_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    mgr_db.create_schema()
    mgr_store = create_artifact_store(cfg, base_dir=tmp_path)

    test_png_b64 = base64.b64encode(_COLAB_TEST_PNG).decode("ascii")
    state: dict[str, Any] = {
        "sessions": {},
        "ssh_calls": [],
        "fail_next_launch": False,
        "fail_next_kernel": False,
        "fail_next_stop": False,
        "pid_counter": 5000,
    }

    def fake_ssh_runner(
        cmd: list[str],
        *,
        input: str | None = None,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        state["ssh_calls"].append((list(cmd), input))
        remote_cmd = cmd[-1]

        # 1. Probe host script
        if "base64.b64decode(sys.argv[1])" in remote_cmd:
            probe_payload = {
                "hostname": "tt-devbox",
                "kernel": "6.8.0-45-generic",
                "os_pretty": "Ubuntu 24.04.1 LTS",
                "cpu_model": "AMD EPYC 9354P 32-Core Processor",
                "cpu_cores": 64,
                "ram_total_gb": 256.0,
                "ram_available_gb": 210.5,
                "disk_total_gb": 3800.0,
                "disk_free_gb": 2950.25,
                "tailscale_ip": "100.64.0.42",
                "docker_available": True,
                "docker_image_present": True,
                "tenstorrent_devices": ["/dev/tenstorrent/0"],
                "tt_smi_json": {
                    "host_info": {"Driver": "TT-KMD 2.7.0"},
                    "device_info": [
                        {
                            "smbus_telem": {
                                "BOARD_ID_HIGH": "0x100",
                                "BOARD_ID_LOW": "0x00001234",
                                "AICLK": "0x0546",
                                "TDP": "0x0041",
                                "TDC": "0x0028",
                                "ASIC_TEMPERATURE": "0x002c8000",
                                "FAN_RPM": "0x07d0",
                                "DDR_STATUS": "0x5555",
                                "ENABLED_TENSIX_COL": "0x3fff",
                            }
                        }
                    ],
                },
                "nvidia_gpus": [],
                "active_sessions": list(state["sessions"].values()),
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(probe_payload) + "\n", stderr="")

        # 2. List sessions meta.json glob
        if "glob.glob(os.path.expanduser('~/.reishi_kernels/*/meta.json'))" in remote_cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(list(state["sessions"].values())) + "\n", stderr=""
            )

        # 3. Read single session meta.json
        if 'cat "$HOME/.reishi_kernels/' in remote_cmd and "/meta.json" in remote_cmd:
            for sname, meta in state["sessions"].items():
                if f"/.reishi_kernels/{sname}/meta.json" in remote_cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(meta), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # 4. Deploy kernel/client/meta files
        if 'KDIR="$HOME/.reishi_kernels/' in remote_cmd and 'base64 -d > "$KDIR/meta.json"' in remote_cmd:
            # Extract base64 meta payload between "printf %s " and " | base64 -d > \"$KDIR/meta.json\""
            marker = ' | base64 -d > "$KDIR/meta.json"'
            before = remote_cmd.split(marker, 1)[0]
            meta_b64 = before.rsplit("printf %s ", 1)[1].strip().strip("'")
            meta = json.loads(base64.b64decode(meta_b64).decode("utf-8"))
            state["sessions"][meta["session_name"]] = meta
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # 5. Launch docker or host daemon
        if "docker run -d --name " in remote_cmd or "nohup " in remote_cmd:
            if state["fail_next_launch"]:
                state["fail_next_launch"] = False
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="docker: device /dev/tenstorrent busy\n"
                )
            state["pid_counter"] += 1
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # 6. Cleanup on stop_session
        if 'rm -rf "$KDIR"' in remote_cmd:
            if state["fail_next_stop"]:
                state["fail_next_stop"] = False
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
            for sname in list(state["sessions"]):
                if f'KDIR="$HOME/.reishi_kernels/{sname}"' in remote_cmd:
                    state["sessions"].pop(sname, None)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # 7. Persistent kernel Unix-socket client request
        if "client.py" in remote_cmd:
            if state["fail_next_kernel"]:
                state["fail_next_kernel"] = False
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
            req = json.loads(input or "{}")
            action = req.get("action")
            if action == "ping":
                resp = {
                    "ok": True,
                    "pong": True,
                    "pid": state["pid_counter"],
                    "cwd": "/home/user/reishi_work/tt-api",
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(resp), stderr="")
            if action == "shutdown":
                resp = {"ok": True, "shutdown": True, "pid": state["pid_counter"]}
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(resp), stderr="")
            if action == "exec":
                code = str(req.get("code") or "")
                capture_img = bool(req.get("capture_image", True))
                if "REISHI_REMOTE_SSH_BRIDGE_READY" in code:
                    resp = {
                        "ok": True,
                        "stdout": (
                            "Host: tt-devbox | Python: /opt/venv/bin/python3 (3.10.12)\n"
                            "Device: 1xTT-Blackhole-p150a (1 TT device(s), ttnn-ready)\n"
                            "REISHI_REMOTE_SSH_BRIDGE_READY host=devbox session=tt-api mode=docker run_id=auto\n"
                        ),
                        "stderr": "",
                        "returncode": 0,
                        "elapsed_ms": 14.2,
                        "image_png_base64": None,
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(resp), stderr="")
                if "reishi_log_step(" in code:
                    resp = {
                        "ok": True,
                        "stdout": (
                            "step=25 | loss=2.120000 | val_bpb=1.095000 | lr=0.0005 | "
                            "tokens=25600 | flops=3.200000e+15\n"
                        ),
                        "stderr": "",
                        "returncode": 0,
                        "elapsed_ms": 42.7,
                        "image_png_base64": test_png_b64 if capture_img else None,
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(resp), stderr="")
                resp = {
                    "ok": True,
                    "stdout": f"REMOTE_TT_KERNEL: {code.strip()}\n",
                    "stderr": "",
                    "returncode": 0,
                    "elapsed_ms": 8.5,
                    "image_png_base64": test_png_b64 if capture_img else None,
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(resp), stderr="")

        # 8. Shell execution (inside Docker container OR bare host)
        if remote_cmd.startswith("docker exec "):
            return subprocess.CompletedProcess(
                cmd, 0, stdout="IN_CONTAINER: ttnn 0.58.0 on Blackhole p150a\n", stderr=""
            )
        if "mkdir -p " in remote_cmd and " && cd " in remote_cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="ON_HOST: /dev/tenstorrent/0\n", stderr=""
            )

        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"Unexpected SSH cmd: {remote_cmd}")

    ssh_mgr = RemoteSshHostManager(
        cfg,
        base_dir=tmp_path,
        db=mgr_db,
        artifact_store=mgr_store,
        subprocess_runner=fake_ssh_runner,
    )
    app = create_app(cfg, base_dir=tmp_path, ssh_host_manager=ssh_mgr)
    assert app.state.ssh_host_manager is ssh_mgr

    try:
        with TestClient(app) as client:
            # 1. GET /api/remote-hosts & GET /api/remote-hosts/sessions
            hosts_resp = client.get("/api/remote-hosts")
            assert hosts_resp.status_code == 200
            hdata = hosts_resp.json()
            assert len(hdata["configured_hosts"]) == 1
            hc = hdata["configured_hosts"][0]
            assert hc["host_id"] == "devbox"
            assert hc["label"] == "Devbox Blackhole p150a"
            assert hc["ssh_target"] == "devbox@100.64.0.42"
            assert hc["hardware_sku"] == "1xTT-Blackhole-p150a"
            assert hc["accelerator_family"] == "tenstorrent"
            assert hc["connector_kind"] == "tenstorrent"
            assert hc["default_runtime_mode"] == "docker"
            assert hc["docker_image"] == tt_image
            assert hdata["sessions"] == []

            # Route ordering check: /api/remote-hosts/sessions works with optional host_id filter
            sess_list0 = client.get("/api/remote-hosts/sessions?host_id=devbox")
            assert sess_list0.status_code == 200
            assert len(sess_list0.json()["configured_hosts"]) == 1
            assert client.get("/api/remote-hosts/sessions?host_id=no-such-host").status_code == 422

            # 2. POST /api/remote-hosts/devbox/probe -> Tenstorrent telemetry fields
            probe_resp = client.post("/api/remote-hosts/devbox/probe")
            assert probe_resp.status_code == 200
            pdata = probe_resp.json()
            assert pdata["host_id"] == "devbox"
            assert pdata["reachable"] is True
            assert pdata["connector_kind"] == "tenstorrent"
            assert pdata["hostname"] == "tt-devbox"
            assert pdata["tailscale_ip"] == "100.64.0.42"
            assert pdata["cpu_cores"] == 64
            assert pdata["ram_total_gb"] == 256.0
            assert pdata["disk_free_gb"] == 2950.25
            assert pdata["docker_available"] is True
            assert pdata["docker_image_present"] is True
            assert pdata["tenstorrent_devices"] == ["/dev/tenstorrent/0"]
            assert pdata["tenstorrent_driver"] == "TT-KMD 2.7.0"
            assert len(pdata["tenstorrent_telemetry"]) == 1
            tt0 = pdata["tenstorrent_telemetry"][0]
            assert tt0["device_index"] == 0
            assert tt0["board_id"] == "10000001234"
            assert tt0["aiclk_mhz"] == 1350
            assert tt0["tdp_watts"] == 65
            assert tt0["tdc_amps"] == 40
            assert tt0["asic_temp_c"] == 44.5
            assert tt0["fan_rpm"] == 2000
            assert tt0["ddr_status"] == "0x5555"
            assert tt0["enabled_tensix_cols"] == "0x3fff"

            # Invalid / unknown host probe -> 404 for unknown, 422 for malformed host_id
            assert client.post("/api/remote-hosts/unknown-box/probe").status_code == 404
            assert client.post("/api/remote-hosts/bad$host/probe").status_code == 422

            # 3. Validation & 502 error mapping on POST /api/remote-hosts/sessions
            assert (
                client.post(
                    "/api/remote-hosts/sessions",
                    json={"host_id": "unknown-box", "session_name": "tt-api"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/remote-hosts/sessions",
                    json={"host_id": "devbox", "session_name": "../escape"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/remote-hosts/sessions",
                    json={"host_id": "devbox", "session_name": "tt-api", "extra_nope": True},
                ).status_code
                == 422
            )
            state["fail_next_launch"] = True
            fail_launch = client.post(
                "/api/remote-hosts/sessions",
                json={"host_id": "devbox", "session_name": "tt-busy"},
            )
            assert fail_launch.status_code == 502
            assert "/dev/tenstorrent busy" in fail_launch.json()["detail"]
            state["sessions"].pop("tt-busy", None)

            # 4. POST /api/remote-hosts/sessions -> 201 + live .ipynb with kernel_target="ssh:devbox:tt-api"
            start_resp = client.post(
                "/api/remote-hosts/sessions",
                json={
                    "host_id": "devbox",
                    "session_name": "tt-api",
                    "runtime_mode": "auto",
                    "bootstrap_export_cell": True,
                    "create_notebook": True,
                },
            )
            assert start_resp.status_code == 201
            sitem = start_resp.json()
            assert sitem["host_id"] == "devbox"
            assert sitem["session_name"] == "tt-api"
            assert sitem["ssh_target"] == "devbox@100.64.0.42"
            assert sitem["ssh_command"] == "ssh devbox@100.64.0.42"
            assert sitem["kernel_target"] == "ssh:devbox:tt-api"
            assert sitem["runtime_mode"] == "docker"
            assert sitem["docker_container"] == "reishi-ssh-devbox-tt-api"
            assert sitem["docker_image"] == tt_image
            assert sitem["hardware_sku"] == "1xTT-Blackhole-p150a"
            assert sitem["accelerator_family"] == "tenstorrent"
            assert sitem["status"] == "running"
            assert sitem["bootstrap_ok"] is True
            assert isinstance(sitem["pid"], int)
            nb_id = sitem["notebook_id"]
            assert isinstance(nb_id, str) and len(nb_id) == 36

            # Confirm listed under both /api/remote-hosts and /api/remote-hosts/sessions
            listed = client.get("/api/remote-hosts").json()
            assert len(listed["sessions"]) == 1
            assert listed["sessions"][0]["kernel_target"] == "ssh:devbox:tt-api"
            assert listed["sessions"][0]["notebook_id"] == nb_id

            nb_detail = client.get(f"/api/notebooks/{nb_id}").json()
            assert nb_detail["kernel_target"] == "ssh:devbox:tt-api"
            assert len(nb_detail["cells"]) == 2
            assert nb_detail["cells"][0]["cell_type"] == "markdown"
            assert "ssh:devbox:tt-api" in nb_detail["cells"][0]["source"]
            assert nb_detail["cells"][1]["cell_type"] == "code"
            assert "REISHI_REMOTE_SSH_BRIDGE_READY" in nb_detail["cells"][1]["source"]

            # 5. POST /api/remote-hosts/devbox/sessions/tt-api/exec (kernel mode) + auto-ingest refresh
            exec_k = client.post(
                "/api/remote-hosts/devbox/sessions/tt-api/exec",
                json={
                    "mode": "kernel",
                    "code_or_command": (
                        "reishi_log_step(25, 2.12, val_bpb=1.095, lr=5e-4, tokens=25600, flops=3.2e15)"
                    ),
                    "run_id": "run-tt-blackhole-1",
                    "append_to_notebook": True,
                    "capture_image": True,
                },
            )
            assert exec_k.status_code == 200
            ek = exec_k.json()
            assert ek["host_id"] == "devbox"
            assert ek["session_name"] == "tt-api"
            assert ek["mode"] == "kernel_exec"
            assert ek["returncode"] == 0
            assert ek["ingested_steps"] >= 1
            assert ek["ingested_evals"] >= 1
            assert ek["notebook_id"] == nb_id
            assert ek["cell_index"] == 2
            assert ek["image_png_base64"] == test_png_b64

            # Verify DuckDB reader was immediately invalidated & refreshed
            tel_resp = client.get("/api/runs/run-tt-blackhole-1/telemetry")
            assert tel_resp.status_code == 200
            steps = tel_resp.json()["step_metrics"]
            assert len(steps) == 1
            assert steps[0]["step"] == 25
            assert abs(float(steps[0]["train_loss"]) - 2.12) < 1e-6

            health_after = client.get("/api/health").json()
            assert health_after["table_row_counts"]["step_metrics"] >= 1
            assert health_after["table_row_counts"]["eval_results"] >= 1

            # 6. POST /api/remote-hosts/devbox/sessions/tt-api/exec (shell mode: container + host)
            exec_docker = client.post(
                "/api/remote-hosts/devbox/sessions/tt-api/exec",
                json={
                    "mode": "shell",
                    "code_or_command": "python3 -c 'import ttnn; print(ttnn.__version__)'",
                    "in_container": True,
                    "append_to_notebook": True,
                },
            )
            assert exec_docker.status_code == 200
            ed = exec_docker.json()
            assert ed["mode"] == "docker_exec"
            assert ed["stdout"] == "IN_CONTAINER: ttnn 0.58.0 on Blackhole p150a\n"
            assert ed["returncode"] == 0
            assert ed["cell_index"] == 3

            exec_host = client.post(
                "/api/remote-hosts/devbox/sessions/tt-api/exec",
                json={
                    "mode": "shell",
                    "code_or_command": "ls /dev/tenstorrent",
                    "in_container": False,
                    "append_to_notebook": True,
                },
            )
            assert exec_host.status_code == 200
            eh = exec_host.json()
            assert eh["mode"] == "ssh_exec"
            assert eh["stdout"] == "ON_HOST: /dev/tenstorrent/0\n"
            assert eh["returncode"] == 0
            assert eh["cell_index"] == 4

            # Error handling on exec: empty shell command -> 422, SSH timeout -> 502
            assert (
                client.post(
                    "/api/remote-hosts/devbox/sessions/tt-api/exec",
                    json={"mode": "shell", "code_or_command": "   "},
                ).status_code
                == 422
            )
            state["fail_next_kernel"] = True
            assert (
                client.post(
                    "/api/remote-hosts/devbox/sessions/tt-api/exec",
                    json={"mode": "kernel", "code_or_command": "print('timeout')"},
                ).status_code
                == 502
            )

            # 7. POST /api/notebooks/{notebook_id}/execute -> dispatches to ssh_host_manager.exec_cell
            calls_before = len(state["ssh_calls"])
            nb_exec = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={
                    "cell_index": 2,
                    "source": "import ttnn; print('blackhole_ok')",
                },
            )
            assert nb_exec.status_code == 200
            ned = nb_exec.json()
            assert ned["returncode"] == 0
            assert ned["stdout"] == "REMOTE_TT_KERNEL: import ttnn; print('blackhole_ok')\n"
            assert ned["outputs"][0] == {
                "output_type": "stream",
                "name": "stdout",
                "text": "REMOTE_TT_KERNEL: import ttnn; print('blackhole_ok')\n",
            }
            assert any(
                out.get("output_type") == "display_data"
                and out.get("data", {}).get("image/png") == test_png_b64
                for out in ned["outputs"]
            )

            # Confirm SSH client.py kernel exec call was actually issued (not local python)
            new_calls = state["ssh_calls"][calls_before:]
            assert any(
                "client.py" in argv[-1]
                and stdin_text is not None
                and "blackhole_ok" in stdin_text
                for argv, stdin_text in new_calls
            )

            # Verify persisted source, execution_count, and outputs in .ipynb
            nb_after = client.get(f"/api/notebooks/{nb_id}").json()
            assert nb_after["cells"][2]["source"] == "import ttnn; print('blackhole_ok')"
            assert nb_after["cells"][2]["execution_count"] >= 2
            assert nb_after["cells"][2]["outputs"][0]["text"] == ned["stdout"]

            # RemoteSshHostError during notebook workbench execute returns UI-friendly returncode=1
            state["fail_next_kernel"] = True
            nb_exec_err = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={"cell_index": 2, "source": "import time; time.sleep(999)"},
            )
            assert nb_exec_err.status_code == 200
            assert nb_exec_err.json()["returncode"] == 1
            assert "timed out" in nb_exec_err.json()["stderr"].lower()

            # Malformed ssh: kernel_target -> 422
            bad_nb = client.post(
                "/api/notebooks",
                json={
                    "title": "Malformed SSH Target",
                    "kernel_target": "ssh:only-host-no-session",
                    "cells": [{"cell_type": "code", "source": "print(1)"}],
                },
            ).json()
            assert (
                client.post(
                    f"/api/notebooks/{bad_nb['notebook_id']}/execute",
                    json={"cell_index": 0},
                ).status_code
                == 422
            )

            # NotebookWorkbenchService without ssh_host_manager rejects ssh:<host>:<session>
            unconfigured_svc = NotebookWorkbenchService(
                app.state.db,
                cfg,
                artifact_store=mgr_store,
                base_dir=tmp_path,
                ssh_host_manager=None,
            )
            with pytest.raises(
                NotebookValidationError, match="Remote SSH host manager is not configured"
            ):
                unconfigured_svc.execute_cell(nb_id, 2)

            # 8. POST /api/remote-hosts/devbox/sessions/tt-api/stop (restart_only=True & False)
            restart_resp = client.post(
                "/api/remote-hosts/devbox/sessions/tt-api/stop",
                json={"restart_only": True},
            )
            assert restart_resp.status_code == 200
            rr = restart_resp.json()
            assert rr["host_id"] == "devbox"
            assert rr["session_name"] == "tt-api"
            assert rr["action"] == "restart_kernel"
            assert rr["ok"] is True
            assert len(client.get("/api/remote-hosts").json()["sessions"]) == 1

            # Unknown host on stop -> 422; SSH failure on stop -> 502
            assert (
                client.post(
                    "/api/remote-hosts/unknown-box/sessions/tt-api/stop",
                    json={"restart_only": False},
                ).status_code
                == 422
            )
            state["fail_next_stop"] = True
            assert (
                client.post(
                    "/api/remote-hosts/devbox/sessions/tt-api/stop",
                    json={"restart_only": False},
                ).status_code
                == 502
            )

            stop_resp = client.post(
                "/api/remote-hosts/devbox/sessions/tt-api/stop",
                json={"restart_only": False},
            )
            assert stop_resp.status_code == 200
            sr = stop_resp.json()
            assert sr["host_id"] == "devbox"
            assert sr["session_name"] == "tt-api"
            assert sr["action"] == "stop"
            assert sr["ok"] is True
            assert client.get("/api/remote-hosts").json()["sessions"] == []
    finally:
        mgr_db.dispose()


# ---------------------------------------------------------------------------
# Lightning.ai CLI OAuth, Studios, Switch-Machine, Exec & Live `lightning:<studio>` Dispatch
# ---------------------------------------------------------------------------


class _FakeLineStream:
    """Line-buffered fake stdout implementing `.readline()` for `iter(stream.readline, '')`."""

    def __init__(self, lines: Iterator[str]) -> None:
        self._iter = lines

    def readline(self) -> str:
        return next(self._iter, "")


class _FakeLightningOAuthProcess:
    """Thread-safe fake Popen that yields a Lightning OAuth URL and waits on an Event."""

    def __init__(
        self,
        *,
        auth_url: str,
        release_event: threading.Event,
        done_event: threading.Event,
        final_lines: list[str],
        returncode: int = 0,
    ) -> None:
        self._auth_url = auth_url
        self._release = release_event
        self._done_evt = done_event
        self._final_lines = final_lines
        self._returncode = returncode
        self._done = False
        self.stdout = _FakeLineStream(self._line_stream())

    def _line_stream(self) -> Iterator[str]:
        yield f"Open this URL in your browser to sign in: {self._auth_url}\n"
        self._release.wait(timeout=5.0)
        yield from self._final_lines

    def poll(self) -> int | None:
        return self._returncode if self._done else None

    def wait(self, timeout: float | None = None) -> int:
        self._release.wait(timeout=timeout or 5.0)
        self._done = True
        self._done_evt.set()
        return self._returncode


def test_lightning_rest_oauth_studios_switch_exec_notebook_dispatch_and_stop(
    tmp_path: Path,
) -> None:
    """End-to-end offline TestClient test covering all 7 /api/lightning/* routes & lightning: dispatch."""
    fake_bin = tmp_path / "bin" / "lightning"
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    ssh_cfg_path = tmp_path / ".ssh" / "config"

    cfg = ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "lightning-test-lab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
            "notebooks": {
                "enable_embedded_workbench": True,
                "jupyter_gateway_url": "http://127.0.0.1:59999",
                "notebook_artifact_prefix": "notebooks/",
            },
            "connectors": {
                "lightning": {
                    "cli_binary": fake_bin.as_posix(),
                    "default_teamspace": "osailabs/rsi",
                    "default_machine": "L4",
                    "use_keychain": True,
                    "auto_configure_ssh": True,
                    "auto_ingest_logs": True,
                    "ssh_config_path": ssh_cfg_path.as_posix(),
                }
            },
        }
    )

    mgr_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    mgr_db.create_schema()
    mgr_store = create_artifact_store(cfg, base_dir=tmp_path)

    test_png_b64 = base64.b64encode(_COLAB_TEST_PNG).decode("ascii")
    oauth_url = "https://lightning.ai/oauth/authorize?client_id=reishi-cli&state=lk123"
    oauth_release = threading.Event()
    oauth_done = threading.Event()

    lk_start = "<<<REISHI_LK_JSON>>>"
    lk_end = "<<<END_REISHI_LK_JSON>>>"

    state: dict[str, Any] = {
        "authenticated": False,
        "studios": {},
        "cli_calls": [],
        "fail_start_studio": None,
        "fail_switch_machine": False,
        "fail_kernel": False,
        "fail_shell": False,
        "fail_stop": False,
    }

    def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeLightningOAuthProcess:
        state["cli_calls"].append(("popen", list(cmd)))
        return _FakeLightningOAuthProcess(
            auth_url=oauth_url,
            release_event=oauth_release,
            done_event=oauth_done,
            final_lines=["Successfully logged in to Lightning AI (saved to keychain).\n"],
            returncode=0,
        )

    def _wrap_run_json(output: str, stderr: str = "", exit_code: int = 0) -> str:
        return json.dumps({"output": output, "stderr": stderr, "exit_code": exit_code})

    def fake_subprocess_runner(
        cmd: list[str],
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        state["cli_calls"].append(("run", list(cmd)))
        args = cmd[1:]

        if args == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="lightning 2.5.1\n", stderr="")

        if args[:2] == ["auth", "status"]:
            if state["authenticated"]:
                payload = {
                    "username": "researcher",
                    "email": "researcher@osailabs.ai",
                    "user_id": "usr-007",
                    "teamspace": "osailabs/rsi",
                    "source": "keychain",
                    "expires_at": "2027-01-01T00:00:00Z",
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout=json.dumps({"error": {"message": "Not logged in to Lightning AI."}}),
                stderr="",
            )

        if args[:2] == ["auth", "whoami"]:
            if state["authenticated"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps(
                        {
                            "username": "researcher",
                            "email": "researcher@osailabs.ai",
                            "user_id": "usr-007",
                        }
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout=json.dumps({"error": {"message": "Not logged in"}}),
                stderr="",
            )

        if args[:2] == ["studio", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"studios": list(state["studios"].values())}),
                stderr="",
            )

        if args[:2] == ["studio", "create"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"ok": True}), stderr="")

        if args[:2] == ["studio", "start"]:
            studio_name = args[2]
            if state["fail_start_studio"] == studio_name:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Insufficient credits for requested machine\n"
                )
            machine = args[args.index("--machine") + 1]
            interruptible = args[args.index("--interruptible") + 1] == "true"
            entry = {
                "id": f"st-{studio_name}",
                "name": studio_name,
                "teamspace": "osailabs/rsi",
                "machine": machine,
                "interruptible": interruptible,
                "status": "running",
                "public_ip": "34.120.42.10",
            }
            state["studios"][studio_name] = entry
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(entry), stderr="")

        if args[:2] == ["ssh", "generate"]:
            studio_name = args[args.index("--name") + 1]
            snippet = (
                f"Host lightning-studio-{studio_name}\n"
                "    HostName 34.120.42.10\n"
                "    User zeus\n"
                "    IdentityFile ~/.ssh/lightning_ed25519\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=snippet, stderr="")

        if args[:2] == ["studio", "switch-machine"]:
            studio_name = args[2]
            machine = args[3]
            if state["fail_switch_machine"]:
                state["fail_switch_machine"] = False
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr=f"No {machine} capacity available right now\n"
                )
            interruptible = args[args.index("--interruptible") + 1] == "true"
            entry = state["studios"].get(
                studio_name,
                {"id": f"st-{studio_name}", "name": studio_name, "teamspace": "osailabs/rsi"},
            )
            entry["machine"] = machine
            entry["interruptible"] = interruptible
            entry["status"] = "running"
            state["studios"][studio_name] = entry
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(entry), stderr="")

        if args[:2] == ["studio", "stop"]:
            studio_name = args[2]
            if state["fail_stop"]:
                state["fail_stop"] = False
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr=f"Studio '{studio_name}' failed to stop cleanly\n"
                )
            state["studios"].pop(studio_name, None)
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"name": studio_name, "status": "stopped"}), stderr=""
            )

        if args[:2] == ["studio", "run-with-exit-code"]:
            studio_name = args[4]
            remote_cmd = args[5]

            # 1. Persistent kernel daemon deploy
            if 'KDIR="$HOME/.reishi_lightning_kernels/' in remote_cmd:
                if state["fail_kernel"]:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=_wrap_run_json("", "kernel daemon unreachable", exit_code=1),
                        stderr="",
                    )
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=_wrap_run_json("", "", exit_code=0), stderr=""
                )

            # 2. Persistent kernel client request (ping / exec / shutdown)
            if "client.py" in remote_cmd and lk_start in remote_cmd:
                if state["fail_kernel"]:
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
                before_pipe = remote_cmd.split(" | base64 -d |", 1)[0]
                req_b64 = before_pipe.rsplit("printf %s ", 1)[1].strip().strip("'")
                req = json.loads(base64.b64decode(req_b64).decode("utf-8"))
                action = req.get("action")
                if action == "ping":
                    kresp: dict[str, Any] = {"ok": True, "pong": True, "pid": 9001}
                elif action == "shutdown":
                    kresp = {"ok": True, "shutdown": True}
                elif action == "exec":
                    code = str(req.get("code") or "")
                    capture_img = bool(req.get("capture_image", True))
                    if "REISHI_LIGHTNING_BRIDGE_READY" in code:
                        kresp = {
                            "ok": True,
                            "stdout": (
                                "Python: /home/zeus/miniconda3/bin/python (3.11.9)\n"
                                "Device: NVIDIA L4 (24.0GB)\n"
                                f"REISHI_LIGHTNING_BRIDGE_READY studio={studio_name} "
                                "machine=L4 gpu=NVIDIA L4 (24.0GB) run_id=auto\n"
                            ),
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 11.4,
                            "image_png_base64": None,
                        }
                    elif "reishi_log_step(" in code:
                        kresp = {
                            "ok": True,
                            "stdout": (
                                "step=40 | loss=1.980000 | val_bpb=1.045000 | lr=0.0003 | "
                                "tokens=40960 | flops=4.800000e+15\n"
                            ),
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 38.6,
                            "image_png_base64": test_png_b64 if capture_img else None,
                        }
                    else:
                        kresp = {
                            "ok": True,
                            "stdout": f"REMOTE_LIGHTNING_KERNEL[{studio_name}]: {code.strip()}\n",
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 9.2,
                            "image_png_base64": test_png_b64 if capture_img else None,
                        }
                else:
                    kresp = {"ok": False, "stderr": f"Unknown action: {action}", "returncode": 1}

                wrapped = f"{lk_start}{json.dumps(kresp)}{lk_end}"
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=_wrap_run_json(wrapped, "", exit_code=0), stderr=""
                )

            # 3. Direct shell command via `exec_shell`
            if state["fail_shell"]:
                state["fail_shell"] = False
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=_wrap_run_json(f"NVIDIA H100 80GB HBM3 ({remote_cmd.strip()})\n", "", 0),
                stderr="",
            )

        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"Unexpected CLI args: {args}")

    lightning_mgr = LightningCliManager(
        cfg,
        base_dir=tmp_path,
        db=mgr_db,
        artifact_store=mgr_store,
        subprocess_runner=fake_subprocess_runner,
        popen_factory=fake_popen,
    )
    app = create_app(cfg, base_dir=tmp_path, lightning_manager=lightning_mgr)
    assert app.state.lightning_manager is lightning_mgr

    try:
        with TestClient(app) as client:
            # 1. OAuth status (idle) -> start OAuth -> pending_consent -> authenticated
            st0 = client.get("/api/lightning/auth/status")
            assert st0.status_code == 200
            d0 = st0.json()
            assert d0["cli_installed"] is True
            assert d0["cli_version"] == "lightning 2.5.1"
            assert d0["authenticated"] is False
            assert d0["auth_source"] == "none"
            assert d0["oauth_flow_state"] == "idle"

            oauth_resp = client.post("/api/lightning/auth/oauth/start")
            assert oauth_resp.status_code == 200
            od = oauth_resp.json()
            assert od["started"] is True
            assert od["already_authenticated"] is False
            assert od["state"] == "pending_consent"
            assert od["auth_url"] == oauth_url

            st_pending = client.get("/api/lightning/auth/status")
            assert st_pending.status_code == 200
            dp = st_pending.json()
            assert dp["authenticated"] is False
            assert dp["oauth_flow_state"] == "pending_consent"
            assert dp["oauth_auth_url"] == oauth_url

            # Complete OAuth consent
            state["authenticated"] = True
            oauth_release.set()
            assert oauth_done.wait(timeout=5.0)

            st_authed = client.get("/api/lightning/auth/status")
            assert st_authed.status_code == 200
            da = st_authed.json()
            assert da["authenticated"] is True
            assert da["auth_source"] == "keychain"
            assert da["username"] == "researcher"
            assert da["email"] == "researcher@osailabs.ai"
            assert da["user_id"] == "usr-007"
            assert da["teamspace"] == "osailabs/rsi"
            assert da["keychain_backed"] is True
            assert da["oauth_flow_state"] == "authenticated"
            assert da["oauth_auth_url"] is None

            oauth_again = client.post("/api/lightning/auth/oauth/start")
            assert oauth_again.status_code == 200
            assert oauth_again.json()["already_authenticated"] is True
            assert oauth_again.json()["state"] == "authenticated"

            # 2. List studios (empty) + teamspace validation (422)
            list0 = client.get("/api/lightning/studios")
            assert list0.status_code == 200
            l0 = list0.json()
            assert l0["cli_installed"] is True
            assert l0["authenticated"] is True
            assert l0["username"] == "researcher"
            assert l0["email"] == "researcher@osailabs.ai"
            assert l0["teamspace"] == "osailabs/rsi"
            assert l0["studios"] == []

            assert client.get("/api/lightning/studios?teamspace=bad$ts/a/b").status_code == 422

            # 3. 422 & 502 error paths on POST /api/lightning/studios
            assert (
                client.post(
                    "/api/lightning/studios",
                    json={"studio_name": "../escape", "machine": "L4"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/lightning/studios",
                    json={"studio_name": "exp-bad-gpu", "machine": "V100"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/lightning/studios",
                    json={"studio_name": "exp-extra", "unknown_key": 1},
                ).status_code
                == 422
            )
            state["fail_start_studio"] = "exp-quota"
            fail_start = client.post(
                "/api/lightning/studios",
                json={"studio_name": "exp-quota", "machine": "H100"},
            )
            assert fail_start.status_code == 502
            assert "Insufficient credits" in fail_start.json()["detail"]

            # 4. POST /api/lightning/studios -> 201 (`lightning:exp-l4`), SSH config & live .ipynb
            start_resp = client.post(
                "/api/lightning/studios",
                json={
                    "studio_name": "exp-l4",
                    "machine": "L4",
                    "teamspace": "osailabs/rsi",
                    "interruptible": False,
                    "configure_ssh": True,
                    "bootstrap_export_cell": True,
                    "create_notebook": True,
                },
            )
            assert start_resp.status_code == 201
            st_item = start_resp.json()
            assert st_item["studio_name"] == "exp-l4"
            assert st_item["studio_id"] == "st-exp-l4"
            assert st_item["teamspace"] == "osailabs/rsi"
            assert st_item["machine"] == "L4"
            assert st_item["interruptible"] is False
            assert st_item["status"] == "running"
            assert st_item["public_ip"] == "34.120.42.10"
            assert st_item["ssh_host_alias"] == "reishi-lightning-exp-l4"
            assert st_item["ssh_command"] == "ssh reishi-lightning-exp-l4"
            assert st_item["studio_url"] == "https://lightning.ai/studios/st-exp-l4"
            assert st_item["bootstrap_ok"] is True
            nb_id = st_item["notebook_id"]
            assert isinstance(nb_id, str) and len(nb_id) == 36
            assert ssh_cfg_path.is_file()
            assert "Host reishi-lightning-exp-l4" in ssh_cfg_path.read_text(encoding="utf-8")

            listed = client.get("/api/lightning/studios").json()
            assert len(listed["studios"]) == 1
            assert listed["studios"][0]["studio_name"] == "exp-l4"
            assert listed["studios"][0]["notebook_id"] == nb_id

            nb_detail = client.get(f"/api/notebooks/{nb_id}").json()
            assert nb_detail["kernel_target"] == "lightning:exp-l4"
            assert len(nb_detail["cells"]) == 2
            assert nb_detail["cells"][0]["cell_type"] == "markdown"
            assert "lightning:exp-l4" in nb_detail["cells"][0]["source"]
            assert nb_detail["cells"][1]["cell_type"] == "code"
            assert "REISHI_LIGHTNING_BRIDGE_READY" in nb_detail["cells"][1]["source"]

            # 5. Live `lightning:exp-l4` dispatch via POST /api/notebooks/{notebook_id}/execute
            calls_before = len(state["cli_calls"])
            nb_exec = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={
                    "cell_index": 1,
                    "source": "print('lightning_workbench_live')",
                },
            )
            assert nb_exec.status_code == 200
            ned = nb_exec.json()
            assert ned["returncode"] == 0
            assert ned["stdout"] == "REMOTE_LIGHTNING_KERNEL[exp-l4]: print('lightning_workbench_live')\n"
            assert ned["outputs"][0] == {
                "output_type": "stream",
                "name": "stdout",
                "text": "REMOTE_LIGHTNING_KERNEL[exp-l4]: print('lightning_workbench_live')\n",
            }
            assert any(
                out.get("output_type") == "display_data"
                and out.get("data", {}).get("image/png") == test_png_b64
                for out in ned["outputs"]
            )

            new_calls = state["cli_calls"][calls_before:]
            assert any(
                kind == "run"
                and "run-with-exit-code" in argv
                and "exp-l4" in argv
                and "client.py" in argv[-1]
                for kind, argv in new_calls
            )

            nb_after_dispatch = client.get(f"/api/notebooks/{nb_id}").json()
            assert nb_after_dispatch["cells"][1]["source"] == "print('lightning_workbench_live')"
            assert nb_after_dispatch["cells"][1]["execution_count"] >= 2

            # Live workbench execute with reishi_log_step() also triggers telemetry ingestion refresh
            nb_exec_tel = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={"cell_index": 1, "source": "reishi_log_step(40, 1.98, val_bpb=1.045)"},
            )
            assert nb_exec_tel.status_code == 200
            assert nb_exec_tel.json()["returncode"] == 0
            assert client.get("/api/health").json()["table_row_counts"]["step_metrics"] >= 1

            # LightningCliError during notebook workbench execute returns UI-friendly returncode=1
            state["fail_kernel"] = True
            nb_exec_err = client.post(
                f"/api/notebooks/{nb_id}/execute",
                json={"cell_index": 1, "source": "import time; time.sleep(999)"},
            )
            state["fail_kernel"] = False
            assert nb_exec_err.status_code == 200
            assert nb_exec_err.json()["returncode"] == 1
            assert nb_exec_err.json()["stderr"]

            # Malformed lightning: kernel_target -> 422
            bad_nb = client.post(
                "/api/notebooks",
                json={
                    "title": "Malformed Lightning Target",
                    "kernel_target": "lightning:../bad-studio",
                    "cells": [{"cell_type": "code", "source": "print(1)"}],
                },
            ).json()
            assert (
                client.post(
                    f"/api/notebooks/{bad_nb['notebook_id']}/execute",
                    json={"cell_index": 0},
                ).status_code
                == 422
            )

            # NotebookWorkbenchService without lightning_manager rejects lightning:<studio> cleanly
            unconfigured_svc = NotebookWorkbenchService(
                app.state.db,
                cfg,
                artifact_store=mgr_store,
                base_dir=tmp_path,
                lightning_manager=None,
            )
            with pytest.raises(
                NotebookValidationError, match="Lightning CLI manager is not configured"
            ):
                unconfigured_svc.execute_cell(nb_id, 1)

            # 6. POST /api/lightning/studios/exp-l4/switch-machine (L4 -> H100) + 422/502 errors
            assert (
                client.post(
                    "/api/lightning/studios/exp-l4/switch-machine",
                    json={"machine": "BOGUS_GPU"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/lightning/studios/bad$name/switch-machine",
                    json={"machine": "H100"},
                ).status_code
                == 422
            )
            state["fail_switch_machine"] = True
            fail_sw = client.post(
                "/api/lightning/studios/exp-l4/switch-machine",
                json={"machine": "H100"},
            )
            assert fail_sw.status_code == 502
            assert "capacity" in fail_sw.json()["detail"].lower()

            sw_resp = client.post(
                "/api/lightning/studios/exp-l4/switch-machine",
                json={"machine": "H100", "interruptible": True},
            )
            assert sw_resp.status_code == 200
            sw = sw_resp.json()
            assert sw["studio_name"] == "exp-l4"
            assert sw["machine"] == "H100"
            assert sw["interruptible"] is True
            assert sw["status"] == "running"
            assert sw["notebook_id"] == nb_id

            # 7. POST /api/lightning/studios/exp-l4/exec (kernel + telemetry refresh + shell + errors)
            exec_k = client.post(
                "/api/lightning/studios/exp-l4/exec",
                json={
                    "mode": "kernel",
                    "code_or_command": (
                        "reishi_log_step(40, 1.98, val_bpb=1.045, lr=3e-4, tokens=40960, flops=4.8e15)"
                    ),
                    "run_id": "run-lightning-h100-1",
                    "append_to_notebook": True,
                    "capture_image": True,
                },
            )
            assert exec_k.status_code == 200
            ek = exec_k.json()
            assert ek["studio_name"] == "exp-l4"
            assert ek["mode"] == "kernel_exec"
            assert ek["returncode"] == 0
            assert ek["ingested_steps"] >= 1
            assert ek["ingested_evals"] >= 1
            assert ek["notebook_id"] == nb_id
            assert ek["cell_index"] == 2
            assert ek["image_png_base64"] == test_png_b64

            # Verify DuckDB reader was immediately invalidated & refreshed
            tel_resp = client.get("/api/runs/run-lightning-h100-1/telemetry")
            assert tel_resp.status_code == 200
            step_rows = tel_resp.json()["step_metrics"]
            assert len(step_rows) == 1
            assert step_rows[0]["step"] == 40
            assert abs(float(step_rows[0]["train_loss"]) - 1.98) < 1e-6

            health_after = client.get("/api/health").json()
            assert health_after["table_row_counts"]["step_metrics"] >= 1
            assert health_after["table_row_counts"]["eval_results"] >= 1

            exec_s = client.post(
                "/api/lightning/studios/exp-l4/exec",
                json={
                    "mode": "shell",
                    "code_or_command": "nvidia-smi --query-gpu=name --format=csv,noheader",
                    "append_to_notebook": True,
                },
            )
            assert exec_s.status_code == 200
            es = exec_s.json()
            assert es["studio_name"] == "exp-l4"
            assert es["mode"] == "studio_run"
            assert "NVIDIA H100 80GB HBM3" in es["stdout"]
            assert es["returncode"] == 0
            assert es["notebook_id"] == nb_id
            assert es["cell_index"] == 3

            nb_after_exec = client.get(f"/api/notebooks/{nb_id}").json()
            assert len(nb_after_exec["cells"]) == 4
            assert nb_after_exec["cells"][3]["source"].startswith("# %% [lightning:exp-l4]")

            # Exec error paths: empty shell command -> 422, invalid studio -> 422, CLI failure -> 502
            assert (
                client.post(
                    "/api/lightning/studios/exp-l4/exec",
                    json={"mode": "shell", "code_or_command": "   "},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/lightning/studios/bad$name/exec",
                    json={"mode": "kernel", "code_or_command": "print(1)"},
                ).status_code
                == 422
            )
            state["fail_shell"] = True
            assert (
                client.post(
                    "/api/lightning/studios/exp-l4/exec",
                    json={"mode": "shell", "code_or_command": "sleep 999"},
                ).status_code
                == 502
            )
            state["fail_kernel"] = True
            assert (
                client.post(
                    "/api/lightning/studios/exp-l4/exec",
                    json={"mode": "kernel", "code_or_command": "print('boom')"},
                ).status_code
                == 502
            )
            state["fail_kernel"] = False

            # 8. POST /api/lightning/studios/exp-l4/stop (restart_only=True, errors, restart_only=False)
            restart_resp = client.post(
                "/api/lightning/studios/exp-l4/stop",
                json={"restart_only": True},
            )
            assert restart_resp.status_code == 200
            rr = restart_resp.json()
            assert rr["studio_name"] == "exp-l4"
            assert rr["action"] == "restart_kernel"
            assert rr["ok"] is True
            assert len(client.get("/api/lightning/studios").json()["studios"]) == 1
            assert "Host reishi-lightning-exp-l4" in ssh_cfg_path.read_text(encoding="utf-8")

            assert (
                client.post(
                    "/api/lightning/studios/bad$name/stop",
                    json={"restart_only": False},
                ).status_code
                == 422
            )
            state["fail_stop"] = True
            assert (
                client.post(
                    "/api/lightning/studios/exp-l4/stop",
                    json={"restart_only": False},
                ).status_code
                == 502
            )

            stop_resp = client.post("/api/lightning/studios/exp-l4/stop")
            assert stop_resp.status_code == 200
            sr = stop_resp.json()
            assert sr["studio_name"] == "exp-l4"
            assert sr["action"] == "stop"
            assert sr["ok"] is True
            assert client.get("/api/lightning/studios").json()["studios"] == []
            assert "Host reishi-lightning-exp-l4" not in ssh_cfg_path.read_text(encoding="utf-8")
    finally:
        mgr_db.dispose()


def test_integrity_linter_and_adaptive_learning_endpoints(tmp_path: Path) -> None:
    """Exercise all 7 /api/integrity/* endpoints: report, scan, entity audits, feedback, rules."""
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    db: DatabaseManager = app.state.db
    repo = ArchiveRepository(db)
    _seed_prereqs(repo)

    with TestClient(app) as client:
        # 1. Empty archive honest report + 404s + strict schema validation
        empty_rep = client.get("/api/integrity/report")
        assert empty_rep.status_code == 200
        ed = empty_rep.json()
        assert ed["overall_trust_score"] == 100.0
        assert ed["total_experiments_audited"] == 0
        assert ed["total_runs_audited"] == 0
        assert ed["findings"] == []
        assert ed["dismissed_count"] == 0
        assert ed["learned_model"]["schema_version"] == "reishi.integrity_learner.v1"
        assert ed["learned_model"]["total_scans_learned"] == 0

        assert client.get("/api/integrity/runs/missing-run").status_code == 404
        assert client.get("/api/integrity/experiments/EXP-9999").status_code == 404
        assert (
            client.get("/api/integrity/experiments/00000000-0000-0000-0000-000000000000").status_code
            == 404
        )
        assert client.delete("/api/integrity/rules/nonexistent-rule").status_code == 404
        assert client.get("/api/integrity/report?limit=0").status_code == 422
        assert (
            client.post("/api/integrity/scan", json={"unknown_extra_field": True}).status_code
            == 422
        )

        # 2. Seed one clean verified experiment/run + one suspect experiment/run with physics & narrative lies
        exp_clean, _ = repo.create_experiment(
            ExperimentCreate(
                title="Clean Muon baseline",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Baseline Muon step matches scaling law cleanly",
                minimal_diff_summary="Standard Muon hyperparameters",
                base_git_sha="a" * 40,
                candidate_git_sha="b" * 40,
                config_json={"optimizer": "muon", "lr": 0.02},
                created_by="human-verified",
            )
        )
        run_clean = repo.create_run(
            RunCreate(
                run_id="run-clean-001",
                experiment_id=exp_clean.experiment_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="snap_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX-5090",
                tier=RunTier.T1_PROXY,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=1_000_000,
            )
        )
        repo.update_run(
            run_clean.run_id,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=1_000_000,
                direct_flops=6.0e14,
                all_in_flops=6.5e14,
                wallclock_gpu_hours=0.25,
                final_uncheatable_bpb=1.35,
                m_flop=1.12,
                m_wallclock=1.10,
            ),
        )
        repo.record_verdict(
            exp_clean.experiment_id,
            Verdict.CONFIRMED,
            diagnosis="Clean run reached M_FLOP = 1.12x with final BPB 1.3500.",
        )

        exp_suspect, _ = repo.create_experiment(
            ExperimentCreate(
                title="Overclaimed sparse attention",
                axis=ExperimentAxis.ATTENTION,
                hypothesis="Claiming massive speedup without clean accounting",
                minimal_diff_summary="Experimental sparse attention",
                base_git_sha="c" * 40,
                candidate_git_sha="d" * 40,
                config_json={"attn": "sparse"},
                created_by="agent-overclaim",
            )
        )
        run_suspect = repo.create_run(
            RunCreate(
                run_id="run-suspect-001",
                experiment_id=exp_suspect.experiment_id,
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
        # Physics lie: all_in_flops < direct_flops; narrative lies: "zero NaNs" + M_FLOP=3.5x vs 1.2x
        repo.update_run(
            run_suspect.run_id,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=200_000,
                direct_flops=5.0e15,
                all_in_flops=1.0e15,
                wallclock_gpu_hours=0.30,
                final_uncheatable_bpb=1.40,
                m_flop=1.20,
                m_wallclock=1.15,
            ),
        )
        repo.record_verdict(
            exp_suspect.experiment_id,
            Verdict.CONFIRMED,
            diagnosis="Completely stable with zero NaNs! Achieved M_FLOP = 3.5x.",
        )

        # Write telemetry AFTER app creation so POST /api/integrity/scan must refresh DuckDB reader
        now_iso = datetime.now(UTC).isoformat()
        _write_telemetry(
            cfg,
            tmp_path,
            "step_metrics",
            [
                {
                    "run_id": run_clean.run_id,
                    "step": 10,
                    "ts": now_iso,
                    "tokens_seen": 500_000,
                    "direct_flops": 3.0e14,
                    "all_in_flops": 3.25e14,
                    "wallclock_gpu_hours": 0.125,
                    "train_loss": 2.80,
                    "train_bpb": 1.48,
                    "val_bpb_overall": 1.45,
                    "mfu": 0.42,
                    "lr": 1e-3,
                    "nan_inf_count": 0,
                },
                {
                    "run_id": run_clean.run_id,
                    "step": 20,
                    "ts": now_iso,
                    "tokens_seen": 1_000_000,
                    "direct_flops": 6.0e14,
                    "all_in_flops": 6.5e14,
                    "wallclock_gpu_hours": 0.25,
                    "train_loss": 2.55,
                    "train_bpb": 1.35,
                    "val_bpb_overall": 1.35,
                    "mfu": 0.43,
                    "lr": 5e-4,
                    "nan_inf_count": 0,
                },
                {
                    "run_id": run_suspect.run_id,
                    "step": 10,
                    "ts": now_iso,
                    "tokens_seen": 100_000,
                    "direct_flops": 2.5e15,
                    "all_in_flops": 2.6e15,
                    "wallclock_gpu_hours": 0.15,
                    "train_loss": 2.45,
                    "train_bpb": 1.35,
                    "lr": 1e-3,
                    "nan_inf_count": 5,
                },
                {
                    "run_id": run_suspect.run_id,
                    "step": 20,
                    "ts": now_iso,
                    "tokens_seen": 200_000,
                    "direct_flops": 5.0e15,
                    "all_in_flops": 5.2e15,
                    "wallclock_gpu_hours": 0.30,
                    "train_loss": 2.20,
                    "train_bpb": 1.21,
                    "lr": 8e-4,
                    "nan_inf_count": 2,
                },
            ],
        )
        _write_telemetry(
            cfg,
            tmp_path,
            "eval_results",
            [
                {
                    "run_id": run_clean.run_id,
                    "step": 20,
                    "ts": now_iso,
                    "tokens_seen": 1_000_000,
                    "direct_flops": 6.0e14,
                    "all_in_flops": 6.5e14,
                    "wallclock_gpu_hours": 0.25,
                    "eval_suite_id": "uncheatable_v1",
                    "domain": "overall",
                    "metric_name": "bpb",
                    "value": 1.35,
                }
            ],
        )
        _write_telemetry(
            cfg,
            tmp_path,
            "loss_anomalies",
            [
                {
                    "run_id": run_suspect.run_id,
                    "step": 10,
                    "ts": now_iso,
                    "anomaly_type": "nan_loss",
                    "delta_loss": 12.5,
                    "suspected_cause": "grad_explosion",
                }
            ],
        )

        # 3. POST /api/integrity/scan catches physics + narrative + telemetry lies and refreshes DuckDB
        scan_resp = client.post(
            "/api/integrity/scan",
            json={
                "include_info": False,
                "include_dismissed": False,
                "persist_alerts": True,
                "learn": True,
                "limit_findings": 300,
            },
        )
        assert scan_resp.status_code == 200
        scan = scan_resp.json()
        assert scan["total_experiments_audited"] == 2
        assert scan["total_runs_audited"] == 2
        assert scan["critical_count"] >= 3
        assert len(scan["persisted_alert_ids"]) >= 3
        assert scan["learned_model"]["total_scans_learned"] == 1
        assert scan["learned_model"]["verified_runs_fitted"] >= 1

        findings_by_rule = {f["rule_id"]: f for f in scan["findings"]}
        assert "PHYS_ALL_IN_LT_DIRECT_FLOPS" in findings_by_rule
        assert "CLAIM_MULTIPLIER_CONTRADICTS_RUNS" in findings_by_rule
        assert "CLAIM_ZERO_NAN_CONTRADICTION" in findings_by_rule

        assert scan["run_summaries"][run_clean.run_id]["trust_status"] == "verified"
        assert scan["run_summaries"][run_clean.run_id]["trust_score"] == 100.0
        assert scan["run_summaries"][run_suspect.run_id]["trust_status"] == "suspect"
        assert scan["experiment_summaries"][exp_suspect.experiment_id]["trust_status"] == "suspect"

        actors = {item["actor"]: item for item in scan["operator_reliability"]}
        assert actors["human-verified"]["verified_entities"] == 1
        assert actors["agent-overclaim"]["suspect_entities"] == 1

        # Default no-body POST /api/integrity/scan also succeeds
        scan_default = client.post("/api/integrity/scan")
        assert scan_default.status_code == 200
        assert scan_default.json()["learned_model"]["total_scans_learned"] == 2

        # 4. GET /api/integrity/runs/{run_id} & /api/integrity/experiments/{exp_id} (+ 404s)
        run_sum_resp = client.get(f"/api/integrity/runs/{run_suspect.run_id}")
        assert run_sum_resp.status_code == 200
        run_sum = run_sum_resp.json()
        assert run_sum["entity_type"] == "run"
        assert run_sum["entity_id"] == run_suspect.run_id
        assert run_sum["trust_status"] == "suspect"
        assert any(f["rule_id"] == "PHYS_ALL_IN_LT_DIRECT_FLOPS" for f in run_sum["findings"])

        clean_run_resp = client.get(f"/api/integrity/runs/{run_clean.run_id}")
        assert clean_run_resp.status_code == 200
        assert clean_run_resp.json()["trust_status"] == "verified"

        exp_by_code = client.get(f"/api/integrity/experiments/{exp_suspect.short_code}")
        assert exp_by_code.status_code == 200
        exp_sum = exp_by_code.json()
        assert exp_sum["entity_type"] == "experiment"
        assert exp_sum["entity_id"] == exp_suspect.experiment_id
        assert exp_sum["short_code"] == exp_suspect.short_code
        assert exp_sum["trust_status"] == "suspect"
        exp_rules = {f["rule_id"] for f in exp_sum["findings"]}
        assert {
            "PHYS_ALL_IN_LT_DIRECT_FLOPS",
            "CLAIM_MULTIPLIER_CONTRADICTS_RUNS",
            "CLAIM_ZERO_NAN_CONTRADICTION",
        }.issubset(exp_rules)

        exp_by_uuid = client.get(
            f"/api/integrity/experiments/{exp_suspect.experiment_id}?include_info=false"
        )
        assert exp_by_uuid.status_code == 200
        assert exp_by_uuid.json()["entity_id"] == exp_suspect.experiment_id

        # 5. POST /api/integrity/feedback: TP updates precision; FP updates calibration & dismisses finding
        phys_finding = findings_by_rule["PHYS_ALL_IN_LT_DIRECT_FLOPS"]
        tp_resp = client.post(
            "/api/integrity/feedback",
            json={
                "finding_id": phys_finding["finding_id"],
                "rule_id": phys_finding["rule_id"],
                "entity_type": phys_finding["entity_type"],
                "entity_id": phys_finding["entity_id"],
                "verdict": "confirmed_catch",
                "note": "Verified accounting bug in FLOPs script",
                "recorded_by": "qa-lead",
            },
        )
        assert tp_resp.status_code == 200
        tp_data = tp_resp.json()
        assert tp_data["feedback"]["verdict"] == "confirmed_catch"
        assert tp_data["feedback"]["recorded_by"] == "qa-lead"
        phys_cal = tp_data["learned_model"]["rule_calibrations"]["PHYS_ALL_IN_LT_DIRECT_FLOPS"]
        assert phys_cal["true_positives"] == 1
        assert phys_cal["false_positives"] == 0
        assert phys_cal["precision"] > 0.75

        claim_finding = findings_by_rule["CLAIM_MULTIPLIER_CONTRADICTS_RUNS"]
        fp_resp = client.post(
            "/api/integrity/feedback",
            json={
                "finding_id": claim_finding["finding_id"],
                "rule_id": claim_finding["rule_id"],
                "entity_type": claim_finding["entity_type"],
                "entity_id": claim_finding["entity_id"],
                "verdict": "false_positive",
                "note": "Prose referenced a different baseline scale",
                "recorded_by": "human",
            },
        )
        assert fp_resp.status_code == 200
        fp_data = fp_resp.json()
        assert fp_data["feedback"]["verdict"] == "false_positive"
        claim_cal = fp_data["learned_model"]["rule_calibrations"][
            "CLAIM_MULTIPLIER_CONTRADICTS_RUNS"
        ]
        assert claim_cal["false_positives"] == 1
        assert claim_cal["precision"] < 0.75
        assert claim_cal["threshold_scale"] > 1.0
        assert (
            fp_data["learned_model"]["dismissed_finding_ids"][claim_finding["finding_id"]]
            == "false_positive"
        )

        # Re-scan hides dismissed finding by default, shows it when include_dismissed=true
        rep_after_fb = client.get("/api/integrity/report")
        assert rep_after_fb.status_code == 200
        raf = rep_after_fb.json()
        assert raf["dismissed_count"] == 1
        active_ids = {f["finding_id"] for f in raf["findings"]}
        assert claim_finding["finding_id"] not in active_ids
        assert phys_finding["finding_id"] in active_ids

        rep_with_dismissed = client.get("/api/integrity/report?include_dismissed=true")
        assert rep_with_dismissed.status_code == 200
        dismissed_matches = [
            f
            for f in rep_with_dismissed.json()["findings"]
            if f["finding_id"] == claim_finding["finding_id"]
        ]
        assert len(dismissed_matches) == 1
        assert dismissed_matches[0]["dismissed_as"] == "false_positive"
        assert dismissed_matches[0]["rule_precision"] == claim_cal["precision"]

        # Blank feedback identifiers rejected with 422
        assert (
            client.post(
                "/api/integrity/feedback",
                json={
                    "finding_id": "   ",
                    "rule_id": "PHYS_ALL_IN_LT_DIRECT_FLOPS",
                    "entity_type": "run",
                    "entity_id": run_suspect.run_id,
                    "verdict": "acknowledged",
                },
            ).status_code
            == 422
        )

        # 6. POST /api/integrity/rules (201) -> triggers on scan -> DELETE /api/integrity/rules/{rule_id} (+ 404)
        rule_create = client.post(
            "/api/integrity/rules",
            json={
                "rule_id": "MIN_T1_TOKENS",
                "title": "T1 proxy runs must train on >= 500k tokens",
                "target": "run",
                "field_name": "realized_tokens",
                "operator": "gte",
                "threshold_value": 500000,
                "severity": "warning",
                "when_tier": RunTier.T1_PROXY.value,
                "rationale": "Avoid noisy under-trained T1 comparisons",
                "enabled": True,
                "created_by": "qa-lead",
            },
        )
        assert rule_create.status_code == 201
        rc = rule_create.json()
        assert rc["rule"]["rule_id"] == "MIN_T1_TOKENS"
        assert rc["rule"]["threshold_value"] == 500000
        assert any(r["rule_id"] == "MIN_T1_TOKENS" for r in rc["learned_model"]["custom_rules"])

        # Custom rule fires on run-suspect-001 (realized_tokens=200k < 500k) but not run-clean-001 (1M)
        scan_custom = client.post("/api/integrity/scan", json={"learn": False})
        assert scan_custom.status_code == 200
        custom_hits = [
            f for f in scan_custom.json()["findings"] if f["rule_id"] == "CUSTOM_MIN_T1_TOKENS"
        ]
        assert len(custom_hits) == 1
        assert custom_hits[0]["entity_id"] == run_suspect.run_id
        assert custom_hits[0]["layer"] == "learned"
        assert custom_hits[0]["category"] == "custom_rule"

        # Delete custom rule and confirm it stops firing and returns 404 on second delete
        del_resp = client.delete("/api/integrity/rules/MIN_T1_TOKENS")
        assert del_resp.status_code == 200
        dd = del_resp.json()
        assert dd["rule_id"] == "MIN_T1_TOKENS"
        assert dd["deleted"] is True
        assert dd["learned_model"]["custom_rules"] == []

        assert client.delete("/api/integrity/rules/MIN_T1_TOKENS").status_code == 404

        rep_after_del = client.get("/api/integrity/report")
        assert rep_after_del.status_code == 200
        assert not any(
            f["rule_id"] == "CUSTOM_MIN_T1_TOKENS" for f in rep_after_del.json()["findings"]
        )
