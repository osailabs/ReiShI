"""End-to-end tests for Universal Auto-Ingestion (log/json/jsonl/yaml/toml/csv) and RSI Dataset Export."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from reishi.api.app import create_app
from reishi.cli.main import app as cli_app
from reishi.common.config import AutoIngestConfig, ReishiConfig, load_config
from reishi.common.enums import (
    ExitClassification,
    ExperimentAxis,
    IncidentCategory,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.connectors.auto_ingest import IngestArtifactInput, UniversalAutoIngester
from reishi.corpus.dataset_export import DatasetExportOptions, RsiDatasetExporter
from reishi.mcp.tools import ReishiMcpService
from reishi.orchestrator.daemon import ReishiDaemon
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    JournalEntryCreate,
    RunCreate,
    RunSummaryUpdate,
    WaterfallEntryCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.incident_repo import (
    ErrorEventCreate,
    IncidentRepository,
    IncidentResolution,
    IncidentUpsert,
)
from reishi.storage.models import (
    AgentReview,
    SealedDivergenceAlert,
    SealedEvalResult,
    WatchdogAlert,
    WeightIntervention,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CFG = REPO_ROOT / "config" / "reishi.example.toml"

SEALED_SENTINEL = "TOP_SECRET_SEALED_HOLDOUT_SENTINEL_99481"


def _setup_local_env(tmp_path: Path) -> tuple[ReishiConfig, DatabaseManager]:
    cfg = load_config(EXAMPLE_CFG)
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    return cfg, db


def test_auto_ingest_all_formats_and_negative_signals(tmp_path: Path) -> None:
    cfg, db = _setup_local_env(tmp_path)
    try:
        ingester = UniversalAutoIngester(cfg, base_dir=tmp_path, db=db)

        # 1. Raw training log with steps, val_bpb, resource telemetry, a loss spike, and CUDA OOM traceback
        raw_log = "\n".join(
            [
                "step=10 loss=2.40 val_bpb=1.18 lr=3e-4 grad_norm=0.45 tokens=100k flops=3.0e13 mfu=42% hbm=8.2GB step_ms=110",
                "step=20 loss=2.25 val_bpb=1.12 lr=3e-4 grad_norm=0.41 tokens=200k flops=6.0e13 mfu=43% hbm=8.3GB step_ms=108",
                "step=30 loss=2.15 val_bpb=1.08 lr=3e-4 grad_norm=0.39 tokens=300k flops=9.0e13 mfu=44% hbm=8.3GB step_ms=107",
                "step=40 loss=2.08 val_bpb=1.04 lr=3e-4 grad_norm=0.38 tokens=400k flops=1.2e14 mfu=44% hbm=8.4GB step_ms=106",
                "step=50 loss=2.01 val_bpb=1.01 lr=3e-4 grad_norm=0.37 tokens=500k flops=1.5e14 mfu=45% hbm=8.4GB step_ms=105",
                "step=60 loss=8.95 val_bpb=2.90 lr=3e-4 grad_norm=9.20 tokens=600k flops=1.8e14 mfu=45% hbm=11.9GB step_ms=140",
                "Traceback (most recent call last):",
                '  File "train.py", line 212, in step',
                "    out = model(x)",
                "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
            ]
        )
        # Dry run first must not persist anything
        dry = ingester.ingest_artifacts(
            [IngestArtifactInput(filename="muon_crash.log", content=raw_log)],
            run_id="run_log_oom_01",
            eval_suite_id="uncheatable_code_v1",
            dry_run=True,
        )
        assert dry.dry_run is True
        assert dry.step_metrics_written == 6
        assert dry.eval_results_written == 6
        assert dry.resource_profiles_written == 6
        assert dry.loss_anomalies_written >= 1
        assert dry.error_events_logged >= 1
        assert ArchiveRepository(db).get_run("run_log_oom_01") is None

        # Live ingest persists run, Parquet telemetry, loss anomaly, error event, and OOM incident
        rep = ingester.ingest_artifacts(
            [IngestArtifactInput(filename="muon_crash.log", content=raw_log)],
            run_id="run_log_oom_01",
            eval_suite_id="uncheatable_code_v1",
            dry_run=False,
        )
        assert rep.dry_run is False
        assert rep.runs_created == 1
        assert rep.step_metrics_written == 6
        assert rep.eval_results_written == 6
        assert rep.resource_profiles_written == 6
        assert rep.loss_anomalies_written >= 1
        assert rep.error_events_logged >= 1
        assert rep.incidents_created_or_linked >= 1
        assert rep.parquet_files_flushed >= 1

        saved_run = ArchiveRepository(db).get_run("run_log_oom_01")
        assert saved_run is not None
        assert saved_run.status == RunStatus.FAILED.value
        assert saved_run.exit_classification == ExitClassification.OOM.value

        # 2. Directory scan with co-located YAML config + JSONL steps + TOML eval + CSV metrics
        runs_dir = tmp_path / "drop_runs"
        exp_dir = runs_dir / "exp_muon_50m"
        exp_dir.mkdir(parents=True)
        (exp_dir / "config.yaml").write_text(
            "run_id: run_yaml_bundle_02\n"
            "title: Muon + QK-Norm 50M\n"
            "axis: optimizer_schedule\n"
            "hypothesis: Orthogonalized Muon improves FLOP efficiency\n"
            "n_active_params: 50000000\n"
            "hardware_sku: 1xRTX5070-12GB\n"
            "eval_suite_id: uncheatable_code_v1\n"
            "verdict: confirmed\n"
            "m_flop: 1.38\n"
            "is_pareto_frontier: true\n",
            encoding="utf-8",
        )
        (exp_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 100, "train_loss": 1.85, "val_bpb": 0.94, "tokens_seen": 1000000, "lr": 0.001, "mfu": 0.48})
            + "\n"
            + json.dumps({"step": 200, "train_loss": 1.62, "val_bpb": 0.86, "tokens_seen": 2000000, "lr": 0.0005, "mfu": 0.51})
            + "\n",
            encoding="utf-8",
        )
        (exp_dir / "eval.toml").write_text(
            'run_id = "run_yaml_bundle_02"\n'
            'pretrain_log_ppl = 1.75\n'
            'eval_log_ppl = 1.88\n',
            encoding="utf-8",
        )

        # Standalone CSV file
        (runs_dir / "ablation_csv_run.csv").write_text(
            "step,train_loss,val_bpb,tokens_seen,direct_flops,lr\n"
            "50,2.10,1.05,500000,1.5e14,0.0003\n"
            "100,1.95,0.97,1000000,3.0e14,0.0003\n",
            encoding="utf-8",
        )

        scan_rep = ingester.scan_path(runs_dir)
        assert scan_rep.files_processed == 4
        assert "run_yaml_bundle_02" in scan_rep.affected_run_ids
        assert scan_rep.step_metrics_written >= 4
        assert scan_rep.eval_results_written >= 4

        run2 = ArchiveRepository(db).get_run("run_yaml_bundle_02")
        assert run2 is not None
        assert run2.is_pareto_frontier is True
        assert run2.final_monorepo_eval_log_ppl == 1.88
        assert run2.final_monorepo_pretrain_log_ppl == 1.75

        # Re-scanning unchanged directory skips everything idempotently
        scan_again = ingester.scan_path(runs_dir)
        assert scan_again.files_processed == 0
        assert scan_again.files_skipped_unchanged == 4

        # Verify FastAPI Frontier & Runs views immediately auto-populate from ingested data!
        api_app = create_app(cfg, base_dir=tmp_path)
        with TestClient(api_app) as client:
            frontier = client.get("/api/views/frontier?eval_suite_id=uncheatable_code_v1")
            assert frontier.status_code == 200
            f_data = frontier.json()
            run_ids = {s["run_id"] for s in f_data["internal_series"]}
            assert "run_yaml_bundle_02" in run_ids
            assert "run_log_oom_01" in run_ids

            telem = client.get("/api/runs/run_log_oom_01/telemetry")
            assert telem.status_code == 200
            t_data = telem.json()
            assert len(t_data["step_metrics"]) == 6
            assert len(t_data["loss_anomalies"]) >= 1

            monorepo = client.get("/api/views/monorepo")
            assert monorepo.status_code == 200
            assert any(p["run_id"] == "run_yaml_bundle_02" for p in monorepo.json()["points"])

            # Verify upload + status REST endpoints directly
            st_resp = client.get("/api/ingest/status")
            assert st_resp.status_code == 200
            assert st_resp.json()["tracked_files_count"] == 4

            up_resp = client.post(
                "/api/ingest/upload",
                json={
                    "files": [
                        {
                            "filename": "quick.json",
                            "content": json.dumps(
                                {
                                    "run_id": "run_api_json_03",
                                    "title": "API JSON Upload",
                                    "steps": [
                                        {"step": 1, "loss": 2.0, "val_bpb": 1.0, "tokens_seen": 100000, "direct_flops": 3e13, "lr": 1e-3}
                                    ],
                                }
                            ),
                        }
                    ]
                },
            )
            assert up_resp.status_code == 200
            assert up_resp.json()["affected_run_ids"] == ["run_api_json_03"]
    finally:
        db.dispose()


def test_daemon_runs_configured_watch_dir_auto_ingest(tmp_path: Path) -> None:
    watch_dir = tmp_path / "watched_logs"
    watch_dir.mkdir()
    (watch_dir / "daemon_run.log").write_text(
        "step=10 loss=2.20 val_bpb=1.10 tokens=500k flops=1.5e14 lr=3e-4\n",
        encoding="utf-8",
    )

    base_cfg = load_config(EXAMPLE_CFG)
    cfg = base_cfg.model_copy(
        update={
            "auto_ingest": AutoIngestConfig(
                enabled=True,
                watch_dirs=[str(watch_dir)],
            )
        }
    )
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    try:
        daemon = ReishiDaemon(cfg, base_dir=tmp_path, db=db)
        tick1 = daemon.run_once()
        assert tick1.auto_ingested_files == 1
        assert len(tick1.auto_ingested_runs) == 1

        # Second tick skips unchanged file
        tick2 = daemon.run_once()
        assert tick2.auto_ingested_files == 0
    finally:
        db.dispose()


def test_rsi_dataset_export_signals_dpo_sft_zip_and_sealed_audit_isolation(tmp_path: Path) -> None:
    cfg, db = _setup_local_env(tmp_path)
    admin_db = DatabaseManager.from_config(cfg, role=DatabaseRole.HUMAN_ADMIN, base_dir=tmp_path)
    admin_db.create_schema()
    try:
        archive = ArchiveRepository(db)
        incidents = IncidentRepository(db)
        now = datetime.now(UTC)

        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="uncheatable_v1",
                suite_kind="uncheatable",
                manifest_sha256="a" * 64,
            )
        )
        archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id="ds_1",
                name="Dataset v1",
                tokenizer_id="tok",
                tokenizer_hash="b" * 64,
                total_tokens=1_000_000,
                mixture_spec={"code": 1.0},
            )
        )
        archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash="fp_1",
                hardware_sku="1xRTX5070-12GB",
                gpu_count=1,
                interconnect="pcie",
                container_digest="img",
                framework_version="torch-2.6",
                driver_or_runtime_version="cuda-12.8",
                dataset_snapshot_id="ds_1",
                tokenizer_hash="b" * 64,
                eval_harness_sha="c" * 64,
                dataloader_seed=42,
            )
        )

        # Negative parent experiment (refuted + failed run)
        exp_neg, _ = archive.create_experiment(
            ExperimentCreate(
                title="Unstable high-LR Muon",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Try 1e-2 LR without QK-Norm.",
                minimal_diff_summary="lr=1e-2",
                base_git_sha="aaa111",
                config_json={"lr": 1e-2, "qk_norm": False},
            )
        )
        archive.record_verdict(
            exp_neg.experiment_id,
            verdict=Verdict.REFUTED,
            diagnosis="Attention logits diverged to NaN at step 400.",
            failure_mode_tags=["nan_divergence", "logit_explosion"],
        )
        run_neg = archive.create_run(
            RunCreate(
                run_id="run_neg_001",
                experiment_id=exp_neg.experiment_id,
                fingerprint_hash="fp_1",
                dataset_snapshot_id="ds_1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX5070-12GB",
                tier=RunTier.T1_PROXY,
                schedule_phase=SchedulePhase.DECAYED,
                n_active_params=50_000_000,
                n_total_params=50_000_000,
                target_tokens=1_000_000,
                status=RunStatus.FAILED,
            )
        )
        archive.update_run(
            run_neg.run_id,
            RunSummaryUpdate(
                exit_classification=ExitClassification.NAN_DIVERGENCE,
                exit_reason="Loss became NaN at step 400",
                final_uncheatable_bpb=1.45,
                m_flop=0.72,
            ),
        )

        # Positive child experiment (causal refinement -> confirmed + Pareto + waterfall)
        exp_pos, _ = archive.create_experiment(
            ExperimentCreate(
                title="QK-Norm stabilized Muon",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Add QK-Norm to bound attention logits under Muon.",
                minimal_diff_summary="Add QK-Norm + lr=1.5e-3",
                base_git_sha="aaa111",
                parent_experiment_id=exp_neg.experiment_id,
                config_json={"lr": 1.5e-3, "qk_norm": True},
            )
        )
        archive.record_verdict(
            exp_pos.experiment_id,
            verdict=Verdict.CONFIRMED,
            diagnosis="Achieved 1.48x FLOP efficiency with clean convergence.",
        )
        run_pos = archive.create_run(
            RunCreate(
                run_id="run_pos_002",
                experiment_id=exp_pos.experiment_id,
                fingerprint_hash="fp_1",
                dataset_snapshot_id="ds_1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX5070-12GB",
                tier=RunTier.T2_SWEEP,
                schedule_phase=SchedulePhase.DECAYED,
                n_active_params=50_000_000,
                n_total_params=50_000_000,
                target_tokens=2_000_000,
                status=RunStatus.COMPLETED,
            )
        )
        archive.update_run(
            run_pos.run_id,
            RunSummaryUpdate(
                realized_tokens=2_000_000,
                direct_flops=6e14,
                final_uncheatable_bpb=0.82,
                m_flop=1.48,
                m_wallclock=1.35,
                is_pareto_frontier=True,
            ),
        )
        archive.append_waterfall_entry(
            WaterfallEntryCreate(
                promoted_run_id=run_pos.run_id,
                experiment_id=exp_pos.experiment_id,
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                label="QK-Norm Muon",
                incremental_m_flop=1.48,
                incremental_m_wallclock=1.35,
                cumulative_m_flop=1.48,
                cumulative_m_wallclock=1.35,
            )
        )
        archive.record_journal_entry(
            JournalEntryCreate(
                session_id="sess-rsi",
                action_type="verdict_recorded",
                summary="Promoted QK-Norm Muon after refuting unnormalized Muon",
                rationale="Eliminated NaN divergence and gained 1.48x M_FLOP.",
                related_experiment_ids=[exp_pos.experiment_id],
                related_run_ids=[run_pos.run_id],
            )
        )

        # Resolved incident + open incident + error event
        inc_resolved = incidents.upsert_incident(
            IncidentUpsert(
                title="Attention logit overflow under Muon",
                category=IncidentCategory.NUMERICAL_INSTABILITY,
                symptoms_summary="grad_norm > 50 followed by NaN loss",
                severity="high",
            )
        )
        incidents.resolve_incident(
            inc_resolved.incident_id,
            IncidentResolution(
                root_cause="Unbounded QK dot products in BF16",
                resolution_summary="Apply RMSNorm to Q and K projections before attention",
                prevention_guard="test_qk_norm_logit_cap",
            ),
        )
        incidents.log_error_event(
            ErrorEventCreate(
                phase="training",
                error_type="NaNDivergenceError",
                error_message="Non-finite loss at step 400",
                run_id=run_neg.run_id,
                experiment_id=exp_neg.experiment_id,
            )
        )

        with db.session() as sess:
            sess.add(
                AgentReview(
                    run_id=run_pos.run_id,
                    experiment_id=exp_pos.experiment_id,
                    verdict="approve_promotion",
                    checks_json={"causality_ok": True},
                    objections=[],
                    summary="Verified clean FLOP accounting and holdout stability.",
                )
            )
            sess.add(
                WeightIntervention(
                    run_id=run_neg.run_id,
                    step=350,
                    intervention_kind="spectral_clamp_edit",
                    opt_state_policy="preserve",
                    nudge_rel_norm=0.05,
                    survived_opt_washout=False,
                    rolled_back=True,
                )
            )
            sess.add(
                WatchdogAlert(
                    severity="critical",
                    category="hardware_fault",
                    run_id=run_neg.run_id,
                    summary="Thermal throttle detected during divergence.",
                    details={"temp_c": 91},
                )
            )

        # Seed Parquet telemetry including loss anomaly + passing/failing kernel benchmark
        pq_root = (tmp_path / cfg.analytics_db.local_parquet_root).resolve()
        pw = ParquetTelemetryWriter(pq_root)
        pw.write_row(
            "step_metrics",
            {
                "run_id": run_pos.run_id,
                "step": 100,
                "ts": now,
                "tokens_seen": 1_000_000,
                "direct_flops": 3e14,
                "all_in_flops": 3.1e14,
                "wallclock_gpu_hours": 0.25,
                "schedule_phase": "decayed",
                "train_loss": 1.4,
                "train_bpb": 0.85,
                "val_bpb_overall": 0.82,
                "lr": 1.5e-3,
            },
        )
        pw.write_row(
            "loss_anomalies",
            {
                "run_id": run_neg.run_id,
                "step": 400,
                "ts": now,
                "anomaly_type": "nan_loss",
                "delta_loss": 12.5,
                "suspected_cause": "attention_logit_overflow",
            },
        )
        pw.write_row(
            "kernel_benchmarks",
            {
                "run_id": run_pos.run_id,
                "ts": now,
                "kernel_name": "fused_qknorm_attn",
                "backend": "triton",
                "hardware_sku": "1xRTX5070-12GB",
                "shape_signature": "B4_T2048_D512",
                "speedup_vs_baseline": 1.42,
                "sanitizer_passed": True,
                "equiv_passed": True,
            },
        )
        pw.flush()

        # CRITICAL SECURITY TEST: Seed sealed_audit with unique sentinel that MUST NEVER leak!
        with admin_db.sealed_session() as s_sess:
            s_sess.add(
                SealedEvalResult(
                    run_id=run_pos.run_id,
                    step=100,
                    sealed_suite_id=SEALED_SENTINEL,
                    eval_harness_sha="sealed_sha",
                    trigger_reason="promotion_candidate",
                    bpb=0.79,
                )
            )
            s_sess.add(
                SealedDivergenceAlert(
                    run_id=run_pos.run_id,
                    sealed_suite_id=SEALED_SENTINEL,
                    dev_bpb=0.82,
                    sealed_bpb=0.79,
                    gap_delta_bpb=0.03,
                    severity="warning",
                )
            )

        # 1. Test direct Layer 2 exporter
        exporter = RsiDatasetExporter(cfg, base_dir=tmp_path, db=db)
        try:
            payload = exporter.build_dataset(DatasetExportOptions())
            assert payload.summary.sealed_audit_excluded is True
            assert payload.summary.positive_signals >= 4
            assert payload.summary.negative_signals >= 5
            assert payload.summary.preference_pairs >= 2
            pair_kinds = {p.pair_kind for p in payload.preference_pairs}
            assert "causal_dag_refinement" in pair_kinds
            assert "incident_root_cause_fix" in pair_kinds

            # Test ZIP export & SHA-256 manifest verification + ZERO sealed_audit leakage
            zip_bytes, media_type, _fname, _summary = exporter.serialize_export(fmt="zip")
            assert media_type == "application/zip"
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = set(zf.namelist())
                assert {
                    "manifest.json",
                    "all_signals.jsonl",
                    "sft_messages.jsonl",
                    "dpo_preferences.jsonl",
                    "incidents_and_negatives.jsonl",
                    "raw_telemetry.jsonl",
                }.issubset(names)

                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                assert manifest["sealed_audit_excluded"] is True
                for file_name, info in manifest["files"].items():
                    content = zf.read(file_name)
                    assert len(content) == info["bytes"]
                    assert hashlib.sha256(content).hexdigest() == info["sha256"]
                    decoded = content.decode("utf-8")
                    assert SEALED_SENTINEL not in decoded
                    assert "sealed_audit" not in decoded
        finally:
            exporter.close()

        # 2. Test REST API endpoints (/api/export/summary and /api/export/dataset)
        api_app = create_app(cfg, base_dir=tmp_path)
        with TestClient(api_app) as client:
            sum_resp = client.get("/api/export/summary")
            assert sum_resp.status_code == 200
            s_json = sum_resp.json()
            assert s_json["sealed_audit_excluded"] is True
            assert s_json["positive_signals"] >= 4
            assert s_json["negative_signals"] >= 5
            assert s_json["preference_pairs"] >= 2

            for fmt in ("zip", "jsonl", "sft", "dpo"):
                dl = client.get(f"/api/export/dataset?format={fmt}")
                assert dl.status_code == 200
                assert dl.headers["X-Reishi-Sealed-Audit-Excluded"] == "true"
                assert hashlib.sha256(dl.content).hexdigest() == dl.headers["X-Reishi-Export-Sha256"]
                if fmt != "zip":
                    text = dl.content.decode("utf-8")
                    assert SEALED_SENTINEL not in text
                    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
                    assert len(lines) >= 1

        # 3. Test MCP tool `export_rsi_dataset` (uses MCP_READONLY, zero sealed_audit access)
        with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
            mcp_out = svc.export_rsi_dataset(
                output_path=str(tmp_path / "mcp_export.zip"),
                fmt="zip",
            )
            assert mcp_out["exported"] is True
            assert (tmp_path / "mcp_export.zip").is_file()
            assert mcp_out["summary"]["sealed_audit_excluded"] is True

        # 4. Test CLI `reishi export-dataset`
        cfg_file = tmp_path / "reishi.toml"
        cfg_file.write_text(EXAMPLE_CFG.read_text(encoding="utf-8"), encoding="utf-8")
        cli_out_path = tmp_path / "cli_rsi.jsonl"
        runner = CliRunner()
        cli_res = runner.invoke(
            cli_app,
            [
                "export-dataset",
                "--config",
                str(cfg_file),
                "--repo-root",
                str(tmp_path),
                "--format",
                "sft",
                "-o",
                str(cli_out_path),
                "--json",
            ],
        )
        assert cli_res.exit_code == 0, cli_res.output
        assert cli_out_path.is_file()
        assert SEALED_SENTINEL not in cli_out_path.read_text(encoding="utf-8")
    finally:
        admin_db.dispose()
        db.dispose()


def test_osai_log_jsonl_report_enrichment_warnings_and_error_promotion(tmp_path: Path) -> None:
    """Verify OSAI/model1-recipe log + JSONL + report parsing, warning-to-incident capture, and existing-run dedup."""
    cfg, db = _setup_local_env(tmp_path)
    try:
        archive = ArchiveRepository(db)
        incidents = IncidentRepository(db)
        now = datetime.now(UTC)

        # Pre-seed an authoritative existing experiment + completed run with existing Parquet eval_results
        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="osai_stem_4dom_v1",
                suite_kind="uncheatable",
                manifest_sha256="a" * 64,
            )
        )
        archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id="ds_osai",
                name="OSAI STEM",
                tokenizer_id="tok",
                tokenizer_hash="b" * 64,
                total_tokens=60_000_000,
                mixture_spec={"code": 0.25, "math": 0.25, "science": 0.25, "web": 0.25},
            )
        )
        archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash="fp_blackwell",
                hardware_sku="1xRTX-PRO-6000-Blackwell-96GB",
                gpu_count=1,
                interconnect="pcie",
                container_digest="img",
                framework_version="torch-2.8",
                driver_or_runtime_version="cuda-12.8",
                dataset_snapshot_id="ds_osai",
                tokenizer_hash="b" * 64,
                eval_harness_sha="c" * 64,
                dataloader_seed=42,
            )
        )
        exp, _ = archive.create_experiment(
            ExperimentCreate(
                short_code="EXP-0014",
                title="C5 Zero-Waste Hourglass P=2",
                axis=ExperimentAxis.ARCHITECTURE,
                hypothesis="Hourglass core P=2 cuts FLOPs 15%.",
                minimal_diff_summary="core_hourglass_stride=2",
                base_git_sha="d292acc",
                config_json={"core_hourglass_stride": 2},
            )
        )
        archive.record_verdict(
            exp.experiment_id,
            verdict=Verdict.REFUTED,
            diagnosis="Authoritative verdict: x_t blindness caused +49 mBPB regression.",
        )
        archive.create_run(
            RunCreate(
                run_id="exp14-c5-zerowaste-hg2",
                experiment_id=exp.experiment_id,
                fingerprint_hash="fp_blackwell",
                dataset_snapshot_id="ds_osai",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX-PRO-6000-Blackwell-96GB",
                tier=RunTier.T3_VALIDATION,
                schedule_phase=SchedulePhase.DECAYED,
                n_active_params=63_171_405,
                n_total_params=101_615_655,
                target_tokens=59_899_904,
                status=RunStatus.COMPLETED,
            )
        )
        archive.update_run(
            "exp14-c5-zerowaste-hg2",
            RunSummaryUpdate(
                realized_tokens=59_899_904,
                direct_flops=5.9846e16,
                all_in_flops=5.9846e16,
                final_uncheatable_bpb=1.1189,
            ),
        )

        # Pre-seed existing Parquet eval_results at step=250 so enrichment must NOT duplicate them
        pq_root = (tmp_path / cfg.analytics_db.local_parquet_root).resolve()
        pw = ParquetTelemetryWriter(pq_root)
        for dom, val in (
            ("overall", 1.6589),
            ("code", 0.7985),
            ("math", 1.7217),
            ("science", 1.8524),
            ("web", 2.2629),
        ):
            pw.write_row(
                "eval_results",
                {
                    "run_id": "exp14-c5-zerowaste-hg2",
                    "step": 250,
                    "ts": now,
                    "tokens_seen": 16_384_000,
                    "direct_flops": 1.637e16,
                    "all_in_flops": 1.637e16,
                    "wallclock_gpu_hours": 0.05,
                    "schedule_phase": "decayed",
                    "is_wsd_cooldown": False,
                    "eval_suite_id": "osai_stem_4dom_v1",
                    "domain": dom,
                    "metric_name": "bpb",
                    "context_mode": "file",
                    "value": val,
                },
            )
        pw.flush()

        # Pre-seed two unlinked ErrorEvents (exact format logged by remote training agent)
        ev_triton, _ = incidents.log_error_event(
            ErrorEventCreate(
                phase="preflight",
                error_type="TritonCompilationError",
                error_message=(
                    "triton.compiler.errors.CompilationError in block_attn_res _select_ptr_8: "
                    "pointer<fp32> vs pointer<bf16>; fixed immediately with explicit .to(dt) cast."
                ),
                experiment_id=exp.experiment_id,
                hardware_sku="1xRTX-PRO-6000-Blackwell-96GB",
                git_sha="3b8cb59",
                auto_link_incident=False,
            )
        )
        ev_dynamo, _ = incidents.log_error_event(
            ErrorEventCreate(
                phase="training",
                error_type="InternalTorchDynamoError",
                error_message=(
                    "InternalTorchDynamoError: AsPythonConstantNotImplementedError: "
                    "SymNodeVariable() is not a constant in torch.set_grad_enabled(pass_grad); "
                    "fixed by using contextlib.nullcontext()/torch.no_grad() + dynamic=False."
                ),
                run_id="exp14-c5-zerowaste-hg2",
                experiment_id=exp.experiment_id,
                hardware_sku="1xRTX-PRO-6000-Blackwell-96GB",
                git_sha="4811e47",
                auto_link_incident=False,
            )
        )

        # Realistic OSAI exp14.log + train_metrics.jsonl + exp14_report.json fixtures
        exp14_log = "\n".join(
            [
                ">>> Launching EXP-0014 [exp14-c5-zerowaste-hg2] @ d292acc for 59,899,904 tokens",
                "Device: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)",
                "Model: backbone=63,171,309 params",
                "UserWarning: torch.compile graph break on dynamic router shape fallback",
                "RuntimeWarning: dataloader worker prefetch queue near saturation",
                "step=  50/914 | +  3.28M tok | R=2 | ce=10.9156 | aux=2.1864 | step= 25.2k (avg= 23.3k) tok/s | moe={'max_top1_pct': 18.2, 'min_active': 16, 'mean_active': 16.0} | 2.3m",
                "step= 150/914 | +  9.83M tok | R=3 | ce= 6.4120 | aux=0.8120 | step=355.0k (avg=120.0k) tok/s | moe={'max_top1_pct': 35.6, 'min_active': 16, 'mean_active': 16.0} | 2.6m",
                "[EVAL step=250 t=178.7s peak=17.56GB] R3={'bpb': 1.6589} | bpb_R3={'code': 0.7985, 'math': 1.7217, 'science': 1.8524, 'web': 2.2629}",
            ]
        )
        train_metrics_jsonl = "\n".join(
            [
                # Duplicate step=1 with elapsed_sec reset (restart / compile stall signal!)
                json.dumps({"step": 1, "total_tokens": 65536, "ce": 10.80, "ce_ema": 10.80, "lr_scale": 0.02, "elapsed_sec": 143.27, "tok_per_s": 457.4, "win_tok_per_s": 457.4}),
                json.dumps({"step": 1, "total_tokens": 65536, "ce": 10.75, "ce_ema": 10.75, "lr_scale": 0.02, "elapsed_sec": 12.96, "tok_per_s": 5058.3, "win_tok_per_s": 5058.3}),
                json.dumps({"step": 50, "total_tokens": 3276800, "ce": 9.10, "ce_ema": 10.9156, "lr_scale": 1.0, "elapsed_sec": 140.5, "tok_per_s": 23300.0, "win_tok_per_s": 25200.0, "moe": {"max_top1_pct": 18.2, "min_active": 16, "mean_active": 16.0}}),
                json.dumps({"step": 100, "total_tokens": 6553600, "ce": 7.45, "ce_ema": 8.10, "lr_scale": 1.0, "elapsed_sec": 149.8, "tok_per_s": 43740.0, "win_tok_per_s": 352000.0, "moe": {"max_top1_pct": 14.0, "min_active": 16, "mean_active": 16.0}}),
                json.dumps({"step": 150, "total_tokens": 9830400, "ce": 5.95, "ce_ema": 6.4120, "lr_scale": 1.0, "elapsed_sec": 159.0, "tok_per_s": 61820.0, "win_tok_per_s": 355000.0, "moe": {"max_top1_pct": 35.6, "min_active": 16, "mean_active": 16.0}}),
                json.dumps({"step": 200, "total_tokens": 13107200, "ce": 5.10, "ce_ema": 5.40, "lr_scale": 1.0, "elapsed_sec": 168.2, "tok_per_s": 77920.0, "win_tok_per_s": 356000.0, "moe": {"max_top1_pct": 9.1, "min_active": 16, "mean_active": 16.0}}),
                json.dumps({"step": 250, "total_tokens": 16384000, "ce": 4.65, "ce_ema": 4.82, "lr_scale": 0.95, "elapsed_sec": 177.5, "tok_per_s": 92300.0, "win_tok_per_s": 354000.0, "moe": {"max_top1_pct": 8.3, "min_active": 16, "mean_active": 16.0}}),
                json.dumps({"eval_step": 250, "elapsed_sec": 178.7, "peak_vram_gb": 17.56, "val_r3": {"mean": {"bpb": 1.6589}, "code": {"bpb": 0.7985}, "math": {"bpb": 1.7217}, "science": {"bpb": 1.8524}, "web": {"bpb": 2.2629}}}),
            ]
        )
        exp14_report_json = json.dumps(
            {
                "tag": "exp14-c5-zerowaste-hg2",
                "bb_params": 63_171_405,
                "tot_params": 101_615_655,
                "steady_tok_s_k": 345.61,
                "peak_vram_gb": 18.28,
            }
        )

        ingester = UniversalAutoIngester(cfg, base_dir=tmp_path, db=db)
        rep = ingester.ingest_artifacts(
            [
                IngestArtifactInput(filename="exp14.log", content=exp14_log),
                IngestArtifactInput(filename="train_metrics.jsonl", content=train_metrics_jsonl),
                IngestArtifactInput(filename="exp14_report.json", content=exp14_report_json),
            ],
            run_id="exp14-c5-zerowaste-hg2",
            dry_run=False,
        )

        assert rep.runs_created == 0
        assert rep.runs_updated == 1
        assert rep.step_metrics_written == 6  # steps 1, 50, 100, 150, 200, 250
        assert rep.eval_results_written == 0  # all 5 step=250 eval rows already existed in Parquet!
        assert rep.resource_profiles_written >= 1
        # Must log warning incidents (UserWarning + RunRestartOrCompileStallWarning + ThroughputStallWarning + MoERouterImbalanceWarning)
        assert rep.incidents_created_or_linked >= 4

        # Authoritative existing Run & Experiment must NOT be clobbered by warnings!
        saved_run = archive.get_run("exp14-c5-zerowaste-hg2")
        assert saved_run is not None
        assert saved_run.status == RunStatus.COMPLETED.value
        assert saved_run.final_uncheatable_bpb == 1.1189
        saved_exp = archive.get_experiment("EXP-0014")
        assert saved_exp is not None
        assert saved_exp.verdict == Verdict.REFUTED.value
        assert "x_t blindness" in (saved_exp.diagnosis or "")

        # Verify instantaneous JSONL `ce=9.10` won over console `ce_ema=10.9156` and FLOPs scaled to authoritative run
        api_app = create_app(cfg, base_dir=tmp_path)
        with TestClient(api_app) as client:
            telem = client.get("/api/runs/exp14-c5-zerowaste-hg2/telemetry")
            assert telem.status_code == 200
            steps_by_num = {s["step"]: s for s in telem.json()["step_metrics"]}
            assert abs(steps_by_num[50]["train_loss"] - 9.10) < 1e-4
            expected_flops_250 = (16_384_000 / 59_899_904) * 5.9846e16
            assert abs(steps_by_num[250]["direct_flops"] - expected_flops_250) / expected_flops_250 < 1e-3

        # Re-ingesting the exact same artifacts must write 0 duplicate step_metrics and 0 duplicate ErrorEvents
        rep_again = ingester.ingest_artifacts(
            [
                IngestArtifactInput(filename="exp14.log", content=exp14_log),
                IngestArtifactInput(filename="train_metrics.jsonl", content=train_metrics_jsonl),
            ],
            run_id="exp14-c5-zerowaste-hg2",
            dry_run=False,
        )
        assert rep_again.step_metrics_written == 0
        assert rep_again.eval_results_written == 0
        assert rep_again.error_events_logged == 0

        # Promote the 2 unlinked ErrorEvents into resolved Incidents
        promoted_codes = ingester.sync_unlinked_error_events_to_incidents(dry_run=False)
        assert len(promoted_codes) == 2

        with db.session() as sess:
            import sqlalchemy as sa

            from reishi.storage.models import ErrorEvent, Incident

            all_incidents = list(sess.execute(sa.select(Incident)).scalars())
            by_exc = {inc.exception_type: inc for inc in all_incidents}
            assert "TritonCompilationError" in by_exc
            assert by_exc["TritonCompilationError"].category == IncidentCategory.KERNEL_BUG.value
            assert by_exc["TritonCompilationError"].status == "resolved"
            assert "InternalTorchDynamoError" in by_exc
            assert by_exc["InternalTorchDynamoError"].category == IncidentCategory.RUNTIME_CRASH.value
            assert by_exc["InternalTorchDynamoError"].status == "resolved"
            assert "RunRestartOrCompileStallWarning" in by_exc
            assert "ThroughputStallWarning" in by_exc
            assert "MoERouterImbalanceWarning" in by_exc
            assert "TorchCompileWarning" in by_exc
            assert "PythonWarning" in by_exc

            # Confirm original ErrorEvents are now linked to their promoted Incidents
            e1 = sess.get(ErrorEvent, ev_triton.event_id)
            e2 = sess.get(ErrorEvent, ev_dynamo.event_id)
            assert e1 is not None and e1.incident_id == by_exc["TritonCompilationError"].incident_id
            assert e2 is not None and e2.incident_id == by_exc["InternalTorchDynamoError"].incident_id
    finally:
        db.dispose()
