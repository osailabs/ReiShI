"""Tests for append-only integrity audit logging and ReiShI RSI dataset export integration."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from reishi.api.app import create_app
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    FrameworkBackend,
    RunStatus,
    RunTier,
    Verdict,
)
from reishi.corpus.dataset_export import DatasetExportOptions, RsiDatasetExporter
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.integrity_learner import CustomIntegrityRule
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    ExperimentCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.integrity_logs import (
    INTEGRITY_LOG_ARTIFACT_PREFIX,
    IntegrityAuditEvent,
    IntegrityEventLogger,
    compute_finding_event_id,
    read_integrity_events,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _make_local_cfg(tmp_path: Path) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "profile": {
                "mode": "local",
                "lab_name": "Test Integrity Lab",
                "autonomous_mode": True,
            },
            "metadata_db": {
                "local_url": f"sqlite:///{(tmp_path / 'data' / 'reishi_meta.db').as_posix()}"
            },
            "analytics_db": {
                "local_parquet_root": (tmp_path / "data" / "parquet").as_posix()
            },
            "artifact_store": {
                "local_root": (tmp_path / "data" / "artifacts").as_posix()
            },
            "telemetry_sync": {
                "spool_dir": (tmp_path / "data" / "spool").as_posix()
            },
            "mcp": {
                "trace_dir": (tmp_path / "data" / "mcp_traces").as_posix()
            },
        }
    )


def _seed_env(archive: ArchiveRepository) -> None:
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="ds_v1",
            name="pretrain_v1",
            tokenizer_id="bpe_v1",
            tokenizer_hash="tokhash_v1",
            total_tokens=1_000_000_000,
            mixture_spec={"web": 1.0},
        )
    )
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="fp_clean_v1",
            hardware_sku="1xH100-SXM5-80GB",
            gpu_count=1,
            interconnect="nvlink",
            container_digest="sha256:abc",
            framework_backend=FrameworkBackend.PYTORCH_CUDA,
            framework_version="2.6.0",
            driver_or_runtime_version="550.54",
            dataset_snapshot_id="ds_v1",
            tokenizer_hash="tokhash_v1",
            eval_harness_sha="1" * 40,
            dataloader_seed=42,
        )
    )


def test_integrity_event_logger_dedup_sanitization_and_remote_mirror(tmp_path: Path) -> None:
    cfg = _make_local_cfg(tmp_path)
    mirror_store = LocalArtifactStore(tmp_path / "remote_mirror")
    logger = IntegrityEventLogger(
        cfg,
        base_dir=tmp_path,
        artifact_store=mirror_store,
        sync_to_artifact_store=True,
    )

    ev_id = compute_finding_event_id(
        finding_id="fnd_001",
        rule_id="PHYS_ALL_IN_LT_DIRECT_FLOPS",
        severity="critical",
        entity_type="run",
        entity_id="run_bad_1",
        claimed_value="all_in=1e17",
        observed_value="direct=2e17",
    )
    ev = IntegrityAuditEvent(
        event_id=ev_id,
        event_kind="finding",
        source="archive_audit",
        finding_id="fnd_001",
        rule_id="PHYS_ALL_IN_LT_DIRECT_FLOPS",
        category="physics",
        layer="static",
        severity="critical",
        entity_type="run",
        entity_id="run_bad_1",
        short_code="EXP-0001",
        axis="architecture",
        title="All-in FLOPs below direct FLOPs",
        summary="Impossible thermodynamic accounting.",
        claimed_value="all_in=1e17",
        observed_value="direct=2e17",
        remediation="Fix FLOPs accounting.",
        rule_precision=0.92,
        evidence={
            "bad_float": float("nan"),
            "inf_float": float("inf"),
            "huge_blob": "x" * 20_000,
        },
    )

    assert logger.record_events([ev, ev]) == 1
    # Repeated identical event across scans is deduplicated cleanly
    assert logger.record_event(ev) is False
    logger.flush()

    # Check remote ArtifactStore mirror received the JSONL file
    mirrored = mirror_store.list_artifacts(prefix=INTEGRITY_LOG_ARTIFACT_PREFIX)
    assert len(mirrored) == 1
    raw_mirrored = mirror_store.get_bytes(mirrored[0].key).decode("utf-8")
    # Strict RFC-8259 JSON (no NaN / Infinity)
    parsed_line = json.loads(
        raw_mirrored.strip(),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-JSON constant: {x}")),
    )
    assert parsed_line["event_id"] == ev_id
    assert parsed_line["evidence"]["_truncated"] is True

    # Delete local files and confirm read_integrity_events recovers seamlessly from remote mirror
    for p in logger.log_dir.glob("*.jsonl"):
        p.unlink()
    recovered = read_integrity_events(
        cfg,
        base_dir=tmp_path,
        artifact_store=mirror_store,
        include_remote=True,
    )
    assert len(recovered) == 1
    assert recovered[0].event_id == ev_id
    assert recovered[0].severity == "critical"
    logger.close()


def test_auditor_logs_all_severities_feedback_rules_and_exports_to_rsi_dataset(
    tmp_path: Path,
) -> None:
    cfg = _make_local_cfg(tmp_path)
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    archive = ArchiveRepository(db)
    _seed_env(archive)

    try:
        # Architecture experiment with impossible physics (critical) + prose overstatement
        exp_arch, _ = archive.create_experiment(
            ExperimentCreate(
                title="Test Architecture Claim Audit",
                axis=ExperimentAxis.ARCHITECTURE,
                hypothesis="Improves BPB by 2x FLOPs",
                base_git_sha="a" * 40,
                minimal_diff_summary="Arch test change",
                config_json={"d_model": 512},
            )
        )
        run_arch = archive.create_run(
            RunCreate(
                run_id="run_arch_suspect",
                experiment_id=exp_arch.experiment_id,
                tier=RunTier.T1_PROXY,
                fingerprint_hash="fp_clean_v1",
                dataset_snapshot_id="ds_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xH100-SXM5-80GB",
                n_total_params=100_000_000,
                n_active_params=100_000_000,
                target_tokens=10_000_000,
            )
        )
        archive.update_run(
            run_arch.run_id,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=10_000_000,
                direct_flops=2.0e18,
                all_in_flops=1.0e18,  # triggers CRITICAL PHYS_ALL_IN_LT_DIRECT_FLOPS
                wallclock_gpu_hours=0.5,
                final_uncheatable_bpb=0.92,
                m_flop=1.10,
            ),
        )
        archive.record_verdict(
            exp_arch.experiment_id,
            Verdict.CONFIRMED,
            diagnosis="Achieved 3.5x M_FLOP speedup with zero NaNs.",
        )

        # Optimizer experiment for axis-filter isolation
        exp_opt, _ = archive.create_experiment(
            ExperimentCreate(
                title="Optimizer Axis Run",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Lower lr improves stability",
                base_git_sha="b" * 40,
                minimal_diff_summary="Lower LR test",
                config_json={"lr": 1e-4},
            )
        )
        run_opt = archive.create_run(
            RunCreate(
                run_id="run_opt_check",
                experiment_id=exp_opt.experiment_id,
                tier=RunTier.T1_PROXY,
                fingerprint_hash="fp_clean_v1",
                dataset_snapshot_id="ds_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xH100-SXM5-80GB",
                n_total_params=100_000_000,
                n_active_params=100_000_000,
                target_tokens=10_000_000,
            )
        )
        archive.update_run(
            run_opt.run_id,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=10_000_000,
                direct_flops=6.0e15,
                all_in_flops=6.5e15,
                wallclock_gpu_hours=0.2,
                final_uncheatable_bpb=0.95,
                m_flop=1.05,
            ),
        )
        archive.record_verdict(
            exp_opt.experiment_id,
            Verdict.CONFIRMED,
            diagnosis="Clean confirmed optimizer test.",
        )

        auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=cfg, base_dir=tmp_path)

        # Teach one INFO-severity rule and one WARNING-severity rule (then delete the temp one)
        auditor.teach_rule(
            CustomIntegrityRule(
                rule_id="MIN_TOKENS_INFO",
                title="Informative minimum token budget notice",
                target="run",
                field_name="realized_tokens",
                operator="gte",
                threshold_value=50_000_000,
                severity="info",
                when_axis="architecture",
                rationale="Short runs under 50M tokens are exploratory only.",
                created_by="mcp_agent",
            )
        )
        auditor.teach_rule(
            CustomIntegrityRule(
                rule_id="TEMP_RULE_TO_DELETE",
                title="Temporary rule for deletion audit",
                target="run",
                field_name="wallclock_gpu_hours",
                operator="lte",
                threshold_value=10.0,
                severity="warning",
                created_by="mcp_agent",
            )
        )
        _, deleted = auditor.delete_rule("TEMP_RULE_TO_DELETE")
        assert deleted is True

        # Run audit with include_info=False (default UI behavior): INFO findings MUST STILL BE LOGGED
        report = auditor.audit_archive(include_info=False, persist_alerts=False, learn=False)
        assert report.critical_count >= 1
        assert report.info_count >= 1
        assert all(f.severity != "info" for f in report.findings)

        # Running the exact same audit a second time must NOT duplicate log entries
        events_after_first = read_integrity_events(cfg, base_dir=tmp_path, include_remote=False)
        auditor.audit_archive(include_info=False, persist_alerts=False, learn=False)
        events_after_second = read_integrity_events(cfg, base_dir=tmp_path, include_remote=False)
        assert len(events_after_second) == len(events_after_first)

        severities_logged = {e.severity for e in events_after_first if e.event_kind == "finding"}
        assert "critical" in severities_logged
        assert "info" in severities_logged  # informative items logged even when include_info=False

        # Record both confirmed_catch (TP) and false_positive (FP) feedback
        crit_finding = next(f for f in report.findings if f.severity == "critical")
        auditor.record_feedback(
            finding_id=crit_finding.finding_id,
            rule_id=crit_finding.rule_id,
            entity_type=crit_finding.entity_type,
            entity_id=crit_finding.entity_id,
            verdict="confirmed_catch",
            note="Verified FLOPs inversion bug in training logger.",
            recorded_by="human_reviewer",
        )
        auditor.record_feedback(
            finding_id="fnd_synthetic_fp",
            rule_id="CUSTOM_MIN_TOKENS_INFO",
            entity_type="run",
            entity_id=run_arch.run_id,
            verdict="false_positive",
            note="Expected short proxy run.",
            recorded_by="human_reviewer",
        )
        auditor.close()

        # Export full RSI dataset and verify all integrity records, DPO pairs, ZIP slice, and summary
        exporter = RsiDatasetExporter(cfg, base_dir=tmp_path, db=db, telemetry_reader=reader)
        payload = exporter.build_dataset(DatasetExportOptions(include_raw=False))
        summary = payload.summary

        assert summary.sealed_audit_excluded is True
        assert summary.integrity_events_count >= 5
        assert summary.integrity_findings_count >= 2
        assert summary.integrity_feedback_count == 2
        assert summary.counts_by_record_type.get("integrity_finding", 0) >= 2
        assert summary.counts_by_record_type.get("integrity_feedback", 0) == 2
        assert summary.counts_by_record_type.get("integrity_custom_rule", 0) >= 2

        pair_kinds = {p.pair_kind for p in payload.preference_pairs}
        assert "integrity_claim_vs_verified" in pair_kinds
        assert "integrity_feedback_calibration" in pair_kinds

        # Verify ZIP bundle contains integrity_audit.jsonl + manifest checksum
        zip_bytes, media_type, _fname, zip_summary = exporter.serialize_export(
            fmt="zip", options=DatasetExportOptions(include_raw=False)
        )
        assert media_type == "application/zip"
        assert zip_summary.integrity_events_count == summary.integrity_events_count

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            assert "integrity_audit.jsonl" in names
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert "integrity_audit.jsonl" in manifest["files"]
            assert manifest["summary"]["integrity_events_count"] == summary.integrity_events_count
            audit_lines = [
                json.loads(line)
                for line in zf.read("integrity_audit.jsonl").decode("utf-8").splitlines()
                if line.strip()
            ]
            assert len(audit_lines) >= 5
            assert {r["record_type"] for r in audit_lines} == {
                "integrity_finding",
                "integrity_feedback",
                "integrity_custom_rule",
            }
            # Verify informative item is included with neutral polarity
            info_recs = [
                r
                for r in audit_lines
                if r["record_type"] == "integrity_finding" and r["labels"].get("severity") == "info"
            ]
            assert len(info_recs) >= 1
            assert info_recs[0]["signal_polarity"] == "neutral"

        # Verify axis filtering restricts integrity findings to selected axis
        opt_summary = exporter.get_summary(
            DatasetExportOptions(include_raw=False, axis="optimizer_schedule")
        )
        assert opt_summary.integrity_findings_count < summary.integrity_findings_count
    finally:
        reader.close()
        db.dispose()


def test_api_integrity_scan_populates_export_summary_and_zip(tmp_path: Path) -> None:
    cfg = _make_local_cfg(tmp_path)
    app = create_app(cfg, base_dir=tmp_path, enable_response_cache=False)

    with TestClient(app) as client:
        exp_resp = client.post(
            "/api/experiments",
            json={
                "title": "Unbacked Confirmed Claim",
                "axis": "architecture",
                "hypothesis": "Claim without runs",
                "base_git_sha": "c" * 40,
            },
        )
        assert exp_resp.status_code == 201
        exp_id = exp_resp.json()["experiment_id"]

        # Teach a custom info rule via REST API
        rule_resp = client.post(
            "/api/integrity/rules",
            json={
                "rule_id": "REQUIRE_BPB_HYPOTHESIS",
                "title": "Experiment hypothesis should mention BPB",
                "target": "experiment",
                "field_name": "hypothesis",
                "operator": "contains",
                "threshold_value": "bpb",
                "severity": "info",
                "rationale": "Hypotheses should target BPB.",
            },
        )
        assert rule_resp.status_code == 201

        # Trigger integrity scan -> logs findings (including info) + taught rule
        scan_resp = client.post(
            "/api/integrity/scan",
            json={"include_info": False, "persist_alerts": False, "learn": False},
        )
        assert scan_resp.status_code == 200

        # Export summary must immediately reflect the logged integrity events
        sum_resp = client.get("/api/export/summary?include_raw=false")
        assert sum_resp.status_code == 200
        body = sum_resp.json()
        assert body["integrity_events_count"] >= 2
        assert body["integrity_findings_count"] >= 1
        assert body["counts_by_record_type"].get("integrity_finding", 0) >= 1
        assert body["counts_by_record_type"].get("integrity_custom_rule", 0) >= 1

        # Download ZIP bundle and verify integrity_audit.jsonl is present & linked to exp_id
        dl_resp = client.get("/api/export/dataset?format=zip&include_raw=false")
        assert dl_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(dl_resp.content), "r") as zf:
            lines = [
                json.loads(line)
                for line in zf.read("integrity_audit.jsonl").decode("utf-8").splitlines()
                if line.strip()
            ]
            assert any(r["labels"].get("entity_id") == exp_id for r in lines)
