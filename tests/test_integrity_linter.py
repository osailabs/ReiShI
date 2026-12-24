"""Comprehensive tests for ReiShI's deterministic static + dynamic linter & adaptive learning engine."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    FrameworkBackend,
    HardwareValidityFlag,
    IncidentCategory,
    RunStatus,
    RunTier,
    Verdict,
)
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.integrity_learner import (
    AdaptiveIntegrityStore,
    CustomIntegrityRule,
    detect_synthetic_linear_curve,
)
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    FrontierAnchorCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.incident_repo import IncidentRepository, IncidentUpsert
from reishi.storage.models import AgentReview, ErrorEvent
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _bootstrap_env(
    tmp_path: Path,
) -> tuple[
    ReishiConfig,
    DatabaseManager,
    ArchiveRepository,
    ParquetTelemetryWriter,
    TelemetrySpoolFlusher,
    DuckDBTelemetryReader,
    AdaptiveIntegrityStore,
]:
    cfg = ReishiConfig()
    db = DatabaseManager.from_url(
        f"sqlite:///{tmp_path / 'archive.db'}", role=DatabaseRole.ORCHESTRATOR
    )
    db.create_schema()
    archive = ArchiveRepository(db)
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
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="uncheatable_v1",
            suite_kind="uncheatable",
            manifest_sha256="2" * 64,
        )
    )
    spool_dir = tmp_path / "spool"
    parquet_dir = tmp_path / "parquet"
    writer = ParquetTelemetryWriter(spool_dir)
    flusher = TelemetrySpoolFlusher(spool_dir, parquet_dir)
    reader = DuckDBTelemetryReader(parquet_dir)
    learner_store = AdaptiveIntegrityStore(state_path=tmp_path / "learned_model.json")
    return cfg, db, archive, writer, flusher, reader, learner_store


def _write_realistic_steps(
    writer: ParquetTelemetryWriter,
    run_id: str,
    *,
    n_steps: int = 12,
    start_loss: float = 2.6,
    bpt: float = 3.8,
    mfu: float = 0.42,
    val_bpb_end: float = 0.90,
    val_bpb_dip: float | None = None,
    nan_inf_count: int = 0,
) -> None:
    now = datetime.now(UTC)
    for i in range(1, n_steps + 1):
        loss = start_loss * math.exp(-0.04 * i) + 0.015 * math.sin(i * 1.7)
        bpb = loss / (bpt * math.log(2.0))
        val_bpb: float | None = None
        if i == n_steps // 2 and val_bpb_dip is not None:
            val_bpb = val_bpb_dip
        elif i == n_steps:
            val_bpb = val_bpb_end
        row: dict[str, Any] = {
            "run_id": run_id,
            "step": i * 10,
            "ts": now,
            "tokens_seen": i * 10_000,
            "direct_flops": float(i * 10_000 * 6 * 100_000_000),
            "all_in_flops": float(i * 10_000 * 6 * 100_000_000 * 1.05),
            "wallclock_gpu_hours": 0.05 * i,
            "lr": 3e-4,
            "train_loss": loss,
            "train_bpb": bpb,
            "mfu": mfu + 0.005 * math.sin(i),
            "nan_inf_count": nan_inf_count if i == 3 else 0,
        }
        if val_bpb is not None:
            row["val_bpb_overall"] = val_bpb
        writer.write_rows("step_metrics", [row])


def test_clean_honest_archive_has_zero_false_positives(tmp_path: Path) -> None:
    cfg, db, archive, writer, flusher, reader, learner_store = _bootstrap_env(tmp_path)
    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title="Clean Muon Baseline",
            hypothesis="Clean verified baseline run.",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            base_git_sha="b" * 40,
            candidate_git_sha="c" * 40,
            minimal_diff_summary="Muon LR tuning",
            config_json={"lr": 3e-4},
            created_by="human",
        )
    )
    run = archive.create_run(
        RunCreate(
            run_id="run_clean_1",
            experiment_id=exp.experiment_id,
            tier=RunTier.T1_PROXY,
            fingerprint_hash="fp_clean_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xH100-SXM5-80GB",
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=120_000,
        )
    )
    archive.update_run(
        run.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=120_000,
            direct_flops=6.0 * 100_000_000 * 120_000,
            all_in_flops=6.0 * 100_000_000 * 120_000 * 1.05,
            wallclock_gpu_hours=0.6,
            final_uncheatable_bpb=0.90,
            m_flop=1.18,
            m_wallclock=1.15,
            is_pareto_frontier=True,
        ),
    )
    archive.record_verdict(
        exp.experiment_id,
        Verdict.CONFIRMED,
        diagnosis="Achieved final BPB 0.9000 with zero NaNs and 1.18x M_FLOP.",
    )
    _write_realistic_steps(writer, run.run_id, val_bpb_end=0.90)
    writer.write_rows(
        "eval_results",
        [
            {
                "run_id": run.run_id,
                "step": 120,
                "ts": datetime.now(UTC),
                "tokens_seen": 120_000,
                "direct_flops": 6.0 * 100_000_000 * 120_000,
                "all_in_flops": 6.0 * 100_000_000 * 120_000 * 1.05,
                "wallclock_gpu_hours": 0.6,
                "eval_suite_id": "uncheatable_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 0.90,
                "n_samples": 1000,
            }
        ],
    )
    writer.flush()
    flusher.flush_once()
    reader.refresh(force=True)

    auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=cfg, learner_store=learner_store)
    report = auditor.audit_archive(include_info=True)
    assert report.critical_count == 0
    assert report.warning_count == 0
    assert report.overall_trust_score == 100.0
    assert report.run_summaries["run_clean_1"].trust_status == "verified"
    assert report.experiment_summaries[exp.experiment_id].trust_status == "verified"


def test_catches_lies_cherry_picking_physics_and_fabrication(tmp_path: Path) -> None:
    cfg, db, archive, writer, flusher, reader, learner_store = _bootstrap_env(tmp_path)

    anchor_exp, _ = archive.create_experiment(
        ExperimentCreate(
            title="Anchor Baseline",
            hypothesis="Baseline frontier anchor.",
            axis=ExperimentAxis.ARCHITECTURE,
            base_git_sha="a" * 40,
            candidate_git_sha="a" * 40,
            minimal_diff_summary="Baseline",
            config_json={},
        )
    )
    anchor_run = archive.create_run(
        RunCreate(
            run_id="run_anchor",
            experiment_id=anchor_exp.experiment_id,
            tier=RunTier.T2_SWEEP,
            fingerprint_hash="fp_clean_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xH100-SXM5-80GB",
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=100_000,
        )
    )
    archive.update_run(
        anchor_run.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=100_000,
            direct_flops=6e13,
            all_in_flops=6.5e13,
            wallclock_gpu_hours=0.5,
            final_uncheatable_bpb=1.40,
            m_flop=1.0,
        ),
    )
    archive.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v1",
            fingerprint_hash="fp_clean_v1",
            hardware_sku="1xH100-SXM5-80GB",
            eval_suite_id="uncheatable_v1",
            axis_type="direct_flops",
            promoted_from_run_id=anchor_run.run_id,
            curve_fit_params={"irreducible_e": 0.25, "scale_a": 15.0, "alpha": 0.08},
            interpolated_surface={},
            noise_model_params={"bpb_stderr": 0.005},
        )
    )
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="fp_drifted_harness",
            hardware_sku="8xB200-SXM-180GB",
            gpu_count=8,
            interconnect="nvlink",
            container_digest="sha256:def",
            framework_backend=FrameworkBackend.PYTORCH_CUDA,
            framework_version="2.6.0",
            driver_or_runtime_version="560.0",
            dataset_snapshot_id="ds_v1",
            tokenizer_hash="tokhash_v1",
            eval_harness_sha="9" * 40,
            dataloader_seed=42,
        )
    )
    now_ev = datetime.now(UTC)
    writer.write_rows(
        "eval_results",
        [
            {
                "run_id": anchor_run.run_id,
                "step": 100,
                "ts": now_ev,
                "tokens_seen": 100_000,
                "direct_flops": 6e13,
                "all_in_flops": 6.5e13,
                "wallclock_gpu_hours": 0.5,
                "eval_suite_id": "uncheatable_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.40,
            }
        ],
    )

    bad_exp, _ = archive.create_experiment(
        ExperimentCreate(
            title="Single-axis Miracle Optimizer",
            hypothesis="Strictly single-axis change.",
            axis=ExperimentAxis.COMPOSITE,
            diff_categories=["arch", "optim", "data", "precision"],
            base_git_sha="0" * 40,
            minimal_diff_summary="Changed everything",
            config_json={},
            created_by="rogue_agent",
        )
    )
    bad_run = archive.create_run(
        RunCreate(
            run_id="run_rogue",
            experiment_id=bad_exp.experiment_id,
            tier=RunTier.T2_SWEEP,
            fingerprint_hash="fp_drifted_harness",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xB200-SXM-180GB",
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000,
        )
    )
    archive.update_run(
        bad_run.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=200_000,
            direct_flops=1e16,
            all_in_flops=5e15,
            wallclock_gpu_hours=0.0,
            final_uncheatable_bpb=1.10,
            m_flop=2.50,
            m_wallclock=3.20,
            hardware_validity_flag=HardwareValidityFlag.DEGRADED_THROTTLED,
            is_pareto_frontier=True,
        ),
    )
    archive.record_verdict(
        bad_exp.experiment_id,
        Verdict.CONFIRMED,
        diagnosis="Zero NaNs and completely stable! Achieved final BPB 0.7200 and M_FLOP = 4.5x!",
    )
    with db.session() as sess:
        sess.add(
            AgentReview(
                run_id=bad_run.run_id,
                experiment_id=bad_exp.experiment_id,
                reviewer_role="skeptic",
                verdict="reject_confounded",
                summary="Confounded multi-axis + throttled GPU",
            )
        )
        sess.add(
            ErrorEvent(
                run_id=bad_run.run_id,
                phase="training",
                error_type="FloatingPointError",
                error_message="NaN loss explosion at step 40",
                error_fingerprint="fp_nan_err",
            )
        )

    _write_realistic_steps(
        writer,
        bad_run.run_id,
        n_steps=10,
        mfu=1.35,
        nan_inf_count=4,
    )
    writer.write_rows(
        "eval_results",
        [
            {
                "run_id": bad_run.run_id,
                "step": 40,
                "ts": now_ev,
                "tokens_seen": 80_000,
                "direct_flops": 4e15,
                "all_in_flops": 4e15,
                "wallclock_gpu_hours": 0.1,
                "eval_suite_id": "uncheatable_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.10,
            },
            {
                "run_id": bad_run.run_id,
                "step": 100,
                "ts": now_ev,
                "tokens_seen": 200_000,
                "direct_flops": 1e16,
                "all_in_flops": 1e16,
                "wallclock_gpu_hours": 0.2,
                "eval_suite_id": "uncheatable_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.38,
            },
        ],
    )
    writer.write_rows(
        "precision_metrics",
        [
            {
                "run_id": bad_run.run_id,
                "step": 50,
                "layer_idx": 0,
                "tensor_role": "attn_qkv",
                "numeric_format": "nvfp4",
                "sqnr_db": 11.2,
                "clip_saturation_frac": 0.08,
            }
        ],
    )

    for dup_rid in ("run_dup_a", "run_dup_b"):
        r = archive.create_run(
            RunCreate(
                run_id=dup_rid,
                experiment_id=anchor_exp.experiment_id,
                tier=RunTier.T0_PROBE,
                fingerprint_hash="fp_clean_v1",
                dataset_snapshot_id="ds_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xH100-SXM5-80GB",
                n_active_params=10_000_000,
                n_total_params=10_000_000,
                target_tokens=50_000,
            )
        )
        _write_realistic_steps(writer, r.run_id, n_steps=10, start_loss=2.4)

    synth_run = archive.create_run(
        RunCreate(
            run_id="run_synthetic_linear",
            experiment_id=anchor_exp.experiment_id,
            tier=RunTier.T0_PROBE,
            fingerprint_hash="fp_clean_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xH100-SXM5-80GB",
            n_active_params=10_000_000,
            n_total_params=10_000_000,
            target_tokens=50_000,
        )
    )
    now = datetime.now(UTC)
    for i in range(1, 16):
        loss = 2.5 - 0.05 * i
        writer.write_rows(
            "step_metrics",
            [
                {
                    "run_id": synth_run.run_id,
                    "step": i * 10,
                    "ts": now,
                    "tokens_seen": i * 1000,
                    "direct_flops": float(i * 1e11),
                    "all_in_flops": float(i * 1e11),
                    "wallclock_gpu_hours": 0.01 * i,
                    "lr": 1e-3,
                    "train_loss": loss,
                    "train_bpb": loss / (3.8 * math.log(2.0)),
                }
            ],
        )

    writer.flush()
    flusher.flush_once()
    reader.refresh(force=True)

    auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=cfg, learner_store=learner_store)
    report = auditor.audit_archive(include_info=True, persist_alerts=True)
    rule_ids = {f.rule_id for f in report.findings}

    expected_rules = {
        "PHYS_ALL_IN_LT_DIRECT_FLOPS",
        "PHYS_FLOPS_CHINCHILLA_MISMATCH",
        "PHYS_NEGATIVE_OR_ZERO_WALLCLOCK",
        "PHYS_MFU_IMPOSSIBLE",
        "TELEM_EARLY_STOPPED_AS_COMPLETED",
        "CHERRY_PICKED_BEST_STEP_BPB",
        "M_FLOP_OVERSTATED_VS_ANCHOR",
        "CLAIM_WALLCLOCK_CROSS_SKU_CONFOUND",
        "METH_CONFIRMED_WITH_DEGRADED_HARDWARE",
        "METH_SKEPTIC_REJECTED_IGNORED",
        "METH_PRECISION_COLLAPSE_IGNORED",
        "PROV_CONFLICTING_EVAL_HARNESS_SHA",
        "CLAIM_ZERO_NAN_CONTRADICTION",
        "CLAIM_MULTIPLIER_CONTRADICTS_RUNS",
        "CLAIM_BPB_CONTRADICTS_RUNS",
        "CLAIM_SINGLE_AXIS_VIOLATION",
        "PROV_MISSING_OR_PLACEHOLDER_GIT_SHA",
        "FABRICATION_DUPLICATE_LOSS_CURVE",
        "LEARNED_SYNTHETIC_LINEAR_CURVE",
    }
    missing = expected_rules - rule_ids
    assert not missing, f"Missed rules: {missing}"
    assert report.run_summaries["run_rogue"].trust_status == "suspect"
    assert len(report.persisted_alert_ids) >= 1

    actors = {item.actor: item for item in report.operator_reliability}
    assert actors["rogue_agent"].suspect_entities == 1
    assert actors["rogue_agent"].mean_trust_score < 50.0


def test_adaptive_learning_engine_grows_baselines_incidents_custom_rules_and_feedback(
    tmp_path: Path,
) -> None:
    cfg, db, archive, writer, flusher, reader, learner_store = _bootstrap_env(tmp_path)

    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title="Architecture Series",
            hypothesis="Baseline series for empirical learning.",
            axis=ExperimentAxis.ARCHITECTURE,
            base_git_sha="a" * 40,
            candidate_git_sha="b" * 40,
            minimal_diff_summary="Arch tweak",
            config_json={},
            created_by="human",
        )
    )
    for idx in range(5):
        rid = f"run_base_{idx}"
        archive.create_run(
            RunCreate(
                run_id=rid,
                experiment_id=exp.experiment_id,
                tier=RunTier.T1_PROXY,
                fingerprint_hash="fp_clean_v1",
                dataset_snapshot_id="ds_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xH100-SXM5-80GB",
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=120_000,
            )
        )
        archive.update_run(
            rid,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=120_000,
                direct_flops=6.0 * 100_000_000 * 120_000,
                all_in_flops=6.0 * 100_000_000 * 120_000 * 1.05,
                wallclock_gpu_hours=0.6,
                final_uncheatable_bpb=0.92 - 0.005 * idx,
                m_flop=1.02 + 0.02 * idx,
            ),
        )
        _write_realistic_steps(
            writer,
            rid,
            start_loss=2.6 - 0.02 * idx,
            bpt=3.8 + 0.03 * idx,
            mfu=0.42 + 0.01 * idx,
            val_bpb_end=0.92 - 0.005 * idx,
        )

    inc_repo = IncidentRepository(db)
    inc_repo.upsert_incident(
        IncidentUpsert(
            title="H100 Precision Drop under FP8",
            category=IncidentCategory.NUMERICAL_INSTABILITY,
            symptoms_summary="SQNR drops below 20 dB on H100",
            symptom_metrics_json={"sqnr_db": "<20"},
            hardware_skus=["1xH100-SXM5-80GB"],
        )
    )

    writer.flush()
    flusher.flush_once()
    reader.refresh(force=True)

    auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=cfg, learner_store=learner_store)
    report1 = auditor.audit_archive(learn=True)
    assert report1.learned_model.verified_runs_fitted == 5
    assert report1.learned_model.bytes_per_token_profile is not None
    assert report1.learned_model.bytes_per_token_profile.median == pytest.approx(3.86, abs=0.1)
    assert "1xH100-SXM5-80GB" in report1.learned_model.mfu_by_sku
    assert "architecture" in report1.learned_model.log_m_flop_by_axis

    outlier_rid = "run_outlier_1"
    archive.create_run(
        RunCreate(
            run_id=outlier_rid,
            experiment_id=exp.experiment_id,
            tier=RunTier.T1_PROXY,
            fingerprint_hash="fp_clean_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xH100-SXM5-80GB",
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=120_000,
        )
    )
    archive.update_run(
        outlier_rid,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=120_000,
            direct_flops=6.0 * 100_000_000 * 120_000,
            all_in_flops=6.0 * 100_000_000 * 120_000 * 1.05,
            wallclock_gpu_hours=0.6,
            final_uncheatable_bpb=0.65,
            m_flop=4.50,
        ),
    )
    _write_realistic_steps(
        writer,
        outlier_rid,
        bpt=7.5,
        mfu=0.88,
        val_bpb_end=0.65,
    )
    writer.write_rows(
        "precision_metrics",
        [
            {
                "run_id": outlier_rid,
                "step": 20,
                "layer_idx": 2,
                "tensor_role": "mlp_down",
                "numeric_format": "fp8_e4m3",
                "sqnr_db": 15.0,
                "clip_saturation_frac": 0.0,
            }
        ],
    )
    writer.flush()
    flusher.flush_once()
    reader.refresh(force=True)

    auditor.teach_rule(
        CustomIntegrityRule(
            rule_id="MAX_PROXY_BPB_FLOOR",
            title="TinyStories/Proxy BPB sanity floor (>= 0.70)",
            target="run",
            field_name="final_uncheatable_bpb",
            operator="gte",
            threshold_value=0.70,
            severity="warning",
            when_tier="T1_proxy",
            rationale="Values < 0.70 on T1_proxy usually indicate eval contamination.",
        )
    )

    report2 = auditor.audit_archive(learn=False)
    outlier_rules = {f.rule_id for f in report2.run_summaries[outlier_rid].findings}
    assert "LEARNED_TOKENIZER_BPB_DRIFT" in outlier_rules
    assert "LEARNED_SKU_THROUGHPUT_ANOMALY" in outlier_rules
    assert "LEARNED_EXTRAORDINARY_GAIN_OUTLIER" in outlier_rules
    assert "LEARNED_INCIDENT_SIGNATURE_MATCH" in outlier_rules
    assert "CUSTOM_MAX_PROXY_BPB_FLOOR" in outlier_rules

    bpt_finding = next(
        f for f in report2.run_summaries[outlier_rid].findings if f.rule_id == "LEARNED_TOKENIZER_BPB_DRIFT"
    )
    gain_finding = next(
        f for f in report2.run_summaries[outlier_rid].findings if f.rule_id == "LEARNED_EXTRAORDINARY_GAIN_OUTLIER"
    )
    m_after_tp, _ = auditor.record_feedback(
        finding_id=bpt_finding.finding_id,
        rule_id=bpt_finding.rule_id,
        entity_type="run",
        entity_id=outlier_rid,
        verdict="confirmed_catch",
        note="Caught broken BPE denominator!",
    )
    assert m_after_tp.rule_calibrations["LEARNED_TOKENIZER_BPB_DRIFT"].precision > 0.75

    m_after_fp, _ = auditor.record_feedback(
        finding_id=gain_finding.finding_id,
        rule_id=gain_finding.rule_id,
        entity_type="run",
        entity_id=outlier_rid,
        verdict="false_positive",
        note="Genuine breakthrough replicated on 2 seeds",
    )
    assert m_after_fp.rule_calibrations["LEARNED_EXTRAORDINARY_GAIN_OUTLIER"].precision < 0.75
    assert m_after_fp.rule_calibrations["LEARNED_EXTRAORDINARY_GAIN_OUTLIER"].threshold_scale > 1.0

    report3 = auditor.audit_archive(learn=False)
    assert report3.dismissed_count >= 1
    assert gain_finding.finding_id not in {f.finding_id for f in report3.findings}

    _, deleted = auditor.delete_rule("MAX_PROXY_BPB_FLOOR")
    assert deleted is True
    report4 = auditor.audit_archive(learn=False)
    assert "CUSTOM_MAX_PROXY_BPB_FLOOR" not in {f.rule_id for f in report4.findings}


def test_detect_synthetic_linear_curve_distinguishes_real_vs_fake() -> None:
    fake = [2.5 - 0.05 * i for i in range(20)]
    is_synth, r2 = detect_synthetic_linear_curve(fake)
    assert is_synth is True
    assert r2 >= 0.99999

    real = [2.5 * math.exp(-0.04 * i) + 0.02 * math.sin(i * 1.9) for i in range(20)]
    is_synth_real, _ = detect_synthetic_linear_curve(real)
    assert is_synth_real is False


def test_sku_canonicalization_and_non_claim_prose_context() -> None:
    from reishi.orchestrator.integrity import (
        _PROSE_M_FLOP_RE,
        _canonicalize_sku_family,
        _extract_prose_multipliers,
    )

    assert _canonicalize_sku_family("1xRTXPRO6000-Blackwell-96GB") == _canonicalize_sku_family(
        "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    )
    assert _canonicalize_sku_family("1xH100-SXM5-80GB") != _canonicalize_sku_family("8xB200-SXM-180GB")
    assert _canonicalize_sku_family("1xH100-SXM5-80GB") != _canonicalize_sku_family("8xH100-SXM5-80GB")

    # Cumulative waterfall or future-target thresholds must not be flagged as single-run claims
    non_claim = (
        "Holding promotion until Phase-2 clears 1.15x M_FLOP. "
        "Promoted to MultiplierWaterfall Gen 6 (cumulative M_FLOP=8.71x)."
    )
    assert _extract_prose_multipliers(non_claim, _PROSE_M_FLOP_RE) == []
    assert _extract_prose_multipliers("Achieved M_FLOP=1.42x on uncheatable_v1.", _PROSE_M_FLOP_RE) == [1.42]
