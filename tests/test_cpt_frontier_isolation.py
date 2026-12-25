"""Tests for continued-pretraining (CPT) lineage detection, frontier isolation, and integrity rules."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import sqlalchemy as sa
from fastapi.testclient import TestClient

from reishi.api.app import create_app
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    FrameworkBackend,
    RunStatus,
    RunTier,
)
from reishi.mcp.charts import render_frontier_chart
from reishi.mcp.tools import ReishiMcpService
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.lineage import assess_run_lineage, normalize_base_checkpoint_id
from reishi.storage.models import Experiment, Run
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _make_cfg(tmp_path: Path) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "cpt-test", "autonomous_mode": True},
            "metadata_db": {
                "local_url": f"sqlite:///{(tmp_path / 'data' / 'archive.db').as_posix()}"
            },
            "analytics_db": {"local_parquet_root": (tmp_path / "data" / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "data" / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "data" / "spool").as_posix()},
            "mcp": {"trace_dir": (tmp_path / "data" / "mcp_traces").as_posix()},
        }
    )


def _seed_cpt_scenario(tmp_path: Path) -> tuple[ReishiConfig, DatabaseManager, DuckDBTelemetryReader]:
    cfg = _make_cfg(tmp_path)
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    archive = ArchiveRepository(db)

    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="ds_v1",
            name="pretrain_v1",
            tokenizer_id="bpe_64k",
            tokenizer_hash="tok64k",
            total_tokens=1_000_000_000,
            mixture_spec={"stem": 1.0},
        )
    )
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="fp_v1",
            hardware_sku="1xRTXPRO6000-Blackwell-96GB",
            gpu_count=1,
            interconnect="pcie",
            container_digest="sha256:test",
            framework_backend=FrameworkBackend.PYTORCH_CUDA,
            framework_version="2.6.0",
            driver_or_runtime_version="570.0",
            dataset_snapshot_id="ds_v1",
            tokenizer_hash="tok64k",
            eval_harness_sha="1" * 40,
            dataloader_seed=42,
        )
    )
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="osai_stem_4dom_v1",
            suite_kind="uncheatable",
            manifest_sha256="2" * 64,
        )
    )

    # 1. Cold-start from-scratch champion
    exp_cold, _ = archive.create_experiment(
        ExperimentCreate(
            title="Cold-start C5 Architecture",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Clean from-scratch run.",
            base_git_sha="a" * 40,
            minimal_diff_summary="C5 trunk",
            config_json={"from_scratch": True},
        )
    )
    r_cold = archive.create_run(
        RunCreate(
            run_id="exp13-c5-coldstart",
            experiment_id=exp_cold.experiment_id,
            tier=RunTier.T3_VALIDATION,
            fingerprint_hash="fp_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTXPRO6000-Blackwell-96GB",
            n_active_params=60_000_000,
            n_total_params=90_000_000,
            target_tokens=50_000_000,
        )
    )
    archive.update_run(
        r_cold.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=50_000_000,
            direct_flops=7.0e16,
            all_in_flops=7.0e16,
            wallclock_gpu_hours=0.12,
            final_uncheatable_bpb=1.0696,
            is_pareto_frontier=True,
        ),
    )

    # 2. Unaccounted 90s CPT run (like cpt90s-arm3-fullstack) polluting Pareto at tiny stage FLOPs
    exp_cpt, _ = archive.create_experiment(
        ExperimentCreate(
            title="Seed-v0 90s CPT",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="90s continued pretraining from seed-v0-rl.",
            base_git_sha="b" * 40,
            minimal_diff_summary="90s CPT bakeoff",
            config_json={"init_ckpt": "seed-v0-rl"},
        )
    )
    r_cpt_bad = archive.create_run(
        RunCreate(
            run_id="cpt90s-arm3-fullstack",
            experiment_id=exp_cpt.experiment_id,
            tier=RunTier.T2_SWEEP,
            fingerprint_hash="fp_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTXPRO6000-Blackwell-96GB",
            n_active_params=45_100_000,
            n_total_params=75_000_000,
            target_tokens=57_670_000,
        )
    )
    archive.update_run(
        r_cpt_bad.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=57_670_000,
            direct_flops=7.38e15,
            all_in_flops=7.38e15,  # Missing upstream seed-v0-rl FLOPs!
            wallclock_gpu_hours=0.025,
            final_uncheatable_bpb=0.9418,
            is_pareto_frontier=True,
        ),
    )

    # 3. Accounted multi-stage CPT run (parent compute properly included in all_in_flops)
    exp_stage2, _ = archive.create_experiment(
        ExperimentCreate(
            title="Stage-2 CPT with Cumulative FLOPs",
            axis=ExperimentAxis.CORPUS,
            hypothesis="Continue from cold-start checkpoint with full cumulative FLOPs accounting.",
            base_git_sha="c" * 40,
            minimal_diff_summary="Stage-2 CPT",
            config_json={"init_ckpt": "exp13-c5-coldstart"},
        )
    )
    r_cpt_good = archive.create_run(
        RunCreate(
            run_id="exp0008-stage2-cpt",
            experiment_id=exp_stage2.experiment_id,
            tier=RunTier.T3_VALIDATION,
            fingerprint_hash="fp_v1",
            dataset_snapshot_id="ds_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTXPRO6000-Blackwell-96GB",
            parent_checkpoint_run_id=r_cold.run_id,
            n_active_params=60_000_000,
            n_total_params=90_000_000,
            target_tokens=50_000_000,
        )
    )
    archive.update_run(
        r_cpt_good.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=50_000_000,
            direct_flops=4.4e16,
            all_in_flops=1.14e17,  # 7.0e16 parent + 4.4e16 stage = 1.14e17
            wallclock_gpu_hours=0.20,
            final_uncheatable_bpb=1.0337,
            is_pareto_frontier=True,
        ),
    )

    # Write matching Parquet eval_results for v_frontier_bpb_vs_flops
    spool = tmp_path / "data" / "spool"
    parquet_root = tmp_path / "data" / "parquet"
    writer = ParquetTelemetryWriter(spool)
    now = datetime.now(UTC)
    writer.write_rows(
        "eval_results",
        [
            {
                "run_id": r_cold.run_id,
                "step": 800,
                "ts": now,
                "tokens_seen": 50_000_000,
                "direct_flops": 7.0e16,
                "all_in_flops": 7.0e16,
                "wallclock_gpu_hours": 0.12,
                "schedule_phase": "decayed",
                "eval_suite_id": "osai_stem_4dom_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.0696,
            },
            {
                "run_id": r_cpt_bad.run_id,
                "step": 879,
                "ts": now,
                "tokens_seen": 57_670_000,
                "direct_flops": 7.38e15,
                "all_in_flops": 7.38e15,
                "wallclock_gpu_hours": 0.025,
                "schedule_phase": "decayed",
                "eval_suite_id": "osai_stem_4dom_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 0.9418,
            },
            {
                "run_id": r_cpt_good.run_id,
                "step": 900,
                "ts": now,
                "tokens_seen": 50_000_000,
                "direct_flops": 4.4e16,
                "all_in_flops": 1.14e17,
                "wallclock_gpu_hours": 0.20,
                "schedule_phase": "decayed",
                "eval_suite_id": "osai_stem_4dom_v1",
                "domain": "overall",
                "metric_name": "bpb",
                "value": 1.0337,
            },
        ],
    )
    writer.flush()
    TelemetrySpoolFlusher(spool, parquet_root).flush_once()
    reader = DuckDBTelemetryReader(parquet_root)
    return cfg, db, reader


def test_cpt_lineage_integrity_rules_and_frontier_isolation(tmp_path: Path) -> None:
    cfg, db, reader = _seed_cpt_scenario(tmp_path)
    try:
        # 1. Verify Layer 1 lineage classification
        with db.session() as sess:
            run_objs = {r.run_id: r for r in sess.execute(sa.select(Run)).scalars()}
            exp_objs = {e.experiment_id: e for e in sess.execute(sa.select(Experiment)).scalars()}

        cold_lin = assess_run_lineage(
            run_objs["exp13-c5-coldstart"],
            exp_objs[run_objs["exp13-c5-coldstart"].experiment_id],
            run_objs,
        )
        bad_lin = assess_run_lineage(
            run_objs["cpt90s-arm3-fullstack"],
            exp_objs[run_objs["cpt90s-arm3-fullstack"].experiment_id],
            run_objs,
        )
        good_lin = assess_run_lineage(
            run_objs["exp0008-stage2-cpt"],
            exp_objs[run_objs["exp0008-stage2-cpt"].experiment_id],
            run_objs,
        )

        assert cold_lin.origin == "from_scratch"
        assert bad_lin.origin == "continued_pretrain_unaccounted"
        assert bad_lin.eligible_for_cumulative_frontier is False
        assert good_lin.origin == "continued_pretrain_accounted"
        assert good_lin.effective_cumulative_flops == 1.14e17

        # 2. Verify IntegrityAuditor catches CPT_MISSING_UPSTREAM_FLOPS & CPT_PARETO_CONTAMINATION
        #    and does NOT falsely flag exp13-c5-coldstart as dominated by cpt90s-arm3-fullstack
        auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=cfg, base_dir=tmp_path)
        rep = auditor.audit_archive(include_info=False, persist_alerts=False, learn=False)
        bad_rule_ids = {f.rule_id for f in rep.run_summaries["cpt90s-arm3-fullstack"].findings}
        cold_rule_ids = {f.rule_id for f in rep.run_summaries["exp13-c5-coldstart"].findings}
        assert "CPT_MISSING_UPSTREAM_FLOPS" in bad_rule_ids
        assert "CPT_PARETO_CONTAMINATION" in bad_rule_ids
        assert "METH_PARETO_FLAG_DOMINATED" not in cold_rule_ids
        auditor.close()

        # 3. Verify MCP get_frontier_state excludes unaccounted CPT from pareto_runs
        with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
            fstate = svc.get_frontier_state()
            pareto_ids = [r["run_id"] for r in fstate["pareto_runs"]]
            assert "cpt90s-arm3-fullstack" not in pareto_ids
            assert "cpt90s-arm3-fullstack" in fstate["excluded_unaccounted_cpt_runs"]
            assert "exp13-c5-coldstart" in pareto_ids
            assert "exp0008-stage2-cpt" in pareto_ids

        # 4. Verify MCP chart excludes unaccounted CPT by default and plots accounted CPT at cumulative FLOPs
        chart = render_frontier_chart(
            view="bpb_vs_flops",
            telemetry=reader,
            read_db=db,
            x_axis="direct_flops",
            eval_suite_id="osai_stem_4dom_v1",
        )
        assert chart.empty is False
        assert all("cpt90s-arm3-fullstack" not in str(s) for s in chart.series)

        # 5. Verify FastAPI /api/views/frontier policies
        app = create_app(cfg, base_dir=tmp_path, enable_response_cache=False)
        with TestClient(app) as client:
            # Default: accounted_only
            r_def = client.get("/api/views/frontier?x_axis=direct_flops")
            assert r_def.status_code == 200
            body_def = r_def.json()
            ids_def = {s["run_id"]: s for s in body_def["internal_series"]}
            assert "cpt90s-arm3-fullstack" not in ids_def
            assert "cpt90s-arm3-fullstack" in body_def["excluded_unaccounted_cpt_runs"]
            assert "exp13-c5-coldstart" in ids_def
            assert "exp0008-stage2-cpt" in ids_def
            # Accounted CPT run is plotted at cumulative 1.14e17 (NOT stage-only 4.4e16!)
            assert ids_def["exp0008-stage2-cpt"]["points"][0]["x"] == 1.14e17
            assert ids_def["exp0008-stage2-cpt"]["is_continued_pretrain"] is True
            assert ids_def["exp13-c5-coldstart"]["points"][0]["x"] == 7.0e16

            # Policy: from_scratch_only
            r_fs = client.get("/api/views/frontier?x_axis=direct_flops&cpt_policy=from_scratch_only")
            assert r_fs.status_code == 200
            ids_fs = [s["run_id"] for s in r_fs.json()["internal_series"]]
            assert ids_fs == ["exp13-c5-coldstart"]

            # Policy: all (shows cpt90s if requested, but never marks it is_pareto_frontier=True)
            r_all = client.get("/api/views/frontier?x_axis=direct_flops&cpt_policy=all")
            assert r_all.status_code == 200
            ids_all = {s["run_id"]: s for s in r_all.json()["internal_series"]}
            assert "cpt90s-arm3-fullstack" in ids_all
            assert ids_all["cpt90s-arm3-fullstack"]["is_pareto_frontier"] is False
            assert ids_all["cpt90s-arm3-fullstack"]["training_origin"] == "continued_pretrain_unaccounted"

            # Policy: cpt_only (shows ONLY continued-pretrain checkpoints; stage FLOPs on direct_flops,
            # cumulative FLOPs on all_in_flops; hides from-scratch runs, anchor, and external models)
            assert body_def["cpt_run_count"] == 2
            assert body_def["from_scratch_run_count"] == 1

            r_cpt_stage = client.get("/api/views/frontier?x_axis=direct_flops&cpt_policy=cpt_only")
            assert r_cpt_stage.status_code == 200
            body_cpt_stage = r_cpt_stage.json()
            ids_cpt_stage = {s["run_id"]: s for s in body_cpt_stage["internal_series"]}
            assert set(ids_cpt_stage.keys()) == {"cpt90s-arm3-fullstack", "exp0008-stage2-cpt"}
            assert "exp13-c5-coldstart" not in ids_cpt_stage
            assert body_cpt_stage["active_anchor"] is None
            assert body_cpt_stage["external_models"] == []
            assert body_cpt_stage["excluded_unaccounted_cpt_runs"] == []
            # On direct_flops in cpt_only mode, accounted CPT plots at stage FLOPs (4.4e16)
            assert ids_cpt_stage["exp0008-stage2-cpt"]["points"][0]["x"] == 4.4e16

            r_cpt_cum = client.get("/api/views/frontier?x_axis=all_in_flops&cpt_policy=cpt_only")
            assert r_cpt_cum.status_code == 200
            ids_cpt_cum = {s["run_id"]: s for s in r_cpt_cum.json()["internal_series"]}
            assert set(ids_cpt_cum.keys()) == {"cpt90s-arm3-fullstack", "exp0008-stage2-cpt"}
            # On all_in_flops in cpt_only mode, accounted CPT plots at full cumulative FLOPs (1.14e17)
            assert ids_cpt_cum["exp0008-stage2-cpt"]["points"][0]["x"] == 1.14e17

        # 6. Verify MCP chart renderer also supports cpt_policy='cpt_only'
        cpt_chart = render_frontier_chart(
            view="bpb_vs_flops",
            telemetry=reader,
            read_db=db,
            x_axis="direct_flops",
            eval_suite_id="osai_stem_4dom_v1",
            cpt_policy="cpt_only",
        )
        assert cpt_chart.empty is False
        chart_series_names = {str(s.get("name")) for s in cpt_chart.series}
        assert "cpt90s-arm3-fullstack" in chart_series_names
        assert "exp0008-stage2-cpt" in chart_series_names
        assert "exp13-c5-coldstart" not in chart_series_names
    finally:
        reader.close()
        db.dispose()


def test_base_checkpoint_isolation_auto_suite_and_step0_baseline(tmp_path: Path) -> None:
    """Verify isolating Frontier by base_checkpoint across eval suites (e.g. pruned Inkling Wave-2 CPT)."""
    assert (
        normalize_base_checkpoint_id(
            "OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1"
        )
        == "inkling2-3.6b-osai-graft-v1"
    )
    assert (
        normalize_base_checkpoint_id("OSAILABS/Inkling-2-3.6B-Base@dd755c7c30649563")
        == "Inkling-2-3.6B-Base"
    )
    assert (
        normalize_base_checkpoint_id("/content/osai_cpt/runs/frontier-a2-r0-fp8-pm5ep/ckpt_latest")
        == "frontier-a2-r0-fp8-pm5ep"
    )

    cfg, db, reader = _seed_cpt_scenario(tmp_path)
    try:
        archive = ArchiveRepository(db)
        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="osai_wave2_4dom_holdout_v1",
                suite_kind="uncheatable",
                manifest_sha256="9" * 64,
            )
        )

        # Seed a pruned Inkling CPT baseline run evaluated on a DIFFERENT suite (`osai_wave2_4dom_holdout_v1`)
        exp_ink1, _ = archive.create_experiment(
            ExperimentCreate(
                title="Inkling-2 3.76B Wave-2 Baseline CPT",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Establish Wave-2 CPT baseline on pruned Inkling-2.",
                base_git_sha="d" * 40,
                minimal_diff_summary="Wave-2 AdamW baseline",
                config_json={
                    "base_checkpoint": "OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1",
                },
            )
        )
        r_ink1 = archive.create_run(
            RunCreate(
                run_id="exp54-inkling2-wave2-baseline",
                experiment_id=exp_ink1.experiment_id,
                tier=RunTier.MIDTRAIN_ANNEAL,
                fingerprint_hash="fp_v1",
                dataset_snapshot_id="ds_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTXPRO6000-Blackwell-96GB",
                n_active_params=3_768_577_181,
                n_total_params=3_768_577_181,
                target_tokens=10_000_000,
            )
        )
        archive.update_run(
            r_ink1.run_id,
            RunSummaryUpdate(
                status=RunStatus.COMPLETED,
                realized_tokens=10_000_000,
                direct_flops=1.84e17,
                all_in_flops=1.0000184e22,
                wallclock_gpu_hours=0.53,
                final_uncheatable_bpb=0.5131,
            ),
        )

        # Seed a queued sibling run using `base_ckpt` key (verifies `_INIT_CKPT_KEYS` + active_or_queued_count)
        exp_ink2, _ = archive.create_experiment(
            ExperimentCreate(
                title="Inkling-2 3.76B NorMuon + CWD + SWA",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="NorMuon beats AdamW baseline on pruned Inkling-2.",
                base_git_sha="e" * 40,
                minimal_diff_summary="NorMuon + CWD",
                config_json={
                    "base_ckpt": "OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1",
                },
            )
        )
        archive.create_run(
            RunCreate(
                run_id="exp55-inkling2-wave2-normuon",
                experiment_id=exp_ink2.experiment_id,
                tier=RunTier.MIDTRAIN_ANNEAL,
                fingerprint_hash="fp_v1",
                dataset_snapshot_id="ds_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTXPRO6000-Blackwell-96GB",
                n_active_params=3_768_577_181,
                n_total_params=3_768_577_181,
                target_tokens=10_000_000,
                status=RunStatus.QUEUED,
            )
        )

        # Write step=0 + intermediate + final eval_results for exp54 on osai_wave2_4dom_holdout_v1
        spool = tmp_path / "data" / "spool"
        parquet_root = tmp_path / "data" / "parquet"
        now = datetime.now(UTC)
        writer = ParquetTelemetryWriter(spool)
        for st, df, af, wh, tok, bpb in (
            (0, 0.0, 1.0e22, 0.0, 0, 0.5496),
            (100, 6.0e16, 1.000006e22, 0.17, 3_280_000, 0.5376),
            (305, 1.84e17, 1.0000184e22, 0.53, 10_000_000, 0.5131),
        ):
            writer.write_row(
                "eval_results",
                {
                    "run_id": r_ink1.run_id,
                    "step": st,
                    "ts": now,
                    "tokens_seen": tok,
                    "direct_flops": df,
                    "all_in_flops": af,
                    "wallclock_gpu_hours": wh,
                    "schedule_phase": "decayed",
                    "is_wsd_cooldown": False,
                    "eval_suite_id": "osai_wave2_4dom_holdout_v1",
                    "domain": "overall",
                    "metric_name": "bpb",
                    "context_mode": "file",
                    "value": bpb,
                },
            )
        writer.flush()
        TelemetrySpoolFlusher(spool, parquet_root).flush_once()
        reader.refresh(force=True)

        app = create_app(cfg, base_dir=tmp_path, enable_response_cache=False)
        with TestClient(app) as client:
            # Default request (osai_stem_4dom_v1) MUST still surface inkling2-3.6b-osai-graft-v1 in available_base_checkpoints!
            r_def = client.get("/api/views/frontier?x_axis=direct_flops")
            assert r_def.status_code == 200
            ckpts = {c["checkpoint_id"]: c for c in r_def.json()["available_base_checkpoints"]}
            assert "inkling2-3.6b-osai-graft-v1" in ckpts
            ink_meta = ckpts["inkling2-3.6b-osai-graft-v1"]
            assert ink_meta["run_count"] == 1
            assert ink_meta["active_or_queued_count"] == 1
            assert ink_meta["eval_suites"] == ["osai_wave2_4dom_holdout_v1"]

            # Selecting base_checkpoint auto-switches eval_suite_id -> osai_wave2_4dom_holdout_v1,
            # isolates ONLY the Inkling run, plots Stage FLOPs (6e16 -> 1.84e17), and preserves step-0 baseline!
            r_iso = client.get(
                "/api/views/frontier?x_axis=direct_flops&base_checkpoint=inkling2-3.6b-osai-graft-v1"
            )
            assert r_iso.status_code == 200
            body_iso = r_iso.json()
            assert body_iso["eval_suite_id"] == "osai_wave2_4dom_holdout_v1"
            assert body_iso["base_checkpoint"] == "inkling2-3.6b-osai-graft-v1"
            assert body_iso["cpt_policy"] == "cpt_only"
            assert body_iso["active_anchor"] is None
            assert body_iso["external_models"] == []
            assert len(body_iso["internal_series"]) == 1
            s = body_iso["internal_series"][0]
            assert s["run_id"] == "exp54-inkling2-wave2-baseline"
            assert s["base_checkpoint_id"] == "inkling2-3.6b-osai-graft-v1"
            assert s["baseline_step0_bpb"] == 0.5496
            pos_xs = [p["x"] for p in s["points"] if p["step"] > 0]
            assert pos_xs == [6.0e16, 1.84e17]

        # Verify MCP chart renderer supports base_checkpoint isolation
        iso_chart = render_frontier_chart(
            view="bpb_vs_flops",
            telemetry=reader,
            read_db=db,
            x_axis="direct_flops",
            eval_suite_id="osai_wave2_4dom_holdout_v1",
            base_checkpoint="inkling2-3.6b-osai-graft-v1",
        )
        assert iso_chart.empty is False
        assert {str(item.get("name")) for item in iso_chart.series} == {
            "exp54-inkling2-wave2-baseline"
        }
    finally:
        reader.close()
        db.dispose()
