"""End-to-end tests for ReiShI closed-loop recursion, Zone-B self-evolution, MCP & REST API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from reishi.api.app import create_app
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    FrameworkBackend,
    HardwareValidityFlag,
    RunStatus,
    RunTier,
    Verdict,
)
from reishi.corpus.dataset_export import DatasetExportOptions, RsiDatasetExporter
from reishi.mcp.tools import ReishiMcpService
from reishi.orchestrator.harness_evolution import HarnessEvolutionService
from reishi.orchestrator.recursion import (
    RecursionCycleOptions,
    RecursiveFeedbackEngine,
    derive_dynamic_literature_queries,
    detect_cpt_checkpoint_gains,
    score_ideas_with_active_harness,
)
from reishi.orchestrator.recursion_guards import (
    evaluate_promotion_quorum,
    verify_markdown_citations,
)
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    IdeaCreate,
    RunCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import ChangeManifest, GateExpectation
from reishi.storage.incident_repo import IncidentRepository, IncidentResolution, IncidentUpsert
from reishi.storage.models import Experiment, IdeaInbox, Run
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _make_cfg(tmp_path: Path) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "osailabs"},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'reishi.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
            "runner": {"worktree_root": (tmp_path / "worktrees").as_posix()},
        }
    )


def _seed_rich_archive(cfg: ReishiConfig, tmp_path: Path) -> tuple[DatabaseManager, DuckDBTelemetryReader]:
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    archive = ArchiveRepository(db)
    incidents = IncidentRepository(db)
    now = datetime.now(UTC)
    snap = archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="ds-test-v1",
            name="test-corpus",
            tokenizer_id="tiktoken-test",
            tokenizer_hash="e" * 64,
            total_tokens=1_000_000_000,
            mixture_spec={"web": 0.5, "code": 0.5},
        )
    )
    fp = archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="f" * 64,
            hardware_sku="1xA100-80GB",
            gpu_count=1,
            interconnect="pcie",
            container_digest="sha256:test",
            framework_backend=FrameworkBackend.PYTORCH_CUDA,
            framework_version="2.6.0",
            driver_or_runtime_version="570.0",
            dataset_snapshot_id=snap.snapshot_id,
            tokenizer_hash="e" * 64,
            eval_harness_sha="1" * 40,
            dataloader_seed=42,
        )
    )
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="osai_wave2_4dom_holdout_v1",
            suite_kind="uncheatable",
            manifest_sha256="2" * 64,
        )
    )

    # 1. Seed 8 historical scored experiments where low risk + high headroom strongly predicts high M_FLOP
    #    (while predicted_gain is noisy/inverted on several items), giving real >1 SE room over h0.
    historical_specs = [
        ("Clean kernel fusion winner", ExperimentAxis.KERNELS, Verdict.CONFIRMED, False, 1.45, 0.95),
        ("Clean muon schedule winner", ExperimentAxis.OPTIMIZER_SCHEDULE, Verdict.CONFIRMED, False, 1.38, 0.98),
        ("Clean GQA architecture win", ExperimentAxis.ARCHITECTURE, Verdict.CONFIRMED, False, 1.32, 1.00),
        ("Clean corpus mixture win", ExperimentAxis.CORPUS, Verdict.CONFIRMED, False, 1.24, 1.02),
        ("Confounded noisy fp8 run", ExperimentAxis.PRECISION_STABILITY, Verdict.REFUTED, True, 0.72, 1.40),
        ("Confounded lr explosion", ExperimentAxis.OPTIMIZER_SCHEDULE, Verdict.REFUTED, True, 0.68, 1.50),
        ("Confounded stale ckpt run", ExperimentAxis.ARCHITECTURE, Verdict.REFUTED, True, 0.75, 1.35),
        ("Confounded bad packing run", ExperimentAxis.CORPUS, Verdict.REFUTED, True, 0.70, 1.45),
    ]
    created_exp_ids: list[str] = []
    for idx, (title, axis, verdict, confounded, obs_m, claimed_pred) in enumerate(historical_specs, start=1):
        exp, _ = archive.create_experiment(
            ExperimentCreate(
                title=title,
                axis=axis,
                hypothesis=f"Test {title} on matched compute budget.",
                minimal_diff_summary=f"Apply {title.lower()} diff.",
                base_git_sha="a" * 40,
                config_json={"lr": 3e-4, "seed": idx},
                quantitative_prediction={"m_flop": claimed_pred},
            )
        )
        created_exp_ids.append(exp.experiment_id)
        run = archive.create_run(
            RunCreate(
                run_id=f"hist-run-{idx}",
                experiment_id=exp.experiment_id,
                fingerprint_hash=fp.fingerprint_hash,
                dataset_snapshot_id=snap.snapshot_id,
                runner_adapter="bare_metal_torchrun",
                tier=RunTier.T1_PROXY,
                hardware_sku="1xA100-80GB",
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=50_000_000,
            )
        )
        with db.session() as sess:
            db_exp = sess.get(Experiment, exp.experiment_id)
            db_run = sess.get(Run, run.run_id)
            assert db_exp is not None and db_run is not None
            db_exp.verdict = verdict.value
            db_exp.is_confounded = confounded
            db_exp.diagnosis = f"{'Confirmed gain' if verdict == Verdict.CONFIRMED else 'Refuted instability'} for {title}."
            db_run.status = RunStatus.COMPLETED.value if not confounded else RunStatus.FAILED.value
            db_run.m_flop = obs_m
            db_run.direct_flops = 1.0e16
            db_run.all_in_flops = 1.0e16
            db_run.wallclock_gpu_hours = 0.5
            db_run.final_uncheatable_bpb = 0.90 if obs_m > 1.0 else 1.25
            db_run.hardware_validity_flag = HardwareValidityFlag.CLEAN.value
            db_run.started_at = now
            db_run.ended_at = now

    # Link 2 accepted ideas to finished experiments to exercise Idea-Outcome & source hit-rate loop
    idea_win = archive.enqueue_idea(
        IdeaCreate(
            title="Spawned kernel fusion idea",
            description="Proposed kernel fusion from headroom attribution.",
            axis=ExperimentAxis.KERNELS,
            source="headroom_engine",
            priority=80,
        )
    )
    archive.update_idea_status(
        idea_win.idea_id, "accepted", spawned_experiment_id=created_exp_ids[0]
    )
    idea_loss = archive.enqueue_idea(
        IdeaCreate(
            title="Spawned aggressive fp8 idea",
            description="Proposed FP8 recipe from external literature.",
            axis=ExperimentAxis.PRECISION_STABILITY,
            source="external_literature",
            priority=75,
        )
    )
    archive.update_idea_status(
        idea_loss.idea_id, "accepted", spawned_experiment_id=created_exp_ids[4]
    )

    # 2. Seed two CPT siblings on canonical checkpoint `inkling2-3.6b-osai-graft-v1`
    #    where candidate hits baseline's final BPB (0.515) in half the Stage FLOPs (2.00x!)
    ckpt_ref = "OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1"
    exp_base, _ = archive.create_experiment(
        ExperimentCreate(
            title="Wave2 Inkling-2 baseline fast CPT",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Baseline AdamW CPT on grafted pruned Inkling-2.",
            minimal_diff_summary="10M token AdamW CPT",
            base_git_sha="b" * 40,
            config_json={"base_checkpoint": ckpt_ref, "optimizer": "adamw"},
        )
    )
    archive.create_run(
        RunCreate(
            run_id="exp54-inkling2-fast-10m",
            experiment_id=exp_base.experiment_id,
            fingerprint_hash=fp.fingerprint_hash,
            dataset_snapshot_id=snap.snapshot_id,
            runner_adapter="bare_metal_torchrun",
            tier=RunTier.T2_SWEEP,
            hardware_sku="1xA100-80GB",
            n_active_params=3_760_000_000,
            n_total_params=3_760_000_000,
            target_tokens=10_000_000,
        )
    )
    exp_win, _ = archive.create_experiment(
        ExperimentCreate(
            title="Wave2 Inkling-2 NorMuon CWD SWA CPT",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="NorMuon + CWD + SWA accelerates pruned checkpoint recovery.",
            minimal_diff_summary="NorMuon + CWD + SWA 10M CPT",
            base_git_sha="c" * 40,
            config_json={"base_ckpt": ckpt_ref, "optimizer": "normuon"},
        )
    )
    archive.create_run(
        RunCreate(
            run_id="exp55-inkling2-normuon-cwd-swa-10m",
            experiment_id=exp_win.experiment_id,
            fingerprint_hash=fp.fingerprint_hash,
            dataset_snapshot_id=snap.snapshot_id,
            runner_adapter="bare_metal_torchrun",
            tier=RunTier.T2_SWEEP,
            hardware_sku="1xA100-80GB",
            n_active_params=3_760_000_000,
            n_total_params=3_760_000_000,
            target_tokens=10_000_000,
        )
    )
    with db.session() as sess:
        for rid, bpb, secs in (
            ("exp54-inkling2-fast-10m", 0.515, 0),
            ("exp55-inkling2-normuon-cwd-swa-10m", 0.5105, 60),
        ):
            r = sess.get(Run, rid)
            assert r is not None
            r.status = RunStatus.COMPLETED.value
            r.direct_flops = 1.8e17
            r.all_in_flops = 1.000018e22
            r.wallclock_gpu_hours = 0.52
            r.final_uncheatable_bpb = bpb
            r.hardware_validity_flag = HardwareValidityFlag.CLEAN.value
            r.started_at = datetime(2026, 12, 24, 18, secs // 60, 0, tzinfo=UTC)
            r.ended_at = datetime(2026, 12, 24, 19, secs // 60, 0, tzinfo=UTC)

    spool = tmp_path / "spool"
    parquet_root = tmp_path / "parquet"
    writer = ParquetTelemetryWriter(spool)
    eval_rows = [
        # Step 0 base checkpoint loss
        ("exp54-inkling2-fast-10m", 0, 0.0, 1.0e22, 0.5496),
        ("exp54-inkling2-fast-10m", 100, 6.0e16, 1.000006e22, 0.535),
        ("exp54-inkling2-fast-10m", 300, 1.8e17, 1.000018e22, 0.515),
        ("exp55-inkling2-normuon-cwd-swa-10m", 0, 0.0, 1.0e22, 0.5496),
        ("exp55-inkling2-normuon-cwd-swa-10m", 75, 4.5e16, 1.0000045e22, 0.530),
        ("exp55-inkling2-normuon-cwd-swa-10m", 150, 9.0e16, 1.000009e22, 0.515),
        ("exp55-inkling2-normuon-cwd-swa-10m", 300, 1.8e17, 1.000018e22, 0.5105),
    ]
    writer.write_rows(
        "step_metrics",
        [
            {
                "run_id": rid,
                "step": step,
                "ts": now,
                "tokens_seen": step * 32_768,
                "direct_flops": d_flops,
                "all_in_flops": a_flops,
                "wallclock_gpu_hours": 0.0017 * step,
                "train_loss": bpb * 2.5,
                "val_bpb_overall": bpb,
            }
            for rid, step, d_flops, a_flops, bpb in eval_rows
        ],
    )
    writer.write_rows(
        "eval_results",
        [
            {
                "run_id": rid,
                "step": step,
                "ts": now,
                "tokens_seen": step * 32_768,
                "direct_flops": d_flops,
                "all_in_flops": a_flops,
                "wallclock_gpu_hours": 0.0017 * step,
                "eval_suite_id": "osai_wave2_4dom_holdout_v1",
                "domain": "overall",
                "context_mode": "single_doc",
                "eval_context_len": 4096,
                "schedule_phase": "decayed",
                "is_wsd_cooldown": False,
                "metric_name": "bpb",
                "value": bpb,
                "nll_sum": bpb * 0.693147 * 10000.0,
                "byte_count": 10000,
                "token_count": 2500,
                "n_samples": 100,
            }
            for rid, step, d_flops, a_flops, bpb in eval_rows
        ],
    )
    writer.flush()
    TelemetrySpoolFlusher(spool, parquet_root).flush_once()

    # 3. Seed one open incident + one resolved incident with a minable numeric Run threshold
    incidents.upsert_incident(
        IncidentUpsert(
            title="FP8 grad overflow under aggressive NorMuon LR",
            category="numerical_instability",
            severity="high",
            symptoms_summary="NaN loss spike observed on FP8 attention blocks above lr=8e-4.",
        )
    )
    resolved_inc = incidents.upsert_incident(
        IncidentUpsert(
            title="Runaway wallclock stall beyond 12 GPU-hours",
            category="distributed_nccl",
            severity="medium",
            symptoms_summary="Dataloader worker hung past 12 GPU-hours without progress.",
            symptom_metrics_json={"wallclock_gpu_hours": {"gt": 12.0}},
        )
    )
    incidents.resolve_incident(
        resolved_inc.incident_id,
        IncidentResolution(
            root_cause="Unbounded prefetch queue deadlock.",
            resolution_summary="Capped prefetch depth and enabled heartbeat reaper.",
            prevention_guard="Flag any run exceeding 12 GPU-hours wallclock.",
        ),
    )

    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    reader.refresh(force=True)
    return db, reader


def test_closed_loop_recursion_evolves_harness_closes_runs_and_exports_rsi(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    db, reader = _seed_rich_archive(cfg, tmp_path)
    try:
        # Verify CPT Stage-FLOPs gain detection (~2.00x)
        gains = detect_cpt_checkpoint_gains(db, reader)
        assert len(gains) == 1
        assert gains[0].base_checkpoint_id == "inkling2-3.6b-osai-graft-v1"
        assert gains[0].winning_run_id == "exp55-inkling2-normuon-cwd-swa-10m"
        assert gains[0].baseline_run_id == "exp54-inkling2-fast-10m"
        assert abs(gains[0].stage_m_flop - 2.0) < 0.05
        assert gains[0].step0_bpb == 0.5496
        assert gains[0].delta_from_step0_bpb is not None and gains[0].delta_from_step0_bpb < -0.03

        # Adaptive literature queries should pick up active CPT keywords (normuon/swa/cwd)
        queries = derive_dynamic_literature_queries(db, reader)
        assert queries
        assert any("normuon" in q.lower() or "swa" in q.lower() or "pretraining" in q.lower() for q in queries)

        engine = RecursiveFeedbackEngine(cfg, db, telemetry_reader=reader, base_dir=tmp_path)
        rec = engine.run_cycle(
            RecursionCycleOptions(
                trigger="manual_api",
                auto_ingest=False,
                sync_literature=False,
            )
        )

        assert rec.errors == []
        assert len(rec.input_snapshot_digest) == 64
        assert len(rec.output_snapshot_digest) == 64
        assert len(rec.record_hash) == 64
        assert rec.prev_cycle_hash == "0" * 64
        assert rec.promotion_mode == "auto_quorum"
        assert rec.runs_skeptic_audited >= 4
        assert len(rec.cpt_gains_detected) == 1
        assert rec.ideas_outcome_closed == 2
        assert len(rec.idea_source_hit_rates) == 2
        assert rec.ideas_synthesized >= 2
        assert rec.memory_distilled is True
        assert rec.memory_promoted is True
        assert rec.guardrails_distilled is True
        assert rec.guardrails_promoted is True
        assert rec.ranker_evolved is True
        assert rec.ranker_promoted is True
        assert rec.oos_ranker_audit is not None
        assert rec.oos_ranker_audit.deterministic_verified is True
        assert rec.oos_ranker_audit.adversarial_inputs_passed is True
        assert rec.oos_ranker_audit.id_invariance_max_diff <= 1e-6
        assert rec.oos_ranker_audit.order_invariance_max_diff == 0.0
        assert rec.oos_ranker_audit.oos_z > 1.0
        assert rec.oos_ranker_audit.overfit_gap <= cfg.rsi.max_ranker_overfit_gap
        assert (
            rec.oos_ranker_audit.permutation_p_value is not None
            and rec.oos_ranker_audit.permutation_p_value <= cfg.rsi.max_ranker_permutation_p
        )
        assert rec.prediction_calibration is not None
        assert rec.prediction_calibration.n_scored == 8
        assert len(rec.checks_and_balances) >= 24
        assert all(c.passed for c in rec.checks_and_balances)
        assert rec.harness_version_before == "h0"
        assert rec.harness_version_after != "h0"
        assert rec.custom_rules_mined >= 1
        assert rec.ideas_reranked >= 2

        # Verify evolved Zone-B scripts/idea_ranker.py actually executes and tags queued ideas
        with db.session() as sess:
            queued = list(sess.query(IdeaInbox).filter(IdeaInbox.status == "queued").all())
        assert queued
        assert any(
            (idea.prior_art_report or {}).get("surrogate_ranking", {}).get("harness_version_id")
            == rec.harness_version_after
            for idea in queued
        )
        scores, active_ver = score_ideas_with_active_harness(
            engine.harness_store,
            [{"predicted_gain": 0.2, "novelty_score": 0.8, "headroom_score": 0.7, "risk_penalty": 0.1}],
        )
        assert scores is not None and len(scores) == 1
        assert active_ver == rec.harness_version_after

        # Second cycle must be idempotent (zero duplicate ideas, zero duplicate memory promotions)
        rec2 = engine.run_cycle(
            RecursionCycleOptions(
                trigger="manual_api",
                auto_ingest=False,
                sync_literature=False,
            )
        )
        assert rec2.ideas_synthesized == 0
        assert rec2.memory_promoted is False
        assert rec2.custom_rules_mined == 0

        # Verify RSI dataset export captures the closed-loop recursion cycles
        exporter = RsiDatasetExporter(cfg, db=db, telemetry_reader=reader, base_dir=tmp_path)
        payload = exporter.build_dataset(DatasetExportOptions(include_raw=False))
        assert payload.summary.recursion_cycles_count >= 2
        assert any(s.record_type == "recursion_cycle" for s in payload.signals)
    finally:
        reader.close()
        db.dispose()


def test_mcp_context_and_rest_api_recursion_and_rollback_watchdog(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    db, reader = _seed_rich_archive(cfg, tmp_path)
    reader.close()
    db.dispose()

    # 1. MCP run_recursion_cycle (idempotent) + get_research_context active_harness injection
    with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
        r1 = svc.run_recursion_cycle(
            idempotency_key="rec-idem-1",
            auto_ingest=False,
            sync_literature=False,
        )
        r2 = svc.run_recursion_cycle(
            idempotency_key="rec-idem-1",
            auto_ingest=False,
            sync_literature=False,
        )
        assert r1["cycle_id"] == r2["cycle_id"]
        assert r1["harness_version_after"] != "h0"

        ctx, _ = svc.get_research_context()
        assert ctx["active_harness"] is not None
        assert ctx["active_harness"]["version_id"] == r1["harness_version_after"]
        assert len(ctx["active_harness"]["distilled_memory"]) >= 1
        assert len(ctx["active_harness"]["cpt_lineage_gains"]) == 1

        st = svc.get_recursion_status(cycle_limit=5)
        assert st["active_harness"]["version_id"] == r1["harness_version_after"]
        assert len(st["recent_cycles"]) >= 1

    # 2. REST API routes (/api/recursion/status, /run-cycle, /scheduler)
    app = create_app(cfg, base_dir=tmp_path)
    with TestClient(app) as client:
        st_resp = client.get("/api/recursion/status")
        assert st_resp.status_code == 200
        st_json = st_resp.json()
        assert st_json["active_harness"]["version_id"] != "h0"
        assert len(st_json["cpt_lineage_gains"]) == 1

        dry_resp = client.post(
            "/api/recursion/run-cycle",
            json={"dry_run": True, "auto_ingest": False, "sync_literature": False},
        )
        assert dry_resp.status_code == 200
        assert dry_resp.json()["dry_run"] is True

        sched_on = client.post(
            "/api/recursion/scheduler",
            json={"enabled": True, "interval_sec": 600.0, "auto_ingest": False},
        )
        assert sched_on.status_code == 200
        assert sched_on.json()["running"] is True

        sched_off = client.post(
            "/api/recursion/scheduler",
            json={"enabled": False, "interval_sec": 600.0, "auto_ingest": False},
        )
        assert sched_off.status_code == 200
        assert sched_off.json()["running"] is False

    # 3. Rollback watchdog automatically reverts an active promoted version with <35% credit accuracy
    db2 = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    reader2 = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    try:
        engine = RecursiveFeedbackEngine(cfg, db2, telemetry_reader=reader2, base_dir=tmp_path)
        active_ver = engine.harness_store.get_active_version()
        assert active_ver.parent_version_id is not None
        parent_ver_id = active_ver.parent_version_id

        hsvc = HarnessEvolutionService(
            cfg, db2, telemetry_reader=reader2, base_dir=tmp_path, harness_store=engine.harness_store
        )
        for i in range(3):
            out = hsvc.propose_edit(
                scope="planning",
                file_updates={"memory.md": active_ver.files["memory.md"] + f"\n- probe_{i}\n"},
                change_manifest=ChangeManifest(
                    mechanism=f"Probe bootstrap test {i} for rollback watchdog verification.",
                    change=f"Append probe_{i} bullet.",
                    components=["memory.md"],
                    expected={
                        "g1": GateExpectation(direction="raise", size="+0.1", why="test expectation")
                    },
                ),
                run_shuffled_audit=False,
            )
            assert out.accepted_for_replay
            engine.harness_store.update_branch(out.branch.branch_id, credit_accuracy=0.10)

        rb_rec = engine.run_cycle(
            RecursionCycleOptions(
                auto_ingest=False,
                close_runs=False,
                synthesize_ideas=False,
                distill_memory=False,
                evolve_ranker=False,
                calibrate_integrity=False,
                rerank_inbox=False,
                rollback_watchdog=True,
            )
        )
        assert rb_rec.harness_rolled_back is True
        assert rb_rec.rollback_target_version == parent_ver_id
        assert rb_rec.harness_version_after == parent_ver_id
    finally:
        reader2.close()
        db2.dispose()


def test_recursion_bit_for_bit_determinism(tmp_path: Path) -> None:
    """Two independent identical archives must produce bit-for-bit identical recursion outputs."""
    dir_a = tmp_path / "lab_a"
    dir_b = tmp_path / "lab_b"
    dir_a.mkdir()
    dir_b.mkdir()
    cfg_a = _make_cfg(dir_a)
    cfg_b = _make_cfg(dir_b)
    db_a, reader_a = _seed_rich_archive(cfg_a, dir_a)
    db_b, reader_b = _seed_rich_archive(cfg_b, dir_b)
    try:
        eng_a = RecursiveFeedbackEngine(cfg_a, db_a, telemetry_reader=reader_a, base_dir=dir_a)
        eng_b = RecursiveFeedbackEngine(cfg_b, db_b, telemetry_reader=reader_b, base_dir=dir_b)

        opts = RecursionCycleOptions(
            trigger="manual_api",
            auto_ingest=False,
            sync_literature=False,
            k_folds=4,
        )
        rec_a = eng_a.run_cycle(opts)
        rec_b = eng_b.run_cycle(opts)

        assert rec_a.input_snapshot_digest == rec_b.input_snapshot_digest
        assert rec_a.harness_version_after == rec_b.harness_version_after
        assert rec_a.oos_ranker_audit == rec_b.oos_ranker_audit
        assert rec_a.prediction_calibration == rec_b.prediction_calibration
        assert rec_a.idea_source_hit_rates == rec_b.idea_source_hit_rates

        ver_a = eng_a.harness_store.get_active_version()
        ver_b = eng_b.harness_store.get_active_version()
        assert ver_a.digest == ver_b.digest
        assert ver_a.files["memory.md"] == ver_b.files["memory.md"]
        assert ver_a.files["guardrails.md"] == ver_b.files["guardrails.md"]
        assert ver_a.files["scripts/idea_ranker.py"] == ver_b.files["scripts/idea_ranker.py"]

        with db_a.session() as sa_sess, db_b.session() as sb_sess:
            qa = sorted(
                (i.title, i.priority)
                for i in sa_sess.query(IdeaInbox).filter(IdeaInbox.status == "queued").all()
            )
            qb = sorted(
                (i.title, i.priority)
                for i in sb_sess.query(IdeaInbox).filter(IdeaInbox.status == "queued").all()
            )
        assert qa == qb and len(qa) >= 2
    finally:
        reader_a.close()
        reader_b.close()
        db_a.dispose()
        db_b.dispose()


def test_recursion_checks_and_balances_circuit_breakers(tmp_path: Path) -> None:
    """Verify stage_only, protocol freeze, 24h rate limit, and integrity trust floor guards."""
    # 1. Stage-only governance: verifies all 6 checks pass, stages branches, ZERO auto-promotions
    d_stage = tmp_path / "stage_only"
    d_stage.mkdir()
    cfg_s = _make_cfg(d_stage)
    db_s, reader_s = _seed_rich_archive(cfg_s, d_stage)
    try:
        eng_s = RecursiveFeedbackEngine(cfg_s, db_s, telemetry_reader=reader_s, base_dir=d_stage)
        rec_s = eng_s.run_cycle(
            RecursionCycleOptions(
                promotion_mode="stage_only",
                auto_ingest=False,
                sync_literature=False,
            )
        )
        assert rec_s.promotion_mode == "stage_only"
        assert rec_s.harness_version_after == "h0"
        assert rec_s.memory_distilled is True and rec_s.memory_promoted is False
        assert rec_s.guardrails_distilled is True and rec_s.guardrails_promoted is False
        assert rec_s.ranker_evolved is True and rec_s.ranker_promoted is False
        assert len(rec_s.approval_requests_created) == 3
        assert all(c.passed for c in rec_s.checks_and_balances)
        pending_branches = [b for b in eng_s.harness_store.list_branches() if b.decision == "pending"]
        assert len(pending_branches) >= 3
    finally:
        reader_s.close()
        db_s.dispose()

    # 2. Frozen protocol.json blocks mid-campaign harness promotion
    d_proto = tmp_path / "protocol_lock"
    d_proto.mkdir()
    cfg_p = _make_cfg(d_proto)
    db_p, reader_p = _seed_rich_archive(cfg_p, d_proto)
    try:
        eng_p = RecursiveFeedbackEngine(cfg_p, db_p, telemetry_reader=reader_p, base_dir=d_proto)
        hsvc_p = HarnessEvolutionService(
            cfg_p, db_p, telemetry_reader=reader_p, base_dir=d_proto, harness_store=eng_p.harness_store
        )
        hsvc_p.freeze_protocol("camp-frozen-wave2", notes="Locked for controlled comparison")
        rec_p = eng_p.run_cycle(
            RecursionCycleOptions(
                promotion_mode="auto_quorum",
                auto_ingest=False,
                sync_literature=False,
            )
        )
        assert rec_p.harness_version_after == "h0"
        assert rec_p.memory_promoted is False
        assert rec_p.guardrails_promoted is False
        assert rec_p.ranker_promoted is False
        proto_checks = [c for c in rec_p.checks_and_balances if c.check_id == "protocol_freeze_integrity"]
        assert proto_checks and all(not c.passed for c in proto_checks)
    finally:
        reader_p.close()
        db_p.dispose()

    # 3. 24h anti-thrashing rate-limit circuit breaker caps promotions per 24h
    d_rate = tmp_path / "rate_limit"
    d_rate.mkdir()
    cfg_r = _make_cfg(d_rate)
    cfg_r = cfg_r.model_copy(
        update={"rsi": cfg_r.rsi.model_copy(update={"max_harness_promotions_per_24h": 1})}
    )
    db_r, reader_r = _seed_rich_archive(cfg_r, d_rate)
    try:
        eng_r = RecursiveFeedbackEngine(cfg_r, db_r, telemetry_reader=reader_r, base_dir=d_rate)
        rec_r = eng_r.run_cycle(
            RecursionCycleOptions(
                promotion_mode="auto_quorum",
                auto_ingest=False,
                sync_literature=False,
            )
        )
        promoted_total = sum(
            1 for flag in (rec_r.memory_promoted, rec_r.guardrails_promoted, rec_r.ranker_promoted) if flag
        )
        assert promoted_total == 1
        rate_fails = [
            c
            for c in rec_r.checks_and_balances
            if c.check_id == "promotion_rate_limit" and not c.passed
        ]
        assert len(rate_fails) >= 2
    finally:
        reader_r.close()
        db_r.dispose()

    # 4. Integrity trust floor blocks scripts/idea_ranker.py evolution under critical telemetry corruption
    d_trust = tmp_path / "trust_floor"
    d_trust.mkdir()
    cfg_t = _make_cfg(d_trust)
    db_t, reader_t = _seed_rich_archive(cfg_t, d_trust)
    try:
        # Inject contradictory summary BPB vs final eval_results telemetry -> critical TELEM_RUN_VS_EVAL_BPB_MISMATCH
        with db_t.session() as sess:
            corrupt_run = sess.get(Run, "exp54-inkling2-fast-10m")
            assert corrupt_run is not None
            corrupt_run.final_uncheatable_bpb = 0.9999

        eng_t = RecursiveFeedbackEngine(cfg_t, db_t, telemetry_reader=reader_t, base_dir=d_trust)
        rec_t = eng_t.run_cycle(
            RecursionCycleOptions(
                promotion_mode="auto_quorum",
                auto_ingest=False,
                sync_literature=False,
            )
        )
        assert rec_t.ranker_promoted is False
        trust_fails = [
            c
            for c in rec_t.checks_and_balances
            if c.check_id == "integrity_trust_floor" and c.scope == "modeling" and not c.passed
        ]
        assert len(trust_fails) == 1
        assert "TELEM_RUN_VS_EVAL_BPB_MISMATCH" in trust_fails[0].summary
    finally:
        reader_t.close()
        db_t.dispose()


def test_cryptographic_ledger_tamper_detection_noop_and_determinism_audit(tmp_path: Path) -> None:
    """Verify hash-chained ledger tamper detection, no-op short-circuit, and 2-pass determinism audit."""
    cfg = _make_cfg(tmp_path)
    db, reader = _seed_rich_archive(cfg, tmp_path)
    try:
        engine = RecursiveFeedbackEngine(cfg, db, telemetry_reader=reader, base_dir=tmp_path)
        rec1 = engine.run_cycle(
            RecursionCycleOptions(auto_ingest=False, sync_literature=False)
        )
        assert rec1.record_hash and len(rec1.record_hash) == 64
        assert rec1.prev_cycle_hash == "0" * 64
        assert rec1.output_snapshot_digest and len(rec1.output_snapshot_digest) == 64

        # Second cycle with skip_if_unchanged=True short-circuits deterministically on identical snapshot
        rec_noop = engine.run_cycle(
            RecursionCycleOptions(
                auto_ingest=False,
                sync_literature=False,
                skip_if_unchanged=True,
            )
        )
        assert rec_noop.noop_skipped is True
        assert rec_noop.input_snapshot_digest == rec1.output_snapshot_digest
        assert len(engine.cycle_store.list_recent(limit=20)) == 1

        # Second real cycle links prev_cycle_hash to rec1.record_hash
        rec2 = engine.run_cycle(
            RecursionCycleOptions(
                auto_ingest=False,
                sync_literature=False,
                skip_if_unchanged=False,
            )
        )
        assert rec2.prev_cycle_hash == rec1.record_hash
        assert rec2.record_hash and rec2.record_hash != rec1.record_hash

        # Full non-mutating determinism & ledger proof must pass across all 4 checks
        audit = engine.verify_determinism()
        assert audit.all_passed is True
        assert audit.ledger.chain_valid is True
        assert audit.ledger.chained_records == 2
        assert audit.harness_digests_verified is True
        assert audit.active_script_verified is True
        assert audit.two_pass_replay_identical is True
    finally:
        reader.close()
        db.dispose()

    # Verify REST POST /api/recursion/verify and MCP get_recursion_status(verify_determinism=True)
    app = create_app(cfg, base_dir=tmp_path)
    with TestClient(app) as client:
        v_resp = client.post("/api/recursion/verify")
        assert v_resp.status_code == 200
        v_json = v_resp.json()
        assert v_json["all_passed"] is True
        assert v_json["ledger"]["chain_valid"] is True

    with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
        st = svc.get_recursion_status(cycle_limit=5, verify_determinism=True)
        assert st["determinism_audit"]["all_passed"] is True
        assert st["governance"]["ledger_integrity"]["chain_valid"] is True

    # Tamper 1 field in cycles.jsonl -> verify_chain & verify_determinism MUST catch it!
    db2 = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    reader2 = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    try:
        engine2 = RecursiveFeedbackEngine(cfg, db2, telemetry_reader=reader2, base_dir=tmp_path)
        log_path = engine2.cycle_store.log_path
        tampered_text = log_path.read_text(encoding="utf-8").replace(
            '"ideas_synthesized":' + str(rec1.ideas_synthesized),
            '"ideas_synthesized":999',
            1,
        )
        log_path.write_text(tampered_text, encoding="utf-8")

        broken_ledger = engine2.cycle_store.verify_chain()
        assert broken_ledger.chain_valid is False
        assert rec1.cycle_id in broken_ledger.tampered_record_ids

        broken_audit = engine2.verify_determinism()
        assert broken_audit.all_passed is False
        assert any(
            c.check_id == "ledger_hash_chain" and not c.passed for c in broken_audit.checks
        )
    finally:
        reader2.close()
        db2.dispose()


def test_anti_oscillation_cooldown_citation_grounding_and_watchdog_invariants(tmp_path: Path) -> None:
    """Verify citation grounding, bloat cap, anti-oscillation cooldown & watchdog script rollback."""
    cfg = _make_cfg(tmp_path)
    db, reader = _seed_rich_archive(cfg, tmp_path)
    try:
        engine = RecursiveFeedbackEngine(cfg, db, telemetry_reader=reader, base_dir=tmp_path)
        hsvc = HarnessEvolutionService(
            cfg, db, telemetry_reader=reader, base_dir=tmp_path, harness_store=engine.harness_store
        )

        # 1. Ungrounded citation check: citing non-existent EXP-9999 must fail citation grounding
        active = engine.harness_store.get_active_version()
        fake_mem = active.files["memory.md"] + "\n- [Confirmed · EXP-9999] Fabricated win.\n"
        prop_fake = hsvc.propose_edit(
            scope="planning",
            file_updates={"memory.md": fake_mem},
            change_manifest=ChangeManifest(
                mechanism="Test citation grounding against EXP-9999 bootstrap evidence.",
                change="Append ungrounded EXP-9999 bullet.",
                components=["memory.md"],
                expected={
                    "evidence_coverage": GateExpectation(
                        direction="raise", size="+1", why="test citation check"
                    )
                },
            ),
            run_shuffled_audit=False,
        )
        assert prop_fake.accepted_for_replay
        cite_ok, missing = verify_markdown_citations(db, prop_fake.branch)
        assert cite_ok is False
        assert "EXP-9999" in missing
        quorum_ok, checks = evaluate_promotion_quorum(
            scope="planning",
            branch=prop_fake.branch,
            cfg=cfg,
            harness_service=hsvc,
            cycle_store=engine.cycle_store,
            promotions_this_cycle=0,
            db=db,
        )
        assert quorum_ok is False
        assert any(
            c.check_id == "temporal_and_citation_validity" and not c.passed for c in checks
        )

        # 2. Bloat ceiling check: shrink max_harness_total_bytes below actual harness size
        tiny_cfg = cfg.model_copy(
            update={"rsi": cfg.rsi.model_copy(update={"max_harness_total_bytes": 4_096})}
        )
        # Note: default harness is ~4KB; pad memory.md slightly past 4096B to trigger cap cleanly
        bloated_mem = active.files["memory.md"] + "\n" + ("- Valid note.\n" * 60)
        prop_bloat = hsvc.propose_edit(
            scope="planning",
            file_updates={"memory.md": bloated_mem},
            change_manifest=ChangeManifest(
                mechanism="Test bootstrap bloat ceiling guard.",
                change="Pad memory.md above 4096 total bytes.",
                components=["memory.md"],
                expected={
                    "evidence_coverage": GateExpectation(
                        direction="raise", size="+1", why="test bloat guard"
                    )
                },
            ),
            run_shuffled_audit=False,
        )
        if prop_bloat.accepted_for_replay:
            bloat_ok, bloat_checks = evaluate_promotion_quorum(
                scope="planning",
                branch=prop_bloat.branch,
                cfg=tiny_cfg,
                harness_service=hsvc,
                cycle_store=engine.cycle_store,
                promotions_this_cycle=0,
                db=db,
            )
            assert bloat_ok is False
            assert any(
                c.check_id == "diff_blast_radius" and not c.passed for c in bloat_checks
            )

        # 3. Promote a broken order-dependent ranker via force=True, then verify 3-signal watchdog
        #    automatically detects the broken invariant, rolls back, AND triggers post-rollback cooldown!
        order_dependent_script = (
            '"""Order-dependent broken ranker for watchdog test."""\n\n'
            "from __future__ import annotations\n"
            "from typing import Any\n\n"
            "def score_candidates(items: list[dict[str, Any]], context: dict[str, Any] | None = None) -> list[float]:\n"
            "    return [float(idx) for idx, _ in enumerate(items)]\n"
        )
        prop_bad = hsvc.propose_edit(
            scope="modeling",
            file_updates={"scripts/idea_ranker.py": order_dependent_script},
            change_manifest=ChangeManifest(
                mechanism="Bootstrap watchdog test injecting order-dependent ranker.",
                change="Inject index-dependent score_candidates.",
                components=["scripts/idea_ranker.py"],
                expected={
                    "ranking_concordance": GateExpectation(
                        direction="raise", size="+0.1", why="watchdog test"
                    )
                },
            ),
            run_shuffled_audit=False,
        )
        assert prop_bad.accepted_for_replay
        bad_ver, _ = hsvc.promote_candidate(prop_bad.branch.branch_id, actor="test", force=True)
        assert engine.harness_store.get_active_version().version_id == bad_ver.version_id

        rb_rec = engine.run_cycle(
            RecursionCycleOptions(
                auto_ingest=False,
                close_runs=False,
                synthesize_ideas=False,
                distill_memory=False,
                distill_guardrails=False,
                evolve_ranker=False,
                calibrate_integrity=False,
                rerank_inbox=False,
                rollback_watchdog=True,
            )
        )
        assert rb_rec.harness_rolled_back is True
        assert rb_rec.rollback_target_version == "h0"
        assert engine.harness_store.get_active_version().version_id == "h0"

        # 4. Now during post-rollback cooldown, auto-promotion MUST be blocked by anti_oscillation_cooldown!
        post_rb_rec = engine.run_cycle(
            RecursionCycleOptions(
                promotion_mode="auto_quorum",
                auto_ingest=False,
                sync_literature=False,
            )
        )
        assert post_rb_rec.harness_version_after == "h0"
        assert post_rb_rec.memory_promoted is False
        assert post_rb_rec.guardrails_promoted is False
        assert post_rb_rec.ranker_promoted is False
        osc_fails = [
            c
            for c in post_rb_rec.checks_and_balances
            if c.check_id == "anti_oscillation_cooldown" and not c.passed
        ]
        assert len(osc_fails) >= 2
    finally:
        reader.close()
        db.dispose()
