"""Wave 2 end-to-end cross-package integration tests spanning all 7 implemented packages."""

from __future__ import annotations

import json
import sys
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from reishi.common import (
    ExperimentAxis,
    HardwareValidityFlag,
    IncidentCategory,
    PowerLawFrontier,
    RunStatus,
    RunTier,
    Verdict,
    load_config,
)
from reishi.corpus import (
    BadBatchForensicsIndex,
    BatchDocumentRef,
    CorpusWindowTracker,
    DocumentSample,
    FlywheelGuard,
)
from reishi.eval import (
    PretrainEvalAdapter,
    SealedAuditWorker,
    compute_bpb_and_log_ppl,
)
from reishi.orchestrator import (
    BareMetalRunnerAdapter,
    BudgetEnforcer,
    RunSpec,
    SteerAction,
    evaluate_scaling_decision,
    fit_power_law_frontier,
    run_preflight_gate,
)
from reishi.sdk import FileSteeringChannel
from reishi.storage import (
    ArchiveRepository,
    DatabaseManager,
    DatabaseRole,
    DatasetSnapshotCreate,
    DuckDBTelemetryReader,
    EnvFingerprintCreate,
    ErrorEventCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    FrontierAnchorCreate,
    IncidentRepository,
    IncidentResolution,
    IncidentUpsert,
    ParquetTelemetryWriter,
    PriorArtQuery,
    RolePermissionError,
    RunCreate,
    TelemetrySpoolFlusher,
    WaterfallEntryCreate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wave2_full_autonomous_loop_e2e(tmp_path: Path) -> None:
    """Verify Archive -> Budget -> Pre-Flight -> BareMetal <-> SDK Steering -> Eval -> Scoring -> Sealed Audit."""
    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    cfg_path = REPO_ROOT / "config" / "reishi.example.toml"

    # 1. Bootstrap Archive + Registries under ORCHESTRATOR role
    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        db.create_schema()
        archive = ArchiveRepository(db)
        incidents = IncidentRepository(db)

        archive.upsert_eval_suite(
            EvalSuiteCreate(
                eval_suite_id="uncheatable_code_v1",
                suite_kind="uncheatable",
                manifest_sha256="a" * 64,
            )
        )
        archive.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id="ds_wave2_v1",
                name="Wave 2 Code Mix",
                tokenizer_id="osai-tok-v1",
                tokenizer_hash="b" * 64,
                total_tokens=1_000_000_000,
                mixture_spec={"code": 1.0},
            )
        )
        archive.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash="c" * 64,
                hardware_sku="cpu-ci",
                gpu_count=1,
                interconnect="PCIe",
                container_digest="sha256:wave2",
                framework_version="numpy-2",
                driver_or_runtime_version="cpu",
                dataset_snapshot_id="ds_wave2_v1",
                tokenizer_hash="b" * 64,
                eval_harness_sha="d" * 64,
                dataloader_seed=42,
                is_calibrated=True,
            )
        )

        # Prior-art check starts novel
        prior = archive.check_idea_prior_art(
            PriorArtQuery(
                title="Muon with QK-norm on WSD trunk",
                hypothesis="Improves BPB per FLOP without logit blowup",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            )
        )
        assert prior.classification == "novel"

        exp, _ = archive.create_experiment(
            ExperimentCreate(
                title="Muon with QK-norm on WSD trunk",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Improves BPB per FLOP without logit blowup",
                minimal_diff_summary="Enable QK-norm + Muon on 2D hidden params",
                base_git_sha="e" * 40,
                config_json={"optimizer": "muon", "qk_norm": True, "lr": 1.5e-3},
                diff_categories=["opt.muon", "arch.qk_norm"],
                idempotency_key="wave2-exp-1",
            )
        )

        run_id = "run_wave2_live_001"
        archive.create_run(
            RunCreate(
                run_id=run_id,
                experiment_id=exp.experiment_id,
                fingerprint_hash="c" * 64,
                dataset_snapshot_id="ds_wave2_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="cpu-ci",
                tier=RunTier.T2_SWEEP,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=1_000_000,
                status=RunStatus.QUEUED,
                idempotency_key="wave2-run-1",
            )
        )

        # 2. Hard budget check
        budget = BudgetEnforcer(cfg, db)
        b_res = budget.check_launch(requested_gpu_hours=2.0, requested_arms=1)
        assert b_res.allowed is True

        # 3. Pre-Flight Gate (Zone A + real causal forward perturbation check)
        def _causal_model(tokens: np.ndarray) -> np.ndarray:
            t_len = tokens.shape[0]
            out = np.zeros((t_len, 32), dtype=np.float64)
            running = 0.0
            for idx in range(t_len):
                running += float(tokens[idx] + 1)
                out[idx, int(tokens[idx]) % 32] = running / float(idx + 1)
            return out

        worker_script = tmp_path / "worker.py"
        ready_marker = tmp_path / "worker.ready"
        worker_script.write_text(
            textwrap.dedent(
                f"""\
                import os, time
                from pathlib import Path
                import numpy as np
                from reishi.common import load_config
                from reishi.sdk import TrainingTelemetrySession

                cfg = load_config(Path({str(cfg_path)!r}))
                run_id = os.environ["REISHI_RUN_ID"]
                control_dir = Path(os.environ["REISHI_CONTROL_DIR"])
                with TrainingTelemetrySession(
                    cfg,
                    run_id=run_id,
                    node_id="local-0",
                    hardware_sku="cpu-ci",
                    base_dir=Path({str(tmp_path)!r}),
                    control_dir=control_dir,
                    auto_flush=False,
                    probe_gpu=False,
                ) as sess:
                    sess.log_step(
                        1,
                        tokens_seen=1024,
                        direct_flops=1.0e18,
                        all_in_flops=1.0e18,
                        wallclock_gpu_hours=0.1,
                        lr=1.5e-3,
                        train_loss=2.1,
                        train_bpb=0.60,
                        val_bpb_overall=0.62,
                    )
                    w = np.eye(4, dtype=np.float64)
                    sess.log_optimizer(
                        1,
                        "2d_hidden",
                        "muon",
                        1.5e-3,
                        weight=w,
                        grad=w * 0.1,
                        update=w * 0.01,
                        ortho_update_matrix=w,
                    )
                    Path({str(ready_marker)!r}).write_text("ready", encoding="utf-8")
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline:
                        sess.wakeup_event.wait(timeout=0.05)
                        cmds = sess.poll_steering()
                        if cmds:
                            for cmd in cmds:
                                sess.ack_steering(cmd, accepted=True, step=1, detail="pruned cleanly")
                            break
                """
            ),
            encoding="utf-8",
        )

        spec = RunSpec(
            run_id=run_id,
            experiment_id=exp.experiment_id,
            command=[sys.executable, str(worker_script)],
            working_dir=tmp_path,
            tier=RunTier.T2_SWEEP,
            gpu_count=0,
            changed_paths=["experiments/muon_qknorm/model.py"],
            idempotency_key="bm-wave2-1",
        )
        pf = run_preflight_gate(spec, cfg, forward_fn=_causal_model)
        assert pf.passed is True

        # 4. Launch real subprocess via BareMetalRunnerAdapter & steer via cross-OS FileSteeringChannel
        adapter = BareMetalRunnerAdapter(cfg, base_dir=tmp_path)
        handle = adapter.submit(spec)
        assert handle.pid is not None

        deadline = time.monotonic() + 10.0
        while not ready_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_marker.exists(), "Worker subprocess did not signal readiness"

        steer_res = adapter.steer(run_id, SteerAction(action="prune", payload={"reason": "test"}))
        assert steer_res.accepted is True

        while adapter.status(run_id).status == RunStatus.RUNNING and time.monotonic() < deadline:
            time.sleep(0.05)
        snap = adapter.status(run_id)
        assert snap.status == RunStatus.COMPLETED, (
            f"Worker failed (rc={snap.returncode}, exit={snap.exit_classification})"
        )
        assert snap.returncode == 0

        # Verify worker ACK was written cleanly on the shared FileSteeringChannel
        acks = FileSteeringChannel(adapter.control_root, run_id).read_acks()
        assert len(acks) == 1
        assert acks[0].accepted is True
        assert acks[0].action.value == "prune"

        # 5. Parse eval JSON + Corpus window + Forensics -> Parquet -> DuckDB
        eval_json = tmp_path / "eval_out.json"
        eval_json.write_text(
            json.dumps(
                {
                    "eval_suite_id": "uncheatable_code_v1",
                    "domains": {
                        "code": {"nll_sum": 400.0, "byte_count": 1000, "token_count": 250}
                    },
                }
            ),
            encoding="utf-8",
        )
        eval_rows = PretrainEvalAdapter.parse_pretrain_eval_json(
            eval_json,
            run_id=run_id,
            step=1,
            tokens_seen=1024,
            direct_flops=1.0e18,
            all_in_flops=1.0e18,
            wallclock_gpu_hours=0.1,
            ts=datetime(2026, 12, 23, 12, 0, tzinfo=UTC),
        )
        assert len(eval_rows) == 2  # bpb + log_ppl

        c_tracker = CorpusWindowTracker(
            run_id=run_id,
            dataset_snapshot_id="ds_wave2_v1",
            nominal_shares={"code": 1.0},
            corpus_domain_tokens={"code": 100_000},
        )
        c_tracker.record_step(
            1,
            [DocumentSample(doc_id="d1", domain="code", text="def f(x): return x + 1", token_count=1024)],
        )
        c_rows = c_tracker.flush_window(step_start=1, step_end=1)

        with ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path) as writer:
            PretrainEvalAdapter.write_eval_results_to_parquet(writer, eval_rows)
            writer.write_rows("corpus_windows", [r.to_telemetry_row() for r in c_rows])
        TelemetrySpoolFlusher.from_config(cfg, base_dir=tmp_path).flush_once()

        with DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path) as reader:
            counts = reader.get_table_row_counts()
            assert counts["step_metrics"] == 1
            assert counts["optimizer_metrics"] == 1
            assert counts["eval_results"] == 2
            assert counts["corpus_windows"] == 1
            opt_view = reader.query_metrics_sql(
                "SELECT optimizer_name, max_ortho_residual_err FROM v_optimizer_efficiency_summary"
            )
            assert opt_view.row_count == 1
            assert opt_view.rows[0][0] == "muon"
            assert float(opt_view.rows[0][1]) < 1e-12

        # Flywheel & Forensics checks
        fw = FlywheelGuard.from_config(cfg).audit(
            ["Distributed compilers optimize memory hierarchy across tensor cores cleanly."],
            recursion_depth=0,
            verifier_type="organic",
            real_token_frac=1.0,
        )
        assert fw.passed is True

        with BadBatchForensicsIndex(tmp_path / "forensics") as f_idx:
            manifest = f_idx.record_batch(
                run_id,
                1,
                [BatchDocumentRef(doc_id="d1", shard_uri="s3://b/s1", domain="code", token_count=1024, mean_nll=1.6)],
            )
            assert f_idx.lookup_by_step(run_id, 1) == manifest

        # 6. Fit archived frontier -> score candidate -> promote anchor & waterfall
        true_frontier = PowerLawFrontier(irreducible_e=0.25, scale_a=15.0, alpha=0.08)
        fit_cs = [1e17, 3e17, 1e18, 3e18, 1e19]
        fitted = fit_power_law_frontier(fit_cs, [true_frontier.predict_bpb(c) for c in fit_cs])
        eval_summary = compute_bpb_and_log_ppl([180.0, 220.0], [500, 500], [125, 125])
        cand_bpb = fitted.predict_bpb(1e18) - 0.03
        decision = evaluate_scaling_decision(
            fitted,
            candidate_bpb=cand_bpb,
            candidate_flops=1e18,
            bpb_stderr=0.002,
            hardware_validity_flag=HardwareValidityFlag.CLEAN,
            is_complete=True,
            tier=RunTier.T2_SWEEP,
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
        )
        assert decision.recommendation == "promote"
        assert decision.m_flop.ci_low > 1.0

        archive.promote_frontier_anchor(
            FrontierAnchorCreate(
                version_tag="frontier-v001",
                fingerprint_hash="c" * 64,
                hardware_sku="any",
                eval_suite_id="uncheatable_code_v1",
                axis_type="direct_flops",
                promoted_from_run_id=run_id,
                curve_fit_params={"e": fitted.irreducible_e, "a": fitted.scale_a, "alpha": fitted.alpha},
                interpolated_surface={"bpb_1e18": eval_summary.bpb},
                noise_model_params={"stderr": 0.002},
            )
        )
        archive.append_waterfall_entry(
            WaterfallEntryCreate(
                promoted_run_id=run_id,
                experiment_id=exp.experiment_id,
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                label="Muon + QK-norm",
                incremental_m_flop=decision.m_flop.point,
                incremental_m_wallclock=decision.m_wallclock.point,
                cumulative_m_flop=decision.m_flop.point,
                cumulative_m_wallclock=decision.m_wallclock.point,
            )
        )
        archive.record_verdict(exp.experiment_id, Verdict.CONFIRMED, diagnosis="Verified win")

        # 7. Engineering Incident Memory round-trip
        inc = incidents.upsert_incident(
            IncidentUpsert(
                title="High CPU & low tok/s from Triton cache lock in dataloader",
                category=IncidentCategory.PERF_DEGRADATION,
                symptoms_summary="CPU pegged >90% and tok/s dropped >30%",
                symptom_metrics_json={"cpu_util_pct": ">90", "tok_s_drop_pct": ">30"},
                affected_components=["packages/data", "packages/kernels/triton"],
            )
        )
        incidents.resolve_incident(
            inc.short_code,
            IncidentResolution(
                root_cause="Forked dataloader workers contended on Triton JIT cache directory",
                resolution_summary="Isolate TRITON_CACHE_DIR per worker rank",
                verified_impact_json={"tok_s_before": 14000, "tok_s_after": 24500},
                prevention_guard="Pre-flight check for shared TRITON_CACHE_DIR",
            ),
        )
        incidents.log_error_event(
            ErrorEventCreate(
                phase="data_pipeline",
                error_type="PerfAnomaly",
                error_message="CPU pegged >90% and tok/s dropped >30% in Triton dataloader",
                run_id=run_id,
            )
        )
        live_hits = incidents.match_live_telemetry_symptoms({"cpu_util_pct": 95.0, "tok_s_drop_pct": 40.0})
        assert len(live_hits) == 1
        assert live_hits[0].short_code == inc.short_code

        # Verify ORCHESTRATOR cannot construct SealedAuditWorker
        try:
            SealedAuditWorker(db)
            raise AssertionError("ORCHESTRATOR must not instantiate SealedAuditWorker")
        except RolePermissionError:
            pass

    # 8. Isolated HUMAN_ADMIN SealedAuditWorker verification
    with DatabaseManager.from_config(cfg, role=DatabaseRole.HUMAN_ADMIN, base_dir=tmp_path) as admin_db:
        admin_db.create_schema()
        worker = SealedAuditWorker(admin_db, warning_gap_bpb=0.02, critical_gap_bpb=0.05)
        outcome = worker.record_sealed_eval(
            run_id="run_wave2_live_001",
            step=1,
            sealed_suite_id="sealed_holdout_v1",
            eval_harness_sha="d" * 64,
            trigger_reason="promotion_candidate",
            nll_sum=430.0,
            byte_count=1000,
            token_count=250,
            dev_bpb=0.58,
        )
        assert outcome.alert_triggered is True
        assert outcome.alert_severity == "warning"
