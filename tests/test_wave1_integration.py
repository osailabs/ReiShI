"""Cross-package Wave 1 integration tests verifying real end-to-end data flow."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sqlalchemy as sa

from reishi.common import (
    ConnectorKind,
    ModelFlopSpec,
    load_config,
    total_direct_flops,
)
from reishi.connectors import WorkerLeaseManager, WorkerScope, scan_recipe_repo
from reishi.sdk import (
    GrokkingRadarTracker,
    LossSpikeDetector,
    NumericFormat,
    ResourceProfiler,
    analyze_tensor_precision,
    compute_decomposed_nll,
)
from reishi.storage import (
    DatabaseManager,
    DatabaseRole,
    DuckDBTelemetryReader,
    Experiment,
    LocalArtifactStore,
    LocalSemanticEmbedder,
    ParquetTelemetryWriter,
    RetentionPolicy,
    TelemetrySpoolFlusher,
    create_artifact_store,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_sdk_probes_flow_through_parquet_spool_into_duckdb_views(tmp_path: Path) -> None:
    """Verify real SDK probe outputs write cleanly to Parquet and aggregate in all DuckDB views."""
    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    run_id = "run_wave1_e2e"
    ts = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    flop_spec = ModelFlopSpec(
        n_active_non_embed_params=100_000_000,
        n_layers=12,
        d_attn=768,
        effective_context_len=2048,
    )
    direct_flops = total_direct_flops(flop_spec, tokens_seen=65_536)

    rng = np.random.default_rng(11)
    logits = rng.standard_normal((2, 32, 64))
    targets = rng.integers(0, 64, size=(2, 32))
    nll = compute_decomposed_nll(logits, targets, byte_count=256)

    tracker = GrokkingRadarTracker()
    w0 = rng.standard_normal((32, 32))
    g0 = rng.standard_normal((32, 32)) * 0.05
    ws0 = tracker.observe(run_id, step=1, layer_idx=0, component="mlp_up", weight=w0, grad=g0)

    prec = analyze_tensor_precision(
        run_id=run_id,
        step=1,
        layer_idx=0,
        tensor_role="weights",
        numeric_format=NumericFormat.FP8_E4M3,
        ref_tensor=w0,
        ref_bpb=nll.train_bpb,
        quant_bpb=nll.train_bpb + 0.004,
    )

    with ResourceProfiler(run_id, node_id="local-0", hardware_sku="cpu-ci") as profiler:
        res_sample = profiler.sample(
            step=1,
            ts=ts,
            step_time_ms=80.0,
            fwd_ms=25.0,
            bwd_ms=45.0,
            opt_ms=8.0,
            comm_wait_ms=2.0,
            dataloader_stall_ms=0.0,
            tokens_per_sec=12_000.0,
            achieved_tflops=150.0,
            gpu_power_w=300.0,
            probe_gpu=False,
        )

    detector = LossSpikeDetector(window_size=12, z_threshold=3.0, min_warmup_steps=5, run_id=run_id)
    for step in range(5):
        detector.update(step, 2.0 + (0.01 if step % 2 == 0 else -0.01), ts=ts)
    spike = detector.update(5, 6.0, ts=ts, batch_hash="bad_batch_01")
    assert spike is not None

    step_row = {
        "run_id": run_id,
        "step": 1,
        "ts": ts,
        "tokens_seen": 65_536,
        "direct_flops": direct_flops,
        "all_in_flops": direct_flops,
        "wallclock_gpu_hours": 0.02,
        "val_bpb_overall": nll.train_bpb + 0.02,
        "lr": 3e-4,
        "joules_per_token": profiler.last_energy.joules_per_token if profiler.last_energy else None,
        **nll.to_step_metrics_fields(),
    }

    with ParquetTelemetryWriter.from_config(cfg, base_dir=tmp_path) as writer:
        writer.write_row("step_metrics", step_row)
        writer.write_row("weight_spectrum_metrics", ws0.to_telemetry_row())
        writer.write_row("precision_metrics", prec.to_telemetry_row())
        writer.write_row("resource_profiles", res_sample.to_telemetry_row())
        writer.write_row("loss_anomalies", spike.to_telemetry_row())

    flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=tmp_path)
    flush_report = flusher.flush_once()
    assert flush_report.files_flushed == 5
    assert not flush_report.failed_files

    with DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path) as reader:
        counts = reader.get_table_row_counts()
        assert counts["step_metrics"] == 1
        assert counts["weight_spectrum_metrics"] == 1
        assert counts["precision_metrics"] == 1
        assert counts["resource_profiles"] == 1
        assert counts["loss_anomalies"] == 1

        grok = reader.query_metrics_sql(
            "SELECT run_id, mean_effective_rank, train_val_gap_bpb FROM v_weight_grokking_signals"
        )
        assert grok.row_count == 1
        assert grok.rows[0][0] == run_id
        assert grok.rows[0][1] > 0.0
        assert abs(float(grok.rows[0][2]) - 0.02) < 1e-9

        prec_q = reader.query_metrics_sql(
            "SELECT numeric_format, avg_sqnr_db, max_precision_gap_bpb FROM v_precision_health_summary"
        )
        assert prec_q.row_count == 1
        assert prec_q.rows[0][0] == "fp8_e4m3"
        assert float(prec_q.rows[0][1]) > 15.0
        assert abs(float(prec_q.rows[0][2]) - 0.004) < 1e-9

        res_q = reader.query_metrics_sql(
            "SELECT run_id, avg_tflops_per_watt, avg_tok_s_per_watt FROM v_run_resource_summary"
        )
        assert res_q.row_count == 1
        assert abs(float(res_q.rows[0][1]) - 0.5) < 1e-9
        assert abs(float(res_q.rows[0][2]) - 40.0) < 1e-9

        nll_q = reader.query_metrics_sql(
            "SELECT train_bpb, pred_entropy, joules_per_token FROM v_nll_information_profile"
        )
        assert nll_q.row_count == 1
        assert abs(float(nll_q.rows[0][2]) - 0.025) < 1e-9


def test_recipe_scan_embed_archive_artifact_and_lease_e2e(tmp_path: Path) -> None:
    """Verify recipe scanner -> embeddings -> SQLite archive + artifacts + ephemeral lease flow."""
    fake_recipe = tmp_path / "model1-recipe"
    exp_dir = fake_recipe / "experiments" / "arch_v2"
    exp_dir.mkdir(parents=True)
    (exp_dir / "README.md").write_text(
        "# Arch V2\nEngram + JEPA + MoE trunk architecture.\n", encoding="utf-8"
    )
    (exp_dir / "config.yaml").write_text("d_model: 1024\nn_layers: 24\n", encoding="utf-8")
    (exp_dir / "architecture.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png-header")

    scan = scan_recipe_repo(fake_recipe)
    assert len(scan.experiments) == 1
    scanned = scan.experiments[0]

    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    store = create_artifact_store(cfg, base_dir=tmp_path)
    assert isinstance(store, LocalArtifactStore)
    art = store.put_file(
        "diagrams/arch_v2.png",
        fake_recipe / scanned.architecture_diagram_uri,  # type: ignore[operator]
        retention_policy=RetentionPolicy.MILESTONE,
        kind="diagram",
    )
    assert store.verify(art.key, expected_sha256=art.sha256)

    embedder = LocalSemanticEmbedder(dim=1536)
    vec = embedder.embed(f"{scanned.title}: {scanned.summary}")

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        db.create_schema()
        with db.session() as sess:
            sess.add(
                Experiment(
                    short_code="EXP-BACKFILL-0001",
                    title=scanned.title,
                    source_origin=scanned.source_origin,
                    recipe_path=scanned.recipe_path,
                    architecture_diagram_uri=art.uri,
                    axis=str(scanned.axis),
                    hypothesis=scanned.summary or scanned.title,
                    minimal_diff_summary="Backfilled from model1-recipe",
                    base_git_sha=scan.git_sha or "0" * 40,
                    config_hash=scanned.config_hash,
                    config_json={"files": scanned.config_files},
                    idea_embedding=vec,
                )
            )

    with (
        DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_READONLY, base_dir=tmp_path) as ro,
        ro.session() as sess,
    ):
        found = sess.execute(
            sa.select(Experiment).where(Experiment.short_code == "EXP-BACKFILL-0001")
        ).scalar_one()
        assert found.recipe_path == "experiments/arch_v2"
        assert found.idea_embedding is not None and len(found.idea_embedding) == 1536

    lease_mgr = WorkerLeaseManager("wave1-integration-secret")
    token, claims = lease_mgr.issue_token(
        node_id="colab-l4-01",
        connector_kind=ConnectorKind.COLAB_PULL,
        scopes=[WorkerScope.POLL_JOB, WorkerScope.UPLOAD_TELEMETRY],
        run_id="run_wave1_e2e",
    )
    verified = lease_mgr.verify_token(
        token,
        required_scope=WorkerScope.UPLOAD_TELEMETRY,
        required_run_id="run_wave1_e2e",
    )
    assert verified.token_id == claims.token_id
