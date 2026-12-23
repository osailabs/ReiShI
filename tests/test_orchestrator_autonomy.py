"""CPU-only tests for remote DuckDB S3 httpfs, headroom, kernel bench, promotion, and ReishiDaemon."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reishi.common.config import (
    AnalyticsDBConfig,
    ArtifactStoreConfig,
    BareMetalTorchrunConfig,
    ProfileConfig,
    ReishiConfig,
    RSIConfig,
    RunnerConfig,
)
from reishi.common.enums import (
    ExperimentAxis,
    HardwareValidityFlag,
    RunStatus,
    RunTier,
    SchedulePhase,
    StorageMode,
    Verdict,
)
from reishi.orchestrator import (
    PromotionPipeline,
    ReishiDaemon,
    RsiTrajectoryEpisode,
    compute_headroom_attribution,
    evaluate_composition_stacking,
    export_verified_rl_trajectory,
    plan_wsd_cooldown_branch,
    run_kernel_benchmark,
    trigger_wsd_cooldown_via_steering,
)
from reishi.sdk.steering import FileSteeringChannel, SteerAck, SteerActionKind
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    FrontierAnchorCreate,
    RunCreate,
)
from reishi.storage.artifacts import LocalArtifactStore, RetentionPolicy
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.models import AgentReview, OperatorJournal, Run, WatchdogAlert
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.telemetry_query import (
    DuckDBTelemetryReader,
    RemoteS3ParquetConfig,
    SqlSandboxError,
    build_s3_config_statements,
    validate_readonly_sql,
)


def _base_ts(offset_sec: int = 0) -> datetime:
    return datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_sec)


def _seed_archive(
    tmp_path: Path,
    *,
    role: DatabaseRole = DatabaseRole.ORCHESTRATOR,
) -> tuple[DatabaseManager, ArchiveRepository, str, str, str]:
    db_path = tmp_path / "archive.db"
    db = DatabaseManager.from_url(f"sqlite:///{db_path}", role=role)
    db.create_schema()
    archive = ArchiveRepository(db)

    suite_id = "uncheatable_v1"
    snap_id = "snap_v1"
    fp_hash = "fp_h100_001"
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id=suite_id,
            suite_kind="uncheatable",
            manifest_sha256="sha256:manifest",
        )
    )
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id=snap_id,
            name="test_snap",
            tokenizer_id="tok_v1",
            tokenizer_hash="tok_sha",
            total_tokens=10_000_000,
            mixture_spec={"code": 0.5, "math": 0.5},
        )
    )
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash=fp_hash,
            hardware_sku="8xH100-SXM5-80GB",
            gpu_count=8,
            interconnect="nvlink",
            container_digest="sha256:img",
            framework_version="2.6.0",
            driver_or_runtime_version="560",
            dataset_snapshot_id=snap_id,
            tokenizer_hash="tok_sha",
            eval_harness_sha="sha_eval",
            dataloader_seed=123,
        )
    )
    return db, archive, suite_id, snap_id, fp_hash


def _create_exp_and_run(
    archive: ArchiveRepository,
    *,
    run_id: str,
    title: str,
    axis: ExperimentAxis,
    fp_hash: str,
    snap_id: str,
    status: RunStatus = RunStatus.COMPLETED,
    hw_flag: HardwareValidityFlag = HardwareValidityFlag.CLEAN,
    target_tokens: int = 1_000_000,
    hardware_sku: str = "8xH100-SXM5-80GB",
) -> tuple[str, str]:
    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title=title,
            axis=axis,
            hypothesis=f"Hypothesis for {title}",
            minimal_diff_summary=f"Minimal diff for {title}",
            base_git_sha="abc1234",
            config_json={"title": title, "axis": axis.value},
        )
    )
    archive.create_run(
        RunCreate(
            run_id=run_id,
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="bare_metal_torchrun",
            hardware_sku=hardware_sku,
            tier=RunTier.T2_SWEEP,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=target_tokens,
            status=status,
            hardware_validity_flag=hw_flag,
        )
    )
    return exp.experiment_id, run_id


def _add_skeptic_review(
    db: DatabaseManager,
    *,
    run_id: str,
    experiment_id: str,
    verdict: str,
    summary: str = "Skeptic audit note",
) -> None:
    with db.session() as sess:
        sess.add(
            AgentReview(
                run_id=run_id,
                experiment_id=experiment_id,
                reviewer_role="skeptic",
                verdict=verdict,
                checks_json={"flops_verified": verdict == "approve_promotion"},
                objections=[] if verdict == "approve_promotion" else ["suspicious jump"],
                summary=summary,
            )
        )


# ---------------------------------------------------------------------------
# 1. Remote DuckDB S3 httpfs Support
# ---------------------------------------------------------------------------


def test_remote_s3_config_validation_and_env_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_REISHI_AK", raising=False)
    monkeypatch.delenv("TEST_REISHI_SK", raising=False)

    # Bad URI scheme rejected
    bad_uri_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        analytics_db=AnalyticsDBConfig(
            remote_parquet_uri="https://bucket/prefix",
            s3_endpoint="http://127.0.0.1:9000",
            s3_access_key_env="TEST_REISHI_AK",
            s3_secret_key_env="TEST_REISHI_SK",
        ),
    )
    with pytest.raises(ValueError, match="s3://"):
        DuckDBTelemetryReader.from_config(bad_uri_cfg, load_httpfs=False)

    # Missing access key env var names the env var
    missing_ak_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        analytics_db=AnalyticsDBConfig(
            remote_parquet_uri="s3://reishi-bucket/telemetry",
            s3_endpoint="http://127.0.0.1:9000",
            s3_access_key_env="TEST_REISHI_AK",
            s3_secret_key_env="TEST_REISHI_SK",
        ),
    )
    with pytest.raises(ValueError, match="TEST_REISHI_AK"):
        DuckDBTelemetryReader.from_config(missing_ak_cfg, load_httpfs=False)

    # Missing secret key env var names the env var
    monkeypatch.setenv("TEST_REISHI_AK", "minio-ak")
    with pytest.raises(ValueError, match="TEST_REISHI_SK"):
        DuckDBTelemetryReader.from_config(missing_ak_cfg, load_httpfs=False)


def test_remote_s3_ssl_derivation_sql_generation_and_offline_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_REISHI_AK", "test_access")
    monkeypatch.setenv("TEST_REISHI_SK", "test_secret")

    # HTTP -> use_ssl=False, scheme stripped
    http_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        analytics_db=AnalyticsDBConfig(
            remote_parquet_uri="s3://reishi-bucket/prod/telemetry/",
            s3_endpoint="http://minio.tailnet.ts.net:9000/",
            s3_region="us-west-2",
            s3_access_key_env="TEST_REISHI_AK",
            s3_secret_key_env="TEST_REISHI_SK",
        ),
    )
    with DuckDBTelemetryReader.from_config(http_cfg, load_httpfs=False) as reader:
        assert reader.remote_s3 is not None
        assert reader.remote_s3.use_ssl is False
        assert reader.remote_s3.s3_endpoint == "minio.tailnet.ts.net:9000"
        assert reader.remote_s3.url_style == "path"

        sql_stmts = build_s3_config_statements(reader.remote_s3, load_httpfs=True)
        assert sql_stmts[0] == "LOAD httpfs"
        assert "ENDPOINT 'minio.tailnet.ts.net:9000'" in sql_stmts[1]
        assert "REGION 'us-west-2'" in sql_stmts[1]
        assert "USE_SSL false" in sql_stmts[1]
        assert "URL_STYLE 'path'" in sql_stmts[1]

        redacted = reader.get_s3_config_sql(redact_secrets=True)
        assert "test_secret" not in "\n".join(redacted)
        assert "***REDACTED***" in "\n".join(redacted)

        # Public attribute must never persist plaintext credentials
        public_stmts = "\n".join(reader.s3_config_statements)
        assert "test_access" not in public_stmts
        assert "test_secret" not in public_stmts
        assert "***REDACTED***" in public_stmts

        mount_sql = reader.mounted_table_sql["step_metrics"]
        assert "s3://reishi-bucket/prod/telemetry/step_metrics/**/*.parquet" in mount_sql
        assert "hive_partitioning=true" in mount_sql
        assert "union_by_name=true" in mount_sql
        assert "'run_id': 'VARCHAR'" in mount_sql

        # Empty typed Arrow tables allow all views to query cleanly offline
        counts = reader.get_table_row_counts()
        assert counts["step_metrics"] == 0
        assert reader.query_metrics_sql("SELECT * FROM v_run_resource_summary").row_count == 0

    # HTTPS -> use_ssl=True, scheme stripped
    https_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        analytics_db=AnalyticsDBConfig(
            remote_parquet_uri="s3://reishi-bucket/telemetry",
            s3_endpoint="https://s3.amazonaws.com",
            s3_access_key_env="TEST_REISHI_AK",
            s3_secret_key_env="TEST_REISHI_SK",
        ),
    )
    with DuckDBTelemetryReader.from_config(https_cfg, load_httpfs=False) as reader:
        assert reader.remote_s3 is not None
        assert reader.remote_s3.use_ssl is True
        assert reader.remote_s3.s3_endpoint == "s3.amazonaws.com"
        stmts = build_s3_config_statements(reader.remote_s3, load_httpfs=True)
        assert "USE_SSL true" in stmts[1]


def test_remote_s3_missing_files_fallback_and_sql_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb

    remote_cfg = RemoteS3ParquetConfig(
        remote_parquet_uri="s3://demo-bucket/prefix",
        s3_endpoint="http://127.0.0.1:9000",
        s3_region="us-east-1",
        access_key="ak",
        secret_key="sk",
        use_ssl=False,
    )

    class _FakeConn:
        def __init__(self) -> None:
            self._real = duckdb.connect(":memory:")
            self.executed: list[str] = []

        def execute(self, sql: str) -> Any:
            self.executed.append(sql)
            if sql == "LOAD httpfs":
                return None
            if sql.startswith("CREATE OR REPLACE SECRET"):
                return None
            if "read_parquet('s3://" in sql:
                raise duckdb.IOException("No files found that match the pattern s3://...")
            return self._real.execute(sql)

        def register(self, name: str, tbl: Any) -> Any:
            return self._real.register(name, tbl)

        def unregister(self, name: str) -> Any:
            return self._real.unregister(name)

        def interrupt(self) -> None:
            self._real.interrupt()

        def close(self) -> None:
            self._real.close()

    fake = _FakeConn()
    monkeypatch.setattr(duckdb, "connect", lambda *_args, **_kwargs: fake)

    with DuckDBTelemetryReader(remote_s3=remote_cfg, load_httpfs=True) as reader:
        assert any(s == "LOAD httpfs" for s in fake.executed)
        assert any("CREATE OR REPLACE SECRET reishi_s3" in s for s in fake.executed)
        counts = reader.get_table_row_counts()
        assert counts["kernel_benchmarks"] == 0

    # SQL sandbox remains strict
    for bad_sql in (
        "SELECT * FROM read_parquet('s3://demo-bucket/step_metrics/*.parquet')",
        "LOAD httpfs",
        "INSTALL httpfs",
        "SET s3_endpoint = 'evil.example.com'",
        "CREATE OR REPLACE SECRET x (TYPE s3)",
    ):
        with pytest.raises(SqlSandboxError):
            validate_readonly_sql(bad_sql, {"step_metrics", "v_run_resource_summary"})


# ---------------------------------------------------------------------------
# 2. Frontier Headroom Attribution Engine
# ---------------------------------------------------------------------------


def test_headroom_attribution_empty_and_populated(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    parquet_root.mkdir()

    # Empty store -> honest data_sufficient=False
    with DuckDBTelemetryReader(parquet_root) as reader:
        empty_report = compute_headroom_attribution(reader)
        assert empty_report.data_sufficient is False
        assert empty_report.ranked_opportunities == []
        assert set(empty_report.arenas.keys()) == {
            "systems_kernels",
            "precision_stability",
            "optimization",
            "weight_space",
            "data",
            "architecture_attention",
        }

    # Populate all 6 arenas with real Parquet telemetry
    writer = ParquetTelemetryWriter(parquet_root)
    ts = _base_ts()
    writer.write_row(
        "resource_profiles",
        {
            "run_id": "run_h1",
            "step": 100,
            "ts": ts,
            "node_id": "node0",
            "hardware_sku": "8xH100-SXM5-80GB",
            "rank": 0,
            "gpu_sm_util_pct": 52.0,
            "tensor_core_util_pct": 40.0,
            "mfu": 0.28,
            "roofline_regime": "memory",
            "step_time_ms": 1000.0,
            "comm_wait_ms": 220.0,
            "dataloader_stall_ms": 80.0,
            "checkpoint_pause_ms": 10.0,
        },
    )
    writer.write_row(
        "precision_metrics",
        {
            "run_id": "run_h1",
            "step": 100,
            "layer_idx": 4,
            "tensor_role": "activations",
            "numeric_format": "fp8_e4m3",
            "sqnr_db": 15.0,
            "clip_saturation_frac": 0.04,
            "underflow_zero_frac": 0.02,
            "update_swamping_frac": 0.01,
            "precision_gap_bpb": 0.02,
        },
    )
    writer.write_row(
        "layer_metrics",
        {
            "run_id": "run_h1",
            "step": 100,
            "layer_idx": 4,
            "component": "mlp",
            "outlier_kurtosis": 28.0,
        },
    )
    writer.write_row(
        "optimizer_metrics",
        {
            "run_id": "run_h1",
            "step": 100,
            "param_group": "2d_hidden",
            "optimizer_name": "muon",
            "effective_lr": 0.02,
            "grad_update_cos_sim": 0.18,
            "batch_to_gns_ratio": 3.5,
            "ortho_residual_err": 0.05,
        },
    )
    writer.write_row(
        "weight_spectrum_metrics",
        {
            "run_id": "run_h1",
            "step": 100,
            "layer_idx": 2,
            "component": "qkv",
            "effective_rank": 3.2,
            "esd_powerlaw_alpha": 4.9,
            "grad_low_freq_energy_ratio": 0.72,
            "delta2_frob_norm": 0.11,
        },
    )
    writer.write_row(
        "step_metrics",
        {
            "run_id": "run_h1",
            "step": 100,
            "ts": ts,
            "tokens_seen": 500_000,
            "direct_flops": 1.0e17,
            "all_in_flops": 1.0e17,
            "wallclock_gpu_hours": 0.2,
            "train_loss": 2.1,
            "train_bpb": 0.42,
            "val_bpb_overall": 0.55,
            "lr": 3e-4,
            "icl_context_slope": -0.01,
            "calibration_gap": 0.6,
            "decision_tok_nll": 3.6,
            "boilerplate_tok_nll": 0.6,
            "logit_z_loss": 0.08,
        },
    )
    writer.write_rows(
        "corpus_windows",
        [
            {
                "run_id": "run_h1",
                "dataset_snapshot_id": "snap_v1",
                "step_start": 0,
                "step_end": 100,
                "domain": "code",
                "realized_token_share": 0.5,
                "nominal_token_share": 0.5,
                "epoch_num": 0.5,
                "val_loss_slope": -0.08,
            },
            {
                "run_id": "run_h1",
                "dataset_snapshot_id": "snap_v1",
                "step_start": 0,
                "step_end": 100,
                "domain": "web",
                "realized_token_share": 0.5,
                "nominal_token_share": 0.5,
                "epoch_num": 3.2,
                "val_loss_slope": -0.002,
            },
        ],
    )
    writer.flush()

    db, archive, _, _, _ = _seed_archive(tmp_path)
    try:
        with DuckDBTelemetryReader(parquet_root) as reader:
            report = compute_headroom_attribution(reader, archive=archive, run_id="run_h1")
            assert report.data_sufficient is True
            assert len(report.ranked_opportunities) == 6
            scores = [report.arenas[name].score for name in report.ranked_opportunities]
            assert scores == sorted(scores, reverse=True)
            assert report.arenas["systems_kernels"].evidence["roofline_regime"] == "memory"
            assert report.arenas["systems_kernels"].top_drag == "low_mfu"
            assert report.arenas["precision_stability"].top_drag == "clip_saturation"
            assert report.arenas["optimization"].top_drag == "ortho_residual_err"
            assert report.arenas["weight_space"].top_drag == "grokking_onset_candidate"
            assert report.arenas["data"].evidence["steepest_domain"] == "code"
            assert report.arenas["data"].evidence["saturating_domain"] == "web"
            assert report.arenas["architecture_attention"].evidence["avg_decision_bpb"] > (
                report.arenas["architecture_attention"].evidence["avg_boilerplate_bpb"]
            )
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 3. T0_kernel_bench Harness
# ---------------------------------------------------------------------------


def test_kernel_bench_parity_timing_sanitizer_and_parquet(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    writer = ParquetTelemetryWriter(parquet_root)

    rng = np.random.default_rng(42)
    a = rng.standard_normal((64, 64), dtype=np.float32)
    b = rng.standard_normal((64, 64), dtype=np.float32)

    def ref_fn(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = x.astype(np.float64) @ y.astype(np.float64)
        grad = out @ y.astype(np.float64).T
        return out, grad

    def good_cand(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = x @ y
        grad = out @ y.T
        return out, grad

    passed = run_kernel_benchmark(
        run_id="run_kb_pass",
        kernel_name="gemm_test",
        backend="numpy_ref",
        hardware_sku="cpu-test",
        shape_signature="M=64,K=64,N=64",
        dtype="float32",
        reference_fn=ref_fn,
        candidate_fn=good_cand,
        inputs=(a, b),
        flops_per_call=2.0 * 64 * 64 * 64,
        bytes_moved_per_call=3.0 * 64 * 64 * 4,
        peak_tflops=1.0,
        peak_hbm_gbps=100.0,
        warmup_iters=2,
        bench_iters=5,
        sanitizer_cmd=[sys.executable, "-c", "pass"],
        telemetry_writer=writer,
    )
    assert passed.equiv_passed is True
    assert passed.sanitizer_checked is True
    assert passed.sanitizer_passed is True
    assert passed.passed is True
    assert passed.fwd_latency_us is not None and passed.fwd_latency_us > 0.0
    assert passed.bwd_latency_us is None
    assert passed.baseline_latency_us is not None and passed.baseline_latency_us > 0.0
    assert passed.speedup_vs_baseline is not None and passed.speedup_vs_baseline > 0.0
    assert passed.achieved_tflops is not None and passed.achieved_tflops > 0.0
    assert passed.achieved_hbm_gbps is not None and passed.achieved_hbm_gbps > 0.0
    assert passed.roofline_pct is not None and passed.roofline_pct > 0.0

    # Verify Parquet row is readable via DuckDBTelemetryReader
    with DuckDBTelemetryReader(parquet_root) as reader:
        res = reader.query_metrics_sql(
            "SELECT run_id, kernel_name, equiv_passed, sanitizer_passed FROM kernel_benchmarks"
        )
        assert res.row_count == 1
        assert res.rows[0] == ["run_kb_pass", "gemm_test", True, True]

    # Buggy output fails parity
    def buggy_cand(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (x @ y) + 5.0, (x @ y) @ y.T

    buggy = run_kernel_benchmark(
        run_id="run_kb_bug",
        kernel_name="gemm_buggy",
        backend="numpy_ref",
        hardware_sku="cpu-test",
        shape_signature="M=64,K=64,N=64",
        reference_fn=ref_fn,
        candidate_fn=buggy_cand,
        inputs=(a, b),
        warmup_iters=0,
        bench_iters=2,
    )
    assert buggy.equiv_passed is False
    assert buggy.passed is False
    assert any("fwd" in r for r in buggy.failure_reasons)

    # NaN output fails immediately
    def nan_cand(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = x @ y
        out[0, 0] = np.nan
        return out, None  # type: ignore[return-value]

    nan_res = run_kernel_benchmark(
        run_id="run_kb_nan",
        kernel_name="gemm_nan",
        backend="numpy_ref",
        hardware_sku="cpu-test",
        shape_signature="M=64,K=64,N=64",
        reference_fn=ref_fn,
        candidate_fn=nan_cand,
        inputs=(a, b),
        warmup_iters=0,
        bench_iters=1,
    )
    assert nan_res.equiv_passed is False
    assert nan_res.passed is False
    assert any("non-finite" in r for r in nan_res.failure_reasons)

    # Failing sanitizer command fails overall pass
    bad_san = run_kernel_benchmark(
        run_id="run_kb_sanfail",
        kernel_name="gemm_sanfail",
        backend="numpy_ref",
        hardware_sku="cpu-test",
        shape_signature="M=64,K=64,N=64",
        reference_fn=ref_fn,
        candidate_fn=good_cand,
        inputs=(a, b),
        warmup_iters=0,
        bench_iters=1,
        sanitizer_cmd=[sys.executable, "-c", "import sys; sys.exit(1)"],
    )
    assert bad_san.equiv_passed is True
    assert bad_san.sanitizer_checked is True
    assert bad_san.sanitizer_passed is False
    assert bad_san.passed is False


# ---------------------------------------------------------------------------
# 4. Promotion Pipeline, Skeptic Audit, Concurrent Rebase, WSD & RL Export
# ---------------------------------------------------------------------------


def test_promotion_pipeline_skeptic_rebase_drift_and_trajectory(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    traj_dir = tmp_path / "trajectories"
    cfg = ReishiConfig(
        rsi=RSIConfig(
            enable_adversarial_skeptic=True,
            export_verified_rl_trajectories=True,
            transfer_drift_check_every_n_promotions=2,
        )
    )
    pipeline = PromotionPipeline(cfg, db, archive, trajectory_dir=traj_dir)
    curve = {"irreducible_e": 0.25, "scale_a": 12.0, "alpha": 0.12}
    noise = {"bpb_stderr": 0.005}
    try:
        # Role enforcement blocks MCP_OPERATOR
        op_db = DatabaseManager.from_url(
            f"sqlite:///{tmp_path / 'archive.db'}", role=DatabaseRole.MCP_OPERATOR
        )
        op_pipeline = PromotionPipeline(cfg, op_db, ArchiveRepository(op_db))
        with pytest.raises(RolePermissionError):
            op_pipeline.promote_candidate(
                "missing",
                eval_suite_id=suite_id,
                curve_fit_params=curve,
                interpolated_surface={},
                noise_model_params=noise,
                incremental_m_flop=1.2,
                incremental_m_wallclock=1.15,
            )
        op_db.dispose()

        # Run 1: blocked without Skeptic review
        exp1_id, run1_id = _create_exp_and_run(
            archive,
            run_id="run_p1",
            title="Muon + spectral lr",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            fp_hash=fp_hash,
            snap_id=snap_id,
        )
        out_missing = pipeline.promote_candidate(
            run1_id,
            eval_suite_id=suite_id,
            curve_fit_params=curve,
            interpolated_surface={"pts": []},
            noise_model_params=noise,
            incremental_m_flop=1.4,
            incremental_m_wallclock=1.25,
        )
        assert out_missing.promoted is False
        assert "Skeptic" in out_missing.reason

        # Blocked when Skeptic rejects
        _add_skeptic_review(db, run_id=run1_id, experiment_id=exp1_id, verdict="reject_confounded")
        out_rej = pipeline.promote_candidate(
            run1_id,
            eval_suite_id=suite_id,
            curve_fit_params=curve,
            interpolated_surface={"pts": []},
            noise_model_params=noise,
            incremental_m_flop=1.4,
            incremental_m_wallclock=1.25,
        )
        assert out_rej.promoted is False
        assert "reject_confounded" in out_rej.reason

        # Approved by Skeptic -> succeeds as frontier-v001
        _add_skeptic_review(db, run_id=run1_id, experiment_id=exp1_id, verdict="approve_promotion")
        out1 = pipeline.promote_candidate(
            run1_id,
            eval_suite_id=suite_id,
            curve_fit_params=curve,
            interpolated_surface={"pts": []},
            noise_model_params=noise,
            incremental_m_flop=1.4,
            incremental_m_wallclock=1.25,
        )
        assert out1.promoted is True
        assert out1.new_version_tag == "frontier-v001"
        assert out1.waterfall_generation_seq == 1
        assert out1.transfer_drift_check_due is False
        assert out1.trajectory_path is not None
        assert Path(out1.trajectory_path).is_file()

        run1 = archive.get_run(run1_id)
        exp1 = archive.get_experiment(exp1_id)
        assert run1 is not None and run1.artifact_retention_policy == "frontier_permanent"
        assert run1.is_pareto_frontier is True
        assert exp1 is not None and exp1.verdict == Verdict.CONFIRMED.value

        # Run 2 raced against stale parent_anchor_id=None -> requires eta_stack check
        exp2_id, run2_id = _create_exp_and_run(
            archive,
            run_id="run_p2",
            title="FP8 fused MLP kernel",
            axis=ExperimentAxis.KERNELS,
            fp_hash=fp_hash,
            snap_id=snap_id,
        )
        _add_skeptic_review(db, run_id=run2_id, experiment_id=exp2_id, verdict="approve_promotion")

        # Missing observed_combined_m_flop -> blocked
        out_need_comp = pipeline.promote_candidate(
            run2_id,
            eval_suite_id=suite_id,
            curve_fit_params=curve,
            interpolated_surface={},
            noise_model_params=noise,
            incremental_m_flop=1.3,
            incremental_m_wallclock=1.3,
            parent_anchor_id=None,
        )
        assert out_need_comp.promoted is False
        assert out_need_comp.composition_check is not None
        assert out_need_comp.composition_check.required is True

        # Destructive interference (eta_stack = 1.2 / (1.4 * 1.3) = 0.659 < 0.80) -> blocked
        out_destr = pipeline.promote_candidate(
            run2_id,
            eval_suite_id=suite_id,
            curve_fit_params=curve,
            interpolated_surface={},
            noise_model_params=noise,
            incremental_m_flop=1.3,
            incremental_m_wallclock=1.3,
            parent_anchor_id=None,
            observed_combined_m_flop=1.20,
        )
        assert out_destr.promoted is False
        assert out_destr.composition_check is not None
        assert out_destr.composition_check.eta_stack is not None
        assert out_destr.composition_check.eta_stack < 0.80

        # Constructive stacking (eta_stack = 1.75 / (1.4 * 1.3) = 0.961 >= 0.80) -> promoted!
        out2 = pipeline.promote_candidate(
            run2_id,
            eval_suite_id=suite_id,
            curve_fit_params=curve,
            interpolated_surface={},
            noise_model_params=noise,
            incremental_m_flop=1.3,
            incremental_m_wallclock=1.3,
            parent_anchor_id=None,
            observed_combined_m_flop=1.75,
        )
        assert out2.promoted is True
        assert out2.new_version_tag == "frontier-v002"
        assert out2.waterfall_generation_seq == 2
        assert out2.transfer_drift_check_due is True
        assert out2.composition_check is not None and out2.composition_check.passed is True

        # Validate waterfall cumulative product
        wf = archive.get_multiplier_waterfall()
        assert len(wf) == 2
        assert wf[1].cumulative_m_flop == pytest.approx(1.4 * 1.3)

        # Validate exported JSONL RL trajectories
        traj_lines = Path(out2.trajectory_path).read_text(encoding="utf-8").strip().splitlines()  # type: ignore[arg-type]
        assert len(traj_lines) == 2
        ep = RsiTrajectoryEpisode.model_validate(json.loads(traj_lines[-1]))
        assert ep.run_id == run2_id
        assert ep.verdict == "confirmed"
        assert ep.m_flop == pytest.approx(1.3)

        # Standalone helpers
        comp = evaluate_composition_stacking(1.5, 1.2, 1.7)
        assert comp.passed is True
        manual_ep = export_verified_rl_trajectory(
            archive, run1_id, tmp_path / "manual_traj.jsonl"
        )
        assert manual_ep.run_id == run1_id
    finally:
        db.dispose()


def test_wsd_cooldown_plan_and_steering(tmp_path: Path) -> None:
    spec = plan_wsd_cooldown_branch(
        parent_run_id="trunk_001",
        fork_step=5000,
        checkpoint_uri="s3://bucket/ckpts/trunk_001_s5000",
        total_trunk_tokens=1_000_000,
        cooldown_frac=0.12,
    )
    assert spec.cooldown_tokens == 120_000
    assert spec.branch_run_id.startswith("trunk_001_wsd_s5000_")

    channel = FileSteeringChannel(tmp_path / "control", "trunk_001")
    cmd_path = trigger_wsd_cooldown_via_steering(channel, spec)
    assert cmd_path.is_file()

    polled = channel.poll_commands()
    assert len(polled) == 1
    assert polled[0].action == SteerActionKind.FORK_WSD_COOLDOWN
    assert polled[0].payload["cooldown_tokens"] == 120_000


# ---------------------------------------------------------------------------
# 5. Decoupled ReishiDaemon
# ---------------------------------------------------------------------------


def test_reishi_daemon_reap_gc_prune_and_run_forever(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    artifact_root = tmp_path / "artifacts"
    control_root = tmp_path / "control"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(artifact_root)

    cfg = ReishiConfig(
        artifact_store=ArtifactStoreConfig(
            local_root=str(artifact_root),
            min_free_disk_gb=50.0,
            gc_refuted_run_checkpoints_after_hours=0,
        ),
        runner=RunnerConfig(
            bare_metal_torchrun=BareMetalTorchrunConfig(deadlock_hang_timeout_sec=300)
        ),
    )

    now = _base_ts(1000)

    try:
        # 1. Seed a stale deadlocked run
        _, dead_run_id = _create_exp_and_run(
            archive,
            run_id="run_deadlock",
            title="Stuck NCCL run",
            axis=ExperimentAxis.SYSTEMS_DISTRIBUTED,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING,
        )
        with db.session() as sess:
            dead_run = sess.get(Run, dead_run_id)
            assert dead_run is not None
            dead_run.started_at = now - timedelta(seconds=900)
            dead_run.heartbeat_at = now - timedelta(seconds=600)

        # 2. Seed an active frontier anchor and a clearly losing in-flight run past grace period
        _, anchor_run_id = _create_exp_and_run(
            archive,
            run_id="run_anchor",
            title="Anchor baseline",
            axis=ExperimentAxis.ARCHITECTURE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.COMPLETED,
        )
        archive.promote_frontier_anchor(
            FrontierAnchorCreate(
                version_tag="frontier-v001",
                fingerprint_hash=fp_hash,
                hardware_sku="8xH100-SXM5-80GB",
                eval_suite_id=suite_id,
                axis_type="direct_flops",
                schedule_phase="decayed",
                promoted_from_run_id=anchor_run_id,
                curve_fit_params={"e": 0.2, "a": 10.0, "alpha": 0.1},
                interpolated_surface={},
                noise_model_params={"stderr": 0.005},
            )
        )

        _, losing_run_id = _create_exp_and_run(
            archive,
            run_id="run_losing",
            title="Clearly losing arch",
            axis=ExperimentAxis.ARCHITECTURE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING,
            target_tokens=1_000_000,
        )
        with db.session() as sess:
            losing_run = sess.get(Run, losing_run_id)
            assert losing_run is not None
            losing_run.started_at = now - timedelta(seconds=60)
            losing_run.heartbeat_at = now - timedelta(seconds=5)

        writer = ParquetTelemetryWriter(parquet_root)
        writer.write_row(
            "step_metrics",
            {
                "run_id": losing_run_id,
                "step": 400,
                "ts": now,
                "tokens_seen": 400_000,  # 40% progress (past 25% slow-warmup grace)
                "direct_flops": 1.0e17,
                "all_in_flops": 1.0e17,
                "wallclock_gpu_hours": 0.1,
                "train_loss": 4.2,
                "train_bpb": 0.85,
                "val_bpb_overall": 0.90,  # far worse than anchor prediction ~0.40
                "lr": 1e-4,
                "frontier_delta_slope": 0.02,  # diverging, not catching up
                "frontier_z_score": 8.5,
            },
        )
        writer.flush()

        # 3. Seed ephemeral vs frontier_permanent artifacts
        artifact_store.put_bytes(
            "runs/run_tmp/ckpt_ephemeral.bin",
            b"ephemeral-data" * 100,
            retention_policy=RetentionPolicy.EPHEMERAL,
            run_id="run_tmp",
            kind="checkpoint",
        )
        artifact_store.put_bytes(
            "runs/run_anchor/ckpt_perm.bin",
            b"permanent-data" * 100,
            retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
            run_id="run_anchor",
            kind="checkpoint",
        )

        with DuckDBTelemetryReader(parquet_root) as reader:
            daemon = ReishiDaemon(
                cfg,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                control_root=control_root,
            )
            tick1 = daemon.run_once(now=now, current_free_disk_gb=10.0)
            assert tick1.errors == []
            assert dead_run_id in tick1.reaped_runs
            assert losing_run_id in tick1.pruned_runs
            assert "runs/run_tmp/ckpt_ephemeral.bin" in tick1.gc_deleted_artifacts
            assert "runs/run_anchor/ckpt_perm.bin" not in tick1.gc_deleted_artifacts
            assert tick1.gc_freed_bytes > 0
            assert "daily_gpu_hours_used" in tick1.budget_status

            # Permanent artifact preserved on disk
            assert artifact_store.verify("runs/run_anchor/ckpt_perm.bin") is True

            # Deadlocked run updated in DB + WatchdogAlert emitted
            dead_after = archive.get_run(dead_run_id)
            assert dead_after is not None
            assert dead_after.status == RunStatus.FAILED.value
            assert dead_after.exit_classification == "nccl_deadlock"

            with db.session() as sess:
                alerts = list(sess.query(WatchdogAlert).all())
                assert any(a.category == "deadlock_killed" for a in alerts)
                assert any(a.category == "disk_pressure" for a in alerts)
                journal = list(sess.query(OperatorJournal).all())
                assert any(j.action_type == "run_steered" for j in journal)

            # FileSteeringChannel received PRUNE command
            channel = FileSteeringChannel(control_root, losing_run_id)
            cmds = channel.poll_commands()
            assert len(cmds) == 1
            assert cmds[0].action == SteerActionKind.PRUNE

            # Second tick does NOT send duplicate PRUNE command
            tick2 = daemon.run_once(now=now + timedelta(seconds=5), current_free_disk_gb=200.0)
            assert tick2.pruned_runs == []
            assert channel.poll_commands() == []

            # Acknowledge PRUNE and verify a fresh ReishiDaemon instance does NOT re-issue PRUNE
            channel.write_ack(
                SteerAck(
                    command_id=cmds[0].command_id,
                    run_id=losing_run_id,
                    action=SteerActionKind.PRUNE,
                    accepted=True,
                    step=400,
                )
            )
            fresh_daemon = ReishiDaemon(
                cfg,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                control_root=control_root,
            )
            tick_after_restart = fresh_daemon.run_once(
                now=now + timedelta(seconds=10), current_free_disk_gb=200.0
            )
            assert tick_after_restart.pruned_runs == []
            assert channel.poll_commands() == []

            # run_forever executes cleanly for max_ticks=2
            reports = daemon.run_forever(interval_sec=0.01, max_ticks=2)
            assert len(reports) == 2
    finally:
        db.dispose()
