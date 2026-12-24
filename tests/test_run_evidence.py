"""Exercise real archive, SDK, Parquet, daemon, export and MCP boundaries on CPU."""

from __future__ import annotations

import asyncio
import io
import json
import math
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mcp import types as mcp_types

from reishi.common.config import ReishiConfig
from reishi.common.flops import PowerLawFrontier, nll_to_bpb, nll_to_log_ppl
from reishi.connectors.auto_ingest import (
    IngestArtifactInput,
    UniversalAutoIngester,
    parse_artifacts_to_bundle,
)
from reishi.corpus.dataset_export import DatasetExportOptions, RsiDatasetExporter
from reishi.eval.pretrain_eval_adapter import PretrainEvalAdapter
from reishi.mcp import ReishiMcpService, create_mcp_server
from reishi.orchestrator.daemon import ReishiDaemon
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.multi_agent import MultiAgentOrchestrator
from reishi.orchestrator.promotion import PromotionPipeline
from reishi.sdk.session import TrainingTelemetrySession
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EvalSuiteCreate,
    FrontierAnchorCreate,
    RunSummaryUpdate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.integrity_logs import read_integrity_events
from reishi.storage.mcp_traces import read_mcp_traces
from reishi.storage.models import DatasetSnapshot, EvalSuite
from reishi.storage.parquet_schemas import normalize_rows_to_table
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.run_evidence import load_run_evidence
from reishi.storage.telemetry_query import DuckDBTelemetryReader

CFG = ReishiConfig()
AXES: dict[str, Any] = dict(
    tokens_seen=100, direct_flops=6000.0, all_in_flops=6100.0, wallclock_gpu_hours=0.1
)


@pytest.fixture
def db(tmp_path: Path) -> Iterator[DatabaseManager]:
    database = DatabaseManager.from_config(CFG, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    database.create_schema()
    try:
        yield database
    finally:
        database.dispose()


def _artifact(run_id: str, **fields: Any) -> IngestArtifactInput:
    return IngestArtifactInput(
        filename="metrics.json",
        content=json.dumps({"run_id": run_id, "title": run_id, "status": "completed", **fields}),
    )


def _session(root: Path, run_id: str) -> TrainingTelemetrySession:
    return TrainingTelemetrySession(
        CFG,
        run_id=run_id,
        base_dir=root,
        auto_flush=False,
        probe_gpu=False,
        register_wakeup=False,
        frontier=PowerLawFrontier(0.1, 1, 0.2),
    )


def test_mixed_schema_and_training_only_logs(tmp_path: Path) -> None:
    # Old Parquet segments have required training metrics. New sparse rows must coexist.
    root = tmp_path / CFG.analytics_db.local_parquet_root
    old = normalize_rows_to_table(
        "step_metrics",
        [
            dict(
                run_id="training",
                step=1,
                ts=datetime.now(UTC),
                train_loss=2.0,
                train_bpb=0.7,
                lr=0.01,
                **AXES,
            ),
        ],
    )
    for name in ("train_bpb", "train_loss", "lr", "wallclock_gpu_hours"):
        index = old.schema.get_field_index(name)
        old = old.set_column(index, old.schema.field(name).with_nullable(False), old.column(index))
    path = root / "step_metrics" / "run_id=training" / "old.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(old, path)
    with _session(tmp_path, "training") as sdk:
        row = sdk.log_step(2, train_loss=1.8, lr=0.01, **AXES)
        assert row["train_bpb"] is None and row["frontier_delta_bpb"] is None
        row = sdk.log_step(3, train_loss=1.7, train_bpb=0.6, lr=0.01, **AXES)
        assert row["live_m_flop_est"] is None
    with DuckDBTelemetryReader(root) as reader:
        assert reader.query_metrics_sql(
            "SELECT train_bpb FROM step_metrics ORDER BY step"
        ).rows == [
            [0.7],
            [None],
            [0.6],
        ]
        assert reader.get_frontier_bpb_points().rows == []
    bundle, _ = parse_artifacts_to_bundle(
        [
            _artifact(
                "logs",
                steps=[
                    {"step": 1, "train_loss": 1.9, "tokens_seen": 120, "pred_entropy": 1.4},
                    {"step": 2, "train_bpb": 0.54, "direct_flops": 1e12},
                ],
            )
        ]
    )
    assert bundle.step_metrics[0]["train_bpb"] is None
    assert bundle.step_metrics[0]["pred_entropy"] == 1.4
    assert bundle.step_metrics[0]["direct_flops"] == 0
    assert bundle.step_metrics[1]["train_loss"] is None
    assert bundle.step_metrics[1]["lr"] is None
    assert bundle.final_uncheatable_bpb is None and bundle.eval_results == []


def test_eval_checks_contexts_and_frontier_units(tmp_path: Path) -> None:
    with _session(tmp_path, "sdk") as sdk:
        args: dict[str, Any] = dict(**AXES, domain="overall", eval_suite_id="uncheatable_v1")
        totals: dict[str, Any] = dict(nll_sum=23.5, byte_count=42, token_count=13)
        with pytest.raises(ValueError, match="byte_count"):
            sdk.log_eval(0, metric_name="bpb", nll_sum=10, byte_count=0, **args)
        sdk.log_eval(1, metric_name="bpb", **totals, **args)
        sdk.log_eval(1, metric_name="log_ppl", **totals, **args)
        sdk.log_eval(2, metric_name="log_ppl", ci_low=1.7, ci_high=1.9, **totals, **args)
        sdk.log_eval(3, metric_name="bpb", value=0.3, nll_sum=23, byte_count=0, **args)
        sdk.log_eval(4, metric_name="bpb", value=0.3, n_samples=0, ci_low=2, ci_high=1, **args)
        sdk.log_eval(5, metric_name="acc", value=0.8, **args)
        sdk.log_eval(6, metric_name="log_ppl", value=0.32, **totals, **args)
        sdk.log_eval(7, metric_name="log_ppl", value=math.inf, **args)
        for step, value, length in [(8, 1.1, 128), (8, 1.2, 256), (9, 1.2, 128), (9, 1.3, 128)]:
            sdk.log_eval(step, metric_name="bpb", value=value, eval_context_len=length, **args)
    with DuckDBTelemetryReader.from_config(CFG, base_dir=tmp_path) as reader:
        rows = reader.query_metrics_sql(
            "SELECT metric_name, value, recomputed_value FROM v_eval_evidence WHERE step = 1 "
            "ORDER BY metric_name"
        ).rows
        for row, expected in zip(
            rows, (nll_to_bpb(23.5, 42), nll_to_log_ppl(23.5, 13)), strict=True
        ):
            assert row[1] == pytest.approx(expected)
            assert row[2] == pytest.approx(expected)
        assert reader.query_metrics_sql(
            "SELECT step, ci_low, ci_high FROM v_frontier_bpb_vs_flops WHERE step <= 2 ORDER BY step"
        ).rows == [[1, None, None], [2, None, None]]
        stats = load_run_evidence(reader, ["sdk"])["sdk"]
        assert stats.eval_consistent == 3
        assert stats.eval_invalid == 2
        assert stats.eval_mismatches == stats.eval_invalid_metadata == stats.eval_unsupported == 1
        assert stats.conflicting_eval_keys == 1
        assert stats.eval_missing_totals == 5
        assert stats.rows_by_table["eval_results"] == 12


def test_ingest_preserves_protocol_and_authoritative_registry(
    tmp_path: Path, db: DatabaseManager
) -> None:
    repo = ArchiveRepository(db)
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="uncheatable_v1",
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
        )
    )
    repo.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="known",
            name="Known",
            tokenizer_id="bpe",
            tokenizer_hash="b" * 64,
            total_tokens=1000,
            mixture_spec={"code": 1.0},
        )
    )
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    base = dict(
        step=2,
        metric_name="bpb",
        nll_sum=100 * math.log(2),
        byte_count=100,
        value=1.0,
        n_samples=10,
        ci_low=0.7,
        ci_high=1.3,
        **AXES,
    )

    def import_eval(length: int) -> int:
        result = ingest.ingest_artifacts(
            [
                _artifact(
                    "protocol",
                    dataset_snapshot_id="known",
                    eval_suite_id="uncheatable_v1",
                    eval_results=[dict(base, eval_context_len=length)],
                )
            ]
        )
        return result.eval_results_written

    assert import_eval(512) == 1
    assert import_eval(1024) == 1
    assert import_eval(1024) == 0
    with db.session() as session:
        suite_row = session.get(EvalSuite, "uncheatable_v1")
        snap_row = session.get(DatasetSnapshot, "known")
        assert suite_row is not None and suite_row.manifest_sha256 == "a" * 64
        assert snap_row is not None and snap_row.tokenizer_hash == "b" * 64
    with DuckDBTelemetryReader.from_config(CFG, base_dir=tmp_path) as reader:
        assert reader.query_metrics_sql(
            "SELECT eval_context_len, n_samples, ci_low, ci_high FROM eval_results ORDER BY 1"
        ).rows == [[512, 10, 0.7, 1.3], [1024, 10, 0.7, 1.3]]
        assert load_run_evidence(reader, ["protocol"])["protocol"].conflicting_eval_keys == 0


def test_sdk_daemon_mcp_and_export_agree(tmp_path: Path, db: DatabaseManager) -> None:
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    ingest.ingest_artifacts([_artifact("evidence", axis="attention", m_flop=1.2, **AXES)])
    with DuckDBTelemetryReader.from_config(CFG, base_dir=tmp_path) as reader:
        daemon = ReishiDaemon(CFG, db=db, base_dir=tmp_path, telemetry_reader=reader)
        with _session(tmp_path, "evidence") as sdk:
            for step in range(1, 4):
                sdk.log_step(
                    step,
                    train_loss=2.0 / step,
                    lr=0.001,
                    **AXES,
                    extra_fields={
                        "tokens_per_sec_per_gpu": step * 100,
                        "grad_norm_global": float(step),
                    },
                )
            args: dict[str, Any] = dict(eval_suite_id="uncheatable_v1", domain="overall", **AXES)
            sdk.log_eval(1, metric_name="bpb", nll_sum=32, byte_count=100, **args)
            sdk.log_eval(2, metric_name="log_ppl", value=0.1, nll_sum=70, token_count=100, **args)
            sdk.log_eval(3, metric_name="bpb", value=0.32, **args)
            sdk.writer.write_row(
                "layer_metrics",
                dict(
                    run_id="evidence",
                    step=1,
                    layer_idx=0,
                    component="attn",
                    grad_norm=0.12,
                ),
            )
        for _ in range(2):
            tick = daemon.run_once(current_free_disk_gb=100.0)
            assert tick.errors == []
            assert tick.integrity_critical_count >= 1
        records = read_integrity_events(CFG, base_dir=tmp_path, include_remote=False)
        snapshots = [e for e in records if e.event_kind == "telemetry_snapshot"]
        assert len(snapshots) == 1 and snapshots[0].source == "daemon_tick"
        facts = snapshots[0].evidence["telemetry"]
        assert facts["rows_by_table"]["layer_metrics"] == 1
        assert facts["median_tokens_per_sec_per_gpu"] == 200
        assert facts["p95_grad_norm"] == pytest.approx(2.9)
        assert (
            facts["eval_consistent"]
            == facts["eval_mismatches"]
            == facts["eval_missing_totals"]
            == 1
        )
        finding = next(e for e in records if e.rule_id == "TELEM_EVAL_ARITHMETIC_MISMATCH")
        assert finding.evidence["example"]["step"] == 2
        assert finding.evidence["example"]["recomputed_value"] == 0.7
        review = MultiAgentOrchestrator(
            CFG, db, ArchiveRepository(db)
        ).run_adversarial_skeptic_audit(
            "evidence",
            telemetry_reader=reader,
        )
        assert review.verdict == "reject_confounded"
        assert "causality_passed" in review.unobserved_checks
        assert "precision_healthy" not in review.checks_json
        assert not review.checks_json["eval_arithmetic_consistent"]

    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        server = create_mcp_server(CFG, base_dir=tmp_path, service=svc)
        response = asyncio.run(
            server.call_tool("get_run_evidence", {"run_id": "evidence", "limit": 1})
        )
        assert isinstance(response, mcp_types.CallToolResult)
        first_block = response.content[0]
        assert isinstance(first_block, mcp_types.TextContent)
        first = json.loads(first_block.text)
        assert first["coverage"] == facts and first["rows"][0]["step"] == 3
        assert first["provenance"]["eval_harness_sha"] is None
        assert first["registered_suites_on_page"]["uncheatable_v1"]["manifest_sha256"] is None
        second = svc.get_run_evidence("evidence", limit=1, offset=first["next_offset"])
        assert second["rows"][0]["step"] == 2
        issues = svc.get_run_evidence("evidence", issues_only=True, domain="overall")
        assert issues["row_count"] == 1 and issues["rows"][0]["arithmetic_status"] == "mismatch"
        assert (
            svc.get_run_evidence("evidence", table="layer_metrics")["rows"][0]["grad_norm"] == 0.12
        )
        assert (
            svc.get_run_evidence("evidence", table="step_metrics", start_step=2)["row_count"] == 2
        )
        with pytest.raises(ValueError):
            svc.get_run_evidence("evidence", table="step_metrics", issues_only=True)
        with pytest.raises(LookupError):
            svc.get_run_evidence("missing' OR 1=1 --")
        assert svc.get_run_digest("evidence")["integrity_audit"]["telemetry_evidence"] == facts
        assert svc.evaluate_scaling_decision("evidence")["recommendation"] == "review_evaluation"
        ctx, _ = svc.get_research_context()
        assert ctx["integrity_guard"]["telemetry"]["conflict_run_ids"] == ["evidence"]
    traces = read_mcp_traces(CFG, base_dir=tmp_path, include_remote=False)
    assert traces[0].tool_name == "get_run_evidence" and traces[0].tool_category == "observe"
    exporter = RsiDatasetExporter(CFG, db=db, base_dir=tmp_path)
    try:
        data, _, _, summary = exporter.serialize_export("zip")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            signals = [json.loads(line) for line in archive.read("run_evidence.jsonl").splitlines()]
            trajectory = next(r for r in signals if r["record_type"] == "run_trajectory")
            assert trajectory["signal_polarity"] == "neutral"
            assert trajectory["labels"]["telemetry_evidence"] == facts
            assert any(r["record_type"] == "telemetry_snapshot" for r in signals)
            assert summary.counts_by_record_type["raw_layer_metrics"] == 1
            assert summary.raw_telemetry_rows == 7
            assert b'"arithmetic_status":"mismatch"' in archive.read("raw_telemetry.jsonl")
            assert b'"eval_mismatches":1' in archive.read("sft_messages.jsonl")
    finally:
        exporter.close()


def test_axis_limits_counts_and_raw_identity(tmp_path: Path, db: DatabaseManager) -> None:
    ingester = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    for run_id, axis in [("a", "attention"), ("b", "architecture")]:
        ingester.ingest_artifacts([_artifact(run_id, axis=axis, **AXES)])
    with ParquetTelemetryWriter(tmp_path / CFG.analytics_db.local_parquet_root) as writer:
        for rid in ("a", "b"):
            for step in (1, 2):
                writer.write_row(
                    "layer_metrics",
                    dict(
                        run_id=rid,
                        step=step,
                        layer_idx=0,
                        component="attn",
                        grad_norm=0.12,
                    ),
                )
                writer.write_row(
                    "loss_anomalies",
                    dict(
                        run_id=rid,
                        step=step,
                        ts=datetime.now(UTC),
                        anomaly_type="loss_spike",
                    ),
                )
                writer.write_row(
                    "kernel_benchmarks",
                    dict(
                        run_id=rid,
                        ts=datetime.now(UTC),
                        kernel_name="op",
                        backend="cpu",
                        hardware_sku="cpu",
                        shape_signature=str(step),
                    ),
                )
    exporter = RsiDatasetExporter(CFG, db=db, base_dir=tmp_path)
    try:
        for negative, neutral, expected in [
            (True, True, 3),
            (True, False, 1),
            (False, True, 2),
            (False, False, 0),
        ]:
            options = DatasetExportOptions(
                axis="architecture",
                include_negative=negative,
                include_neutral=neutral,
                max_raw_rows_per_table=1,
            )
            payload = exporter.build_dataset(options)
            summary = exporter.get_summary(options)
            assert summary.raw_telemetry_rows == len(payload.raw_records) == expected
            assert summary.model_dump(exclude={"generated_at"}) == payload.summary.model_dump(
                exclude={"generated_at"}
            )
            assert all(rec.raw["run_id"] == "b" for rec in payload.raw_records)
            for signal in payload.signals:
                if signal.record_type in ("kernel_benchmark", "loss_anomaly_forensics"):
                    assert signal.raw["run_id"] == "b"
        selected = exporter.build_dataset(DatasetExportOptions(axis="architecture"))
        all_records = exporter.build_dataset()
        assert len({rec.record_id for rec in all_records.raw_records}) == 12
        assert {rec.record_id for rec in selected.raw_records} == {
            rec.record_id for rec in all_records.raw_records if rec.raw["run_id"] == "b"
        }
    finally:
        exporter.close()


def test_domain_comparison_and_failed_checks(tmp_path: Path, db: DatabaseManager) -> None:
    base = dict(step=10, metric_name="bpb", **AXES)
    ingester = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    ingester.ingest_artifacts(
        [
            _artifact(
                "domains",
                final_uncheatable_bpb=1.0,
                m_flop=1.5,
                eval_results=[
                    dict(base, domain="math", value=0.3),
                    dict(base, domain="overall", value=1.0),
                    dict(base, domain="code", value=0.7, step=11),
                ],
            )
        ]
    )
    repo = ArchiveRepository(db)
    with DuckDBTelemetryReader.from_config(CFG, base_dir=tmp_path) as reader:
        auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=CFG, base_dir=tmp_path)
        initial = auditor.audit_run("domains")
        assert initial.critical_count == 0
        repo.update_run(
            "domains",
            RunSummaryUpdate(
                causality_check_passed=True,
                preflight_report={
                    "env": {"REISHI_WORKER_TOKEN": "never-export-me"},
                    "checks": [
                        {"name": "future_token_causality", "passed": False},
                        {"name": "finite_gradients", "skipped": True, "passed": True},
                    ],
                },
            ),
        )
        audit = auditor.audit_run("domains")
        failed = next(f for f in audit.findings if f.rule_id == "METH_FAILED_PREFLIGHT")
        assert failed.evidence["failed_checks"] == ["future_token_causality"]
        assert audit.trust_status == "suspect"
        auditor.close()
        reviewer = MultiAgentOrchestrator(CFG, db, repo)
        review = reviewer.run_adversarial_skeptic_audit("domains", telemetry_reader=reader)
        assert review.verdict == "reject_confounded"
        assert review.checks_json["causality_passed"] is False
        assert "preflight.finite_gradients" not in review.checks_json
        assert "eval_arithmetic_consistent" in review.unobserved_checks
        exporter = RsiDatasetExporter(CFG, db=db, base_dir=tmp_path, telemetry_reader=reader)
        data, *_ = exporter.serialize_export("jsonl", DatasetExportOptions(include_raw=False))
        assert b"never-export-me" not in data
        run = next(
            r for r in map(json.loads, data.splitlines()) if r["record_type"] == "run_trajectory"
        )
        assert run["signal_polarity"] == "neutral"
        assert run["provenance"]["recorded_checks"] == {"future_token_causality": False}
    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        decision = svc.evaluate_scaling_decision("domains")
        assert decision["recommendation"] == "review_preflight"
        assert decision["failed_checks"] == ["future_token_causality"]
        svc.submit_skeptic_review(
            idempotency_key="manual",
            run_id="domains",
            experiment_id=review.experiment_id,
            verdict="approve_promotion",
            checks_json={},
            summary="Manual approval",
        )
        result = svc.request_promotion(
            idempotency_key="preflight", run_id="domains", summary="Request a promotion"
        )
        assert not result["accepted"] and result["blocked_reason"] == "failed_preflight"
    outcome = PromotionPipeline(CFG, db, repo).promote_candidate(
        "domains",
        eval_suite_id="uncheatable_v1",
        curve_fit_params={},
        interpolated_surface={},
        noise_model_params={},
        incremental_m_flop=1.5,
        incremental_m_wallclock=1.2,
    )
    assert not outcome.promoted and "future_token_causality" in outcome.reason


def test_replay_scan_and_audit_over_detail_limit(tmp_path: Path, db: DatabaseManager) -> None:
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    ingest.ingest_artifacts([_artifact("long", **AXES)])
    root = tmp_path / CFG.analytics_db.local_parquet_root
    path = root / "step_metrics" / "run_id=long" / "steps.parquet"
    path.parent.mkdir(parents=True)
    n = 50_001
    row = normalize_rows_to_table(
        "step_metrics", [dict(run_id="long", step=0, ts=datetime.now(UTC), train_loss=1.0, **AXES)]
    )
    table = row.take(pa.array([0] * n))
    index = table.schema.get_field_index("step")
    table = table.set_column(index, table.schema.field(index), pa.array(range(1, n + 1)))
    pq.write_table(table, path)
    steps = [dict(step=step, train_loss=1.0, **AXES) for step in (1, n, n + 1)]
    report = ingest.ingest_artifacts([_artifact("long", steps=steps)], dry_run=True)
    assert report.step_metrics_written == 1
    with DuckDBTelemetryReader(root) as reader:
        auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=CFG, base_dir=tmp_path)
        try:
            summary = auditor.audit_run("long", log_events=False)
        finally:
            auditor.close()
        assert summary.telemetry_evidence is not None
        assert (
            summary.telemetry_evidence.distinct_steps == summary.telemetry_evidence.last_step == n
        )
        finding = next(f for f in summary.findings if f.rule_id == "TELEM_INCOMPLETE_SCAN")
        assert finding.evidence["incomplete_tables"] == ["step_metrics"]
    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        page = svc.get_run_evidence("long", table="step_metrics", limit=1)
        assert page["rows"][0]["step"] == n
        assert page["coverage"]["distinct_steps"] == n


def test_import_totals_and_replay_different_suites_and_claims(
    tmp_path: Path, db: DatabaseManager
) -> None:
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    totals = dict(step=5, nll_sum=10.0, byte_count=50, token_count=25, **AXES)
    metrics = [dict(metric_name=metric, **totals) for metric in ("log_ppl", "bpb")]
    artifact = _artifact(
        "suites", eval_suite_id="uncheatable_v1", eval_context_len=512, eval_results=metrics
    )
    assert ingest.ingest_artifacts([artifact]).eval_results_written == 2
    assert ingest.ingest_artifacts([artifact]).eval_results_written == 0
    other = _artifact(
        "suites", eval_suite_id="uncheatable_v2", eval_context_len=512, eval_results=metrics
    )
    assert ingest.ingest_artifacts([other]).eval_results_written == 2
    claim = _artifact(
        "suites",
        eval_suite_id="uncheatable_v2",
        eval_context_len=512,
        eval_results=[dict(metrics[1], value=0.1)],
    )
    assert ingest.ingest_artifacts([claim]).eval_results_written == 1
    assert ingest.ingest_artifacts([claim]).eval_results_written == 0
    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        report = svc.get_run_evidence("suites", eval_suite_id="uncheatable_v2", issues_only=True)
        assert report["coverage"]["eval_consistent"] == 4
        assert report["coverage"]["conflicting_eval_keys"] == 1
        assert report["coverage"]["eval_mismatches"] == 1
        assert report["row_count"] == 2
        assert all(row["eval_context_len"] == 512 for row in report["rows"])
        assert all(
            row["recomputed_value"] == pytest.approx(nll_to_bpb(10, 50)) for row in report["rows"]
        )
        svc.submit_skeptic_review(
            idempotency_key="approve",
            run_id="suites",
            experiment_id=report["provenance"]["experiment_id"],
            verdict="approve_promotion",
            checks_json={},
            summary="Review",
        )
        result = svc.request_promotion(idempotency_key="conflict", run_id="suites", summary="Check")
        assert not result["accepted"] and result["blocked_reason"] == "conflicting_evaluation"
    bundle, _ = parse_artifacts_to_bundle(
        [
            _artifact(
                "ambiguous",
                steps=[dict(step=5, train_loss=1.0, **AXES)],
                eval_results=[dict(metrics[1], eval_suite_id=s) for s in ("suite_a", "suite_b")],
            )
        ]
    )
    assert bundle.step_metrics[0]["val_bpb_overall"] is None
    assert bundle.final_uncheatable_bpb is None


def test_adapter_keeps_explicit_claims_with_loss_totals(tmp_path: Path) -> None:
    path = tmp_path / "eval.json"
    entry = dict(nll_sum=10.0, byte_count=50, token_count=25, bpb=0.1, log_ppl=0.2)
    path.write_text(json.dumps({"domains": {"code": entry}}), encoding="utf-8")
    rows = PretrainEvalAdapter.parse_pretrain_eval_json(path, run_id="adapter", step=1, **AXES)
    assert {r.metric_name: r.value for r in rows} == {"bpb": 0.1, "log_ppl": 0.2}
    assert all(r.nll_sum == 10 and r.byte_count == 50 and r.token_count == 25 for r in rows)


def test_resource_observations_across_workers_and_mcp_table_access(
    tmp_path: Path, db: DatabaseManager
) -> None:
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    profiles = [
        dict(step=1, node_id="n1", rank=0, step_time_ms=12, clock_throttled="false", bwd_ms=5),
        dict(step=1, node_id="n2", rank=0, step_time_ms=18, clock_throttled=True, ecc_xid_count=1),
        dict(step=2, node_id="n1", rank=0, hbm_reserved_gb=7.5, pipeline_stage_ms_json={"io": 3.5}),
    ]
    artifact = _artifact("resources", resource_profiles=profiles)
    assert ingest.ingest_artifacts([artifact]).resource_profiles_written == 3
    assert ingest.ingest_artifacts([artifact]).resource_profiles_written == 0
    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        page = svc.get_run_evidence("resources", table="resource_profiles")
        facts = page["coverage"]
        assert facts["step_time_samples"] == 2 and facts["median_step_ms"] == 15
        assert facts["throttled_samples"] == facts["ecc_xid_samples"] == 1
        assert page["rows"][0]["hbm_reserved_gb"] == 7.5
        assert json.loads(page["rows"][0]["pipeline_stage_ms_json"]) == {"io": 3.5}
        assert any(r["bwd_ms"] == 5 and r["clock_throttled"] is False for r in page["rows"])
        assert len(facts["rows_by_table"]) == 11
        for table, count in facts["rows_by_table"].items():
            assert svc.get_run_evidence("resources", table=table)["row_count"] == count
        with pytest.raises(ValueError, match="no training step"):
            svc.get_run_evidence("resources", table="kernel_benchmarks", start_step=1)
        with pytest.raises(ValueError, match="Unsupported"):
            svc.get_run_evidence("resources", table=cast(Any, "cluster_goodput_windows"))


def test_sdk_only_corpus_windows_overlap_requested_steps(
    tmp_path: Path, db: DatabaseManager
) -> None:
    with _session(tmp_path, "unregistered") as sdk:
        for start in (1, 11, 21):
            sdk.writer.write_row(
                "corpus_windows",
                dict(
                    run_id="unregistered",
                    dataset_snapshot_id="data",
                    step_start=start,
                    step_end=start + 9,
                    domain="math",
                    realized_token_share=0.2,
                    nominal_token_share=0.25,
                    epoch_num=1.0,
                ),
            )
    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        page = svc.get_run_evidence(
            "unregistered", table="corpus_windows", start_step=10, end_step=15
        )
        assert page["provenance"] is None
        assert page["coverage"]["rows_by_table"]["corpus_windows"] == 3
        assert [r["step_start"] for r in page["rows"]] == [11, 1]


def test_superseded_approval_does_not_reward_a_disputed_run(
    tmp_path: Path, db: DatabaseManager
) -> None:
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    ingest.ingest_artifacts([_artifact("disputed", axis="attention", m_flop=1.4, **AXES)])
    ingest.ingest_artifacts([_artifact("loser", axis="attention", m_flop=0.8, **AXES)])
    run = ArchiveRepository(db).get_run("disputed")
    assert run is not None
    with ReishiMcpService(CFG, base_dir=tmp_path) as svc:
        for verdict in ("approve_promotion", "request_follow_up"):
            svc.submit_skeptic_review(
                run_id=run.run_id,
                experiment_id=run.experiment_id,
                idempotency_key=verdict,
                verdict=verdict,
                checks_json={},
                summary=verdict,
            )
    exporter = RsiDatasetExporter(CFG, db=db, base_dir=tmp_path)
    try:
        data = exporter.build_dataset()
        approvals = [
            r
            for r in data.signals
            if r.record_type == "skeptic_review" and r.labels["verdict"] == "approve_promotion"
        ]
        assert len(approvals) == 1 and approvals[0].signal_polarity == "neutral"
        assert approvals[0].labels["latest_skeptic_verdict"] == "request_follow_up"
        assert all(p.labels.get("chosen_run_id") != "disputed" for p in data.preference_pairs)
        filtered = exporter.build_dataset(DatasetExportOptions(axis="architecture"))
        assert filtered.summary.skeptic_reviews_count == 0
    finally:
        exporter.close()


def test_audit_batches_sibling_runs_without_false_incomplete_scan(
    tmp_path: Path, db: DatabaseManager
) -> None:
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    ingest.ingest_artifacts([_artifact("batch_a", **AXES)])
    ingest.ingest_artifacts([_artifact("batch_b", **AXES)])
    root = tmp_path / CFG.analytics_db.local_parquet_root
    n = 26_000
    for rid in ("batch_a", "batch_b"):
        path = root / "step_metrics" / f"run_id={rid}" / "steps.parquet"
        path.parent.mkdir(parents=True)
        row = normalize_rows_to_table(
            "step_metrics", [dict(run_id=rid, step=0, ts=datetime.now(UTC), train_loss=1.0, **AXES)]
        )
        table = row.take(pa.array([0] * n))
        idx = table.schema.get_field_index("step")
        table = table.set_column(idx, table.schema.field(idx), pa.array(range(1, n + 1)))
        pq.write_table(table, path)

    with DuckDBTelemetryReader(root) as reader:
        auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=CFG, base_dir=tmp_path)
        try:
            report = auditor.audit_archive(
                include_info=False, persist_alerts=False, learn=False, log_events=False
            )
        finally:
            auditor.close()
        for rid in ("batch_a", "batch_b"):
            summary = report.run_summaries[rid]
            assert summary.telemetry_evidence is not None
            assert summary.telemetry_evidence.distinct_steps == n
            assert not any(f.rule_id == "TELEM_INCOMPLETE_SCAN" for f in summary.findings)


def test_audit_catches_cherry_picked_bpb_on_alternate_uncheatable_suite(
    tmp_path: Path, db: DatabaseManager
) -> None:
    repo = ArchiveRepository(db)
    ingest = UniversalAutoIngester(CFG, db=db, base_dir=tmp_path)
    ingest.ingest_artifacts([_artifact("anchor_run", eval_suite_id="osai-stem4-v1", **AXES)])
    anchor_run = repo.get_run("anchor_run")
    assert anchor_run is not None
    repo.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v1",
            fingerprint_hash=anchor_run.fingerprint_hash,
            eval_suite_id="osai-stem4-v1",
            hardware_sku=anchor_run.hardware_sku,
            axis_type="direct_flops",
            promoted_from_run_id="anchor_run",
            curve_fit_params={"e": 0.2, "a": 10.0, "alpha": 0.08},
            interpolated_surface={},
            noise_model_params={"bpb_stderr": 0.01},
        )
    )
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="tinystories_dev_r3",
            suite_kind="uncheatable",
            manifest_sha256="c" * 64,
        )
    )
    ingest.ingest_artifacts(
        [
            _artifact(
                "alt_suite_cherry",
                eval_suite_id="tinystories_dev_r3",
                final_uncheatable_bpb=0.80,
                eval_results=[
                    dict(step=10, metric_name="bpb", domain="overall", value=0.80, **AXES),
                    dict(step=20, metric_name="bpb", domain="overall", value=0.95, **AXES),
                ],
            )
        ]
    )
    with DuckDBTelemetryReader.from_config(CFG, base_dir=tmp_path) as reader:
        auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=CFG, base_dir=tmp_path)
        try:
            summary = auditor.audit_run("alt_suite_cherry", log_events=False)
        finally:
            auditor.close()
        assert any(f.rule_id == "CHERRY_PICKED_BEST_STEP_BPB" for f in summary.findings)
