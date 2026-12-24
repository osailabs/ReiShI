"""Tests for Layer 1 MCP tool-call trace logging, server interception, S3 mirroring & RSI dataset export."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from reishi.common.config import load_config
from reishi.common.enums import ExperimentAxis, RunStatus, RunTier, Verdict
from reishi.corpus.dataset_export import DatasetExportOptions, RsiDatasetExporter
from reishi.mcp.server import create_mcp_server
from reishi.mcp.tools import ReishiMcpService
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
from reishi.storage.mcp_traces import (
    MCP_TRACE_ARTIFACT_PREFIX,
    McpTraceLogger,
    group_traces_by_session,
    read_mcp_traces,
    redact_sensitive_payload,
    sanitize_mcp_response,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CFG = REPO_ROOT / "config" / "reishi.example.toml"


def _bootstrap_local(tmp_path: Path) -> tuple[Any, DatabaseManager]:
    cfg = load_config(EXAMPLE_CFG)
    orch_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    orch_db.create_schema()
    return cfg, orch_db


def test_trace_redaction_image_stripping_and_truncation() -> None:
    redacted = redact_sensitive_payload(
        {
            "title": "Muon test",
            "api_key": "sk-secret-123",
            "nested": {"hf_token": "hf_abc", "safe_value": 42, "nan_val": float("nan")},
        }
    )
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["nested"]["hf_token"] == "***REDACTED***"
    assert redacted["nested"]["safe_value"] == 42
    assert redacted["nested"]["nan_val"] is None

    # Image base64 blocks must be stripped while retaining metadata
    bounded, truncated, digest = sanitize_mcp_response(
        [
            {"type": "image", "mime_type": "image/png", "data": "A" * 5000},
            {"type": "text", "text": json.dumps({"view": "bpb_vs_flops", "series": []})},
        ],
        max_bytes=4096,
    )
    assert not truncated
    assert len(digest) == 64
    assert bounded[0]["type"] == "image"
    assert bounded[0]["omitted_base64_chars"] == 5000
    assert "A" * 100 not in json.dumps(bounded)

    # Oversized JSON response gets cleanly truncated with top-level keys preserved
    big_bounded, big_truncated, _ = sanitize_mcp_response(
        {"huge": "x" * 20_000, "run_id": "run_1"},
        max_bytes=512,
    )
    assert big_truncated is True
    assert big_bounded["_truncated"] is True
    assert "huge" in big_bounded["top_level_keys"]


def test_mcp_server_automatically_logs_read_write_chart_and_error_calls(tmp_path: Path) -> None:
    cfg, orch_db = _bootstrap_local(tmp_path)
    mirror_store = LocalArtifactStore(tmp_path / "remote_mirror")
    logger = McpTraceLogger(
        cfg,
        base_dir=tmp_path,
        session_id="sess_live_intercept",
        artifact_store=mirror_store,
    )

    try:
        with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
            server = create_mcp_server(cfg, base_dir=tmp_path, service=svc, trace_logger=logger)

            async def _exercise() -> None:
                # 1. Read call (Layer 0)
                await server.call_tool("get_research_context", {})
                # 2. Visual chart call (PNG base64 must be stripped from trace!)
                await server.call_tool("render_frontier_chart", {"view": "bpb_vs_flops"})
                # 3. Mutating archive call
                await server.call_tool(
                    "archive_create_experiment",
                    {
                        "idempotency_key": "idem-trace-exp-1",
                        "title": "Trace Logged Muon",
                        "axis": "optimizer_schedule",
                        "hypothesis": "Muon improves sample efficiency.",
                        "minimal_diff_summary": "Swap AdamW for Muon on 2D matrices",
                        "base_git_sha": "a" * 40,
                        "config_json": {"lr": 0.002},
                    },
                )
                # 4. Failing call (unknown run) -> still raises and gets logged as status='error'
                with pytest.raises(Exception, match="Error executing tool get_run_digest"):
                    await server.call_tool("get_run_digest", {"run_id": "nonexistent_run_999"})

            asyncio.run(_exercise())
    finally:
        logger.close()
        orch_db.dispose()

    # Verify local JSONL trace file
    assert logger.session_file.is_file()
    local_traces = read_mcp_traces(cfg, base_dir=tmp_path, include_remote=False)
    assert len(local_traces) == 4
    assert [t.seq for t in local_traces] == [1, 2, 3, 4]
    assert [t.tool_name for t in local_traces] == [
        "get_research_context",
        "render_frontier_chart",
        "archive_create_experiment",
        "get_run_digest",
    ]
    assert local_traces[0].status == "ok"
    assert local_traces[0].tool_category == "observe"
    assert local_traces[1].status == "ok"
    # Image blob stripped in trace
    chart_resp = local_traces[1].response
    assert isinstance(chart_resp, list)
    assert chart_resp[0]["type"] == "image"
    assert chart_resp[0]["omitted_base64_chars"] > 100
    assert local_traces[2].status == "ok"
    assert local_traces[2].idempotency_key == "idem-trace-exp-1"
    assert len(local_traces[2].linked_experiment_ids) == 1
    assert local_traces[3].status == "error"
    assert local_traces[3].error_type is not None
    assert "nonexistent_run_999" in (local_traces[3].error_message or "")

    # Verify non-blocking ArtifactStore remote mirror uploaded the session JSONL
    mirrored = mirror_store.list_artifacts(prefix=MCP_TRACE_ARTIFACT_PREFIX)
    assert len(mirrored) == 1
    assert mirrored[0].key == logger.artifact_key

    # Reading from remote store alone (empty local dir) recovers all 4 deduplicated traces
    alt_cfg = cfg.model_copy(
        update={"mcp": cfg.mcp.model_copy(update={"trace_dir": "./data/empty_traces"})}
    )
    remote_only = read_mcp_traces(
        alt_cfg,
        base_dir=tmp_path,
        artifact_store=mirror_store,
        include_remote=True,
    )
    assert len(remote_only) == 4
    assert len(group_traces_by_session(remote_only)) == 1


def test_rsi_dataset_exporter_joins_mcp_traces_with_outcomes_and_emits_dpo_pairs(
    tmp_path: Path,
) -> None:
    cfg, orch_db = _bootstrap_local(tmp_path)
    repo = ArchiveRepository(orch_db)
    try:
        repo.upsert_dataset_snapshot(
            DatasetSnapshotCreate(
                snapshot_id="ds_trace_test",
                name="Trace Test Corpus",
                tokenizer_id="bpe_v1",
                tokenizer_hash="tok_hash_trace",
                total_tokens=1_000_000,
                mixture_spec={"code": 1.0},
            )
        )
        repo.upsert_env_fingerprint(
            EnvFingerprintCreate(
                fingerprint_hash="fp_trace_test",
                hardware_sku="1xRTX-5090",
                gpu_count=1,
                interconnect="pcie",
                container_digest="sha256:trace",
                framework_version="torch-2.6",
                driver_or_runtime_version="cuda-12.8",
                dataset_snapshot_id="ds_trace_test",
                tokenizer_hash="tok_hash_trace",
                eval_harness_sha="e" * 40,
                dataloader_seed=42,
            )
        )

        # Positive winning experiment + Pareto run
        win_exp, _ = repo.create_experiment(
            ExperimentCreate(
                title="Winning Muon Frontier Shift",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Muon cuts FLOPs by 1.4x",
                minimal_diff_summary="Enable Muon",
                base_git_sha="b" * 40,
                config_json={"lr": 0.002},
            )
        )
        repo.create_run(
            RunCreate(
                run_id="run_win_trace",
                experiment_id=win_exp.experiment_id,
                fingerprint_hash="fp_trace_test",
                dataset_snapshot_id="ds_trace_test",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX-5090",
                tier=RunTier.T1_PROXY,
                n_active_params=50_000_000,
                n_total_params=50_000_000,
                target_tokens=1_000_000,
                status=RunStatus.COMPLETED,
            )
        )
        repo.update_run(
            "run_win_trace",
            RunSummaryUpdate(
                final_uncheatable_bpb=0.61,
                m_flop=1.45,
                is_pareto_frontier=True,
            ),
        )
        repo.record_verdict(win_exp.experiment_id, Verdict.CONFIRMED, diagnosis="1.45x M_FLOP win")

        # Negative refuted experiment
        lose_exp, _ = repo.create_experiment(
            ExperimentCreate(
                title="Divergent Aggressive LR",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="10x LR converges faster",
                minimal_diff_summary="Set lr=0.1",
                base_git_sha="c" * 40,
                config_json={"lr": 0.1},
            )
        )
        repo.record_verdict(lose_exp.experiment_id, Verdict.REFUTED, diagnosis="NaN divergence")

        # Record winning MCP session linked to win_exp / run_win_trace
        win_logger = McpTraceLogger(cfg, base_dir=tmp_path, session_id="sess_winning_agent")
        win_logger.record(
            "get_research_context",
            {},
            status="ok",
            latency_ms=12.4,
            raw_result={"bootstrap_mode": False},
        )
        win_logger.record(
            "submit_experiment",
            {"experiment_id": win_exp.experiment_id, "idempotency_key": "k-win"},
            status="ok",
            latency_ms=8.1,
            raw_result={"accepted": True, "run_id": "run_win_trace"},
        )
        win_logger.close()

        # Record losing MCP session linked to lose_exp + an error call
        lose_logger = McpTraceLogger(cfg, base_dir=tmp_path, session_id="sess_losing_agent")
        lose_logger.record(
            "archive_create_experiment",
            {"title": "Divergent Aggressive LR", "axis": "optimizer_schedule"},
            status="ok",
            latency_ms=6.2,
            raw_result={"experiment_id": lose_exp.experiment_id},
        )
        lose_logger.record(
            "query_metrics_sql",
            {"sql": "DROP TABLE step_metrics"},
            status="error",
            latency_ms=1.1,
            error=ValueError("Forbidden write statement"),
        )
        lose_logger.close()

        exporter = RsiDatasetExporter(cfg, base_dir=tmp_path, db=orch_db)
        try:
            payload = exporter.build_dataset(DatasetExportOptions(include_raw=False))
            assert payload.summary.mcp_tool_traces_count == 4
            assert payload.summary.mcp_sessions_count == 2
            assert payload.summary.counts_by_record_type["mcp_tool_call"] == 4
            assert payload.summary.counts_by_record_type["mcp_session_trajectory"] == 2

            traj_by_sess = {
                r.labels["session_id"]: r
                for r in payload.signals
                if r.record_type == "mcp_session_trajectory"
            }
            assert traj_by_sess["sess_winning_agent"].signal_polarity == "positive"
            assert traj_by_sess["sess_winning_agent"].signal_strength > 0.75
            assert traj_by_sess["sess_losing_agent"].signal_polarity == "negative"
            assert traj_by_sess["sess_losing_agent"].signal_strength < 0.0

            mcp_pairs = [
                p for p in payload.preference_pairs if p.pair_kind == "mcp_trajectory_outcome_pair"
            ]
            assert len(mcp_pairs) == 1
            assert mcp_pairs[0].labels["chosen_session_id"] == "sess_winning_agent"
            assert mcp_pairs[0].labels["rejected_session_id"] == "sess_losing_agent"

            zip_bytes, media_type, _fname, zip_summary = exporter.serialize_export(
                fmt="zip",
                options=DatasetExportOptions(include_raw=False),
            )
            assert media_type == "application/zip"
            assert zip_summary.mcp_tool_traces_count == 4
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                names = set(zf.namelist())
                assert "mcp_tool_traces.jsonl" in names
                assert "manifest.json" in names
                mcp_lines = [
                    json.loads(line)
                    for line in zf.read("mcp_tool_traces.jsonl").decode("utf-8").splitlines()
                    if line.strip()
                ]
                assert len(mcp_lines) == 6  # 4 tool calls + 2 session trajectories
        finally:
            exporter.close()
    finally:
        orch_db.dispose()
