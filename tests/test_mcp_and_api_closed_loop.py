"""CPU-only tests for MCP & FastAPI closed-loop integrity, saturation, approvals, PRs, and webhooks."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import types

from reishi.api import create_app
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    ExperimentAxis,
    RunStatus,
    RunTier,
    SchedulePhase,
)
from reishi.common.flops import PowerLawFrontier
from reishi.connectors.github_connector import GitHubConnector
from reishi.connectors.webhooks import WebhookNotifier
from reishi.mcp import ReishiMcpService, create_mcp_server
from reishi.orchestrator.integrity import CustomIntegrityRule, IntegrityAuditor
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
from reishi.storage.mcp_traces import McpTraceLogger, read_mcp_traces
from reishi.storage.models import AgentReview, ApprovalRequest, Experiment
from reishi.storage.parquet_sink import ParquetTelemetryWriter


def _make_config(
    tmp_path: Path,
    *,
    strict_integrity_verdict_gate: bool = False,
    notifications_enabled: bool = True,
    webhook_url: str = "",
    auto_open_graduation_prs: bool = False,
) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "closed-loop-lab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
            "github": {
                "org": "osailabs",
                "target_recipe_repo": "osailabs/model1-recipe",
                "auto_open_graduation_prs": auto_open_graduation_prs,
            },
            "rsi": {
                "strict_integrity_verdict_gate": strict_integrity_verdict_gate,
                "export_verified_rl_trajectories": False,
            },
            "notifications": {
                "enabled": notifications_enabled,
                "webhook_url": webhook_url,
                "webhook_format": "auto",
            },
            "mcp": {
                "trace_dir": (tmp_path / "mcp_traces").as_posix(),
            },
        }
    )


def _seed_prereqs(repo: ArchiveRepository) -> None:
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="uncheatable_v1",
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
        )
    )
    repo.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="snap_v1",
            name="Closed Loop Snapshot",
            tokenizer_id="tok_v1",
            tokenizer_hash="b" * 64,
            total_tokens=1_000_000_000,
            mixture_spec={"code": 0.6, "web": 0.4},
        )
    )
    repo.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="fp_h100_v1",
            hardware_sku="8xH100-SXM5-80GB",
            gpu_count=8,
            interconnect="nvlink4",
            container_digest="sha256:closedloop",
            framework_version="torch-2.6",
            driver_or_runtime_version="cuda-12.6",
            dataset_snapshot_id="snap_v1",
            tokenizer_hash="b" * 64,
            eval_harness_sha="c" * 64,
            dataloader_seed=42,
            is_calibrated=True,
        )
    )


def _call_mcp_json(server: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    res = asyncio.run(server.call_tool(name, args))
    blocks = res.content if hasattr(res, "content") else res
    txt = [b for b in blocks if isinstance(b, types.TextContent)]
    assert len(txt) == 1
    parsed = json.loads(txt[0].text)
    assert isinstance(parsed, dict)
    return parsed


# ---------------------------------------------------------------------------
# Part 1: Layer 0 `get_research_context` Closed-Loop Upgrades
# ---------------------------------------------------------------------------


def test_research_context_surfaces_integrity_approvals_saturation_and_stays_readonly(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, strict_integrity_verdict_gate=True)
    orch_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    orch_db.create_schema()

    try:
        repo = ArchiveRepository(orch_db)
        _seed_prereqs(repo)

        # Seed a saturated thread (3 consecutive zero-gain runs < 1.02x)
        sat_thread = repo.create_thread(
            title="Saturated AdamW betas sweep",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            conjecture="Tune beta2 on AdamW.",
        )
        now = datetime.now(UTC)
        exp_ids: list[str] = []
        for idx in range(3):
            exp, _ = repo.create_experiment(
                ExperimentCreate(
                    title=f"Beta2 sweep arm {idx}",
                    axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                    hypothesis=f"Try beta2=0.9{idx}",
                    minimal_diff_summary=f"Set beta2=0.9{idx}",
                    base_git_sha="deadbeef",
                    config_json={"beta2": 0.90 + 0.01 * idx},
                    thread_id=sat_thread.thread_id,
                    created_by="alice",
                )
            )
            exp_ids.append(exp.experiment_id)
            run = repo.create_run(
                RunCreate(
                    run_id=f"run_sat_{idx}",
                    experiment_id=exp.experiment_id,
                    fingerprint_hash="fp_h100_v1",
                    dataset_snapshot_id="snap_v1",
                    runner_adapter="bare_metal_torchrun",
                    hardware_sku="8xH100-SXM5-80GB",
                    tier=RunTier.T1_PROXY,
                    schedule_phase=SchedulePhase.DECAYED,
                    n_active_params=100_000_000,
                    n_total_params=100_000_000,
                    target_tokens=100_000_000,
                    status=RunStatus.COMPLETED,
                )
            )
            # Trigger a critical physics finding on the 3rd run (all_in_flops < direct_flops)
            direct_f = 6e16
            all_in_f = 3e16 if idx == 2 else 6.5e16
            repo.update_run(
                run.run_id,
                RunSummaryUpdate(
                    realized_tokens=100_000_000,
                    direct_flops=direct_f,
                    all_in_flops=all_in_f,
                    wallclock_gpu_hours=1.5,
                    final_uncheatable_bpb=0.65,
                    m_flop=1.005,
                    ended_at=now + timedelta(minutes=idx),
                ),
            )

        # Teach one enabled custom rule and one disabled custom rule
        auditor = IntegrityAuditor(orch_db, cfg=cfg, base_dir=tmp_path)
        try:
            auditor.teach_rule(
                CustomIntegrityRule(
                    rule_id="MIN_WALLCLOCK_ENABLED",
                    title="Require non-zero wallclock",
                    target="run",
                    field_name="wallclock_gpu_hours",
                    operator="gt",
                    threshold_value=0.0,
                    severity="warning",
                    when_axis="optimizer_schedule",
                    enabled=True,
                )
            )
            auditor.teach_rule(
                CustomIntegrityRule(
                    rule_id="DISABLED_RULE",
                    title="Should not appear in active_custom_rules",
                    target="run",
                    field_name="wallclock_gpu_hours",
                    operator="gt",
                    threshold_value=999.0,
                    severity="info",
                    enabled=False,
                )
            )
        finally:
            auditor.close()

        # Clear any integrity event files written during teach_rule so we can prove
        # get_research_context itself creates ZERO log files.
        events_dir = (tmp_path / "data" / "integrity" / "events").resolve()
        if events_dir.exists():
            for p in events_dir.rglob("*.jsonl"):
                p.unlink()

        # Seed 6 pending approvals + 1 already-approved row
        with orch_db.session() as sess:
            for i in range(6):
                sess.add(
                    ApprovalRequest(
                        request_kind="frontier_promotion",
                        experiment_id=exp_ids[-1],
                        run_id="run_sat_2",
                        estimated_gpu_hours=2.0 + i,
                        summary=f"Promote candidate #{i}",
                        evidence_json={"integrity_blocked": i == 5},
                        status="pending",
                        created_at=now + timedelta(seconds=i),
                    )
                )
            sess.add(
                ApprovalRequest(
                    request_kind="tier3_run",
                    experiment_id=exp_ids[0],
                    run_id="run_sat_0",
                    summary="Already approved T3 run",
                    status="approved",
                    decided_by="human",
                    created_at=now - timedelta(hours=1),
                )
            )

        with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
            ctx, _ = svc.get_research_context()

            # 1. integrity_guard
            ig = ctx["integrity_guard"]
            assert ig is not None
            assert ig["strict_verdict_gate"] is True
            assert ig["critical_count"] >= 1
            assert 0.0 <= ig["overall_trust_score"] <= 100.0
            active_rule_ids = [r["rule_id"] for r in ig["active_custom_rules"]]
            assert "MIN_WALLCLOCK_ENABLED" in active_rule_ids
            assert "DISABLED_RULE" not in active_rule_ids
            finding_rule_ids = [f["rule_id"] for f in ig["top_unresolved_findings"]]
            assert "PHYS_ALL_IN_LT_DIRECT_FLOPS" in finding_rule_ids
            assert any(op["actor"] == "alice" for op in ig["operator_reliability"])

            # 2. pending_approvals
            pa = ctx["pending_approvals"]
            assert pa["pending_count"] == 6
            assert len(pa["items"]) == 5
            # Newest item (i == 5) has integrity_blocked=True
            assert pa["items"][0]["summary"] == "Promote candidate #5"
            assert pa["items"][0]["integrity_blocked"] is True

            # 3. thread_saturation
            ts = ctx["thread_saturation"]
            assert ts is not None
            assert ts["exploration_ratio"] == pytest.approx(0.0)
            assert ts["axis_entropy_bits"] == pytest.approx(0.0)
            assert len(ts["saturated_threads"]) == 1
            assert ts["saturated_threads"][0]["thread_id"] == sat_thread.thread_id
            assert ts["saturated_threads"][0]["consecutive_zero_gain_runs"] == 3
            assert len(ts["recommended_pivot_axes"]) >= 1
            assert "optimizer_schedule" not in ts["recommended_pivot_axes"]

            # 4. Read-only guarantee: NO integrity event JSONL written by get_research_context!
            written_logs = list(events_dir.rglob("*.jsonl")) if events_dir.exists() else []
            assert written_logs == []

            # 5. Token-budget trimming gracefully trims new sections
            tight_ctx, _ = svc.get_research_context(max_tokens=150)
            assert tight_ctx.get("context_truncated") is True
            assert len(tight_ctx["pending_approvals"]["items"]) <= 3
            assert len(tight_ctx["integrity_guard"]["top_unresolved_findings"]) <= 3
    finally:
        orch_db.dispose()


# ---------------------------------------------------------------------------
# Part 2: Strict Integrity Verdict Gate on `archive_record_verdict`
# ---------------------------------------------------------------------------


def test_strict_integrity_verdict_gate_blocks_and_allows_force_override(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, strict_integrity_verdict_gate=True)
    orch_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    orch_db.create_schema()

    try:
        repo = ArchiveRepository(orch_db)
        _seed_prereqs(repo)

        # Experiment A: completed run with critical physics violation (all_in_flops < direct_flops)
        exp_bad, _ = repo.create_experiment(
            ExperimentCreate(
                title="Bad FLOPs accounting",
                axis=ExperimentAxis.ARCHITECTURE,
                hypothesis="Improves BPB",
                minimal_diff_summary="Adjust MLP ratio",
                base_git_sha="deadbeef",
                config_json={"mlp_ratio": 3.5},
            )
        )
        run_bad = repo.create_run(
            RunCreate(
                run_id="run_bad_physics",
                experiment_id=exp_bad.experiment_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="snap_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="8xH100-SXM5-80GB",
                tier=RunTier.T1_PROXY,
                schedule_phase=SchedulePhase.DECAYED,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=100_000_000,
                status=RunStatus.COMPLETED,
            )
        )
        repo.update_run(
            run_bad.run_id,
            RunSummaryUpdate(
                realized_tokens=100_000_000,
                direct_flops=6e16,
                all_in_flops=2e16,  # critical: < direct_flops
                wallclock_gpu_hours=1.0,
                final_uncheatable_bpb=0.60,
            ),
        )

        # Experiment B: zero completed runs
        exp_empty, _ = repo.create_experiment(
            ExperimentCreate(
                title="No completed run yet",
                axis=ExperimentAxis.ATTENTION,
                hypothesis="New attention mask",
                minimal_diff_summary="Change mask",
                base_git_sha="deadbeef",
                config_json={"window": 1024},
            )
        )

        # Experiment C: clean completed run
        exp_clean, _ = repo.create_experiment(
            ExperimentCreate(
                title="Clean verified run",
                axis=ExperimentAxis.CORPUS,
                hypothesis="More code helps BPB",
                minimal_diff_summary="Upweight code 10%",
                base_git_sha="deadbeef",
                config_json={"code_weight": 0.7},
            )
        )
        run_clean = repo.create_run(
            RunCreate(
                run_id="run_clean_001",
                experiment_id=exp_clean.experiment_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="snap_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="8xH100-SXM5-80GB",
                tier=RunTier.T1_PROXY,
                schedule_phase=SchedulePhase.DECAYED,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=100_000_000,
                status=RunStatus.COMPLETED,
            )
        )
        repo.update_run(
            run_clean.run_id,
            RunSummaryUpdate(
                realized_tokens=100_000_000,
                direct_flops=6e16,
                all_in_flops=6.3e16,
                wallclock_gpu_hours=1.0,
                final_uncheatable_bpb=0.60,
            ),
        )

        with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
            server = create_mcp_server(cfg, base_dir=tmp_path, service=svc)

            # 1. Blocked on critical physics finding
            with pytest.raises(ValueError, match="PHYS_ALL_IN_LT_DIRECT_FLOPS") as exc_info:
                svc.archive_record_verdict(
                    idempotency_key="strict-block-1",
                    experiment_id=exp_bad.experiment_id,
                    verdict="confirmed",
                    diagnosis="Looks great!",
                )
            assert "force_override=True" in str(exc_info.value)

            # Verify DB verdict was NOT mutated
            with orch_db.session() as sess:
                row_bad = sess.get(Experiment, exp_bad.experiment_id)
                assert row_bad is not None
                assert row_bad.verdict == "pending"

            # 2. Blocked on 0 completed runs
            with pytest.raises(ValueError, match="CLAIM_CONFIRMED_WITHOUT_WINNING_RUN"):
                svc.archive_record_verdict(
                    idempotency_key="strict-block-empty-1",
                    experiment_id=exp_empty.experiment_id,
                    verdict="confirmed",
                    diagnosis="Confirmed without runs!",
                )
            with orch_db.session() as sess:
                row_empty = sess.get(Experiment, exp_empty.experiment_id)
                assert row_empty is not None
                assert row_empty.verdict == "pending"

            # 3. Non-'confirmed' verdicts (e.g., refuted) are NOT blocked
            refuted = svc.archive_record_verdict(
                idempotency_key="strict-refute-empty-1",
                experiment_id=exp_empty.experiment_id,
                verdict="refuted",
                diagnosis="Never completed due to bug.",
            )
            assert refuted["verdict"] == "refuted"

            # 4. Clean completed experiment confirms without force_override
            clean_res = svc.archive_record_verdict(
                idempotency_key="strict-clean-1",
                experiment_id=exp_clean.experiment_id,
                verdict="confirmed",
                diagnosis="Clean run verified.",
            )
            assert clean_res["verdict"] == "confirmed"
            assert clean_res["integrity_audit"]["critical_count"] == 0

            # 5. force_override=True bypasses the gate via MCPServer.call_tool
            override_res = _call_mcp_json(
                server,
                "archive_record_verdict",
                {
                    "idempotency_key": "strict-override-1",
                    "experiment_id": exp_bad.experiment_id,
                    "verdict": "confirmed",
                    "diagnosis": "Override justified: known FLOPs logger unit mismatch audited.",
                    "force_override": True,
                },
            )
            assert override_res["verdict"] == "confirmed"
            assert override_res["integrity_audit"]["critical_count"] >= 1
    finally:
        orch_db.dispose()


# ---------------------------------------------------------------------------
# Part 3: 4 New MCP Tools (Registration, Execution, Idempotency & Tracing)
# ---------------------------------------------------------------------------


def test_new_closed_loop_mcp_tools_end_to_end(tmp_path: Path) -> None:
    webhook_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    github_requests: list[tuple[str, str, dict[str, Any]]] = []

    def _webhook_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        webhook_requests.append((str(request.url), dict(request.headers), body))
        return httpx.Response(200, json={"ok": True})

    def _github_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        github_requests.append((request.method, request.url.path, body))
        return httpx.Response(
            201,
            json={
                "number": 42,
                "title": body.get("title", ""),
                "html_url": "https://github.com/osailabs/model1-recipe/pull/42",
                "state": "open",
            },
        )

    cfg = _make_config(
        tmp_path,
        notifications_enabled=True,
        webhook_url="https://hooks.example.test/reishi/secret-token-xyz",
    )
    orch_db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    orch_db.create_schema()
    trace_logger = McpTraceLogger(cfg, base_dir=tmp_path, session_id="sess_closed_loop_mcp")
    notifier = WebhookNotifier(
        cfg,
        base_dir=tmp_path,
        webhook_url="https://hooks.example.test/reishi/secret-token-xyz",
        webhook_secret="super-signing-secret",
        transport=httpx.MockTransport(_webhook_handler),
    )
    gh = GitHubConnector(
        token="ghp_test_token",
        default_repo="osailabs/model1-recipe",
        transport=httpx.MockTransport(_github_handler),
    )

    try:
        repo = ArchiveRepository(orch_db)
        _seed_prereqs(repo)

        exp, _ = repo.create_experiment(
            ExperimentCreate(
                title="Muon + QK-Norm Graduation",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Improves compute efficiency",
                minimal_diff_summary="Enable Muon + QK-Norm",
                base_git_sha="deadbeef",
                config_json={"optimizer": "muon", "qk_norm": True},
            )
        )
        run = repo.create_run(
            RunCreate(
                run_id="run_grad_mcp_001",
                experiment_id=exp.experiment_id,
                fingerprint_hash="fp_h100_v1",
                dataset_snapshot_id="snap_v1",
                runner_adapter="bare_metal_torchrun",
                hardware_sku="8xH100-SXM5-80GB",
                tier=RunTier.T3_VALIDATION,
                schedule_phase=SchedulePhase.DECAYED,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=100_000_000,
                status=RunStatus.COMPLETED,
            )
        )
        repo.update_run(
            run.run_id,
            RunSummaryUpdate(
                realized_tokens=100_000_000,
                direct_flops=6e16,
                all_in_flops=6.3e16,
                wallclock_gpu_hours=2.0,
                final_uncheatable_bpb=0.55,
                m_flop=1.32,
                m_wallclock=1.24,
            ),
        )

        with orch_db.session() as sess:
            appr = ApprovalRequest(
                request_kind="frontier_promotion",
                experiment_id=exp.experiment_id,
                run_id=run.run_id,
                estimated_gpu_hours=2.0,
                summary="Promote Muon + QK-Norm",
                evidence_json={"integrity_blocked": False},
                status="pending",
            )
            sess.add(appr)
            sess.flush()
            approval_id = appr.approval_id

        with ReishiMcpService(
            cfg,
            base_dir=tmp_path,
            webhook_notifier=notifier,
            github_connector=gh,
        ) as svc:
            server = create_mcp_server(
                cfg,
                base_dir=tmp_path,
                service=svc,
                trace_logger=trace_logger,
            )

            # Verify all 4 new tools are registered in MCPServer
            tool_names = {t.name for t in asyncio.run(server.list_tools())}
            assert {
                "list_approval_requests",
                "decide_approval_request",
                "open_graduation_pr",
                "send_notification_webhook",
            }.issubset(tool_names)

            # 1. list_approval_requests
            listed = _call_mcp_json(
                server,
                "list_approval_requests",
                {"status": "pending", "request_kind": "frontier_promotion", "limit": 20},
            )
            assert listed["pending_count"] == 1
            assert len(listed["approvals"]) == 1
            assert listed["approvals"][0]["approval_id"] == approval_id
            assert listed["approvals"][0]["experiment_short_code"] == exp.short_code

            # 2. decide_approval_request + idempotency replay
            decided = _call_mcp_json(
                server,
                "decide_approval_request",
                {
                    "idempotency_key": "mcp-decide-1",
                    "approval_id": approval_id,
                    "decision": "approved",
                    "note": "Verified clean",
                    "decided_by": "operator",
                    "execute_action": True,
                    "open_graduation_pr": False,
                },
            )
            assert decided["approval"]["status"] == "approved"
            assert decided["approval"]["decided_by"] == "operator"
            assert decided["approval"]["decision_note"] == "Verified clean"

            # Replaying with the same idempotency_key returns cached result instead of 409/ValueError
            decided_replay = _call_mcp_json(
                server,
                "decide_approval_request",
                {
                    "idempotency_key": "mcp-decide-1",
                    "approval_id": approval_id,
                    "decision": "approved",
                    "note": "Verified clean",
                },
            )
            assert decided_replay == decided

            # 3. open_graduation_pr + idempotency replay
            pr_res = _call_mcp_json(
                server,
                "open_graduation_pr",
                {
                    "idempotency_key": "mcp-grad-pr-1",
                    "run_id": run.run_id,
                    "experiment_id_or_code": exp.short_code,
                    "head_branch": "reishi/grad-muon-001",
                    "base_branch": "main",
                    "draft": True,
                },
            )
            assert pr_res["opened"] is True
            assert pr_res["pr_number"] == 42
            assert pr_res["pr_url"] == "https://github.com/osailabs/model1-recipe/pull/42"
            assert pr_res["integrity_trust_status"] == "verified"
            assert pr_res["integrity_trust_score"] == 100.0
            assert len(github_requests) == 1
            assert "ReiShI Deterministic Integrity Verification" in github_requests[0][2]["body"]

            pr_replay = _call_mcp_json(
                server,
                "open_graduation_pr",
                {
                    "idempotency_key": "mcp-grad-pr-1",
                    "run_id": run.run_id,
                },
            )
            assert pr_replay == pr_res
            assert len(github_requests) == 1

            # 4. send_notification_webhook + idempotency replay
            wh_count_before = len(webhook_requests)
            wh_res = _call_mcp_json(
                server,
                "send_notification_webhook",
                {
                    "idempotency_key": "mcp-wh-1",
                    "event_kind": "critical_integrity",
                    "title": "Integrity Alert",
                    "message": "Audit found 1 issue",
                    "severity": "critical",
                    "metadata": {"run_id": run.run_id},
                    "force": False,
                },
            )
            assert wh_res["delivered"] is True
            assert wh_res["status_code"] == 200
            assert wh_res["event_kind"] == "critical_integrity"
            assert len(webhook_requests) == wh_count_before + 1
            _, hdrs, payload = webhook_requests[-1]
            lower_hdrs = {k.lower(): v for k, v in hdrs.items()}
            assert lower_hdrs["x-reishi-event"] == "critical_integrity"
            assert lower_hdrs["x-reishi-signature"].startswith("sha256=")
            assert payload["title"] == "Integrity Alert"

            wh_replay = _call_mcp_json(
                server,
                "send_notification_webhook",
                {
                    "idempotency_key": "mcp-wh-1",
                    "event_kind": "critical_integrity",
                    "title": "Integrity Alert",
                    "message": "Audit found 1 issue",
                },
            )
            assert wh_replay == wh_res
            assert len(webhook_requests) == wh_count_before + 1
    finally:
        trace_logger.close()
        notifier.close()
        gh.close()
        orch_db.dispose()

    # Verify all 4 tools were recorded in MCP traces
    traces = read_mcp_traces(cfg, base_dir=tmp_path, include_remote=False)
    traced_names = {t.tool_name for t in traces}
    assert {
        "list_approval_requests",
        "decide_approval_request",
        "open_graduation_pr",
        "send_notification_webhook",
    }.issubset(traced_names)


# ---------------------------------------------------------------------------
# Part 4: FastAPI Closed-Loop REST Endpoints
# ---------------------------------------------------------------------------


def test_api_approvals_notifications_health_and_graduation_pr(tmp_path: Path) -> None:
    webhook_hits: list[tuple[str, dict[str, Any]]] = []
    github_hits: list[tuple[str, dict[str, Any]]] = []

    def _webhook_handler(request: httpx.Request) -> httpx.Response:
        webhook_hits.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(204)

    def _github_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        github_hits.append((request.url.path, body))
        return httpx.Response(
            201,
            json={
                "number": 108,
                "title": body.get("title", ""),
                "html_url": "https://github.com/osailabs/model1-recipe/pull/108",
                "state": "open",
            },
        )

    discord_url = "https://discord.com/api/webhooks/123456789/very-secret-token-value"
    cfg = _make_config(
        tmp_path,
        notifications_enabled=True,
        webhook_url=discord_url,
        auto_open_graduation_prs=False,
    )
    notifier = WebhookNotifier(
        cfg,
        base_dir=tmp_path,
        webhook_url=discord_url,
        webhook_secret="hmac-secret",
        transport=httpx.MockTransport(_webhook_handler),
    )
    gh = GitHubConnector(
        token="ghp_mock",
        default_repo="osailabs/model1-recipe",
        transport=httpx.MockTransport(_github_handler),
    )

    app = create_app(
        cfg,
        base_dir=tmp_path,
        webhook_notifier=notifier,
        github_connector=gh,
    )
    db: DatabaseManager = app.state.db
    repo = ArchiveRepository(db)
    _seed_prereqs(repo)

    # Seed baseline anchor + candidate winning run + Skeptic approval
    frontier = PowerLawFrontier(irreducible_e=0.25, scale_a=12.0, alpha=0.084)
    base_flops = 1e18
    base_bpb = round(frontier.predict_bpb(base_flops), 6)
    win_m_flop = 1.35
    win_bpb = round(frontier.predict_bpb(base_flops * win_m_flop), 6)

    exp_base, _ = repo.create_experiment(
        ExperimentCreate(
            title="Baseline anchor model",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Baseline",
            minimal_diff_summary="Baseline",
            base_git_sha="aaa111",
            config_json={"layers": 12},
        )
    )
    base_run = repo.create_run(
        RunCreate(
            run_id="run_api_base",
            experiment_id=exp_base.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=RunTier.T3_VALIDATION,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=1_000_000_000,
            status=RunStatus.COMPLETED,
        )
    )
    repo.update_run(
        base_run.run_id,
        RunSummaryUpdate(
            realized_tokens=1_000_000_000,
            direct_flops=base_flops,
            all_in_flops=base_flops * 1.05,
            wallclock_gpu_hours=2.0,
            final_uncheatable_bpb=base_bpb,
            m_flop=1.0,
            m_wallclock=1.0,
        ),
    )
    repo.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v1",
            fingerprint_hash="fp_h100_v1",
            hardware_sku="8xH100-SXM5-80GB",
            eval_suite_id="uncheatable_v1",
            axis_type="direct_flops",
            schedule_phase="decayed",
            promoted_from_run_id=base_run.run_id,
            curve_fit_params={"irreducible_e": 0.25, "scale_a": 12.0, "alpha": 0.084},
            interpolated_surface={"points": []},
            noise_model_params={"bpb_stderr": 0.01},
        )
    )

    exp_win, _ = repo.create_experiment(
        ExperimentCreate(
            title="Winner candidate",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Beats frontier",
            minimal_diff_summary="Switch optimizer",
            base_git_sha="bbb222",
            config_json={"optimizer": "muon"},
        )
    )
    win_run = repo.create_run(
        RunCreate(
            run_id="run_api_winner",
            experiment_id=exp_win.experiment_id,
            fingerprint_hash="fp_h100_v1",
            dataset_snapshot_id="snap_v1",
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=RunTier.T3_VALIDATION,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=1_000_000_000,
            status=RunStatus.COMPLETED,
        )
    )
    repo.update_run(
        win_run.run_id,
        RunSummaryUpdate(
            realized_tokens=1_000_000_000,
            direct_flops=base_flops,
            all_in_flops=base_flops * 1.05,
            wallclock_gpu_hours=1.8,
            final_uncheatable_bpb=win_bpb,
            m_flop=win_m_flop,
            m_wallclock=1.28,
        ),
    )

    # Write matching Parquet eval_results so the promoted run passes full telemetry integrity audit
    pw = ParquetTelemetryWriter((tmp_path / "parquet").resolve())
    pw.write_row(
        "eval_results",
        {
            "run_id": win_run.run_id,
            "step": 1000,
            "ts": datetime.now(UTC),
            "tokens_seen": 1_000_000_000,
            "direct_flops": base_flops,
            "all_in_flops": base_flops * 1.05,
            "wallclock_gpu_hours": 1.8,
            "schedule_phase": "decayed",
            "eval_suite_id": "uncheatable_v1",
            "domain": "overall",
            "metric_name": "bpb",
            "value": win_bpb,
        },
    )
    pw.flush()

    with db.session() as sess:
        sess.add(
            AgentReview(
                run_id=win_run.run_id,
                experiment_id=exp_win.experiment_id,
                reviewer_role="skeptic",
                verdict="approve_promotion",
                checks_json={"leakage": "pass"},
                objections=[],
                summary="No confounding variables detected.",
            )
        )
        appr_approve = ApprovalRequest(
            request_kind="frontier_promotion",
            experiment_id=exp_win.experiment_id,
            run_id=win_run.run_id,
            estimated_gpu_hours=1.8,
            summary="Approve winning run promotion",
            evidence_json={"integrity_blocked": False},
            status="pending",
        )
        appr_reject = ApprovalRequest(
            request_kind="zone_c_override",
            experiment_id=exp_win.experiment_id,
            run_id=win_run.run_id,
            estimated_gpu_hours=10.0,
            summary="Suspicious Zone C edit",
            evidence_json={"integrity_blocked": True},
            status="pending",
        )
        sess.add_all([appr_approve, appr_reject])
        sess.flush()
        approve_id = appr_approve.approval_id
        reject_id = appr_reject.approval_id

    try:
        with TestClient(app) as client:
            # 1. GET /api/health reports pending_approvals_count == 2
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["pending_approvals_count"] == 2

            # 2. GET /api/approvals (filtered and unfiltered)
            all_apprs = client.get("/api/approvals?status=pending")
            assert all_apprs.status_code == 200
            adata = all_apprs.json()
            assert adata["pending_count"] == 2
            assert len(adata["approvals"]) == 2
            by_id = {item["approval_id"]: item for item in adata["approvals"]}
            assert by_id[reject_id]["integrity_blocked"] is True
            assert by_id[approve_id]["experiment_short_code"] == exp_win.short_code

            kind_filtered = client.get("/api/approvals?request_kind=zone_c_override")
            assert kind_filtered.status_code == 200
            assert len(kind_filtered.json()["approvals"]) == 1

            # 3. POST /api/approvals/{id}/decide — Approve frontier promotion + open graduation PR
            approve_resp = client.post(
                f"/api/approvals/{approve_id}/decide",
                json={
                    "decision": "approved",
                    "decided_by": "human-reviewer",
                    "note": "Ship to main!",
                    "execute_action": True,
                    "open_graduation_pr": True,
                    "head_branch": "reishi/api-grad-001",
                },
            )
            assert approve_resp.status_code == 200
            d_app = approve_resp.json()
            assert d_app["approval"]["status"] == "approved"
            assert d_app["approval"]["decided_by"] == "human-reviewer"
            assert d_app["action_executed"] is True
            assert d_app["promoted_anchor_id"] is not None
            assert d_app["webhook_delivered"] is True
            assert d_app["graduation_pr"] is not None
            assert d_app["graduation_pr"]["opened"] is True
            assert d_app["graduation_pr"]["pr_number"] == 108

            # 4. Re-deciding an already-decided approval -> 409 Conflict
            conflict_resp = client.post(
                f"/api/approvals/{approve_id}/decide",
                json={"decision": "rejected", "decided_by": "human", "note": "Too late"},
            )
            assert conflict_resp.status_code == 409

            # 5. Reject second pending approval
            reject_resp = client.post(
                f"/api/approvals/{reject_id}/decide",
                json={
                    "decision": "rejected",
                    "decided_by": "human-reviewer",
                    "note": "Zone C edit rejected",
                },
            )
            assert reject_resp.status_code == 200
            d_rej = reject_resp.json()
            assert d_rej["approval"]["status"] == "rejected"
            assert d_rej["action_executed"] is False

            # 6. Unknown approval ID -> 404 Not Found
            missing_resp = client.post(
                "/api/approvals/not-a-valid-uuid/decide",
                json={"decision": "approved"},
            )
            assert missing_resp.status_code == 404

            # 7. GET /api/health now reports pending_approvals_count == 0
            health_after = client.get("/api/health")
            assert health_after.status_code == 200
            assert health_after.json()["pending_approvals_count"] == 0

            # 8. GET /api/notifications/status (masks secret token, detects Discord)
            notif_status = client.get("/api/notifications/status")
            assert notif_status.status_code == 200
            ns = notif_status.json()
            assert ns["enabled"] is True
            assert ns["configured"] is True
            assert ns["resolved_format"] == "discord"
            assert ns["signing_configured"] is True
            assert ns["endpoint_masked"] is not None
            assert "very-secret-token-value" not in ns["endpoint_masked"]
            assert ns["github_target_recipe_repo"] == "osailabs/model1-recipe"
            assert ns["events"]["frontier_promotion"] is True

            # 9. POST /api/notifications/test (default body + custom body)
            hits_before = len(webhook_hits)
            test_default = client.post("/api/notifications/test")
            assert test_default.status_code == 200
            td = test_default.json()
            assert td["event_kind"] == "test"
            assert td["delivered"] is True
            assert td["status_code"] == 204
            assert td["format_used"] == "discord"
            assert len(webhook_hits) == hits_before + 1

            test_custom = client.post(
                "/api/notifications/test",
                json={"title": "Custom Ping", "message": "Hello Discord"},
            )
            assert test_custom.status_code == 200
            assert test_custom.json()["delivered"] is True
            assert "Custom Ping" in webhook_hits[-1][1]["embeds"][0]["title"]

            # 10. POST /api/graduation-pr (success + 404 on unknown run)
            gh_before = len(github_hits)
            grad_resp = client.post(
                "/api/graduation-pr",
                json={
                    "run_id": win_run.run_id,
                    "experiment_id_or_code": exp_win.short_code,
                    "head_branch": "reishi/manual-grad",
                    "base_branch": "main",
                    "draft": False,
                },
            )
            assert grad_resp.status_code == 200
            gdata = grad_resp.json()
            assert gdata["opened"] is True
            assert gdata["pr_number"] == 108
            assert gdata["pr_url"] == "https://github.com/osailabs/model1-recipe/pull/108"
            assert gdata["integrity_trust_status"] == "verified"
            assert len(github_hits) == gh_before + 1

            grad_404 = client.post(
                "/api/graduation-pr",
                json={"run_id": "nonexistent_run_id"},
            )
            assert grad_404.status_code == 404
    finally:
        notifier.close()
        gh.close()


def test_api_lifespan_closes_owned_webhook_notifier(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, notifications_enabled=False)
    app = create_app(cfg, base_dir=tmp_path)
    notifier: WebhookNotifier = app.state.webhook_notifier

    with TestClient(app) as client:
        resp = client.get("/api/notifications/status")
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False
        assert resp.json()["configured"] is False
        assert notifier._client.is_closed is False

    assert notifier._client.is_closed is True
