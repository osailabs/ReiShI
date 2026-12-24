"""CPU-only tests for ReiShI closed-loop daemon automation, approvals, graduation PRs, and webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import sqlalchemy as sa

from reishi.common.config import (
    ArtifactStoreConfig,
    GitHubConfig,
    NotificationsConfig,
    ProfileConfig,
    ReishiConfig,
    RSIConfig,
    TelemetrySyncConfig,
)
from reishi.common.enums import (
    ExperimentAxis,
    HardwareValidityFlag,
    RunStatus,
    RunTier,
    SchedulePhase,
    Verdict,
)
from reishi.connectors.github_connector import GitHubConnector
from reishi.connectors.webhooks import (
    WebhookNotifier,
    detect_webhook_format,
    mask_webhook_url,
)
from reishi.orchestrator import (
    ApprovalService,
    IntegrityAuditor,
    OperatorEvaluationEngine,
    OperatorVersionCreate,
    ReishiDaemon,
)
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    FrontierAnchorCreate,
    IdeaCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    AgentReview,
    ApprovalRequest,
    IdeaInbox,
    MetaEfficiencySnapshot,
    OperatorEval,
    OperatorVersion,
)
from reishi.storage.parquet_sink import ParquetTelemetryWriter
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _base_ts(offset_sec: int = 0) -> datetime:
    return datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_sec)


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
            manifest_sha256="sha256:manifest_proxy",
        )
    )
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id=snap_id,
            name="pretrain_v1",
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
            dataloader_seed=42,
            is_calibrated=True,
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
    m_flop: float | None = None,
    m_wallclock: float | None = None,
    direct_flops: float = 1.0e16,
    all_in_flops: float = 1.05e16,
    wallclock_gpu_hours: float = 0.5,
    status: RunStatus = RunStatus.COMPLETED,
    is_pareto_frontier: bool = False,
    compared_anchor_id: str | None = None,
    thread_id: str | None = None,
    operator_version_id: str | None = None,
    config_json: dict[str, Any] | None = None,
    verdict: Verdict | None = None,
) -> tuple[str, str]:
    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title=title,
            axis=axis,
            hypothesis=f"Hypothesis for {title}",
            minimal_diff_summary=f"Minimal diff for {title}",
            base_git_sha="a" * 40,
            config_json=dict(config_json) if config_json is not None else {"title": title},
            thread_id=thread_id,
            operator_version_id=operator_version_id,
        )
    )
    archive.create_run(
        RunCreate(
            run_id=run_id,
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            compared_anchor_id=compared_anchor_id,
            runner_adapter="bare_metal_torchrun",
            hardware_sku="8xH100-SXM5-80GB",
            tier=RunTier.T2_SWEEP,
            schedule_phase=SchedulePhase.DECAYED,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000,
            status=status,
            hardware_validity_flag=HardwareValidityFlag.CLEAN,
        )
    )
    archive.update_run(
        run_id,
        RunSummaryUpdate(
            direct_flops=direct_flops,
            all_in_flops=all_in_flops,
            wallclock_gpu_hours=wallclock_gpu_hours,
            m_flop=m_flop,
            m_wallclock=m_wallclock,
            causality_check_passed=True,
            is_pareto_frontier=is_pareto_frontier,
        ),
    )
    if verdict is not None:
        archive.record_verdict(
            exp.experiment_id,
            verdict,
            diagnosis=f"Recorded verdict {verdict.value} for {title}.",
        )
    return exp.experiment_id, run_id


def _add_skeptic_approval(
    db: DatabaseManager,
    *,
    run_id: str,
    experiment_id: str,
    summary: str = "Skeptic verified clean scaling gain.",
) -> None:
    with db.session() as sess:
        sess.add(
            AgentReview(
                run_id=run_id,
                experiment_id=experiment_id,
                reviewer_role="skeptic",
                verdict="approve_promotion",
                checks_json={"flops_verified": True, "causality_passed": True},
                objections=[],
                summary=summary,
            )
        )


def _seed_anchor(
    archive: ArchiveRepository,
    *,
    suite_id: str,
    snap_id: str,
    fp_hash: str,
) -> str:
    _, anchor_run_id = _create_exp_and_run(
        archive,
        run_id="run_anchor_base",
        title="Baseline frontier anchor",
        axis=ExperimentAxis.ARCHITECTURE,
        fp_hash=fp_hash,
        snap_id=snap_id,
        m_flop=1.0,
        m_wallclock=1.0,
        is_pareto_frontier=True,
    )
    anchor = archive.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v001",
            fingerprint_hash=fp_hash,
            hardware_sku="8xH100-SXM5-80GB",
            eval_suite_id=suite_id,
            axis_type="direct_flops",
            schedule_phase="decayed",
            promoted_from_run_id=anchor_run_id,
            curve_fit_params={"irreducible_e": 0.20, "scale_a": 10.0, "alpha": 0.10},
            interpolated_surface={},
            noise_model_params={"bpb_stderr": 0.005},
        )
    )
    return anchor.anchor_id


def _make_cfg(
    tmp_path: Path,
    *,
    notifications: NotificationsConfig | None = None,
    github: GitHubConfig | None = None,
    rsi: RSIConfig | None = None,
) -> ReishiConfig:
    return ReishiConfig(
        profile=ProfileConfig(lab_name="testlab"),
        artifact_store=ArtifactStoreConfig(
            local_root=str(tmp_path / "artifacts"),
            min_free_disk_gb=0.01,
        ),
        telemetry_sync=TelemetrySyncConfig(spool_dir=str(tmp_path / "spool")),
        github=github if github is not None else GitHubConfig(auto_open_graduation_prs=False),
        notifications=(
            notifications
            if notifications is not None
            else NotificationsConfig(enabled=False)
        ),
        rsi=rsi if rsi is not None else RSIConfig(export_verified_rl_trajectories=False),
    )


# ---------------------------------------------------------------------------
# Test 1: WebhookNotifier formats, HMAC-SHA256 signing, masking, errors, muting
# ---------------------------------------------------------------------------


def test_webhook_notifier_formats_hmac_masking_errors_and_muting() -> None:
    captured: list[tuple[str, dict[str, str], bytes, dict[str, Any]]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        raw = request.content
        captured.append(
            (
                str(request.url),
                dict(request.headers),
                raw,
                json.loads(raw.decode("utf-8")),
            )
        )
        return httpx.Response(200, json={"ok": True})

    cfg = ReishiConfig(
        profile=ProfileConfig(lab_name="osailabs"),
        notifications=NotificationsConfig(
            enabled=True,
            notify_on_run_failure=False,
        ),
    )

    # URL masking never exposes webhook secret tokens
    discord_url = "https://discord.com/api/webhooks/123456789/super_secret_discord_token"
    slack_url = "https://hooks.slack.com/services/T0001/B0002/super_secret_slack_token"
    generic_url = "https://hooks.example.org/v1/reishi/super_secret_path"

    assert detect_webhook_format(discord_url) == "discord"
    assert detect_webhook_format(slack_url) == "slack"
    assert detect_webhook_format(generic_url) == "generic"

    masked_discord = mask_webhook_url(discord_url)
    assert masked_discord is not None
    assert "super_secret_discord_token" not in masked_discord
    assert masked_discord.endswith("/***")

    # Discord embed payload
    with WebhookNotifier(
        cfg,
        webhook_url=discord_url,
        transport=httpx.MockTransport(ok_handler),
    ) as discord_notifier:
        res_discord = discord_notifier.send_event(
            "critical_integrity",
            title="Physics violation caught",
            message="all_in_flops < direct_flops",
            severity="critical",
            metadata={"run_id": "run_bad_01"},
        )
        assert res_discord.delivered is True
        assert res_discord.format_used == "discord"
        assert res_discord.status_code == 200
        assert res_discord.endpoint_masked == masked_discord

        # Muted event is skipped without firing HTTP request
        before_count = len(captured)
        res_muted = discord_notifier.send_event(
            "run_failure",
            title="Run failed",
            message="OOM",
            severity="warning",
        )
        assert res_muted.delivered is False
        assert res_muted.skipped_reason == "notifications_disabled_or_event_muted"
        assert len(captured) == before_count

    _, _, _, discord_payload = captured[0]
    assert "embeds" in discord_payload
    assert discord_payload["embeds"][0]["title"].startswith("[CRITICAL]")
    assert discord_payload["embeds"][0]["color"] == 0xF43F5E

    # Slack Block Kit payload
    with WebhookNotifier(
        cfg,
        webhook_url=slack_url,
        transport=httpx.MockTransport(ok_handler),
    ) as slack_notifier:
        res_slack = slack_notifier.send_event(
            "frontier_promotion",
            title="Frontier promoted",
            message="Run run_win_01 promoted",
            severity="success",
            metadata={"m_flop": "1.40x"},
        )
        assert res_slack.delivered is True
        assert res_slack.format_used == "slack"
        assert res_slack.endpoint_masked is not None
        assert "super_secret_slack_token" not in res_slack.endpoint_masked

    _, _, _, slack_payload = captured[1]
    assert "blocks" in slack_payload
    assert slack_payload["blocks"][0]["type"] == "header"
    assert "[OK]" in slack_payload["blocks"][0]["text"]["text"]

    # Generic JSON + HMAC-SHA256 signature verification
    secret = "whsec_test_signing_secret_123"
    with WebhookNotifier(
        cfg,
        webhook_url=generic_url,
        webhook_secret=secret,
        transport=httpx.MockTransport(ok_handler),
    ) as generic_notifier:
        res_gen = generic_notifier.send_event(
            "graduation_pr",
            title="Graduation PR #42",
            message="Opened PR",
            severity="success",
            metadata={"pr_number": 42},
        )
        assert res_gen.delivered is True
        assert res_gen.format_used == "generic"
        st = generic_notifier.status()
        assert st["configured"] is True
        assert st["signing_configured"] is True
        assert "super_secret_path" not in str(st["endpoint_masked"])

    _, gen_headers, gen_raw, gen_payload = captured[2]
    expected_sig = "sha256=" + hmac.new(secret.encode("utf-8"), gen_raw, hashlib.sha256).hexdigest()
    assert gen_headers.get("x-reishi-signature") == expected_sig
    assert gen_headers.get("x-reishi-event") == "graduation_pr"
    assert gen_payload["schema_version"] == "reishi.webhook.v1"
    assert gen_payload["event_kind"] == "graduation_pr"
    assert gen_payload["metadata"]["pr_number"] == 42

    # Non-raising error handling: HTTP 500 + network ConnectError
    def err_500_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server failure")

    with WebhookNotifier(
        cfg,
        webhook_url=generic_url,
        transport=httpx.MockTransport(err_500_handler),
    ) as err_notifier:
        res_500 = err_notifier.send_event(
            "frontier_promotion", title="t", message="m", severity="info"
        )
        assert res_500.delivered is False
        assert res_500.status_code == 500
        assert res_500.error is not None and "500" in res_500.error

    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with WebhookNotifier(
        cfg,
        webhook_url=generic_url,
        transport=httpx.MockTransport(connect_err_handler),
    ) as net_err_notifier:
        res_net = net_err_notifier.send_event(
            "frontier_promotion", title="t", message="m", severity="info"
        )
        assert res_net.delivered is False
        assert res_net.error is not None and "connection refused" in res_net.error


# ---------------------------------------------------------------------------
# Test 2: Daemon Integrity Promotion Gate blocks critical physics violation
# ---------------------------------------------------------------------------


def test_daemon_integrity_promotion_gate_blocks_critical_violation(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(tmp_path / "artifacts")
    cfg = _make_cfg(
        tmp_path,
        notifications=NotificationsConfig(enabled=True),
        rsi=RSIConfig(
            enable_integrity_promotion_gate=True,
            export_verified_rl_trajectories=False,
        ),
    )
    now = _base_ts()

    webhook_events: list[dict[str, Any]] = []

    def webhook_handler(request: httpx.Request) -> httpx.Response:
        webhook_events.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    try:
        anchor_id = _seed_anchor(archive, suite_id=suite_id, snap_id=snap_id, fp_hash=fp_hash)

        # Winning run (m_flop=1.4, Skeptic approved) with CRITICAL physics violation: all_in < direct!
        bad_exp_id, bad_run_id = _create_exp_and_run(
            archive,
            run_id="run_bad_physics",
            title="Impossible FLOPs accounting winner",
            axis=ExperimentAxis.KERNELS,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.40,
            m_wallclock=1.35,
            direct_flops=1.0e16,
            all_in_flops=5.0e15,  # CRITICAL: PHYS_ALL_IN_LT_DIRECT_FLOPS
            compared_anchor_id=anchor_id,
        )
        _add_skeptic_approval(db, run_id=bad_run_id, experiment_id=bad_exp_id)

        with (
            DuckDBTelemetryReader(parquet_root) as reader,
            WebhookNotifier(
                cfg,
                webhook_url="https://hooks.example.org/reishi",
                transport=httpx.MockTransport(webhook_handler),
            ) as notifier,
        ):
            daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                auto_promote_winners=True,
                webhook_notifier=notifier,
            )

            tick1 = daemon.run_once(now=now, current_free_disk_gb=200.0)
            assert tick1.errors == []
            assert tick1.integrity_critical_count >= 1
            assert bad_run_id in tick1.integrity_blocked_promotions
            assert bad_run_id not in tick1.promoted_runs
            assert len(tick1.promotion_requests_created) == 1
            assert tick1.webhooks_sent == 2

            # Run was NOT promoted to Pareto frontier
            run_after = archive.get_run(bad_run_id)
            assert run_after is not None
            assert run_after.is_pareto_frontier is False

            # ApprovalRequest records integrity_blocked=True and critical findings
            with db.session() as sess:
                req = sess.get(ApprovalRequest, tick1.promotion_requests_created[0])
                assert req is not None
                assert req.request_kind == "frontier_promotion"
                assert req.status == "pending"
                assert req.evidence_json["integrity_blocked"] is True
                assert req.evidence_json["integrity_trust_score"] < 100.0
                crit_rules = {
                    f["rule_id"] for f in req.evidence_json["critical_findings"]
                }
                assert "PHYS_ALL_IN_LT_DIRECT_FLOPS" in crit_rules

            # Webhooks fired: critical_integrity + approval_requested (warning)
            event_kinds = [ev["event_kind"] for ev in webhook_events]
            assert "critical_integrity" in event_kinds
            assert "approval_requested" in event_kinds
            approval_ev = next(ev for ev in webhook_events if ev["event_kind"] == "approval_requested")
            assert approval_ev["severity"] == "warning"

            # Second tick deduplicates both webhook alerts and approval requests
            tick2 = daemon.run_once(now=now + timedelta(seconds=15), current_free_disk_gb=200.0)
            assert tick2.errors == []
            assert tick2.promotion_requests_created == []
            assert tick2.webhooks_sent == 0
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# Test 3: Clean winner -> auto-promote -> Graduation PR -> webhooks
# ---------------------------------------------------------------------------


def test_daemon_clean_winner_promotes_and_opens_graduation_pr_with_webhooks(
    tmp_path: Path,
) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(tmp_path / "artifacts")
    cfg = _make_cfg(
        tmp_path,
        github=GitHubConfig(
            target_recipe_repo="osailabs/model1-recipe",
            auto_open_graduation_prs=True,
        ),
        notifications=NotificationsConfig(enabled=True),
        rsi=RSIConfig(
            enable_integrity_promotion_gate=True,
            export_verified_rl_trajectories=False,
        ),
    )
    now = _base_ts()

    pr_requests: list[dict[str, Any]] = []
    webhook_events: list[dict[str, Any]] = []

    def github_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/repos/osailabs/model1-recipe/pulls"
        payload = json.loads(request.content.decode("utf-8"))
        pr_requests.append(payload)
        return httpx.Response(
            201,
            json={
                "number": 42,
                "title": payload["title"],
                "html_url": "https://github.com/osailabs/model1-recipe/pull/42",
                "state": "open",
            },
        )

    def webhook_handler(request: httpx.Request) -> httpx.Response:
        webhook_events.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    try:
        anchor_id = _seed_anchor(archive, suite_id=suite_id, snap_id=snap_id, fp_hash=fp_hash)

        clean_exp_id, clean_run_id = _create_exp_and_run(
            archive,
            run_id="run_clean_winner",
            title="Clean fused attention kernel",
            axis=ExperimentAxis.KERNELS,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.35,
            m_wallclock=1.28,
            direct_flops=1.0e16,
            all_in_flops=1.05e16,
            compared_anchor_id=anchor_id,
        )
        _add_skeptic_approval(db, run_id=clean_run_id, experiment_id=clean_exp_id)

        # Write real backing step_metrics telemetry so integrity audit yields verified 100.0/100
        writer = ParquetTelemetryWriter(parquet_root)
        for step_idx, (loss_v, bpb_v) in enumerate([(2.10, 0.72), (1.95, 0.67), (1.82, 0.62)]):
            writer.write_row(
                "step_metrics",
                {
                    "run_id": clean_run_id,
                    "step": (step_idx + 1) * 100,
                    "ts": now + timedelta(seconds=step_idx * 10),
                    "tokens_seen": (step_idx + 1) * 100_000,
                    "direct_flops": (step_idx + 1) * 3.0e15,
                    "all_in_flops": (step_idx + 1) * 3.15e15,
                    "wallclock_gpu_hours": (step_idx + 1) * 0.15,
                    "train_loss": loss_v,
                    "train_bpb": bpb_v,
                    "val_bpb_overall": bpb_v,
                    "mfu": 0.45,
                    "lr": 3e-4,
                },
            )
        writer.flush()

        with (
            DuckDBTelemetryReader(parquet_root) as reader,
            GitHubConnector(
                token="ghp_mock_token",
                default_repo="osailabs/model1-recipe",
                transport=httpx.MockTransport(github_handler),
            ) as gh_connector,
            WebhookNotifier(
                cfg,
                webhook_url="https://hooks.example.org/reishi",
                transport=httpx.MockTransport(webhook_handler),
            ) as notifier,
        ):
            daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                auto_promote_winners=True,
                webhook_notifier=notifier,
                github_connector=gh_connector,
            )

            tick = daemon.run_once(now=now, current_free_disk_gb=200.0)
            assert tick.errors == []
            assert tick.integrity_critical_count == 0
            assert tick.integrity_blocked_promotions == []
            assert tick.promoted_runs == [clean_run_id]
            assert tick.graduation_prs_opened == [
                "https://github.com/osailabs/model1-recipe/pull/42"
            ]
            assert tick.webhooks_sent == 2

            run_after = archive.get_run(clean_run_id)
            exp_after = archive.get_experiment(clean_exp_id)
            assert run_after is not None and run_after.is_pareto_frontier is True
            assert exp_after is not None and exp_after.verdict == Verdict.CONFIRMED.value

            # Graduation PR includes integrity trust score badge
            assert len(pr_requests) == 1
            pr_body = str(pr_requests[0]["body"])
            assert "ReiShI Deterministic Integrity Verification" in pr_body
            assert "`verified`" in pr_body
            assert "100.0/100" in pr_body
            assert clean_run_id in pr_body

            # Webhooks fired: frontier_promotion + graduation_pr
            kinds = [ev["event_kind"] for ev in webhook_events]
            assert kinds == ["frontier_promotion", "graduation_pr"]
            assert all(ev["severity"] == "success" for ev in webhook_events)
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# Test 4: ApprovalService list, approve (+ promote + PR), reject, auto-expire
# ---------------------------------------------------------------------------


def test_approval_service_list_approve_reject_and_expire(tmp_path: Path) -> None:
    db, archive, suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    parquet_root.mkdir()
    cfg = _make_cfg(
        tmp_path,
        github=GitHubConfig(
            target_recipe_repo="osailabs/model1-recipe",
            auto_open_graduation_prs=False,
        ),
        notifications=NotificationsConfig(enabled=True),
    )

    pr_payloads: list[dict[str, Any]] = []
    webhook_events: list[dict[str, Any]] = []

    def github_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        pr_payloads.append(payload)
        return httpx.Response(
            201,
            json={
                "number": 77,
                "title": payload["title"],
                "html_url": "https://github.com/osailabs/model1-recipe/pull/77",
                "state": "open",
            },
        )

    def webhook_handler(request: httpx.Request) -> httpx.Response:
        webhook_events.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    try:
        anchor_id = _seed_anchor(archive, suite_id=suite_id, snap_id=snap_id, fp_hash=fp_hash)

        exp_ok_id, run_ok_id = _create_exp_and_run(
            archive,
            run_id="run_approval_ok",
            title="Human-approved frontier gain",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.25,
            m_wallclock=1.20,
            compared_anchor_id=anchor_id,
        )
        _add_skeptic_approval(db, run_id=run_ok_id, experiment_id=exp_ok_id)

        exp_rej_id, run_rej_id = _create_exp_and_run(
            archive,
            run_id="run_approval_rej",
            title="Rejected candidate",
            axis=ExperimentAxis.ATTENTION,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=1.30,
            compared_anchor_id=anchor_id,
        )

        now_real = datetime.now(UTC)
        with db.session() as sess:
            req_approve = ApprovalRequest(
                request_kind="frontier_promotion",
                experiment_id=exp_ok_id,
                run_id=run_ok_id,
                estimated_gpu_hours=0.5,
                summary="Approve run_approval_ok",
                evidence_json={"integrity_blocked": False, "m_flop": 1.25},
                status="pending",
                created_at=now_real - timedelta(minutes=10),
                expires_at=now_real + timedelta(hours=24),
            )
            req_reject = ApprovalRequest(
                request_kind="frontier_promotion",
                experiment_id=exp_rej_id,
                run_id=run_rej_id,
                estimated_gpu_hours=0.5,
                summary="Review integrity-blocked run_approval_rej",
                evidence_json={"integrity_blocked": True, "m_flop": 1.30},
                status="pending",
                created_at=now_real - timedelta(minutes=5),
                expires_at=now_real + timedelta(hours=24),
            )
            req_stale = ApprovalRequest(
                request_kind="tier3_run",
                experiment_id=exp_rej_id,
                run_id=run_rej_id,
                estimated_gpu_hours=12.0,
                summary="Stale expired request",
                evidence_json={},
                status="pending",
                created_at=now_real - timedelta(hours=72),
                expires_at=now_real - timedelta(hours=1),
            )
            sess.add_all([req_approve, req_reject, req_stale])
            sess.flush()
            approve_id = req_approve.approval_id
            reject_id = req_reject.approval_id
            stale_id = req_stale.approval_id

        with (
            DuckDBTelemetryReader(parquet_root) as reader,
            GitHubConnector(
                token="ghp_mock_token",
                default_repo="osailabs/model1-recipe",
                transport=httpx.MockTransport(github_handler),
            ) as gh_connector,
            WebhookNotifier(
                cfg,
                webhook_url="https://hooks.example.org/reishi",
                transport=httpx.MockTransport(webhook_handler),
            ) as notifier,
        ):
            auditor = IntegrityAuditor(db, telemetry_reader=reader, cfg=cfg, base_dir=tmp_path)
            svc = ApprovalService(
                cfg,
                db,
                archive=archive,
                telemetry_reader=reader,
                integrity_auditor=auditor,
                webhook_notifier=notifier,
                github_connector=gh_connector,
                base_dir=tmp_path,
            )

            # list_approvals auto-expires stale pending request
            pending_count, all_items = svc.list_approvals()
            assert pending_count == 2
            by_id = {item.approval_id: item for item in all_items}
            assert by_id[stale_id].status == "expired"
            assert by_id[reject_id].integrity_blocked is True
            assert by_id[approve_id].integrity_blocked is False

            # Approve -> executes frontier promotion + opens graduation PR + delivers webhooks
            approved_out = svc.decide_approval(
                approve_id,
                "approved",
                decided_by="human_lead",
                note="Looks clean",
                execute_action=True,
                open_graduation_pr=True,
            )
            assert approved_out.approval.status == "approved"
            assert approved_out.approval.decided_by == "human_lead"
            assert approved_out.action_executed is True
            assert approved_out.promoted_anchor_id is not None
            assert approved_out.graduation_pr is not None
            assert approved_out.graduation_pr.opened is True
            assert approved_out.graduation_pr.pr_number == 77
            assert approved_out.webhook_delivered is True
            assert len(pr_payloads) == 1
            assert [ev["event_kind"] for ev in webhook_events] == [
                "frontier_promotion",
                "graduation_pr",
            ]

            promoted_run = archive.get_run(run_ok_id)
            assert promoted_run is not None and promoted_run.is_pareto_frontier is True

            # Reject -> cleanly marks rejected without executing promotion
            rejected_out = svc.decide_approval(
                reject_id,
                "rejected",
                decided_by="human_lead",
                note="Blocked due to physics check",
            )
            assert rejected_out.approval.status == "rejected"
            assert rejected_out.action_executed is False
            assert rejected_out.graduation_pr is None

            rej_run = archive.get_run(run_rej_id)
            assert rej_run is not None and rej_run.is_pareto_frontier is False

            # Pending count is now 0
            pending_after, _ = svc.list_approvals(status="pending")
            assert pending_after == 0
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# Test 5: Second-Order RSI Loop (Meta-Scoring, Surrogate Idea Ranking, Outcome Calibration)
# ---------------------------------------------------------------------------


def test_daemon_continuous_second_order_rsi_loop(tmp_path: Path) -> None:
    db, archive, _suite_id, snap_id, fp_hash = _seed_archive(tmp_path)
    parquet_root = tmp_path / "parquet"
    parquet_root.mkdir()
    artifact_store = LocalArtifactStore(tmp_path / "artifacts")
    cfg = _make_cfg(
        tmp_path,
        rsi=RSIConfig(
            enable_surrogate_idea_ranking=True,
            enable_outcome_integrity_calibration=True,
            export_verified_rl_trajectories=False,
        ),
    )
    now = _base_ts()

    try:
        # 1. Register one active OperatorVersion and one shadow OperatorVersion
        op_engine = OperatorEvaluationEngine(db)
        active_op = op_engine.register_operator_version(
            OperatorVersionCreate(
                label="reishi-op-v1",
                model_provider="anthropic",
                model_name="claude-opus",
                prompt_hash="sha256:prompt1",
                code_git_sha="b" * 40,
            )
        )
        shadow_op = op_engine.register_operator_version(
            OperatorVersionCreate(
                label="reishi-op-shadow",
                model_provider="anthropic",
                model_name="claude-sonnet",
                prompt_hash="sha256:prompt2",
                code_git_sha="c" * 40,
            )
        )
        with db.session() as sess:
            op_row = sess.get(OperatorVersion, active_op.operator_version_id)
            assert op_row is not None
            op_row.status = "active"
            shadow_row = sess.get(OperatorVersion, shadow_op.operator_version_id)
            assert shadow_row is not None
            assert shadow_row.status == "shadow"

        # 2. Create a ResearchThread on ATTENTION that becomes saturated (3 zero-gain runs)
        sat_thread = archive.create_thread(
            title="Saturated Attention Tweaks",
            axis=ExperimentAxis.ATTENTION,
            conjecture="Minor attention head scaling tweaks yield gains",
        )
        for idx, m_val in enumerate([0.98, 0.99, 1.00]):
            _create_exp_and_run(
                archive,
                run_id=f"run_sat_attn_{idx}",
                title=f"Saturated attention tweak {idx}",
                axis=ExperimentAxis.ATTENTION,
                fp_hash=fp_hash,
                snap_id=snap_id,
                m_flop=m_val,
                m_wallclock=m_val,
                thread_id=sat_thread.thread_id,
                operator_version_id=active_op.operator_version_id,
                config_json={"lr": 3e-4, "variant": idx},
            )

        # 3. Seed strong historical runs on KERNELS so surrogate favors KERNELS
        for idx, m_val in enumerate([1.35, 1.42, 1.48]):
            _create_exp_and_run(
                archive,
                run_id=f"run_win_kernel_{idx}",
                title=f"Winning fused kernel {idx}",
                axis=ExperimentAxis.KERNELS,
                fp_hash=fp_hash,
                snap_id=snap_id,
                m_flop=m_val,
                m_wallclock=m_val,
                operator_version_id=active_op.operator_version_id,
                config_json={"lr": 3e-4, "variant": idx},
            )

        # 4. Seed two queued IdeaInbox items at identical initial priority=50
        idea_strong = archive.enqueue_idea(
            IdeaCreate(
                title="Fused Triton SwiGLU backward kernel",
                description="Eliminate intermediate HBM writes in SwiGLU backward.",
                axis=ExperimentAxis.KERNELS,
                priority=50,
            )
        )
        idea_saturated = archive.enqueue_idea(
            IdeaCreate(
                title="Another tiny attention head scaling tweak",
                description="Adjust attention scale factor slightly on saturated thread.",
                axis=ExperimentAxis.ATTENTION,
                priority=50,
                prior_art_report={"thread_id": sat_thread.thread_id},
            )
        )

        # 5. Seed a REFUTED experiment with a deterministic integrity finding on its run
        _refuted_exp_id, _refuted_run_id = _create_exp_and_run(
            archive,
            run_id="run_refuted_bad_flops",
            title="Refuted run with broken FLOPs logging",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            fp_hash=fp_hash,
            snap_id=snap_id,
            m_flop=0.92,
            direct_flops=1.0e16,
            all_in_flops=4.0e15,  # triggers PHYS_ALL_IN_LT_DIRECT_FLOPS
            operator_version_id=active_op.operator_version_id,
            verdict=Verdict.REFUTED,
        )

        with DuckDBTelemetryReader(parquet_root) as reader:
            auditor = IntegrityAuditor(
                db,
                telemetry_reader=reader,
                cfg=cfg,
                base_dir=tmp_path,
                artifact_store=artifact_store,
            )
            daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                integrity_auditor=auditor,
                enable_integrity_audit=True,
                enable_meta_scoring=True,
                enable_surrogate_ranking=True,
                enable_outcome_calibration=True,
            )

            tick1 = daemon.run_once(now=now, current_free_disk_gb=200.0)
            assert tick1.errors == []

            # Meta-efficiency & active OperatorVersion eval persisted
            assert tick1.meta_efficiency_snapshots_recorded == 1
            assert tick1.operator_evals_recorded == 1
            with db.session() as sess:
                meta_rows = list(sess.execute(sa.select(MetaEfficiencySnapshot)).scalars())
                op_eval_rows = list(sess.execute(sa.select(OperatorEval)).scalars())
            assert len(meta_rows) == 1
            assert len(op_eval_rows) == 1
            assert op_eval_rows[0].operator_version_id == active_op.operator_version_id

            # Surrogate ranked ideas & penalized saturated thread
            assert tick1.ideas_reranked_count == 2
            with db.session() as sess:
                strong_after = sess.get(IdeaInbox, idea_strong.idea_id)
                sat_after = sess.get(IdeaInbox, idea_saturated.idea_id)
            assert strong_after is not None and sat_after is not None
            assert strong_after.priority > sat_after.priority
            assert strong_after.priority > 50
            assert sat_after.priority < 50
            assert sat_after.prior_art_report["surrogate_ranking"]["is_saturated"] is True

            # Outcome-driven weak supervision auto-calibrated confirmed_catch
            assert tick1.outcome_calibrations_recorded >= 1
            learned_after_t1 = auditor.get_learned_model()
            auto_fb = [
                fb
                for fb in learned_after_t1.feedback_history
                if fb.recorded_by == "outcome_auto_calibrator"
            ]
            assert len(auto_fb) >= 1
            assert all(fb.verdict == "confirmed_catch" for fb in auto_fb)
            assert any(fb.rule_id == "PHYS_ALL_IN_LT_DIRECT_FLOPS" for fb in auto_fb)
            cal = learned_after_t1.rule_calibrations["PHYS_ALL_IN_LT_DIRECT_FLOPS"]
            assert cal.true_positives >= 1

            # Second tick is fully idempotent (no duplicate snapshots, evals, drift, or calibrations)
            tick2 = daemon.run_once(now=now + timedelta(seconds=30), current_free_disk_gb=200.0)
            assert tick2.errors == []
            assert tick2.meta_efficiency_snapshots_recorded == 0
            assert tick2.operator_evals_recorded == 0
            assert tick2.ideas_reranked_count == 0
            assert tick2.outcome_calibrations_recorded == 0

            with db.session() as sess:
                assert len(list(sess.execute(sa.select(MetaEfficiencySnapshot)).scalars())) == 1
                assert len(list(sess.execute(sa.select(OperatorEval)).scalars())) == 1

            # Fresh daemon instance after restart also stays idempotent for outcome calibration
            fresh_daemon = ReishiDaemon(
                cfg,
                base_dir=tmp_path,
                db=db,
                telemetry_reader=reader,
                artifact_store=artifact_store,
                enable_meta_scoring=False,
                enable_surrogate_ranking=False,
                enable_outcome_calibration=True,
            )
            tick3 = fresh_daemon.run_once(
                now=now + timedelta(seconds=60), current_free_disk_gb=200.0
            )
            assert tick3.errors == []
            assert tick3.outcome_calibrations_recorded == 0
    finally:
        db.dispose()
