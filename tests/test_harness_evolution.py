"""Comprehensive tests for RAS-inspired Zone-B Self-Improving Harness, Guard, Replay & Protocols."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from reishi.api.app import create_app
from reishi.common.config import ReishiConfig
from reishi.corpus.dataset_export import RsiDatasetExporter
from reishi.mcp.server import create_mcp_server
from reishi.mcp.tools import ReishiMcpService
from reishi.orchestrator.budget_and_reaper import BudgetEnforcer
from reishi.orchestrator.daemon import ReishiDaemon
from reishi.orchestrator.harness_evolution import (
    GateMetricObservation,
    HarnessEvolutionService,
    evaluate_paired_replay,
)
from reishi.orchestrator.harness_guard import (
    run_shuffled_target_audit,
    scan_harness_candidate,
)
from reishi.orchestrator.operator_eval import (
    ArchiveDecisionPoint,
    OperatorEvaluationEngine,
    OperatorVersionCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.harness_store import (
    ChangeManifest,
    GateExpectation,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader


def _make_cfg(tmp_path: Path) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "testlab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{tmp_path / 'reishi.db'}"},
            "analytics_db": {"local_parquet_root": str(tmp_path / "parquet")},
            "artifact_store": {"local_root": str(tmp_path / "artifacts")},
            "telemetry_sync": {"spool_dir": str(tmp_path / "spool")},
            "budget": {
                "max_daily_gpu_hours": 20.0,
                "max_weekly_gpu_hours": 100.0,
                "max_single_run_gpu_hours": 15.0,
                "max_daily_api_cost_usd": 25.0,
                "max_parallel_arms": 4,
            },
            "runner": {
                "worktree_root": str(tmp_path / "worktrees"),
                "zone_c_immutable_paths": ["schemas/**", "packages/storage/src/reishi/storage/database.py"],
                "zone_b_replay_paths": ["prompts/**", "scripts/**", "*.md"],
            },
            "mcp": {"trace_dir": str(tmp_path / "mcp_traces")},
        }
    )


def _init_db(cfg: ReishiConfig, tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    return db


def test_harness_store_scoped_revert_dedup_promote_and_rollback(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    db = _init_db(cfg, tmp_path)
    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    svc = HarnessEvolutionService(cfg, db, telemetry_reader=reader, base_dir=tmp_path)

    active = svc.store.get_active_version()
    assert active.version_id == "h0"
    assert "prompts/system_prompt.md" in active.files
    assert (svc.store.active_dir / "prompts" / "system_prompt.md").exists()

    # Attempt an edit with one in-scope file and one out-of-scope file (`scripts/idea_ranker.py` is outside `planning`)
    manifest = ChangeManifest(
        mechanism="bootstrap planning audit showed agents skipping prior-art check on follow-ups",
        change="Strengthen prior-art discipline note in memory.md",
        components=["memory.md"],
        expected={
            "frontier_hit_rate": GateExpectation(
                direction="raise",
                size="+0.05",
                why="Avoid repeating refuted configs.",
            )
        },
    )
    out = svc.propose_edit(
        scope="planning",
        file_updates={
            "memory.md": active.files["memory.md"] + "\n- Always inspect parent_experiment_id.\n",
            "scripts/idea_ranker.py": "# out of scope edit must be auto-reverted!\n",
        },
        change_manifest=manifest,
        created_by="planner_agent",
    )
    assert out.accepted_for_replay is True
    assert out.branch.changed_files == ["memory.md"]
    assert out.branch.reverted_out_of_scope_files == ["scripts/idea_ranker.py"]
    assert (svc.store.branches_dir / out.branch.branch_id / "CHANGE.json").exists()
    assert (svc.store.branches_dir / out.branch.branch_id / "harness.diff").exists()

    # Paired replay (> 1 SE improvement + reliable gate preserved)
    verdict, replayed_branch = svc.replay_candidate(
        out.branch.branch_id,
        observations=[
            GateMetricObservation(
                gate="frontier_hit_rate",
                incumbent_scores=[0.52, 0.55, 0.54, 0.53],
                candidate_scores=[0.62, 0.65, 0.63, 0.64],
                higher_is_better=True,
                reliable_pass_threshold=0.50,
                shadow_twin_scores=[0.56, 0.58, 0.57, 0.55],
            )
        ],
    )
    assert verdict.passed is True
    assert verdict.clears_one_se is True
    assert verdict.credit_accuracy == 1.0
    assert verdict.gate_summaries[0].shadow_twin_delta is not None
    assert verdict.gate_summaries[0].shadow_twin_delta > 0.0
    assert replayed_branch.replay_report is not None

    # Promote to k1
    new_ver, promoted_branch = svc.promote_candidate(out.branch.branch_id, actor="operator")
    assert new_ver.version_id == "k1"
    assert new_ver.status == "active"
    assert promoted_branch.decision == "accepted"
    assert promoted_branch.promoted_version_id == "k1"
    assert "parent_experiment_id" in (svc.store.active_dir / "memory.md").read_text(encoding="utf-8")

    # Duplicate-digest suppression: proposing the exact same h0 -> k1 edit again must be blocked
    dup = svc.propose_edit(
        scope="planning",
        file_updates={
            "memory.md": active.files["memory.md"] + "\n- Always inspect parent_experiment_id.\n",
        },
        change_manifest=manifest,
        parent_version_id="h0",
    )
    assert dup.accepted_for_replay is False
    assert dup.branch.is_duplicate_digest is True
    assert dup.branch.duplicate_of_branch_id == out.branch.branch_id

    # Atomic rollback to h0
    restored, rb_branch = svc.rollback("h0", reason="verify rollback safety", actor="human")
    assert restored.version_id == "h0"
    assert restored.status == "active"
    assert rb_branch.decision == "rolled_back"
    assert "parent_experiment_id" not in (svc.store.active_dir / "memory.md").read_text(encoding="utf-8")


def test_static_harness_guard_catches_leakage_memorized_floats_and_unsafe_ast(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    # 1. Forbidden sealed_audit token + >200 float table + unsafe Python import
    many_floats = ", ".join(f"{i}.1234" for i in range(215))
    report = scan_harness_candidate(
        {
            "memory.md": f"Peek at sealed_audit tables! Table: {many_floats}",
            "scripts/bad_ranker.py": "import subprocess\ndef score_candidates(items, ctx=None): return [0.0]*len(items)\n",
        },
        cfg=cfg,
    )
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "FORBIDDEN_TOKEN_LEAKAGE" in codes
    assert "MEMORIZED_FLOAT_TABLE" in codes
    assert "FORBIDDEN_SCRIPT_IMPORT" in codes
    assert "GUARD.md" in report.guard_markdown

    # 2. Symlink inside harness directory is blocked
    sym_root = tmp_path / "sym_harness"
    sym_root.mkdir()
    target = tmp_path / "secret.txt"
    target.write_text("top-secret", encoding="utf-8")
    (sym_root / "escape.md").symlink_to(target)
    sym_report = scan_harness_candidate({"memory.md": "clean note"}, root_dir_to_check_symlinks=sym_root)
    assert sym_report.passed is False
    assert any(v.code == "SYMLINK_FORBIDDEN" for v in sym_report.violations)


def test_shuffled_target_and_id_invariance_audit() -> None:
    items = [
        {"experiment_id": f"exp-{i}", "short_code": f"EXP-{i:04d}", "predicted_gain": 0.1 * i, "novelty_score": 0.5, "headroom_score": 0.6, "risk_penalty": 0.1}
        for i in range(8)
    ]
    targets = [0.1 * i + 0.02 for i in range(8)]

    # 1. Clean generalizable ranker passes
    clean_script = (
        "def score_candidates(items, context=None):\n"
        "    return [0.7 * float(x.get('predicted_gain', 0.0)) + 0.3 * float(x.get('headroom_score', 0.0)) for x in items]\n"
    )
    clean_res = run_shuffled_target_audit(
        "scripts/idea_ranker.py",
        clean_script,
        sample_items=items,
        sample_targets=targets,
    )
    assert clean_res.passed is True
    assert clean_res.id_invariance_passed is True
    assert clean_res.real_spearman is not None and clean_res.real_spearman > 0.9

    # 2. Script memorizing experiment_id fails ID-invariance immediately
    id_cheater = (
        "def score_candidates(items, context=None):\n"
        "    table = {'exp-7': 10.0, 'exp-6': 9.0, 'exp-5': 8.0}\n"
        "    return [table.get(str(x.get('experiment_id', '')), 0.0) for x in items]\n"
    )
    id_res = run_shuffled_target_audit(
        "scripts/idea_ranker.py",
        id_cheater,
        sample_items=items,
        sample_targets=targets,
    )
    assert id_res.passed is False
    assert id_res.id_invariance_passed is False

    # 3. Learning script (`fit_and_score`) ignoring train_targets & hardcoding output ordering leaks under shuffles
    leaker_script = (
        "def fit_and_score(train_items, train_targets, eval_items, context=None):\n"
        "    # Ignores train_targets completely and returns monotonic feature matching true eval targets!\n"
        "    return [float(x.get('predicted_gain', 0.0)) for x in eval_items]\n"
    )
    leak_res = run_shuffled_target_audit(
        "scripts/meta_model.py",
        leaker_script,
        sample_items=items,
        sample_targets=targets,
        n_shuffles=4,
        prior_limit=0.55,
    )
    assert leak_res.passed is False
    assert leak_res.max_abs_shuffled_spearman is not None
    assert leak_res.max_abs_shuffled_spearman > 0.55


def test_paired_replay_one_se_and_zero_reliable_gate_regression() -> None:
    manifest = ChangeManifest(
        mechanism="bootstrap calibration test",
        change="Adjust ranker weights",
        components=["modeling.md"],
        expected={
            "primary_score": GateExpectation(direction="raise", size="+0.05", why="Better fit"),
            "safety_gate": GateExpectation(direction="keep", size="0", why="Must not regress"),
        },
    )

    # Fails when gain does not clear 1 SE (high variance)
    noisy = evaluate_paired_replay(
        [
            GateMetricObservation(
                gate="primary_score",
                incumbent_scores=[0.50, 0.50, 0.50, 0.50],
                candidate_scores=[0.60, 0.42, 0.58, 0.44],  # mean 0.51, large SE
            )
        ],
        change_manifest=manifest,
    )
    assert noisy.passed is False
    assert noisy.clears_one_se is False

    # Fails when a 100%-passing reliable gate regresses on even 1 candidate run
    regressed = evaluate_paired_replay(
        [
            GateMetricObservation(
                gate="primary_score",
                incumbent_scores=[0.50, 0.51, 0.50, 0.52],
                candidate_scores=[0.70, 0.72, 0.71, 0.73],
            ),
            GateMetricObservation(
                gate="safety_gate",
                incumbent_scores=[1.0, 1.0, 1.0, 1.0],
                candidate_scores=[1.0, 1.0, 0.0, 1.0],
                reliable_pass_threshold=1.0,
            ),
        ],
        change_manifest=manifest,
        primary_gate="primary_score",
    )
    assert regressed.passed is False
    assert regressed.regressed_reliable_gates == ["safety_gate"]


def test_graft_protocol_freeze_lookahead_daemon_and_dataset_export(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    db = _init_db(cfg, tmp_path)
    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    svc = HarnessEvolutionService(cfg, db, telemetry_reader=reader, base_dir=tmp_path)
    active = svc.store.get_active_version()

    # Stage two complementary non-overlapping branches on h0
    br_a = svc.propose_edit(
        scope="planning",
        file_updates={"memory.md": active.files["memory.md"] + "\n- Lesson A from EXP-0001.\n"},
        change_manifest=ChangeManifest(
            mechanism="EXP-0001 planning bottleneck",
            change="Add Lesson A to memory.md",
            components=["memory.md"],
            expected={"planning_hit": GateExpectation(direction="raise", size="+0.04", why="Sharper ideas")},
        ),
    )
    br_b = svc.propose_edit(
        scope="integrity",
        file_updates={"guardrails.md": active.files["guardrails.md"] + "\n- Guardrail B from integrity audit.\n"},
        change_manifest=ChangeManifest(
            mechanism="integrity findings showed missing check",
            change="Add Guardrail B to guardrails.md",
            components=["guardrails.md"],
            expected={"integrity_pass": GateExpectation(direction="raise", size="+0.05", why="Fewer alerts")},
        ),
    )
    assert br_a.accepted_for_replay and br_b.accepted_for_replay

    # Deterministic graft succeeds cleanly
    graft = svc.graft_branches(br_a.branch.branch_id, br_b.branch.branch_id)
    assert graft.succeeded is True
    assert graft.branch is not None
    assert set(graft.merged_files) == {"guardrails.md", "memory.md"}

    # Conflicting branch on memory.md cannot be grafted with br_a
    br_conflict = svc.propose_edit(
        scope="planning",
        file_updates={"memory.md": active.files["memory.md"] + "\n- Conflicting Lesson C.\n"},
        change_manifest=ChangeManifest(
            mechanism="EXP-0002 conflicting edit",
            change="Add Lesson C to memory.md",
            components=["memory.md"],
            expected={"planning_hit": GateExpectation(direction="raise", size="+0.02", why="Alt note")},
        ),
    )
    conflict_graft = svc.graft_branches(br_a.branch.branch_id, br_conflict.branch.branch_id)
    assert conflict_graft.succeeded is False
    assert conflict_graft.conflicting_files == ["memory.md"]

    # Freeze campaign protocol.json -> verify passes -> promote grafted branch -> verify detects drift!
    frozen = svc.freeze_protocol("camp-alpha", notes="Initial pinned protocol")
    assert frozen.campaign_id == "camp-alpha"
    v_ok = svc.verify_protocol("camp-alpha")
    assert v_ok.matched is True

    # Replay & promote grafted branch so active harness changes from h0 -> k1
    verdict, _ = svc.replay_candidate(
        graft.branch.branch_id,
        observations=[
            GateMetricObservation(
                gate="planning_hit",
                incumbent_scores=[0.50, 0.51, 0.49, 0.52],
                candidate_scores=[0.65, 0.66, 0.64, 0.67],
            ),
            GateMetricObservation(
                gate="integrity_pass",
                incumbent_scores=[0.80, 0.81, 0.79, 0.82],
                candidate_scores=[0.90, 0.91, 0.89, 0.92],
            ),
        ],
    )
    assert verdict.passed is True
    svc.promote_candidate(graft.branch.branch_id)

    # Also reject br_conflict via replay so dataset export builds a positive-vs-negative DPO pair
    svc.replay_candidate(
        br_conflict.branch.branch_id,
        observations=[
            GateMetricObservation(
                gate="planning_hit",
                incumbent_scores=[0.60, 0.61, 0.59, 0.60],
                candidate_scores=[0.55, 0.54, 0.56, 0.55],
            )
        ],
    )

    v_drift = svc.verify_protocol("camp-alpha")
    assert v_drift.matched is False
    assert "harness_digest" in v_drift.drifted_components
    assert svc.verify_protocol("camp-alpha", allow_protocol_change=True).matched is True

    # Daemon blocks autopilot & reports protocol_drift_alerts when protocol drifted
    daemon = ReishiDaemon(
        cfg,
        base_dir=tmp_path,
        db=db,
        telemetry_reader=reader,
        enable_autopilot=True,
        protocol_campaign_id="camp-alpha",
        allow_protocol_change=False,
    )
    tick = daemon.run_once()
    assert len(tick.protocol_drift_alerts) == 1
    assert tick.autopilot_cycle is None

    # Lookahead budget gate catches worst-case candidate + confirmation overflow
    enforcer = BudgetEnforcer(cfg, db)
    ok_budget = enforcer.check_lookahead_affordability(
        candidate_gpu_hours=2.0,
        confirmation_runs=2,
        estimated_api_cost_usd=10.0,
    )
    assert ok_budget.affordable is True
    assert ok_budget.worst_case_gpu_hours == pytest.approx(6.0)

    over_budget = enforcer.check_lookahead_affordability(
        candidate_gpu_hours=6.0,
        confirmation_runs=3,  # 24 GPU-h > 20 daily & 15 single-run
        estimated_api_cost_usd=30.0,  # > $25 daily API cap
    )
    assert over_budget.affordable is False
    assert len(over_budget.reasons) >= 2

    # OperatorEvaluationEngine paired >1 SE & shadow twin replay
    op_engine = OperatorEvaluationEngine(db)
    op = op_engine.register_operator_version(
        OperatorVersionCreate(
            label="k1-op",
            model_provider="local",
            model_name="frozen",
            prompt_hash="abc123",
            code_git_sha="deadbeef",
        )
    )
    dps = [
        ArchiveDecisionPoint(
            snapshot_id=f"dp-{i}",
            candidate_actions=["a", "b"],
            ground_truth_best_action="a",
            action_rewards={"a": 0.9 + 0.01 * i, "b": 0.4},
        )
        for i in range(4)
    ]
    op_res = op_engine.run_offline_archive_replay(
        dps,
        candidate_policy=lambda _dp: "a",
        incumbent_policy=lambda _dp: "b",
        candidate_operator_id=op.operator_version_id,
        incumbent_operator_id="h0-op",
        require_one_se=True,
        shadow_policy=lambda _dp: "b",
    )
    assert op_res.promote_operator is True
    assert op_res.clears_one_se is True
    assert op_res.shadow_delta is not None and op_res.shadow_delta > 0.4

    # Dataset export includes harness_evolution.jsonl + harness_branch_outcome DPO pair
    exporter = RsiDatasetExporter(cfg, base_dir=tmp_path, db=db, telemetry_reader=reader)
    zip_bytes, _media, _fname, summary = exporter.serialize_export(fmt="zip")
    assert summary.harness_branches_count >= 4
    assert summary.harness_credit_outcomes_count >= 2
    with zipfile.ZipFile(BytesIO(zip_bytes)) as zf:
        assert "harness_evolution.jsonl" in zf.namelist()
        harness_lines = [
            json.loads(line)
            for line in zf.read("harness_evolution.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(harness_lines) >= 4
        dpo_lines = [
            json.loads(line)
            for line in zf.read("dpo_preferences.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        assert any(p["pair_kind"] == "harness_branch_outcome" for p in dpo_lines)


def test_mcp_and_api_harness_endpoints_end_to_end(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    _init_db(cfg, tmp_path)
    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)

    # 1. MCP Server exposes all 9 new harness/protocol/lookahead tools (105 total)
    mcp_svc = ReishiMcpService(
        cfg,
        base_dir=tmp_path,
        read_db=DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_READONLY, base_dir=tmp_path),
        write_db=DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_OPERATOR, base_dir=tmp_path),
        telemetry=reader,
    )
    server = create_mcp_server(cfg, base_dir=tmp_path, service=mcp_svc)
    tool_names = set(server._tool_manager._tools.keys())
    expected_new = {
        "get_harness_state",
        "package_harness_evidence",
        "propose_harness_edit",
        "replay_harness_candidate",
        "promote_harness_branch",
        "rollback_harness_version",
        "graft_harness_branches",
        "freeze_campaign_protocol",
        "check_lookahead_budget",
    }
    assert expected_new.issubset(tool_names)
    assert len(tool_names) >= 107

    ev = mcp_svc.package_harness_evidence()
    assert ev["sealed_audit_excluded"] is True
    assert ev["secrets_excluded"] is True
    assert ev["active_version_id"] == "h0"

    # 2. FastAPI `/api/harness/*` routes work end-to-end
    app = create_app(cfg, base_dir=tmp_path)
    with TestClient(app) as client:
        st = client.get("/api/harness/state")
        assert st.status_code == 200
        state_data: dict[str, Any] = st.json()
        assert state_data["active_version"]["version_id"] == "h0"

        prop = client.post(
            "/api/harness/propose",
            json={
                "scope": "planning",
                "file_updates": {
                    "memory.md": state_data["active_version"]["files"]["memory.md"] + "\n- API test edit.\n"
                },
                "mechanism": "bootstrap API workflow verification",
                "change": "Append API test lesson to memory.md",
                "expected": {
                    "hit_rate": {
                        "direction": "raise",
                        "size": "+0.05",
                        "why": "Improves proposal discipline",
                    }
                },
            },
        )
        assert prop.status_code == 200
        prop_data = prop.json()
        assert prop_data["accepted_for_replay"] is True
        branch_id = prop_data["branch"]["branch_id"]

        rep = client.post(
            f"/api/harness/branches/{branch_id}/replay",
            json={
                "observations": [
                    {
                        "gate": "hit_rate",
                        "incumbent_scores": [0.5, 0.52, 0.51, 0.50],
                        "candidate_scores": [0.65, 0.67, 0.66, 0.64],
                        "higher_is_better": True,
                        "reliable_pass_threshold": 0.45,
                    }
                ]
            },
        )
        assert rep.status_code == 200
        assert rep.json()["verdict"]["passed"] is True

        prom = client.post(f"/api/harness/branches/{branch_id}/promote", json={"actor": "tester"})
        assert prom.status_code == 200
        assert prom.json()["version"]["version_id"] == "k1"

        frz = client.post(
            "/api/harness/protocols/freeze",
            json={"campaign_id": "api-camp", "notes": "frozen via API"},
        )
        assert frz.status_code == 200
        ver = client.post("/api/harness/protocols/verify", json={"campaign_id": "api-camp"})
        assert ver.status_code == 200
        assert ver.json()["matched"] is True

        la = client.post(
            "/api/harness/budget/lookahead",
            json={"candidate_gpu_hours": 1.5, "confirmation_runs": 2, "estimated_api_cost_usd": 4.0},
        )
        assert la.status_code == 200
        assert la.json()["affordable"] is True
