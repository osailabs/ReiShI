"""Tests for `reishi wrap` (`wrap.py`) and `reishi setup-mcp` (`setup_mcp.py`)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
import sqlalchemy as sa

from reishi.cli.setup_mcp import (
    build_mcp_server_spec,
    default_client_config_path,
    detect_reishi_executable,
    setup_mcp_client,
)
from reishi.cli.wrap import (
    WrapRunOptions,
    detect_runtime_environment,
    run_wrapped_command,
)
from reishi.common.config import ReishiConfig, load_config
from reishi.common.enums import ExperimentAxis, RunTier
from reishi.common.paths import resolve_path
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind, SteerCommand
from reishi.storage.archive_repo import ArchiveRepository
from reishi.storage.artifacts import create_artifact_store
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import ErrorEvent, Incident, OperatorJournal
from reishi.storage.telemetry_query import DuckDBTelemetryReader

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_local_config(tmp_path: Path) -> ReishiConfig:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "reishi.toml"
    shutil.copy2(REPO_ROOT / "config" / "reishi.example.toml", cfg_path)
    return load_config(cfg_path)


# ---------------------------------------------------------------------------
# `reishi wrap` tests
# ---------------------------------------------------------------------------


def test_detect_runtime_environment_deterministic_and_fallbacks(tmp_path: Path) -> None:
    env1 = detect_runtime_environment(tmp_path, fallback_sku="1xRTX-4090")
    env2 = detect_runtime_environment(tmp_path, fallback_sku="1xRTX-4090")

    assert env1["fingerprint_hash"] == env2["fingerprint_hash"]
    assert len(env1["fingerprint_hash"]) == 64
    assert env1["git_sha"] == "0" * 40
    assert env1["python_version"] == (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    assert env1["gpu_count"] >= 1
    assert isinstance(env1["hardware_sku"], str) and env1["hardware_sku"]

    env_cpu = detect_runtime_environment(tmp_path, fallback_sku="")
    assert isinstance(env_cpu["hardware_sku"], str) and env_cpu["hardware_sku"]


def test_wrap_successful_training_subprocess_populates_db_parquet_and_log_artifact(
    tmp_path: Path,
) -> None:
    cfg = _make_local_config(tmp_path)
    env_dump = tmp_path / "child_env.json"
    script = (
        "import json, os, time\n"
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps({{\n"
        "    'REISHI_RUN_ID': os.environ.get('REISHI_RUN_ID'),\n"
        "    'REISHI_EXPERIMENT_ID': os.environ.get('REISHI_EXPERIMENT_ID'),\n"
        "    'REISHI_CONTROL_DIR': os.environ.get('REISHI_CONTROL_DIR'),\n"
        "}))\n"
        "print('step=10, tokens=100000, loss=2.85, train_bpb=1.42, lr=3e-4, grad_norm=0.81', flush=True)\n"
        "print('step=20, tokens=200000, loss=2.50, train_bpb=1.25, val_bpb=1.21, lr=3e-4, grad_norm=0.62', flush=True)\n"
        "print('step=30, tokens=300000, loss=2.20, train_bpb=1.10, val_bpb=1.08, lr=2e-4, grad_norm=0.50', flush=True)\n"
        "time.sleep(0.15)\n"
    )

    opts = WrapRunOptions(
        title="Smoke Wrapped Pretrain",
        hypothesis="Verify zero-code-change wrap telemetry ingestion.",
        axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
        run_id="wrap_smoke_001",
        tier=RunTier.T1_PROXY,
        eval_suite_id="uncheatable_v1",
        hardware_sku="1xTestGPU-24GB",
        n_active_params=10_000_000,
        n_total_params=10_000_000,
        target_tokens=300_000,
        cwd=tmp_path,
        echo_output=False,
        poll_interval_sec=0.05,
        flush_interval_sec=0.5,
        probe_gpu=True,
    )
    report = run_wrapped_command(
        cfg,
        [sys.executable, "-c", script],
        options=opts,
        base_dir=tmp_path,
    )

    assert report.exit_code == 0
    assert report.status == "completed"
    assert report.exit_classification == "clean"
    assert report.run_id == "wrap_smoke_001"
    assert report.pruned_by_steering is False
    assert report.step_metrics_written >= 3
    assert report.eval_results_written >= 2
    assert report.resource_profiles_written >= 1
    assert report.log_artifact_key == "runs/wrap_smoke_001/wrap.log"
    assert report.wallclock_sec >= 0.0

    # Verify child process received REISHI_* environment variables
    dumped = json.loads(env_dump.read_text(encoding="utf-8"))
    assert dumped["REISHI_RUN_ID"] == "wrap_smoke_001"
    assert dumped["REISHI_EXPERIMENT_ID"] == report.experiment_id
    expected_ctrl = resolve_path(cfg.telemetry_sync.spool_dir, tmp_path).parent / "control"
    assert dumped["REISHI_CONTROL_DIR"] == str(expected_ctrl)

    # Verify DB Experiment and Run records
    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        archive = ArchiveRepository(db)
        exp = archive.get_experiment(report.experiment_short_code)
        assert exp is not None
        assert exp.title == "Smoke Wrapped Pretrain"
        assert exp.axis == ExperimentAxis.OPTIMIZER_SCHEDULE.value

        run = archive.get_run("wrap_smoke_001")
        assert run is not None
        assert run.experiment_id == exp.experiment_id
        assert run.status == "completed"
        assert run.exit_classification == "clean"
        assert run.runner_adapter == "reishi_wrap"
        assert run.hardware_sku == "1xTestGPU-24GB"
        assert run.started_at is not None
        assert run.ended_at is not None
        assert run.heartbeat_at is not None

    # Verify Parquet step_metrics and eval_results via DuckDB
    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    try:
        steps_res = reader.query_metrics_sql(
            "SELECT step, train_loss, train_bpb FROM step_metrics "
            "WHERE run_id = 'wrap_smoke_001' ORDER BY step ASC"
        )
        assert len(steps_res.rows) >= 3
        assert int(steps_res.rows[0][0]) == 10
        assert int(steps_res.rows[-1][0]) == 30

        evals_res = reader.query_metrics_sql(
            "SELECT step, eval_suite_id, metric_name, value FROM eval_results "
            "WHERE run_id = 'wrap_smoke_001' ORDER BY step ASC"
        )
        assert len(evals_res.rows) >= 2
        assert evals_res.rows[-1][1] == "uncheatable_v1"
        assert evals_res.rows[-1][2] == "bpb"
        assert float(evals_res.rows[-1][3]) == pytest.approx(1.08, abs=1e-4)

        prof_res = reader.query_metrics_sql(
            "SELECT step, hardware_sku FROM resource_profiles WHERE run_id = 'wrap_smoke_001'"
        )
        assert len(prof_res.rows) >= 1
        assert prof_res.rows[0][1] == "1xTestGPU-24GB"
    finally:
        reader.close()

    # Verify stored wrap.log artifact
    store = create_artifact_store(cfg, base_dir=tmp_path)
    log_bytes = store.get_bytes("runs/wrap_smoke_001/wrap.log")
    log_text = log_bytes.decode("utf-8")
    assert "step=10" in log_text
    assert "val_bpb=1.08" in log_text

    # Re-wrapping with the same experiment_short_code attaches a second run to the same Experiment
    second_report = run_wrapped_command(
        cfg,
        [sys.executable, "-c", "print('step=1 loss=2.0 train_bpb=1.0', flush=True)"],
        options=WrapRunOptions(
            experiment_short_code=report.experiment_short_code,
            run_id="wrap_smoke_002",
            cwd=tmp_path,
            echo_output=False,
            probe_gpu=False,
        ),
        base_dir=tmp_path,
    )
    assert second_report.experiment_id == report.experiment_id
    assert second_report.experiment_short_code == report.experiment_short_code


def test_wrap_failing_oom_subprocess_records_incident_and_error_event(tmp_path: Path) -> None:
    cfg = _make_local_config(tmp_path)
    script = (
        "import sys\n"
        "print('step=1 tokens=10000 loss=3.10 train_bpb=1.55', flush=True)\n"
        "print('RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB', file=sys.stderr, flush=True)\n"
        "sys.exit(1)\n"
    )

    report = run_wrapped_command(
        cfg,
        [sys.executable, "-c", script],
        options=WrapRunOptions(
            run_id="wrap_oom_001",
            hardware_sku="1xH100-80GB",
            cwd=tmp_path,
            echo_output=False,
            poll_interval_sec=0.05,
            probe_gpu=False,
        ),
        base_dir=tmp_path,
    )

    assert report.exit_code == 1
    assert report.status == "failed"
    assert report.exit_classification == "oom"
    assert report.incidents_created_or_linked >= 1

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        archive = ArchiveRepository(db)
        run = archive.get_run("wrap_oom_001")
        assert run is not None
        assert run.status == "failed"
        assert run.exit_classification == "oom"

        with db.session() as sess:
            events = list(
                sess.execute(
                    sa.select(ErrorEvent).where(ErrorEvent.run_id == "wrap_oom_001")
                ).scalars()
            )
            assert len(events) >= 1
            assert any(ev.incident_id is not None for ev in events)

            incidents = list(sess.execute(sa.select(Incident)).scalars())
            assert len(incidents) >= 1
            assert any(inc.category == "oom_memory" for inc in incidents)


def test_wrap_generic_crash_creates_fallback_incident(tmp_path: Path) -> None:
    cfg = _make_local_config(tmp_path)
    report = run_wrapped_command(
        cfg,
        [sys.executable, "-c", "import sys; print('abrupt failure'); sys.exit(2)"],
        options=WrapRunOptions(
            run_id="wrap_generic_fail_001",
            cwd=tmp_path,
            echo_output=False,
            poll_interval_sec=0.05,
            probe_gpu=False,
        ),
        base_dir=tmp_path,
    )
    assert report.exit_code == 2
    assert report.status == "failed"
    assert report.exit_classification == "code_error"
    assert report.incidents_created_or_linked == 1

    with (
        DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db,
        db.session() as sess,
    ):
            ev = sess.execute(
                sa.select(ErrorEvent).where(ErrorEvent.run_id == "wrap_generic_fail_001")
            ).scalar_one_or_none()
            assert ev is not None
            assert ev.incident_id is not None
            inc = sess.get(Incident, ev.incident_id)
            assert inc is not None
            assert inc.category == "runtime_crash"


def test_wrap_steering_prune_terminates_sleeping_subprocess_and_writes_ack(
    tmp_path: Path,
) -> None:
    cfg = _make_local_config(tmp_path)
    run_id = "wrap_prune_001"
    control_root = resolve_path(cfg.telemetry_sync.spool_dir, tmp_path).parent / "control"
    ready_file = tmp_path / "worker_ready.txt"

    script = (
        "import time\n"
        f"open({str(ready_file)!r}, 'w', encoding='utf-8').write('ready')\n"
        "print('step=5 tokens=50000 loss=2.90 train_bpb=1.45', flush=True)\n"
        "time.sleep(30)\n"
    )

    def _send_steering_commands() -> None:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        channel = FileSteeringChannel(control_root, run_id)
        # First send a non-prune steering command, then PRUNE
        channel.send_command(
            SteerCommand(
                command_id="cmd-extend-1",
                run_id=run_id,
                action=SteerActionKind.EXTEND_TOKENS,
                payload={"extra_tokens": 1000},
            )
        )
        time.sleep(0.15)
        channel.send_command(
            SteerCommand(
                command_id="cmd-prune-1",
                run_id=run_id,
                action=SteerActionKind.PRUNE,
                payload={"reason": "Below Pareto frontier"},
            )
        )

    sender = threading.Thread(target=_send_steering_commands, daemon=True)
    sender.start()

    t0 = time.monotonic()
    report = run_wrapped_command(
        cfg,
        [sys.executable, "-c", script],
        options=WrapRunOptions(
            run_id=run_id,
            cwd=tmp_path,
            echo_output=False,
            poll_interval_sec=0.05,
            prune_grace_sec=1.0,
            probe_gpu=False,
        ),
        base_dir=tmp_path,
    )
    elapsed = time.monotonic() - t0
    sender.join(timeout=5.0)

    assert elapsed < 10.0
    assert report.pruned_by_steering is True
    assert report.status == "pruned"
    assert report.exit_classification == "pruned_below_frontier"
    assert "cmd-prune-1" in report.steering_acks
    assert "cmd-extend-1" in report.steering_acks

    channel = FileSteeringChannel(control_root, run_id)
    acks = {ack.command_id: ack for ack in channel.read_acks()}
    assert "cmd-prune-1" in acks
    assert acks["cmd-prune-1"].action == SteerActionKind.PRUNE
    assert acks["cmd-prune-1"].accepted is True
    assert "cmd-extend-1" in acks
    assert acks["cmd-extend-1"].action == SteerActionKind.EXTEND_TOKENS

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        archive = ArchiveRepository(db)
        run = archive.get_run(run_id)
        assert run is not None
        assert run.status == "pruned"
        assert run.exit_classification == "pruned_below_frontier"

        with db.session() as sess:
            journals = list(
                sess.execute(
                    sa.select(OperatorJournal).where(
                        OperatorJournal.action_type == "run_steered"
                    )
                ).scalars()
            )
            assert len(journals) >= 1
            assert any(run_id in j.related_run_ids for j in journals)


def test_wrap_rejects_empty_command(tmp_path: Path) -> None:
    cfg = _make_local_config(tmp_path)
    with pytest.raises(ValueError, match="non-empty"):
        run_wrapped_command(cfg, [], base_dir=tmp_path)


# ---------------------------------------------------------------------------
# `reishi setup-mcp` tests
# ---------------------------------------------------------------------------


def test_detect_reishi_executable_and_build_spec(tmp_path: Path) -> None:
    # Fallback when .venv does not exist
    cmd, base_args = detect_reishi_executable(tmp_path)
    assert cmd == sys.executable
    assert base_args == ["-m", "reishi.cli.main"]

    spec_cmd, spec_args = build_mcp_server_spec(tmp_path)
    assert spec_cmd == sys.executable
    assert spec_args == ["-m", "reishi.cli.main", "mcp", "--repo-root", str(tmp_path.resolve())]

    # When .venv/bin/reishi exists, prefer it
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    reishi_bin = venv_bin / "reishi"
    reishi_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    cmd2, base_args2 = detect_reishi_executable(tmp_path)
    assert cmd2 == str(reishi_bin.resolve())
    assert base_args2 == []

    custom_cfg = tmp_path / "config" / "custom.toml"
    spec_cmd2, spec_args2 = build_mcp_server_spec(tmp_path, config_path=custom_cfg)
    assert spec_cmd2 == str(reishi_bin.resolve())
    assert spec_args2 == [
        "mcp",
        "--repo-root",
        str(tmp_path.resolve()),
        "--config",
        str(custom_cfg.resolve()),
    ]


def test_default_client_config_paths() -> None:
    home = Path.home()
    assert default_client_config_path("claude-code") == home / ".claude.json"
    assert default_client_config_path("cursor") == home / ".cursor" / "mcp.json"
    assert default_client_config_path("codex") == home / ".codex" / "config.toml"
    assert default_client_config_path("generic") is None
    desktop_path = default_client_config_path("claude-desktop")
    assert desktop_path is not None
    assert desktop_path.name == "claude_desktop_config.json"


def test_setup_mcp_client_json_targets_merge_without_clobbering(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    # 1. claude-code dry run + merge into existing .claude.json with unrelated keys & sibling server
    claude_json = tmp_path / ".claude.json"
    claude_json.write_text(
        json.dumps(
            {
                "numStartups": 42,
                "projects": {"/workspace/foo": {"trusted": True}},
                "mcpServers": {
                    "existing-server": {"command": "/usr/bin/other", "args": ["--serve"]}
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    preview = setup_mcp_client("claude-code", repo, output_path=claude_json, write=False)
    assert preview.written is False
    assert preview.target == "claude-code"
    assert preview.config_path == str(claude_json.resolve())
    snippet_obj = json.loads(preview.snippet)
    assert "reishi" in snippet_obj["mcpServers"]
    assert snippet_obj["mcpServers"]["reishi"]["command"] == preview.command
    assert snippet_obj["mcpServers"]["reishi"]["args"] == preview.args
    # Dry run must not have modified file
    assert "reishi" not in json.loads(claude_json.read_text(encoding="utf-8"))["mcpServers"]

    written = setup_mcp_client("claude-code", repo, output_path=claude_json, write=True)
    assert written.written is True
    merged = json.loads(claude_json.read_text(encoding="utf-8"))
    assert merged["numStartups"] == 42
    assert merged["projects"] == {"/workspace/foo": {"trusted": True}}
    assert merged["mcpServers"]["existing-server"] == {
        "command": "/usr/bin/other",
        "args": ["--serve"],
    }
    assert merged["mcpServers"]["reishi"] == {
        "command": written.command,
        "args": written.args,
    }

    # 2. cursor fresh file creation
    cursor_json = tmp_path / ".cursor" / "mcp.json"
    cur_res = setup_mcp_client(
        "cursor",
        repo,
        reishi_config_path=repo / "config" / "reishi.toml",
        output_path=cursor_json,
        write=True,
    )
    assert cur_res.written is True
    assert cursor_json.is_file()
    cur_data = json.loads(cursor_json.read_text(encoding="utf-8"))
    assert "--config" in cur_data["mcpServers"]["reishi"]["args"]

    # 3. generic target without output_path
    gen_res = setup_mcp_client("generic", repo, write=False)
    assert gen_res.config_path is None
    assert gen_res.written is False
    assert "reishi" in json.loads(gen_res.snippet)["mcpServers"]

    with pytest.raises(ValueError, match="output_path"):
        setup_mcp_client("generic", repo, write=True)


def test_setup_mcp_client_codex_toml_append_and_replace_preserves_existing_config(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    codex_toml = tmp_path / ".codex" / "config.toml"
    codex_toml.parent.mkdir(parents=True)

    initial_toml = (
        'model = "o3"\n'
        'approval_policy = "on-request"\n'
        "\n"
        "[mcp_servers.other_tool]\n"
        'command = "/usr/local/bin/other"\n'
        'args = ["--stdio"]\n'
        "\n"
        "[profiles.fast]\n"
        'model = "o4-mini"\n'
    )
    codex_toml.write_text(initial_toml, encoding="utf-8")

    # Append new [mcp_servers.reishi] section
    res1 = setup_mcp_client("codex", repo, output_path=codex_toml, write=True)
    assert res1.written is True
    parsed1 = tomllib.loads(codex_toml.read_text(encoding="utf-8"))
    assert parsed1["model"] == "o3"
    assert parsed1["approval_policy"] == "on-request"
    assert parsed1["mcp_servers"]["other_tool"] == {
        "command": "/usr/local/bin/other",
        "args": ["--stdio"],
    }
    assert parsed1["mcp_servers"]["reishi"] == {
        "command": res1.command,
        "args": res1.args,
    }
    assert parsed1["profiles"]["fast"]["model"] == "o4-mini"

    # Now update [mcp_servers.reishi] in-place with an explicit config path & another section after it
    codex_toml.write_text(
        codex_toml.read_text(encoding="utf-8") + '\n[telemetry]\nenabled = true\n',
        encoding="utf-8",
    )
    custom_cfg = repo / "config" / "reishi.toml"
    res2 = setup_mcp_client(
        "codex",
        repo,
        reishi_config_path=custom_cfg,
        output_path=codex_toml,
        write=True,
    )
    assert res2.written is True
    updated_text = codex_toml.read_text(encoding="utf-8")
    assert updated_text.count("[mcp_servers.reishi]") == 1
    parsed2 = tomllib.loads(updated_text)
    assert parsed2["model"] == "o3"
    assert parsed2["mcp_servers"]["other_tool"]["command"] == "/usr/local/bin/other"
    assert parsed2["mcp_servers"]["reishi"]["args"] == res2.args
    assert str(custom_cfg.resolve()) in parsed2["mcp_servers"]["reishi"]["args"]
    assert parsed2["telemetry"]["enabled"] is True


def test_detect_reishi_executable_windows_venv_path(tmp_path: Path) -> None:
    if os.name == "nt":
        return
    scripts_dir = tmp_path / ".venv" / "Scripts"
    scripts_dir.mkdir(parents=True)
    win_exe = scripts_dir / "reishi.exe"
    win_exe.write_bytes(b"MZ")

    cmd, base_args = detect_reishi_executable(tmp_path)
    assert cmd == str(win_exe.resolve())
    assert base_args == []
