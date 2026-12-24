"""Tests for ReiShI CLI commands (`init`, `doctor`, `wrap`, `setup-mcp`, `sweep`, `daemon`, `autopilot`, `up`)."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from reishi.cli.main import app
from reishi.common.config import load_config
from reishi.common.enums import ExperimentAxis, StorageMode
from reishi.storage.archive_repo import ArchiveRepository, ExperimentCreate
from reishi.storage.database import DatabaseManager, DatabaseRole

REPO_ROOT = Path(__file__).resolve().parent.parent
runner = CliRunner()


def _copy_template_workspace(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / "config" / "reishi.example.toml",
        tmp_path / "config" / "reishi.example.toml",
    )
    shutil.copy2(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")


def _init_local_workspace(tmp_path: Path) -> Path:
    _copy_template_workspace(tmp_path)
    res_init = runner.invoke(app, ["init", "--repo-root", str(tmp_path), "--mode", "local"])
    assert res_init.exit_code == 0, res_init.output
    return tmp_path / "config" / "reishi.toml"


def test_cli_init_and_doctor_end_to_end(tmp_path: Path) -> None:
    # Copy real example config & .gitignore into an isolated temp workspace
    (tmp_path / "config").mkdir()
    shutil.copy2(REPO_ROOT / "config" / "reishi.example.toml", tmp_path / "config" / "reishi.example.toml")
    shutil.copy2(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")

    res_init = runner.invoke(app, ["init", "--repo-root", str(tmp_path), "--mode", "local"])
    assert res_init.exit_code == 0, res_init.output

    cfg_path = tmp_path / "config" / "reishi.toml"
    assert cfg_path.exists()
    cfg = load_config(cfg_path)
    assert cfg.profile.mode == StorageMode.LOCAL
    assert (tmp_path / "data" / "parquet").is_dir()
    assert (tmp_path / "data" / "artifacts").is_dir()
    assert (tmp_path / "data" / "spool").is_dir()
    assert (tmp_path / "data" / "worktrees").is_dir()

    res_doc = runner.invoke(
        app,
        ["doctor", "--repo-root", str(tmp_path), "--config", str(cfg_path), "--json"],
    )
    assert res_doc.exit_code == 0, res_doc.output
    payload = json.loads(res_doc.output)
    assert payload["config_path"] == str(cfg_path.resolve())
    check_names = {c["name"] for c in payload["checks"]}
    assert {"tool:uv", "tool:git", "config", "host_resources", "accelerators", "disk_space"}.issubset(
        check_names
    )


def test_doctor_fails_cleanly_in_remote_mode_when_secrets_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_var in (
        "REISHI_ORCHESTRATOR_DB_URL",
        "REISHI_MCP_READONLY_DB_URL",
        "REISHI_S3_ACCESS_KEY",
        "REISHI_S3_SECRET_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)
    (tmp_path / "config").mkdir()
    shutil.copy2(REPO_ROOT / "config" / "reishi.example.toml", tmp_path / "config" / "reishi.example.toml")
    shutil.copy2(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")

    res_init = runner.invoke(app, ["init", "--repo-root", str(tmp_path), "--mode", "remote"])
    assert res_init.exit_code == 0

    res_doc = runner.invoke(
        app,
        ["doctor", "--repo-root", str(tmp_path), "--config", str(tmp_path / "config" / "reishi.toml"), "--json"],
    )
    assert res_doc.exit_code == 1
    payload = json.loads(res_doc.output)
    remote_chk = next(c for c in payload["checks"] if c["name"] == "remote_secrets")
    assert remote_chk["status"] == "fail"


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_cli_help_includes_new_and_legacy_commands() -> None:
    res = runner.invoke(app, ["--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert res.exit_code == 0, res.output
    plain = _ANSI_ESCAPE_RE.sub("", res.output)
    for cmd in (
        "init",
        "doctor",
        "check",
        "ingest",
        "serve",
        "mcp",
        "daemon",
        "auto-ingest",
        "export-dataset",
        "auth",
        "wrap",
        "autopilot",
        "sweep",
        "setup-mcp",
        "up",
    ):
        assert re.search(rf"\b{re.escape(cmd)}\b", plain), f"Missing '{cmd}' in --help"


def test_cli_wrap_passes_child_flags_and_preserves_exit_code(tmp_path: Path) -> None:
    cfg_path = _init_local_workspace(tmp_path)
    argv_dump = tmp_path / "child_argv.json"
    ok_script = (
        "import json, sys\n"
        f"open({str(argv_dump)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n"
        "print('step=10, tokens=100000, loss=2.40, train_bpb=1.20, val_bpb=1.18', flush=True)\n"
    )

    res_ok = runner.invoke(
        app,
        [
            "wrap",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--title",
            "CLI Wrap Test",
            "--axis",
            "optimizer_schedule",
            "--run-id",
            "cli_wrap_001",
            "--eval-suite",
            "uncheatable_v1",
            "--no-gpu-probe",
            "--json",
            "--",
            sys.executable,
            "-c",
            ok_script,
            "--lr",
            "1e-3",
            "--steps",
            "100",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload = json.loads(res_ok.output)
    assert payload["run_id"] == "cli_wrap_001"
    assert payload["status"] == "completed"
    assert payload["exit_code"] == 0
    assert payload["step_metrics_written"] >= 1
    assert payload["eval_results_written"] >= 1
    assert json.loads(argv_dump.read_text(encoding="utf-8")) == ["--lr", "1e-3", "--steps", "100"]

    res_fail = runner.invoke(
        app,
        [
            "wrap",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--run-id",
            "cli_wrap_fail_001",
            "--no-gpu-probe",
            "--json",
            "--",
            sys.executable,
            "-c",
            "import sys; print('fatal failure'); sys.exit(3)",
        ],
    )
    assert res_fail.exit_code == 3, res_fail.output
    fail_payload = json.loads(res_fail.output)
    assert fail_payload["run_id"] == "cli_wrap_fail_001"
    assert fail_payload["status"] == "failed"
    assert fail_payload["exit_code"] == 3
    assert fail_payload["incidents_created_or_linked"] >= 1


def test_cli_setup_mcp_cursor_dry_run_and_write(tmp_path: Path) -> None:
    cursor_cfg = tmp_path / ".cursor" / "mcp.json"

    res_preview = runner.invoke(
        app,
        [
            "setup-mcp",
            "--client",
            "cursor",
            "--repo-root",
            str(tmp_path),
            "--output",
            str(cursor_cfg),
            "--json",
        ],
    )
    assert res_preview.exit_code == 0, res_preview.output
    preview_data = json.loads(res_preview.output)
    assert preview_data["target"] == "cursor"
    assert preview_data["written"] is False
    assert not cursor_cfg.exists()

    res_write = runner.invoke(
        app,
        [
            "setup-mcp",
            "--client",
            "cursor",
            "--repo-root",
            str(tmp_path),
            "--output",
            str(cursor_cfg),
            "--write",
            "--json",
        ],
    )
    assert res_write.exit_code == 0, res_write.output
    write_data = json.loads(res_write.output)
    assert write_data["written"] is True
    assert cursor_cfg.is_file()
    saved = json.loads(cursor_cfg.read_text(encoding="utf-8"))
    assert "reishi" in saved["mcpServers"]
    assert "mcp" in saved["mcpServers"]["reishi"]["args"]
    assert str(tmp_path.resolve()) in saved["mcpServers"]["reishi"]["args"]


def test_cli_sweep_plan_list_status_advance(tmp_path: Path) -> None:
    cfg_path = _init_local_workspace(tmp_path)
    cfg = load_config(cfg_path)

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        db.create_schema()
        archive = ArchiveRepository(db)
        exp, _ = archive.create_experiment(
            ExperimentCreate(
                title="Muon LR Sweep",
                axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
                hypothesis="Log-spaced LR and WD sweep improves BPB.",
                minimal_diff_summary="Tune lr and wd.",
                base_git_sha="0" * 40,
                config_json={"optimizer": "muon"},
                short_code="EXP-SWEEP-CLI",
            )
        )
        exp_code = exp.short_code

    res_plan = runner.invoke(
        app,
        [
            "sweep",
            "plan",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--experiment-id",
            exp_code,
            "--dim",
            "lr:1e-4:3e-3:log",
            "--dim",
            "wd:0.01:0.2",
            "--arms",
            "4",
            "--min-resource",
            "100000",
            "--max-resource",
            "900000",
            "--reduction-factor",
            "3",
            "--no-surrogate",
            "--no-enqueue",
            "--seed",
            "7",
            "--title",
            "CLI LR Sweep",
            "--json",
        ],
    )
    assert res_plan.exit_code == 0, res_plan.output
    planned = json.loads(res_plan.output)
    sweep_id = planned["sweep_id"]
    assert planned["status"] == "active"
    assert planned["title"] == "CLI LR Sweep"
    assert len(planned["arms"]) == 4
    dims_by_name = {d["name"]: d for d in planned["dimensions"]}
    assert dims_by_name["lr"]["log_scale"] is True
    assert dims_by_name["wd"]["log_scale"] is False

    res_list = runner.invoke(
        app,
        [
            "sweep",
            "list",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--status",
            "active",
            "--json",
        ],
    )
    assert res_list.exit_code == 0, res_list.output
    listed = json.loads(res_list.output)
    assert any(item["sweep_id"] == sweep_id for item in listed)

    res_status = runner.invoke(
        app,
        [
            "sweep",
            "status",
            sweep_id,
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--json",
        ],
    )
    assert res_status.exit_code == 0, res_status.output
    status_data = json.loads(res_status.output)
    assert status_data["sweep_id"] == sweep_id
    assert len(status_data["arms"]) == 4

    res_adv = runner.invoke(
        app,
        [
            "sweep",
            "advance",
            sweep_id,
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--observe",
            "arm_00:100000:1.10",
            "--observe",
            "arm_01:100000:1.30",
            "--observe",
            "arm_02:100000:1.50",
            "--observe",
            "arm_03:100000:1.70",
            "--no-prune",
            "--json",
        ],
    )
    assert res_adv.exit_code == 0, res_adv.output
    adv = json.loads(res_adv.output)
    assert adv["sweep_id"] == sweep_id
    assert adv["best_arm_id"] == "arm_00"
    assert adv["best_loss"] == pytest.approx(1.10)
    assert len(adv["newly_pruned_arms"]) >= 1
    assert adv["steering_commands_sent"] == []


def test_cli_daemon_and_autopilot_once_json(tmp_path: Path) -> None:
    cfg_path = _init_local_workspace(tmp_path)

    res_basic = runner.invoke(
        app,
        [
            "daemon",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--once",
            "--json",
        ],
    )
    assert res_basic.exit_code == 0, res_basic.output
    basic_payload = json.loads(res_basic.output)
    assert basic_payload["errors"] == []
    assert basic_payload["autopilot_cycle"] is None

    res_daemon_ap = runner.invoke(
        app,
        [
            "daemon",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--once",
            "--autopilot",
            "--dispatch",
            "--advance-sweeps",
            "--auto-promote",
            "--json",
        ],
    )
    assert res_daemon_ap.exit_code == 0, res_daemon_ap.output
    daemon_ap_payload = json.loads(res_daemon_ap.output)
    assert daemon_ap_payload["errors"] == []
    assert daemon_ap_payload["autopilot_cycle"] is not None
    assert daemon_ap_payload["autopilot_cycle"]["action_taken"] == "idle_no_opportunity"

    res_autopilot = runner.invoke(
        app,
        [
            "autopilot",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--once",
            "--json",
        ],
    )
    assert res_autopilot.exit_code == 0, res_autopilot.output
    ap_payload = json.loads(res_autopilot.output)
    assert ap_payload["errors"] == []
    assert ap_payload["autopilot_cycle"] is not None
    assert ap_payload["autopilot_cycle"]["action_taken"] == "idle_no_opportunity"


def test_cli_up_dry_run_bootstraps_fresh_workspace(tmp_path: Path) -> None:
    _copy_template_workspace(tmp_path)

    res_up = runner.invoke(
        app,
        [
            "up",
            "--repo-root",
            str(tmp_path),
            "--host",
            "127.0.0.1",
            "--port",
            "8099",
            "--autopilot",
            "--dry-run",
        ],
    )
    assert res_up.exit_code == 0, res_up.output
    assert (tmp_path / "config" / "reishi.toml").is_file()
    assert (tmp_path / "config" / ".reishi.secrets.json").is_file()
    assert (tmp_path / "data" / "parquet").is_dir()
    assert (tmp_path / "data" / "artifacts").is_dir()
    assert (tmp_path / "data" / "spool").is_dir()
    assert (tmp_path / "data" / "worktrees").is_dir()
    assert "http://127.0.0.1:8099" in res_up.output
    assert "Storage mode: local" in res_up.output
    assert "autopilot=on" in res_up.output
    assert "dry-run" in res_up.output.lower()

    res_up_minimal = runner.invoke(
        app,
        [
            "up",
            "--repo-root",
            str(tmp_path),
            "--no-admin",
            "--no-daemon",
            "--dry-run",
        ],
    )
    assert res_up_minimal.exit_code == 0, res_up_minimal.output
    assert "Admin auth: disabled" in res_up_minimal.output
    assert "Background daemon: disabled" in res_up_minimal.output


def test_cli_up_starts_and_stops_background_daemon_with_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from typing import Any

    import uvicorn

    from reishi.cli import main as cli_main

    _copy_template_workspace(tmp_path)

    events: dict[str, Any] = {
        "daemon_kwargs": None,
        "run_forever_started": threading.Event(),
        "stopped": False,
        "uvicorn_called": False,
    }

    class _FakeDaemon:
        def __init__(self, cfg: Any, **kwargs: Any) -> None:
            _ = cfg
            events["daemon_kwargs"] = kwargs

        def run_forever(self, interval_sec: float = 15.0) -> list[Any]:
            events["interval_sec"] = interval_sec
            events["run_forever_started"].set()
            while not events["stopped"]:
                threading.Event().wait(0.01)
            return []

        def stop(self) -> None:
            events["stopped"] = True

    def _fake_create_app(*args: Any, **kwargs: Any) -> object:
        _ = (args, kwargs)
        return object()

    def _fake_uvicorn_run(api_app: Any, *, host: str, port: int) -> None:
        _ = api_app
        assert host == "127.0.0.1"
        assert port == 8088
        events["uvicorn_called"] = True
        assert events["run_forever_started"].wait(timeout=2.0)

    monkeypatch.setattr(cli_main, "_load_daemon_cls", lambda: _FakeDaemon)
    monkeypatch.setattr(cli_main, "_load_create_app", lambda: _fake_create_app)
    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)

    res = runner.invoke(
        app,
        [
            "up",
            "--repo-root",
            str(tmp_path),
            "--port",
            "8088",
            "--autopilot",
            "--daemon-interval",
            "2.5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert events["uvicorn_called"] is True
    assert events["stopped"] is True
    assert events["interval_sec"] == pytest.approx(2.5)
    assert events["daemon_kwargs"]["enable_autopilot"] is True
    assert events["daemon_kwargs"]["auto_dispatch_queued_runs"] is True
    assert events["daemon_kwargs"]["auto_advance_sweeps"] is True
    assert events["daemon_kwargs"]["auto_promote_winners"] is True


def test_cli_validation_errors_for_setup_mcp_and_sweep(tmp_path: Path) -> None:
    cfg_path = _init_local_workspace(tmp_path)

    res_bad_client = runner.invoke(
        app,
        ["setup-mcp", "--client", "unknown-client", "--repo-root", str(tmp_path)],
    )
    assert res_bad_client.exit_code != 0

    res_generic_text = runner.invoke(
        app,
        ["setup-mcp", "--client", "generic", "--repo-root", str(tmp_path)],
    )
    assert res_generic_text.exit_code == 0, res_generic_text.output
    assert "DRY-RUN PREVIEW" in res_generic_text.output
    assert "mcpServers" in res_generic_text.output

    res_bad_dim = runner.invoke(
        app,
        [
            "sweep",
            "plan",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--experiment-id",
            "EXP-NONE",
            "--dim",
            "bad_dim_spec",
        ],
    )
    assert res_bad_dim.exit_code != 0

    res_bad_obs = runner.invoke(
        app,
        [
            "sweep",
            "advance",
            "sweep_missing",
            "--repo-root",
            str(tmp_path),
            "--config",
            str(cfg_path),
            "--observe",
            "invalid_obs",
        ],
    )
    assert res_bad_obs.exit_code != 0
