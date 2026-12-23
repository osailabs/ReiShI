"""Tests for `reishi init` and `reishi doctor` CLI commands."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from reishi.cli.main import app
from reishi.common.config import load_config
from reishi.common.enums import StorageMode

REPO_ROOT = Path(__file__).resolve().parent.parent
runner = CliRunner()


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
