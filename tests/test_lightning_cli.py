"""Offline cross-OS tests for Lightning AI CLI connector, OAuth keychain, SSH config, and persistent Studio kernels."""

from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from reishi.common.config import ConnectorsConfig, LightningConnectorConfig, ReishiConfig
from reishi.connectors.lightning_cli import (
    _LK_END_MARKER,
    _LK_START_MARKER,
    LightningCliError,
    LightningCliManager,
    build_lightning_export_cell,
    lightning_kernel_target_for,
    lightning_ssh_host_alias_for,
    parse_lightning_kernel_target,
    remove_lightning_ssh_config_entry,
    upsert_lightning_ssh_config_entry,
    validate_lightning_machine,
    validate_studio_name,
    validate_teamspace,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import ClusterNode, Notebook


def _make_setup(tmp_path: Path) -> tuple[ReishiConfig, DatabaseManager, LocalArtifactStore]:
    fake_cli = tmp_path / "lightning"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    cfg = ReishiConfig(
        connectors=ConnectorsConfig(
            lightning=LightningConnectorConfig(
                cli_binary=str(fake_cli),
                default_machine="L4",
                ssh_config_path=str(tmp_path / ".ssh" / "config"),
            )
        )
    )
    db = DatabaseManager.from_url(
        f"sqlite:///{tmp_path / 'reishi.db'}", role=DatabaseRole.ORCHESTRATOR
    )
    db.create_schema()
    store = LocalArtifactStore(tmp_path / "artifacts")
    return cfg, db, store


def test_validation_and_ssh_config_upsert_remove(tmp_path: Path) -> None:
    assert validate_studio_name("reishi-l4-studio") == "reishi-l4-studio"
    assert validate_lightning_machine("l4") == "L4"
    assert validate_lightning_machine("h100-x-8") == "H100_X_8"
    assert validate_lightning_machine("rtxp 6000") == "RTXP_6000"
    assert validate_teamspace("osailabs/pretrain") == "osailabs/pretrain"

    with pytest.raises(ValueError):
        validate_studio_name("bad studio")
    with pytest.raises(ValueError):
        validate_lightning_machine("TPU_V99")
    with pytest.raises(ValueError):
        validate_teamspace("a/b/c")

    kt = lightning_kernel_target_for("studio-1")
    assert kt == "lightning:studio-1"
    assert parse_lightning_kernel_target(kt) == "studio-1"
    assert parse_lightning_kernel_target("colab:s1") is None
    assert lightning_ssh_host_alias_for("studio-1") == "reishi-lightning-studio-1"

    ssh_cfg = tmp_path / ".ssh" / "config"
    ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
    ssh_cfg.write_text("Host devbox\n    HostName 100.84.216.73\n", encoding="utf-8")

    snippet = "Host studio-1\n    HostName ssh.lightning.ai\n    User s_01abc\n    IdentityFile ~/.ssh/lightning_ed25519\n"
    alias = upsert_lightning_ssh_config_entry(ssh_cfg, "studio-1", snippet)
    assert alias == "reishi-lightning-studio-1"
    content = ssh_cfg.read_text(encoding="utf-8")
    assert "Host devbox" in content
    assert "Host reishi-lightning-studio-1" in content
    assert "User s_01abc" in content

    assert remove_lightning_ssh_config_entry(ssh_cfg, "studio-1") is True
    after = ssh_cfg.read_text(encoding="utf-8")
    assert "Host devbox" in after
    assert "reishi-lightning-studio-1" not in after


def test_build_lightning_export_cell_executes_cleanly_with_none_ids() -> None:
    src = build_lightning_export_cell("studio-1", machine="L4", run_id=None, experiment_id=None)
    ns: dict[str, Any] = {}
    exec(compile(src, "<lightning-export>", "exec"), ns, ns)
    assert ns["REISHI_RUN_ID"] is None
    assert ns["REISHI_EXPERIMENT_ID"] is None
    assert callable(ns["reishi_log_step"])


def test_lightning_oauth_start_and_full_studio_lifecycle(tmp_path: Path) -> None:
    cfg, db, store = _make_setup(tmp_path)
    state = {"authenticated": False, "machine": "L4"}
    calls: list[list[str]] = []

    def fake_runner(
        cmd: list[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        timeout: float = 60.0,
        env: dict[str, str] | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        args = cmd[1:]
        if args == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="lightning 2026.12.23\n", stderr="")
        if args[:2] == ["auth", "status"]:
            if not state["authenticated"]:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout=json.dumps(
                        {
                            "error": {
                                "code": "UNAUTHENTICATED",
                                "message": "You are not logged in. Run `lightning login`.",
                            }
                        }
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "username": "osai-researcher",
                        "email": "research@osailabs.ai",
                        "user_id": "usr_123",
                        "source": "keychain",
                        "teamspace": "osailabs/frontier",
                    }
                ),
                stderr="",
            )
        if args[:2] == ["auth", "whoami"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unauthenticated")
        if args[:2] == ["studio", "start"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "id": "st_01xyz",
                        "name": "exp-l4",
                        "machine": state["machine"],
                        "status": "running",
                        "public_ip": "34.10.20.30",
                    }
                ),
                stderr="",
            )
        if args[:2] == ["ssh", "generate"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="Host exp-l4\n    HostName ssh.lightning.ai\n    User s_st_01xyz\n",
                stderr="",
            )
        if args[:2] == ["studio", "switch-machine"]:
            state["machine"] = args[3]
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"id": "st_01xyz", "name": "exp-l4", "machine": state["machine"]}),
                stderr="",
            )
        if args[:2] == ["studio", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    [
                        {
                            "id": "st_01xyz",
                            "name": "exp-l4",
                            "machine": state["machine"],
                            "status": "running",
                            "interruptible": True,
                            "teamspace": "osailabs/frontier",
                        }
                    ]
                ),
                stderr="",
            )
        if args[:2] == ["studio", "stop"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"status": "stopped"}), stderr="")
        if args[:2] == ["studio", "files"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="transferred ok\n", stderr="")
        if args[:2] == ["studio", "run-with-exit-code"]:
            remote = args[-1]
            if _LK_START_MARKER in remote:
                # Extract base64 JSON payload passed to client.py
                marker_idx = remote.find("printf %s ", remote.find(_LK_START_MARKER) + 1)
                b64_token = remote[marker_idx + len("printf %s ") :].split(" |", 1)[0].strip("'\"")
                req = json.loads(base64.b64decode(b64_token).decode("utf-8"))
                act = req.get("action")
                payload: dict[str, Any]
                if act == "ping":
                    payload = {"ok": True, "pong": True, "pid": 777}
                elif act == "shutdown":
                    payload = {"ok": True, "shutdown": True}
                else:
                    code = str(req.get("code") or "")
                    if "REISHI_LIGHTNING_BRIDGE_READY" in code:
                        out = "Device: NVIDIA L4 (24.0GB)\nREISHI_LIGHTNING_BRIDGE_READY studio=exp-l4\n"
                    else:
                        out = "step=5 | loss=1.420000 | val_bpb=1.050000 | tokens=2048\n"
                    payload = {
                        "ok": True,
                        "stdout": out,
                        "stderr": "",
                        "returncode": 0,
                        "elapsed_ms": 9.5,
                        "image_png_base64": None,
                    }
                wrapped = f"{_LK_START_MARKER}{json.dumps(payload)}{_LK_END_MARKER}"
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"output": wrapped, "exit_code": 0}),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "output": "step=10 | loss=1.310000 | val_bpb=0.990000 | tokens=4096\n",
                        "exit_code": 0,
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class _FakeLoginPopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.stdout = io.StringIO("Opening browser: https://lightning.ai/oauth/device?code=XYZ\n")
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            state["authenticated"] = True
            self._rc = 0
            return 0

    mgr = LightningCliManager(
        cfg,
        base_dir=tmp_path,
        db=db,
        artifact_store=store,
        subprocess_runner=fake_runner,
        popen_factory=_FakeLoginPopen,
    )

    # 1. Unauthenticated initially
    st0 = mgr.get_auth_status()
    assert st0.cli_installed is True
    assert st0.authenticated is False

    # 2. One-click OAuth saves to OS keychain
    oauth = mgr.start_oauth_login()
    assert oauth.started is True
    assert oauth.state in ("pending_consent", "authenticated")
    st1 = mgr.get_auth_status()
    assert st1.authenticated is True
    assert st1.keychain_backed is True
    assert st1.email == "research@osailabs.ai"

    # 3. Start Studio (L4 spot) -> configures SSH, persistent kernel, live .ipynb, ClusterNode
    info = mgr.start_studio("exp-l4", machine="L4", interruptible=True, create_notebook=True)
    assert info.machine == "L4"
    assert info.interruptible is True
    assert info.ssh_host_alias == "reishi-lightning-exp-l4"
    assert info.bootstrap_ok is True
    assert info.notebook_id is not None

    # 4. Run Python cell + auto-ingest + notebook mirroring
    cell = mgr.exec_kernel("exp-l4", "reishi_log_step(5, 1.42, val_bpb=1.05, tokens=2048)")
    assert cell.returncode == 0
    assert cell.ingested_steps >= 1
    assert cell.cell_index == 2

    # 5. Hot-switch machine L4 -> H100_X_2
    switched = mgr.switch_machine("exp-l4", "H100_X_2", interruptible=False)
    assert switched.machine == "H100_X_2"
    with db.session() as sess:
        node = sess.get(ClusterNode, "lightning-exp-l4")
        assert node is not None
        assert node.hardware_sku == "Lightning-H100_X_2"
        assert node.total_gpus == 2

    # 6. Run shell command + verify notebook has 4 cells
    sh = mgr.exec_shell("exp-l4", "python train.py")
    assert sh.returncode == 0
    assert sh.ingested_steps >= 1
    with db.session() as sess:
        nb = sess.get(Notebook, info.notebook_id)
        assert nb is not None
        doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
        assert len(doc["cells"]) == 4

    # 7. Upload file & list studios
    script = tmp_path / "train.py"
    script.write_text("print('lightning')\n", encoding="utf-8")
    sync = mgr.sync_files("exp-l4", "upload", str(script), "train.py")
    assert sync.ok is True
    listed = mgr.list_studios()
    assert len(listed["studios"]) == 1
    assert listed["studios"][0]["machine"] == "H100_X_2"

    # 8. Stop Studio -> cleans SSH config & marks ClusterNode offline
    stopped = mgr.stop_studio("exp-l4", remove_ssh_config=True)
    assert stopped["stopped"] is True
    assert stopped["ssh_config_removed"] is True
    with db.session() as sess:
        node = sess.get(ClusterNode, "lightning-exp-l4")
        assert node is not None
        assert node.health_status == "offline"


def test_missing_cli_binary_errors_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")
    cfg = ReishiConfig(
        connectors=ConnectorsConfig(
            lightning=LightningConnectorConfig(cli_binary="definitely-missing-lightning-bin")
        )
    )
    mgr = LightningCliManager(cfg, base_dir=tmp_path)
    st = mgr.get_auth_status()
    assert st.cli_installed is False
    with pytest.raises(LightningCliError, match="not installed"):
        mgr.start_studio("s1")


def test_lightning_oauth_return_code_submission_retry_and_api(tmp_path: Path) -> None:
    import queue

    from fastapi.testclient import TestClient

    from reishi.api.app import create_app

    cfg, db, store = _make_setup(tmp_path)
    state = {"authenticated": False}
    spawned_cmds: list[list[str]] = []
    received_codes: list[str] = []

    def fake_runner(
        cmd: list[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        timeout: float = 60.0,
        env: dict[str, str] | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        args = cmd[1:]
        if args == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="lightning 2026.12.23\n", stderr="")
        if args[:2] == ["auth", "status"]:
            if not state["authenticated"]:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout=json.dumps({"error": {"code": "UNAUTHENTICATED", "message": "Not logged in."}}),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "username": "osai-researcher",
                        "email": "research@osailabs.ai",
                        "source": "keychain",
                        "teamspace": "osailabs/frontier",
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unauthenticated")

    class _InteractiveOAuthPopen:
        def __init__(self, cmd: list[str], *args: Any, **kwargs: Any) -> None:
            spawned_cmds.append(list(cmd))
            assert kwargs.get("stdin") == subprocess.PIPE
            self._lines: queue.Queue[str] = queue.Queue()
            self._lines.put("Open: https://platform.lightning.ai/oidc/authorize?client_id=cli\n")
            self._rc: int | None = None
            self.closed = False
            self.stdout = self
            self.stdin = self

        def readline(self) -> str:
            return self._lines.get()

        def write(self, data: str) -> int:
            code = data.strip()
            received_codes.append(code)
            if code == "valid-return-key-999":
                state["authenticated"] = True
                self._rc = 0
                self._lines.put("Logged in successfully.\n")
                self._lines.put("")
            else:
                self._lines.put(
                    "That code was not accepted. It works once and expires after a minute. Try again.\n"
                )
            return len(data)

        def flush(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True
            if self._rc is None:
                self._rc = -15
                self._lines.put("")

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self.close()

        def kill(self) -> None:
            self.close()

        def wait(self, timeout: float | None = None) -> int:
            while self._rc is None:
                pass
            return self._rc

    mgr = LightningCliManager(
        cfg,
        base_dir=tmp_path,
        db=db,
        artifact_store=store,
        subprocess_runner=fake_runner,
        popen_factory=_InteractiveOAuthPopen,
    )

    # No active session yet -> submitting code fails cleanly
    with pytest.raises(LightningCliError, match="No active Lightning AI OAuth"):
        mgr.complete_oauth_login("orphan-code")

    with pytest.raises(ValueError, match="must not be empty"):
        mgr.complete_oauth_login("   ")

    with pytest.raises(ValueError, match="single line"):
        mgr.complete_oauth_login("line1\nline2")

    # Start OAuth -> spawns `--no-browser` and requests return code
    started = mgr.start_oauth_login()
    assert started.started is True
    assert started.state == "pending_consent"
    assert started.needs_return_code is True
    assert started.auth_url == "https://platform.lightning.ai/oidc/authorize?client_id=cli"
    assert "--no-browser" in spawned_cmds[0]

    # Invalid return code keeps session alive and reports rejection detail
    rejected = mgr.complete_oauth_login("expired-key")
    assert rejected.authenticated is False
    assert rejected.oauth_flow_state == "pending_consent"
    assert rejected.needs_return_code is True
    assert "not accepted" in rejected.detail.lower()

    # Valid return code finishes login via stdin -> OS keychain authenticated
    done = mgr.complete_oauth_login("valid-return-key-999")
    assert done.authenticated is True
    assert done.oauth_flow_state == "authenticated"
    assert done.needs_return_code is False
    assert done.email == "research@osailabs.ai"
    assert received_codes == ["expired-key", "valid-return-key-999"]

    # FastAPI endpoint test for POST /api/lightning/auth/oauth/start?force_restart=true & /complete
    state["authenticated"] = False
    received_codes.clear()
    app = create_app(
        cfg,
        base_dir=tmp_path,
        lightning_manager=mgr,
    )
    with TestClient(app) as client:
        r_start = client.post("/api/lightning/auth/oauth/start?force_restart=true")
        assert r_start.status_code == 200
        body = r_start.json()
        assert body["state"] == "pending_consent"
        assert body["needs_return_code"] is True
        assert body["auth_url"].startswith("https://platform.lightning.ai/oidc/authorize")

        r_bad = client.post("/api/lightning/auth/oauth/complete", json={"code": "   "})
        assert r_bad.status_code == 400

        r_ok = client.post(
            "/api/lightning/auth/oauth/complete",
            json={"code": "valid-return-key-999"},
        )
        assert r_ok.status_code == 200
        ok_body = r_ok.json()
        assert ok_body["authenticated"] is True
        assert ok_body["email"] == "research@osailabs.ai"
        assert ok_body["needs_return_code"] is False
