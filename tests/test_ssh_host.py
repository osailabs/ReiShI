"""Offline cross-OS tests for Tailscale/OpenSSH persistent notebook & Tenstorrent host manager."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from reishi.common.config import ConnectorsConfig, ReishiConfig, RemoteSshHostConfig
from reishi.common.enums import ConnectorKind
from reishi.connectors.ssh_host import (
    RemoteSshHostError,
    RemoteSshHostManager,
    build_remote_ssh_export_cell,
    docker_container_name_for,
    kernel_target_for,
    parse_ssh_kernel_target,
    parse_tt_smi_snapshot,
    validate_host_id,
    validate_ssh_session_name,
    validate_ssh_target,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import ClusterNode, Notebook


def _make_cfg(tmp_path: Path) -> tuple[ReishiConfig, DatabaseManager, LocalArtifactStore]:
    cfg = ReishiConfig(
        connectors=ConnectorsConfig(
            ssh_hosts={
                "devbox": RemoteSshHostConfig(
                    ssh_target="devbox@devbox",
                    label="Tailscale Devbox (Tenstorrent Blackhole p150a)",
                    hardware_sku="1xTT-Blackhole-p150a",
                    accelerator_family="tenstorrent",
                    connector_kind=ConnectorKind.TENSTORRENT,
                    gpu_count=1,
                    work_dir="~/reishi_work",
                    default_runtime_mode="docker",
                    docker_image="ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest-rc",
                    docker_python_bin="/opt/venv/bin/python3",
                    docker_extra_args=[
                        "--privileged",
                        "--device=/dev/tenstorrent:/dev/tenstorrent",
                        "--volume=/dev/hugepages-1G:/dev/hugepages-1G",
                        "--network=host",
                    ],
                    tt_smi_bin="~/.tenstorrent-venv/bin/tt-smi",
                )
            }
        )
    )
    db = DatabaseManager.from_url(
        f"sqlite:///{tmp_path / 'reishi.db'}", role=DatabaseRole.ORCHESTRATOR
    )
    db.create_schema()
    store = LocalArtifactStore(tmp_path / "artifacts")
    return cfg, db, store


def test_validation_and_kernel_target_parsing() -> None:
    assert validate_host_id("devbox") == "devbox"
    assert validate_ssh_session_name("tt-exp_01") == "tt-exp_01"
    assert validate_ssh_target("devbox@devbox") == "devbox@devbox"
    assert validate_ssh_target("devbox@100.84.216.73") == "devbox@100.84.216.73"

    with pytest.raises(ValueError):
        validate_host_id("../bad")
    with pytest.raises(ValueError):
        validate_ssh_session_name("bad session")
    with pytest.raises(ValueError):
        validate_ssh_target("-oProxyCommand=evil")
    with pytest.raises(ValueError):
        validate_ssh_target("devbox; rm -rf /")

    kt = kernel_target_for("devbox", "tt-run-1")
    assert kt == "ssh:devbox:tt-run-1"
    assert parse_ssh_kernel_target(kt) == ("devbox", "tt-run-1")
    assert parse_ssh_kernel_target("colab:sess1") is None
    assert docker_container_name_for("devbox", "tt-run-1") == "reishi-ssh-devbox-tt-run-1"


def test_parse_tt_smi_snapshot_blackhole_p150a() -> None:
    sample = {
        "host_info": {"Driver": "TT-KMD 2.13.0", "Hostname": "devbox-GTi14"},
        "device_info": [
            {
                "smbus_telem": {
                    "BOARD_ID_HIGH": "0x403",
                    "BOARD_ID_LOW": "0x31928059",
                    "AICLK": "0x320",
                    "TDP": "0x17",
                    "TDC": "0x20",
                    "ASIC_TEMPERATURE": "0x306b42",
                    "FAN_RPM": "0x60c",
                    "DDR_STATUS": "0x55555555",
                    "ENABLED_TENSIX_COL": "0xfff",
                }
            }
        ],
    }
    driver, devices = parse_tt_smi_snapshot(sample)
    assert driver == "TT-KMD 2.13.0"
    assert len(devices) == 1
    d = devices[0]
    assert d.board_id == "40331928059"
    assert d.aiclk_mhz == 800
    assert d.tdp_watts == 23
    assert d.tdc_amps == 32
    assert d.asic_temp_c == pytest.approx(48.4, abs=0.1)
    assert d.fan_rpm == 1548


def test_build_remote_ssh_export_cell_is_valid_python() -> None:
    src = build_remote_ssh_export_cell(
        "devbox",
        "tt-probe",
        hardware_sku="1xTT-Blackhole-p150a",
        runtime_mode="docker",
        run_id=None,
        experiment_id=None,
    )
    ns: dict[str, Any] = {}
    exec(compile(src, "<export-cell>", "exec"), ns, ns)
    assert ns["REISHI_RUN_ID"] is None
    assert ns["REISHI_EXPERIMENT_ID"] is None
    assert callable(ns["reishi_log_step"])
    assert callable(ns["reishi_tt_telemetry"])
    assert "REISHI_REMOTE_SSH_BRIDGE_READY" in src


def test_probe_start_exec_shell_sync_stop_lifecycle(tmp_path: Path) -> None:
    cfg, db, store = _make_cfg(tmp_path)
    calls: list[list[str]] = []

    def fake_runner(
        cmd: list[str],
        *,
        input: str | None = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float = 60.0,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if cmd[0] == "scp":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        remote = cmd[-1]
        if "exec(base64.b64decode" in remote:
            probe_json = {
                "hostname": "devbox-GTi14",
                "kernel": "7.0.0-48-generic",
                "os_pretty": "Ubuntu 26.04.1 LTS",
                "cpu_model": "Intel(R) Core(TM) Ultra 9 185H",
                "cpu_cores": 22,
                "ram_total_gb": 91.54,
                "ram_available_gb": 85.1,
                "disk_total_gb": 1800.0,
                "disk_free_gb": 1620.0,
                "tailscale_ip": "100.84.216.73",
                "docker_available": True,
                "docker_image_present": True,
                "tenstorrent_devices": ["/dev/tenstorrent/0"],
                "tt_smi_json": {
                    "host_info": {"Driver": "TT-KMD 2.13.0"},
                    "device_info": [
                        {
                            "smbus_telem": {
                                "BOARD_ID_HIGH": "0x403",
                                "BOARD_ID_LOW": "0x31928059",
                                "AICLK": "0x320",
                                "TDP": "0x17",
                                "ASIC_TEMPERATURE": "0x306b42",
                                "FAN_RPM": "0x60c",
                            }
                        }
                    ],
                },
                "nvidia_gpus": [],
                "active_sessions": [],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(probe_json), stderr="")

        if "client.py" in remote and input:
            req = json.loads(input)
            act = req.get("action")
            if act == "ping":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"ok": True, "pong": True, "pid": 4242}), stderr=""
                )
            if act == "shutdown":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"ok": True, "shutdown": True}), stderr=""
                )
            if act == "exec":
                code = str(req.get("code") or "")
                if "REISHI_REMOTE_SSH_BRIDGE_READY" in code:
                    out = (
                        "Device: 1xTT-Blackhole-p150a (1 TT device(s), ttnn-ready)\n"
                        "REISHI_REMOTE_SSH_BRIDGE_READY host=devbox session=tt1 mode=docker run_id=auto\n"
                    )
                else:
                    out = "step=10 | loss=1.500000 | val_bpb=1.100000 | lr=0.001 | tokens=4096\n"
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps(
                        {
                            "ok": True,
                            "stdout": out,
                            "stderr": "",
                            "returncode": 0,
                            "elapsed_ms": 14.2,
                            "image_png_base64": None,
                        }
                    ),
                    stderr="",
                )

        if "glob.glob" in remote:
            meta_list = [
                {
                    "host_id": "devbox",
                    "session_name": "tt1",
                    "runtime_mode": "docker",
                    "docker_container": "reishi-ssh-devbox-tt1",
                    "docker_image": cfg.connectors.ssh_hosts["devbox"].docker_image,
                    "work_dir": "/home/user/reishi_work/tt1",
                    "created_at": "2026-12-24T16:10:00+00:00",
                }
            ]
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(meta_list), stderr="")

        if "docker exec" in remote and "/bin/bash -lc" in remote:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="step=20 | loss=1.350000 | val_bpb=0.980000 | tokens=8192\n",
                stderr="",
            )

        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    mgr = RemoteSshHostManager(
        cfg,
        base_dir=tmp_path,
        db=db,
        artifact_store=store,
        subprocess_runner=fake_runner,
    )

    # 1. Probe host
    probe = mgr.probe_host("devbox")
    assert probe.reachable is True
    assert probe.tailscale_ip == "100.84.216.73"
    assert probe.cpu_cores == 22
    assert probe.ram_total_gb == pytest.approx(91.54)
    assert probe.disk_free_gb == pytest.approx(1620.0)
    assert probe.docker_image_present is True
    assert probe.tenstorrent_driver == "TT-KMD 2.13.0"
    assert len(probe.tenstorrent_telemetry) == 1
    assert probe.tenstorrent_telemetry[0].aiclk_mhz == 800

    with db.session() as sess:
        node = sess.get(ClusterNode, "ssh-devbox")
        assert node is not None
        assert node.connector_kind == "tenstorrent"
        assert node.hardware_sku == "1xTT-Blackhole-p150a"

    # 2. Start session (defaults to docker mode for devbox)
    info = mgr.start_session("devbox", "tt1", create_notebook=True, bootstrap_export_cell=True)
    assert info.runtime_mode == "docker"
    assert info.docker_container == "reishi-ssh-devbox-tt1"
    assert info.bootstrap_ok is True
    assert info.notebook_id is not None
    assert info.kernel_target == "ssh:devbox:tt1"

    # 3. Execute Python cell + verify auto-ingest & notebook mirroring
    cell_res = mgr.exec_cell("devbox", "tt1", "reishi_log_step(10, 1.5, val_bpb=1.1, tokens=4096)")
    assert cell_res.returncode == 0
    assert cell_res.mode == "kernel_exec"
    assert cell_res.ingested_steps >= 1
    assert cell_res.notebook_id == info.notebook_id
    assert cell_res.cell_index == 2

    # 4. Execute shell command inside tt-metalium container
    sh_res = mgr.exec_shell("devbox", "tt1", "python3 train_tt.py")
    assert sh_res.returncode == 0
    assert sh_res.mode == "docker_exec"
    assert sh_res.ingested_steps >= 1
    assert sh_res.cell_index == 3

    # Verify notebook artifact persisted 4 cells total
    with db.session() as sess:
        nb = sess.get(Notebook, info.notebook_id)
        assert nb is not None
        doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
        assert len(doc["cells"]) == 4

    # 5. List sessions
    listed = mgr.list_sessions()
    assert len(listed["configured_hosts"]) == 1
    assert len(listed["sessions"]) == 1
    assert listed["sessions"][0]["session_name"] == "tt1"

    # 6. File sync upload
    local_script = tmp_path / "train_tt.py"
    local_script.write_text("print('hi tt')\n", encoding="utf-8")
    sync_res = mgr.sync_files("devbox", "upload", str(local_script), "~/reishi_work/tt1/train_tt.py")
    assert sync_res.ok is True
    assert any(c[0] == "scp" for c in calls)

    # 7. Stop session
    stop_res = mgr.stop_session("devbox", "tt1")
    assert stop_res["stopped"] is True
    assert stop_res["docker_container_removed"] is True


def test_probe_handles_unreachable_host_gracefully(tmp_path: Path) -> None:
    cfg, db, store = _make_cfg(tmp_path)

    def failing_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            ["ssh"], 255, stdout="", stderr="ssh: connect to host devbox port 22: Connection timed out"
        )

    mgr = RemoteSshHostManager(
        cfg, base_dir=tmp_path, db=db, artifact_store=store, subprocess_runner=failing_runner
    )
    probe = mgr.probe_host("devbox")
    assert probe.reachable is False
    assert "Connection timed out" in probe.detail
    with db.session() as sess:
        node = sess.get(ClusterNode, "ssh-devbox")
        assert node is not None
        assert node.health_status == "offline"
        assert node.free_gpus == 0


def test_start_session_rejects_docker_without_image(tmp_path: Path) -> None:
    cfg = ReishiConfig(
        connectors=ConnectorsConfig(
            ssh_hosts={"cpu-box": RemoteSshHostConfig(ssh_target="user@cpu-box")}
        )
    )

    def _timeout_runner(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=1.0)

    mgr = RemoteSshHostManager(cfg, base_dir=tmp_path, subprocess_runner=_timeout_runner)
    with pytest.raises(ValueError, match="no docker_image is configured"):
        mgr.start_session("cpu-box", "s1", runtime_mode="docker")

    with pytest.raises(RemoteSshHostError, match="timed out"):
        mgr._run_ssh(cfg.connectors.ssh_hosts["cpu-box"], "true", timeout_sec=1.0)
