"""Offline unit & integration tests for the Layer 2 Google Colab CLI orchestrator."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import stat
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError

from reishi.common.config import ColabConnectorConfig, ConnectorsConfig, ReishiConfig
from reishi.connectors import (
    ColabAuthStatus,
    ColabCliError,
    ColabCliManager,
    ColabExecResult,
    ColabOAuthStartResult,
    ColabSessionInfo,
    ColabSyncResult,
    IngestArtifactInput,
    UniversalAutoIngester,
    build_reishi_export_cell,
    remove_ssh_config_entry,
    ssh_host_alias_for,
    upsert_ssh_config_entry,
    validate_hardware_selection,
    validate_session_name,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import ClusterNode, Incident, Notebook
from reishi.storage.telemetry_query import DuckDBTelemetryReader

# Minimal valid 1x1 PNG bytes for `--output-image` tests
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_env(
    tmp_path: Path,
    *,
    auth_strategy: str = "oauth2",
    auto_configure_ssh: bool = True,
    auto_ingest_logs: bool = True,
) -> tuple[ReishiConfig, DatabaseManager, LocalArtifactStore, Path]:
    ssh_cfg_path = tmp_path / ".ssh" / "config"
    cfg = ReishiConfig(
        connectors=ConnectorsConfig(
            colab=ColabConnectorConfig(
                auth_strategy="adc" if auth_strategy == "adc" else "oauth2",
                auto_configure_ssh=auto_configure_ssh,
                auto_ingest_logs=auto_ingest_logs,
                ssh_config_path=str(ssh_cfg_path),
            )
        )
    )
    db = DatabaseManager.from_url(
        f"sqlite:///{(tmp_path / 'reishi_test.db').as_posix()}",
        role=DatabaseRole.ORCHESTRATOR,
    )
    db.create_schema()
    store = LocalArtifactStore(tmp_path / "artifacts")
    return cfg, db, store, ssh_cfg_path


class _FakeOAuthProcess:
    """Thread-safe fake Popen that streams an OAuth consent URL and waits on an Event."""

    def __init__(
        self,
        *,
        auth_url: str,
        release_event: threading.Event,
        final_lines: list[str],
        returncode: int = 0,
    ) -> None:
        self._auth_url = auth_url
        self._release = release_event
        self._final_lines = final_lines
        self._returncode = returncode
        self._done = False
        self.stdout: Iterator[str] = self._line_stream()

    def _line_stream(self) -> Iterator[str]:
        yield f"Please visit this URL to authorize this application: {self._auth_url}\n"
        self._release.wait(timeout=5.0)
        yield from self._final_lines
        self._done = True

    def poll(self) -> int | None:
        return self._returncode if self._done else None

    def wait(self, timeout: float | None = None) -> int:
        self._release.wait(timeout=timeout or 5.0)
        self._done = True
        return self._returncode


# ---------------------------------------------------------------------------
# 1. Validation & Strict Frozen Pydantic Models
# ---------------------------------------------------------------------------


def test_validation_session_name_and_hardware() -> None:
    assert validate_session_name("exp1") == "exp1"
    assert validate_session_name("T4_probe.v2-run") == "T4_probe.v2-run"
    assert validate_session_name("a" * 64) == "a" * 64
    assert ssh_host_alias_for("exp1") == "reishi-colab-exp1"

    for bad_name in ("", " ", "-leading", ".hidden", "has space", "a" * 65, "../etc", "foo;id", "sess\n"):
        with pytest.raises(ValueError):
            validate_session_name(bad_name)

    assert validate_hardware_selection(gpu="t4") == ("T4", None)
    assert validate_hardware_selection(gpu="a100") == ("A100", None)
    assert validate_hardware_selection(gpu="H100") == ("H100", None)
    assert validate_hardware_selection(gpu="l4") == ("L4", None)
    assert validate_hardware_selection(gpu="g4") == ("G4", None)
    assert validate_hardware_selection(tpu="V5E1") == (None, "v5e1")
    assert validate_hardware_selection(tpu="v6e1") == (None, "v6e1")
    assert validate_hardware_selection(gpu="", tpu=None) == (None, None)

    # Reject unknown GPUs cleanly so colab CLI never silently falls back to A100
    for bad_gpu in ("V100", "P100", "RTX4090", "B200"):
        with pytest.raises(ValueError, match="Unsupported Colab GPU"):
            validate_hardware_selection(gpu=bad_gpu)

    for bad_tpu in ("v3-8", "v4", "v5p"):
        with pytest.raises(ValueError, match="Unsupported Colab TPU"):
            validate_hardware_selection(tpu=bad_tpu)

    with pytest.raises(ValueError, match="Cannot specify both"):
        validate_hardware_selection(gpu="T4", tpu="v5e1")


def test_models_are_strict_and_frozen() -> None:
    status = ColabAuthStatus(cli_installed=True)
    with pytest.raises(ValidationError):
        status.cli_installed = False
    with pytest.raises(ValidationError):
        ColabAuthStatus(cli_installed=True, unexpected_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ColabSessionInfo(session_name="s1", extra_key="nope")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ColabExecResult(
            session_name="s1",
            mode="kernel_exec",
            source="x=1",
            stdout="",
            stderr="",
            returncode=0,
            elapsed_ms=1.0,
            bogus=True,  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ColabSyncResult(
            session_name="s1",
            direction="upload",
            local_path="/a",
            remote_path="/b",
            ok=True,
            detail="ok",
            bogus=1,  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ColabOAuthStartResult(started=True, state="pending_consent", detail="ok", bogus=1)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 2. ~/.ssh/config ProxyCommand Upsert / Replace / Remove
# ---------------------------------------------------------------------------


def test_ssh_config_upsert_replace_and_remove_preserves_other_hosts(tmp_path: Path) -> None:
    ssh_cfg = tmp_path / ".ssh" / "config"
    ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
    original_hosts = (
        "Host github.com\n"
        "    User git\n"
        "    IdentityFile ~/.ssh/id_ed25519\n"
        "\n"
        "Host lab-h100\n"
        "    HostName 100.64.0.10\n"
        "    User devbox\n"
    )
    ssh_cfg.write_text(original_hosts, encoding="utf-8")

    alias = upsert_ssh_config_entry(
        ssh_cfg,
        "exp_t4",
        colab_binary="/opt/my tools/colab",
        auth_strategy="oauth2",
        gpu="T4",
    )
    assert alias == "reishi-colab-exp_t4"

    text1 = ssh_cfg.read_text(encoding="utf-8")
    assert "Host github.com" in text1
    assert "Host lab-h100" in text1
    assert "# >>> reishi-colab-exp_t4 >>>" in text1
    assert "Host reishi-colab-exp_t4" in text1
    assert "--auth=oauth2 ssh --proxy-mode -s exp_t4 --gpu T4" in text1
    assert "'/opt/my tools/colab'" in text1 or '"/opt/my tools/colab"' in text1
    assert "# <<< reishi-colab-exp_t4 <<<" in text1
    if os.name == "posix":
        assert stat.S_IMODE(ssh_cfg.stat().st_mode) == 0o600

    # Add a second session and replace the first in-place
    upsert_ssh_config_entry(ssh_cfg, "tpu_box", colab_binary="/usr/local/bin/colab", tpu="v5e1")
    upsert_ssh_config_entry(
        ssh_cfg,
        "exp_t4",
        colab_binary="/usr/local/bin/colab",
        auth_strategy="adc",
        gpu="A100",
        high_mem=True,
    )
    text2 = ssh_cfg.read_text(encoding="utf-8")
    assert text2.count("# >>> reishi-colab-exp_t4 >>>") == 1
    assert "--auth=adc ssh --proxy-mode -s exp_t4 --gpu A100 --high-mem" in text2
    assert "# >>> reishi-colab-tpu_box >>>" in text2
    assert "--tpu v5e1" in text2

    # Remove first session; second session and original hosts stay untouched
    assert remove_ssh_config_entry(ssh_cfg, "exp_t4") is True
    assert remove_ssh_config_entry(ssh_cfg, "exp_t4") is False
    text3 = ssh_cfg.read_text(encoding="utf-8")
    assert "reishi-colab-exp_t4" not in text3
    assert "reishi-colab-tpu_box" in text3
    assert "Host github.com" in text3
    assert "Host lab-h100" in text3

    # Remove second session; original hosts still verbatim
    assert remove_ssh_config_entry(ssh_cfg, "tpu_box") is True
    text4 = ssh_cfg.read_text(encoding="utf-8")
    assert text4.strip() == original_hosts.strip()


# ---------------------------------------------------------------------------
# 3. Export Bridge Cell Execution & Auto-Ingest Compatibility
# ---------------------------------------------------------------------------


def test_build_reishi_export_cell_executes_and_parses_in_auto_ingest(tmp_path: Path) -> None:
    cfg, db, _, _ = _make_env(tmp_path)
    try:
        cell_src = build_reishi_export_cell(
            "bridge_sess",
            run_id="colab_bridge_run_1",
            experiment_id="exp-demo",
            relay_url="",
        )
        # Must compile cleanly as pure Python with zero extra deps
        compiled = compile(cell_src, "<reishi_colab_bridge>", "exec")
        ns: dict[str, Any] = {}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compiled, ns)
            ns["reishi_log_step"](5, 2.80, tokens=262144, flops=7.5e13)
            ns["reishi_log_step"](10, 2.40, val_bpb=1.18, lr=3e-4, tokens=524288, flops=1.5e14, mfu=0.41, step_ms=112.5)
            log_file = tmp_path / "train.log"
            log_file.write_text(
                "step=20 | loss=2.15 | val_bpb=1.07 | lr=0.0003 | tokens=1048576 | flops=3.0e14 | mfu=0.43 | step_ms=108.0\n",
                encoding="utf-8",
            )
            exported = ns["reishi_export_log_file"](str(log_file))
            assert exported == 1

        output = buf.getvalue()
        assert "Device:" in output
        assert "REISHI_COLAB_BRIDGE_READY session=bridge_sess" in output
        assert "run_id=colab_bridge_run_1" in output

        ingester = UniversalAutoIngester(cfg, base_dir=tmp_path, db=db)
        rep = ingester.ingest_artifacts(
            [IngestArtifactInput(filename="colab_bridge_sess.log", content=output, format="log")],
            run_id="colab_bridge_run_1",
        )
        assert rep.step_metrics_written == 3
        assert rep.eval_results_written >= 1
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 4. Auth Status & Non-Blocking OAuth Consent Flow
# ---------------------------------------------------------------------------


def test_get_auth_status_missing_unauthenticated_and_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _, _, ssh_cfg = _make_env(tmp_path)

    # 1. CLI missing
    monkeypatch.setattr("shutil.which", lambda _: None)
    mgr_missing = ColabCliManager(cfg, binary="", ssh_config_path=ssh_cfg)
    st_missing = mgr_missing.get_auth_status()
    assert st_missing.cli_installed is False
    assert st_missing.authenticated is False
    assert mgr_missing.list_sessions()["cli_installed"] is False

    # 2. CLI installed, unauthenticated
    recorded: list[list[str]] = []

    def runner_unauth(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="google-colab-cli 0.8.4\n", stderr="")
        if cmd[2] == "whoami":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Not authenticated. Run colab auth.\n")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    mgr_unauth = ColabCliManager(
        cfg,
        binary="/usr/local/bin/colab",
        ssh_config_path=ssh_cfg,
        subprocess_runner=runner_unauth,
    )
    st_unauth = mgr_unauth.get_auth_status()
    assert st_unauth.cli_installed is True
    assert st_unauth.cli_version == "google-colab-cli 0.8.4"
    assert st_unauth.authenticated is False
    assert st_unauth.keychain_backed is False
    # Global flag --auth=oauth2 MUST precede subcommand!
    assert ["/usr/local/bin/colab", "--auth=oauth2", "whoami"] in recorded

    # 3. CLI installed, authenticated with oauth2 + usage
    recorded.clear()

    def runner_auth(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="0.8.5\n", stderr="")
        if cmd[2] == "whoami":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "Authenticated as researcher@osailabs.org\n"
                    "Scopes: https://www.googleapis.com/auth/colaboratory, openid\n"
                ),
                stderr="",
            )
        if cmd[2] == "usage":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="Compute units remaining: 84.5 (Pro+)\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    mgr_auth = ColabCliManager(
        cfg,
        binary="/usr/local/bin/colab",
        ssh_config_path=ssh_cfg,
        subprocess_runner=runner_auth,
    )
    st_auth = mgr_auth.get_auth_status()
    assert st_auth.cli_installed is True
    assert st_auth.authenticated is True
    assert st_auth.email == "researcher@osailabs.org"
    assert "https://www.googleapis.com/auth/colaboratory" in st_auth.scopes
    assert st_auth.keychain_backed is True
    assert st_auth.usage_summary == "Compute units remaining: 84.5 (Pro+)"
    assert st_auth.oauth_flow_state == "authenticated"
    assert ["/usr/local/bin/colab", "--auth=oauth2", "whoami"] in recorded
    assert ["/usr/local/bin/colab", "--auth=oauth2", "usage"] in recorded

    # 4. ADC strategy reports keychain_backed=False and uses --auth=adc
    cfg_adc, db_adc, _, ssh_adc = _make_env(tmp_path, auth_strategy="adc")
    try:
        recorded.clear()
        mgr_adc = ColabCliManager(
            cfg_adc,
            binary="/usr/local/bin/colab",
            ssh_config_path=ssh_adc,
            subprocess_runner=runner_auth,
        )
        st_adc = mgr_adc.get_auth_status(include_usage=False)
        assert st_adc.authenticated is True
        assert st_adc.auth_strategy == "adc"
        assert st_adc.keychain_backed is False
        assert st_adc.usage_summary is None
        assert ["/usr/local/bin/colab", "--auth=adc", "whoami"] in recorded
    finally:
        db_adc.dispose()


def test_start_oauth_login_captures_url_and_transitions_to_authenticated(tmp_path: Path) -> None:
    cfg, db, _, ssh_cfg = _make_env(tmp_path)
    try:
        is_authed = {"ready": False}
        release = threading.Event()
        oauth_url = "https://accounts.google.com/o/oauth2/auth?client_id=colab&scope=colab"

        def runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            if cmd[1] == "version":
                return subprocess.CompletedProcess(cmd, 0, stdout="0.8.5\n", stderr="")
            if cmd[2] == "whoami":
                if is_authed["ready"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Account: alice@osailabs.org\n", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Not authenticated\n")
            if cmd[2] == "usage":
                return subprocess.CompletedProcess(cmd, 0, stdout="Compute units: 95.0\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unknown")

        popen_cmds: list[list[str]] = []

        def fake_popen(cmd: list[str], **_kw: Any) -> _FakeOAuthProcess:
            popen_cmds.append(list(cmd))
            return _FakeOAuthProcess(
                auth_url=oauth_url,
                release_event=release,
                final_lines=["Authenticated as alice@osailabs.org\n"],
                returncode=0,
            )

        mgr = ColabCliManager(
            cfg,
            binary="/usr/local/bin/colab",
            ssh_config_path=ssh_cfg,
            subprocess_runner=runner,
            popen_factory=fake_popen,
        )

        res = mgr.start_oauth_login(wait_sec=2.0)
        assert res.started is True
        assert res.already_authenticated is False
        assert res.state == "pending_consent"
        assert res.auth_url == oauth_url
        assert popen_cmds == [["/usr/local/bin/colab", "--auth=oauth2", "whoami"]]

        # While browser consent is pending, get_auth_status reports pending_consent + URL
        pending = mgr.get_auth_status(include_usage=False)
        assert pending.authenticated is False
        assert pending.oauth_flow_state == "pending_consent"
        assert pending.oauth_auth_url == oauth_url

        # Complete browser consent -> thread exits and transitions state
        is_authed["ready"] = True
        release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cur = mgr.get_auth_status()
            if cur.authenticated:
                break
            time.sleep(0.02)

        final_st = mgr.get_auth_status()
        assert final_st.authenticated is True
        assert final_st.email == "alice@osailabs.org"
        assert final_st.keychain_backed is True
        assert final_st.oauth_flow_state == "authenticated"

        # Calling start_oauth_login again short-circuits as already_authenticated
        again = mgr.start_oauth_login()
        assert again.already_authenticated is True
        assert again.started is False
        assert again.state == "authenticated"
        assert again.email == "alice@osailabs.org"
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 5. End-to-End Session Lifecycle, Exec, SSH Fallback, Auto-Ingest & Notebook Mirror
# ---------------------------------------------------------------------------


def test_start_session_end_to_end_notebook_cluster_ssh_and_list(tmp_path: Path) -> None:
    cfg, db, store, ssh_cfg = _make_env(tmp_path)
    try:
        # Place a dummy SSH key so ssh_key_available is True
        ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
        (ssh_cfg.parent / "id_ed25519.pub").write_text("ssh-ed25519 AAAATEST\n", encoding="utf-8")

        calls: list[tuple[list[str], str | None]] = []

        def runner(
            cmd: list[str],
            *,
            input: str | None = None,
            **_kw: Any,
        ) -> subprocess.CompletedProcess[str]:
            calls.append((list(cmd), input))
            sub = cmd[2]
            if sub == "new":
                return subprocess.CompletedProcess(cmd, 0, stdout="Created session t4_probe (T4)\n", stderr="")
            if sub == "url":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="https://colab.research.google.com/drive/1abcXYZ\n", stderr=""
                )
            if sub == "exec":
                assert input is not None and "reishi_log_step" in input
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=(
                        "Device: Tesla T4 (15.0GB)\n"
                        "REISHI_COLAB_BRIDGE_READY session=t4_probe gpu=Tesla T4 (15.0GB) run_id=auto\n"
                    ),
                    stderr="",
                )
            if sub == "sessions":
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=(
                        "NAME        HARDWARE     STATUS\n"
                        "t4_probe    T4 high-mem  running\n"
                    ),
                    stderr="",
                )
            if sub == "usage":
                return subprocess.CompletedProcess(cmd, 0, stdout="42.0 compute units left\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"unexpected {cmd}")

        mgr = ColabCliManager(
            cfg,
            base_dir=tmp_path,
            db=db,
            artifact_store=store,
            binary="/usr/local/bin/colab",
            ssh_config_path=ssh_cfg,
            subprocess_runner=runner,
        )

        info = mgr.start_session("t4_probe", gpu="t4", high_mem=True)
        assert info.session_name == "t4_probe"
        assert info.hardware == "T4"
        assert info.gpu == "T4"
        assert info.high_mem is True
        assert info.colab_url == "https://colab.research.google.com/drive/1abcXYZ"
        assert info.ssh_host_alias == "reishi-colab-t4_probe"
        assert info.ssh_command == "ssh reishi-colab-t4_probe"
        assert info.ssh_key_available is True
        assert info.bootstrap_ok is True
        assert info.notebook_id is not None

        # Verify exact CLI flag ordering (--auth BEFORE subcommand)
        assert calls[0][0] == [
            "/usr/local/bin/colab",
            "--auth=oauth2",
            "new",
            "-s",
            "t4_probe",
            "--gpu",
            "T4",
            "--high-mem",
        ]
        assert calls[1][0] == ["/usr/local/bin/colab", "--auth=oauth2", "url", "-s", "t4_probe"]
        assert calls[2][0][:5] == ["/usr/local/bin/colab", "--auth=oauth2", "exec", "-s", "t4_probe"]

        # Verify ~/.ssh/config block created
        ssh_text = ssh_cfg.read_text(encoding="utf-8")
        assert "# >>> reishi-colab-t4_probe >>>" in ssh_text
        assert "ProxyCommand /usr/local/bin/colab --auth=oauth2 ssh --proxy-mode -s t4_probe --gpu T4 --high-mem" in ssh_text

        # Verify ClusterNode upserted cleanly
        with db.session() as sess:
            node = sess.get(ClusterNode, "colab:t4_probe")
            assert node is not None
            assert node.connector_kind == "colab_pull"
            assert node.dispatch_mode == "pull_ephemeral"
            assert node.hardware_sku == "Colab-T4"
            assert node.total_gpus == 1
            assert node.free_gpus == 1
            assert node.health_status == "healthy"

            # Verify live .ipynb row and artifact with Cell 0 + bootstrapped Cell 1
            nb = sess.get(Notebook, info.notebook_id)
            assert nb is not None
            assert nb.notebook_kind == "colab_worker"
            assert nb.kernel_target == "colab:t4_probe"
            assert nb.last_executed_at is not None
            nb_doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
            assert len(nb_doc["cells"]) == 2
            assert nb_doc["cells"][0]["cell_type"] == "markdown"
            assert "reishi-colab-t4_probe" in "".join(nb_doc["cells"][0]["source"])
            assert nb_doc["cells"][1]["cell_type"] == "code"
            assert "reishi_log_step" in "".join(nb_doc["cells"][1]["source"])
            assert nb_doc["cells"][1]["execution_count"] == 1
            cell1_stdout = "".join(nb_doc["cells"][1]["outputs"][0]["text"])
            assert "REISHI_COLAB_BRIDGE_READY" in cell1_stdout

        # Verify CPU-only session also satisfies ClusterNode CHECK (total_gpus > 0)
        cpu_info = mgr.start_session("cpu_box", bootstrap_export_cell=False, create_notebook=False)
        assert cpu_info.hardware == "CPU"
        assert cpu_info.bootstrap_ok is None
        with db.session() as sess:
            cpu_node = sess.get(ClusterNode, "colab:cpu_box")
            assert cpu_node is not None
            assert cpu_node.hardware_sku == "Colab-CPU"
            assert cpu_node.total_gpus == 1
            assert cpu_node.free_gpus == 0

        # Verify list_sessions enriches from Notebook + ClusterNode + ~/.ssh/config + usage
        listed = mgr.list_sessions()
        assert listed["cli_installed"] is True
        assert listed["authenticated"] is True
        assert listed["usage_summary"] == "42.0 compute units left"
        assert len(listed["sessions"]) == 1
        s0 = listed["sessions"][0]
        assert s0["session_name"] == "t4_probe"
        assert s0["gpu"] == "T4"
        assert s0["high_mem"] is True
        assert s0["notebook_id"] == info.notebook_id
        assert s0["colab_url"] == "https://colab.research.google.com/drive/1abcXYZ"
        assert s0["ssh_host_alias"] == "reishi-colab-t4_probe"
    finally:
        db.dispose()


def test_exec_kernel_and_ssh_fallback_auto_ingest_and_notebook_mirror(tmp_path: Path) -> None:
    cfg, db, store, ssh_cfg = _make_env(tmp_path)
    try:
        recorded_cmds: list[tuple[list[str], str | None]] = []

        def runner(
            cmd: list[str],
            *,
            input: str | None = None,
            **_kw: Any,
        ) -> subprocess.CompletedProcess[str]:
            recorded_cmds.append((list(cmd), input))
            sub = cmd[2]
            if sub == "new":
                return subprocess.CompletedProcess(cmd, 0, stdout="started\n", stderr="")
            if sub == "url":
                return subprocess.CompletedProcess(cmd, 0, stdout="https://colab.research.google.com/drive/run1\n", stderr="")
            if sub == "exec":
                # If --output-image was requested, write tiny PNG
                if "--output-image" in cmd:
                    img_idx = cmd.index("--output-image") + 1
                    Path(cmd[img_idx]).write_bytes(_TINY_PNG)
                if input and "reishi_log_step(" in input and "REISHI_COLAB_BRIDGE_READY" not in input:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=(
                            "Device: NVIDIA A100-SXM4-40GB\n"
                            "step=10 loss=2.45 val_bpb=1.18 lr=0.0003 tokens=524288 flops=1.5e14 mfu=0.42 step_ms=95.0\n"
                            "step=20 loss=2.12 val_bpb=1.05 lr=0.0003 tokens=1048576 flops=3.0e14 mfu=0.44 step_ms=92.5\n"
                        ),
                        stderr="",
                    )
                if input and "_r_sp.run(_r_cmd" in input:
                    # Fallback kernel execution returning a CUDA OOM traceback
                    return subprocess.CompletedProcess(
                        cmd,
                        1,
                        stdout="step=30 | loss=2.05 | tokens=1572864 | flops=4.5e14\n",
                        stderr=(
                            "Traceback (most recent call last):\n"
                            '  File "train.py", line 88, in <module>\n'
                            "    loss.backward()\n"
                            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB.\n"
                        ),
                    )
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="Device: A100\nREISHI_COLAB_BRIDGE_READY session=a100_run gpu=A100 run_id=auto\n", stderr=""
                )
            if sub == "ssh":
                # Direct argv ssh command (`nvidia-smi`) succeeds; training bash command hits 429/no SSH key
                if "nvidia-smi" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="NVIDIA A100 40GB\n", stderr="")
                return subprocess.CompletedProcess(
                    cmd,
                    255,
                    stdout="",
                    stderr="HTTP 429 Too Many Requests: SSH key unavailable for runtime\n",
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

        mgr = ColabCliManager(
            cfg,
            base_dir=tmp_path,
            db=db,
            artifact_store=store,
            binary="/usr/local/bin/colab",
            ssh_config_path=ssh_cfg,
            subprocess_runner=runner,
        )

        sess_info = mgr.start_session("a100_run", gpu="A100")
        assert sess_info.notebook_id is not None

        # 1. exec_kernel with env + capture_image + training telemetry ingestion
        kres = mgr.exec_kernel(
            "a100_run",
            "reishi_log_step(10, 2.45, val_bpb=1.18)\nreishi_log_step(20, 2.12, val_bpb=1.05)",
            timeout_sec=90,
            env={"REISHI_RUN_ID": "colab_run_a100"},
            capture_image=True,
            run_id="colab_run_a100",
        )
        assert kres.mode == "kernel_exec"
        assert kres.returncode == 0
        assert kres.image_png_base64 == base64.b64encode(_TINY_PNG).decode("ascii")
        assert kres.ingested_steps == 2
        assert kres.ingested_evals >= 1
        assert kres.notebook_id == sess_info.notebook_id
        assert kres.cell_index == 2  # Cells 0 (md), 1 (bootstrap), 2 (this exec)

        # Verify --env and --output-image flags were passed properly
        exec_cmd = recorded_cmds[-1][0]
        assert exec_cmd[:5] == ["/usr/local/bin/colab", "--auth=oauth2", "exec", "-s", "a100_run"]
        assert "--env" in exec_cmd and "REISHI_RUN_ID=colab_run_a100" in exec_cmd
        assert "--output-image" in exec_cmd

        # Verify Parquet step_metrics were persisted via DuckDBTelemetryReader
        reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
        try:
            q = reader.query_metrics_sql(
                "SELECT step, train_loss FROM step_metrics WHERE run_id = 'colab_run_a100' ORDER BY step"
            )
            assert [int(r[0]) for r in q.rows] == [10, 20]
        finally:
            reader.close()

        # 2. exec_ssh direct argv success (never shell interpolation)
        sres_ok = mgr.exec_ssh("a100_run", ["nvidia-smi", "--query-gpu=name"])
        assert sres_ok.mode == "ssh_exec"
        assert sres_ok.returncode == 0
        assert "NVIDIA A100" in sres_ok.stdout
        assert sres_ok.source == "# %% [ssh] nvidia-smi --query-gpu=name"
        assert sres_ok.cell_index == 3
        assert recorded_cmds[-1][0] == [
            "/usr/local/bin/colab",
            "--auth=oauth2",
            "ssh",
            "-s",
            "a100_run",
            "--",
            "nvidia-smi",
            "--query-gpu=name",
        ]

        # 3. exec_ssh transport failure -> transparent kernel_fallback + OOM incident + single notebook cell
        sres_fb = mgr.exec_ssh(
            "a100_run",
            "python train.py --batch 64 | tee train.log",
            run_id="colab_run_a100",
        )
        assert sres_fb.mode == "kernel_fallback"
        assert sres_fb.returncode == 1
        assert "OutOfMemoryError" in sres_fb.stderr
        assert sres_fb.ingested_steps == 1
        assert sres_fb.ingested_incidents >= 1
        assert sres_fb.source == "# %% [ssh] python train.py --batch 64 | tee train.log"
        assert sres_fb.cell_index == 4

        # Verify fallback code passed to kernel used JSON-serialized subprocess.run, never raw `!`
        fb_stdin = recorded_cmds[-1][1]
        assert fb_stdin is not None
        assert "_r_json.loads(" in fb_stdin
        assert "_r_sp.run(_r_cmd" in fb_stdin
        assert not fb_stdin.lstrip().startswith("!")

        # Verify OOM Incident created in DB
        with db.session() as sess:
            oom_incidents = list(
                sess.execute(
                    sa.select(Incident).where(Incident.category == "oom_memory")
                ).scalars()
            )
            assert len(oom_incidents) >= 1

            # Verify live .ipynb has all 5 cells (md, bootstrap, kernel exec + PNG, ssh ok, ssh fallback)
            nb = sess.get(Notebook, sess_info.notebook_id)
            assert nb is not None
            nb_doc = json.loads(store.get_bytes(nb.notebook_uri).decode("utf-8"))
            assert len(nb_doc["cells"]) == 5
            # Cell 2 includes image/png display_data
            assert any(o.get("output_type") == "display_data" for o in nb_doc["cells"][2]["outputs"])
            # Cell 3 is ssh_exec
            assert "".join(nb_doc["cells"][3]["source"]).startswith("# %% [ssh] nvidia-smi")
            # Cell 4 is kernel_fallback with stderr captured
            assert "".join(nb_doc["cells"][4]["source"]).startswith("# %% [ssh] python train.py")
            assert nb_doc["cells"][4]["metadata"]["reishi_mode"] == "kernel_fallback"
            assert any(
                o.get("output_type") == "stream" and o.get("name") == "stderr"
                for o in nb_doc["cells"][4]["outputs"]
            )
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# 6. sync_files, restart_kernel, stop_session
# ---------------------------------------------------------------------------


def test_sync_files_restart_kernel_and_stop_session(tmp_path: Path) -> None:
    cfg, db, store, ssh_cfg = _make_env(tmp_path)
    try:
        ssh_cfg.parent.mkdir(parents=True, exist_ok=True)
        ssh_cfg.write_text("Host keep-me\n    HostName 10.0.0.1\n", encoding="utf-8")

        seen: list[list[str]] = []

        def runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            seen.append(list(cmd))
            sub = cmd[2]
            if sub == "new":
                return subprocess.CompletedProcess(cmd, 0, stdout="started\n", stderr="")
            if sub == "url":
                return subprocess.CompletedProcess(cmd, 0, stdout="https://colab.research.google.com/drive/z\n", stderr="")
            if sub in {"upload", "download", "restart-kernel", "stop"}:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{sub} ok\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

        mgr = ColabCliManager(
            cfg,
            base_dir=tmp_path,
            db=db,
            artifact_store=store,
            binary="/usr/local/bin/colab",
            ssh_config_path=ssh_cfg,
            subprocess_runner=runner,
        )

        mgr.start_session("l4_worker", gpu="L4", bootstrap_export_cell=False)
        assert "reishi-colab-l4_worker" in ssh_cfg.read_text(encoding="utf-8")

        local_src = tmp_path / "train.py"
        local_src.write_text("print('hi')\n", encoding="utf-8")
        up = mgr.sync_files("l4_worker", "upload", local_src, "/content/train.py")
        assert up.ok is True
        assert up.direction == "upload"
        assert seen[-1] == [
            "/usr/local/bin/colab",
            "--auth=oauth2",
            "upload",
            "-s",
            "l4_worker",
            str(local_src),
            "/content/train.py",
        ]

        local_dst = tmp_path / "ckpt.pt"
        down = mgr.sync_files("l4_worker", "download", local_dst, "/content/ckpt.pt")
        assert down.ok is True
        assert down.direction == "download"
        assert seen[-1] == [
            "/usr/local/bin/colab",
            "--auth=oauth2",
            "download",
            "-s",
            "l4_worker",
            "/content/ckpt.pt",
            str(local_dst),
        ]

        rk = mgr.restart_kernel("l4_worker")
        assert rk["restarted"] is True
        assert seen[-1] == ["/usr/local/bin/colab", "--auth=oauth2", "restart-kernel", "-s", "l4_worker"]

        stopped = mgr.stop_session("l4_worker")
        assert stopped["stopped"] is True
        assert stopped["ssh_config_removed"] is True
        assert stopped["cluster_node_offline"] is True
        assert seen[-1] == ["/usr/local/bin/colab", "--auth=oauth2", "stop", "-s", "l4_worker"]

        # Verify ~/.ssh/config entry cleaned up while unrelated Host kept intact
        remaining_ssh = ssh_cfg.read_text(encoding="utf-8")
        assert "reishi-colab-l4_worker" not in remaining_ssh
        assert "Host keep-me" in remaining_ssh

        # Verify ClusterNode marked offline
        with db.session() as sess:
            node = sess.get(ClusterNode, "colab:l4_worker")
            assert node is not None
            assert node.health_status == "offline"
            assert node.free_gpus == 0

        # Error propagation when CLI returns non-zero on stop
        def failing_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="session not found")

        mgr_err = ColabCliManager(
            cfg,
            binary="/usr/local/bin/colab",
            ssh_config_path=ssh_cfg,
            subprocess_runner=failing_runner,
        )
        with pytest.raises(ColabCliError, match="session not found"):
            mgr_err.stop_session("l4_worker")
    finally:
        db.dispose()
