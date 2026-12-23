"""Tests for zero-export OAuth/CLI credential resolution, local 0600 store, CLI auth, and Tailscale admin SSO."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from reishi.api.app import create_app
from reishi.cli.main import app as cli_app
from reishi.common.auth import (
    ADMIN_TOKEN_KEY,
    RELAY_SECRET_KEY,
    LocalSecretStore,
    ensure_local_reishi_secrets,
    resolve_credential,
)
from reishi.common.config import AuthConfig, ReishiConfig
from reishi.connectors.ephemeral_worker import WorkerLeaseManager, WorkerScope
from reishi.connectors.github_connector import GitHubConnector
from reishi.connectors.hf_connector import HuggingFaceConnector

REPO_ROOT = Path(__file__).resolve().parent.parent
runner = CliRunner()


def test_local_secret_store_permissions_atomic_and_rotation(tmp_path: Path) -> None:
    store = LocalSecretStore(tmp_path / "private" / "secrets.json")
    assert store.keys() == []
    assert store.get("FOO") is None

    store.set("FOO", "bar_secret_value")
    assert store.get("FOO") == "bar_secret_value"
    assert store.keys() == ["FOO"]

    if os.name == "posix":
        mode = stat.S_IMODE(store.path.stat().st_mode)
        assert mode == 0o600

    first_val, created = store.ensure_generated(ADMIN_TOKEN_KEY)
    assert created is True
    assert len(first_val) >= 32

    second_val, created2 = store.ensure_generated(ADMIN_TOKEN_KEY)
    assert created2 is False
    assert second_val == first_val

    rotated_val, rotated = store.ensure_generated(ADMIN_TOKEN_KEY, rotate=True)
    assert rotated is True
    assert rotated_val != first_val

    assert store.delete("FOO") is True
    assert store.delete("FOO") is False
    assert store.get("FOO") is None

    with pytest.raises(ValueError):
        store.set("", "abc")
    with pytest.raises(ValueError):
        store.set("KEY", "   ")


def test_credential_resolution_priority_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("REISHI_SECRETS_FILE", raising=False)
    monkeypatch.delenv("REISHI_DISABLE_EXTERNAL_AUTH_DISCOVERY", raising=False)

    # Isolate user-global store and HF token file
    hf_token_file = tmp_path / "hf_home" / "token"
    hf_token_file.parent.mkdir(parents=True)
    hf_token_file.write_text("hf_oauth_file_secret_999\n", encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN_PATH", str(hf_token_file))

    monkeypatch.setattr(
        "reishi.common.auth.resolve_github_cli_token",
        lambda timeout_sec=5.0: "gho_cli_oauth_token_777",
    )

    isolated_store = LocalSecretStore(tmp_path / "secrets.json")

    # 1. External OAuth/CLI resolution works without env vars
    gh_cred = resolve_credential("GITHUB_TOKEN", secret_store=isolated_store)
    assert gh_cred.source == "gh_cli_oauth"
    assert gh_cred.value == "gho_cli_oauth_token_777"
    assert "gho_cli_oauth_token_777" not in repr(gh_cred)
    assert "gho_cli_oauth_token_777" not in str(gh_cred)
    assert gh_cred.to_status().configured is True

    hf_cred = resolve_credential("HF_TOKEN", secret_store=isolated_store)
    assert hf_cred.source == "hf_token_file"
    assert hf_cred.value == "hf_oauth_file_secret_999"

    # 2. Local 0600 store overrides external CLI discovery
    isolated_store.set("GITHUB_TOKEN", "stored_gh_token")
    gh_stored = resolve_credential("GITHUB_TOKEN", secret_store=isolated_store)
    assert gh_stored.source == "local_secret_store"
    assert gh_stored.value == "stored_gh_token"

    # 3. Explicit environment variable overrides everything
    monkeypatch.setenv("GITHUB_TOKEN", "env_gh_override")
    gh_env = resolve_credential("GITHUB_TOKEN", secret_store=isolated_store)
    assert gh_env.source == "env"
    assert gh_env.value == "env_gh_override"

    # 4. External discovery opt-out via config / env flag
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    empty_store = LocalSecretStore(tmp_path / "empty.json")
    cfg_disabled = ReishiConfig(auth=AuthConfig(allow_cli_oauth_discovery=False))
    assert cfg_disabled.resolve_credential("GITHUB_TOKEN", secret_store=empty_store).source == "missing"

    monkeypatch.setenv("REISHI_DISABLE_EXTERNAL_AUTH_DISCOVERY", "1")
    assert resolve_credential("HF_TOKEN", secret_store=empty_store).source == "missing"


def test_connectors_use_oauth_and_hf_token_file_without_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("REISHI_DISABLE_EXTERNAL_AUTH_DISCOVERY", raising=False)
    monkeypatch.setenv("REISHI_SECRETS_FILE", str(tmp_path / "empty_secrets.json"))

    hf_token_file = tmp_path / "hf_token"
    hf_token_file.write_text("hf_auto_token_abc", encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN_PATH", str(hf_token_file))
    monkeypatch.setattr(
        "reishi.common.auth.resolve_github_cli_token",
        lambda timeout_sec=5.0: "gho_auto_token_xyz",
    )

    seen_auth: dict[str, str] = {}

    def _gh_handler(request: httpx.Request) -> httpx.Response:
        seen_auth["github"] = request.headers.get("Authorization", "")
        return httpx.Response(200, json={"ref": "refs/heads/main", "object": {"sha": "a" * 40}})

    def _hf_handler(request: httpx.Request) -> httpx.Response:
        seen_auth["hf"] = request.headers.get("Authorization", "")
        return httpx.Response(200, json=[])

    cfg = ReishiConfig()
    with GitHubConnector.from_config(cfg, transport=httpx.MockTransport(_gh_handler)) as gh:
        assert gh.get_branch_sha("main").sha == "a" * 40
    with HuggingFaceConnector.from_config(cfg, transport=httpx.MockTransport(_hf_handler)) as hf:
        assert hf.list_org_assets() == []

    assert seen_auth["github"] == "Bearer gho_auto_token_xyz"
    assert seen_auth["hf"] == "Bearer hf_auto_token_abc"


def test_cli_init_auto_generates_secrets_and_auth_commands_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (ADMIN_TOKEN_KEY, RELAY_SECRET_KEY, "REISHI_LOCAL_LLM_KEY", "REISHI_SECRETS_FILE"):
        monkeypatch.delenv(key, raising=False)

    (tmp_path / "config").mkdir()
    shutil.copy2(REPO_ROOT / "config" / "reishi.example.toml", tmp_path / "config" / "reishi.example.toml")
    shutil.copy2(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")

    res_init = runner.invoke(cli_app, ["init", "--repo-root", str(tmp_path), "--mode", "local"])
    assert res_init.exit_code == 0, res_init.output
    secrets_file = tmp_path / "config" / ".reishi.secrets.json"
    assert secrets_file.exists()

    # `reishi auth status --json` never leaks raw secret values
    res_status = runner.invoke(
        cli_app,
        ["auth", "status", "--repo-root", str(tmp_path), "--json"],
    )
    assert res_status.exit_code == 0, res_status.output
    status_payload = json.loads(res_status.output)
    by_name = {c["name"]: c for c in status_payload["credentials"]}
    assert by_name[ADMIN_TOKEN_KEY]["configured"] is True
    assert by_name[ADMIN_TOKEN_KEY]["source"] == "local_secret_store"
    assert by_name[RELAY_SECRET_KEY]["configured"] is True
    assert by_name[RELAY_SECRET_KEY]["source"] == "local_secret_store"

    # `reishi auth admin-token` prints the generated token; status output must not contain it
    res_admin = runner.invoke(cli_app, ["auth", "admin-token", "--repo-root", str(tmp_path)])
    assert res_admin.exit_code == 0
    admin_tok = res_admin.output.strip()
    assert len(admin_tok) >= 32
    assert admin_tok not in res_status.output

    # `reishi auth worker-token --json` mints a valid HMAC lease signed by the local relay secret
    res_worker = runner.invoke(
        cli_app,
        [
            "auth",
            "worker-token",
            "--repo-root",
            str(tmp_path),
            "--worker-id",
            "colab-t4-01",
            "--kind",
            "colab_pull",
            "--json",
        ],
    )
    assert res_worker.exit_code == 0, res_worker.output
    worker_payload = json.loads(res_worker.output)
    relay_secret = LocalSecretStore(base_dir=tmp_path).get(RELAY_SECRET_KEY)
    assert relay_secret is not None
    claims = WorkerLeaseManager(relay_secret).verify_token(
        worker_payload["token"],
        required_scope=WorkerScope.POLL_JOB,
    )
    assert claims.node_id == "colab-t4-01"

    # `reishi auth set --from-stdin` & `unset`
    res_set = runner.invoke(
        cli_app,
        ["auth", "set", "REISHI_LOCAL_LLM_KEY", "--repo-root", str(tmp_path), "--from-stdin"],
        input="local-key-123\n",
    )
    assert res_set.exit_code == 0
    assert LocalSecretStore(base_dir=tmp_path).get("REISHI_LOCAL_LLM_KEY") == "local-key-123"

    res_unset = runner.invoke(
        cli_app,
        ["auth", "unset", "REISHI_LOCAL_LLM_KEY", "--repo-root", str(tmp_path)],
    )
    assert res_unset.exit_code == 0
    assert LocalSecretStore(base_dir=tmp_path).get("REISHI_LOCAL_LLM_KEY") is None


def test_api_auth_status_tailscale_admin_sso_and_worker_bootstrap_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ADMIN_TOKEN_KEY, raising=False)
    monkeypatch.delenv(RELAY_SECRET_KEY, raising=False)
    monkeypatch.delenv("REISHI_SECRETS_FILE", raising=False)

    generated = ensure_local_reishi_secrets(base_dir=tmp_path)
    admin_secret = generated[ADMIN_TOKEN_KEY][0]
    relay_secret = generated[RELAY_SECRET_KEY][0]

    cfg = ReishiConfig(
        auth=AuthConfig(
            trust_tailscale_proxy_headers=True,
            tailscale_admin_logins=["alice@osailabs.org"],
        )
    )

    # 1. With default trusted_proxy_hosts={"127.0.0.1", "::1"}, Starlette TestClient ("testclient")
    #    is NOT a trusted loopback proxy -> spoofed Tailscale-User-Login MUST be rejected with 403!
    app_strict = create_app(
        cfg,
        base_dir=tmp_path,
        enable_human_admin=True,
        admin_token=admin_secret,
        relay_secret=relay_secret,
    )
    with TestClient(app_strict) as client:
        # /api/auth/status exposes provenance only, never raw secret values
        r_status = client.get("/api/auth/status")
        assert r_status.status_code == 200
        body = r_status.json()
        assert body["human_admin_enabled"] is True
        assert body["tailscale_admin_enabled"] is True
        assert admin_secret not in r_status.text
        assert relay_secret not in r_status.text

        # Spoofed Tailscale header from untrusted host is rejected
        r_spoof = client.get(
            "/api/sealed-audit/results",
            headers={"Tailscale-User-Login": "alice@osailabs.org"},
        )
        assert r_spoof.status_code == 403

        # Valid X-Reishi-Admin-Token unlocks Sealed Audit & worker lease bootstrap
        r_ok = client.get(
            "/api/sealed-audit/results",
            headers={"X-Reishi-Admin-Token": admin_secret},
        )
        assert r_ok.status_code == 200

        r_boot_denied = client.post(
            "/api/relay/bootstrap-token",
            json={"worker_id": "colab-admin-1", "connector_kind": "colab_pull"},
        )
        assert r_boot_denied.status_code == 403

        r_boot = client.post(
            "/api/relay/bootstrap-token",
            headers={"X-Reishi-Admin-Token": admin_secret},
            json={"worker_id": "colab-admin-1", "connector_kind": "colab_pull"},
        )
        assert r_boot.status_code == 200
        lease_token = r_boot.json()["token"]
        # Minted scoped token works immediately against /api/relay/jobs/poll
        r_poll = client.post(
            "/api/relay/jobs/poll",
            headers={"Authorization": f"Bearer {lease_token}"},
            json={},
        )
        assert r_poll.status_code == 200
        assert r_poll.json()["assigned"] is False

    # 2. When served behind a trusted proxy host (e.g. tailscale serve on 127.0.0.1),
    #    allowlisted Tailscale-User-Login unlocks Sealed Audit with ZERO token header;
    #    non-allowlisted users still get 403!
    app_trusted_proxy = create_app(
        cfg,
        base_dir=tmp_path,
        enable_human_admin=True,
        admin_token=None,
        relay_secret=relay_secret,
        trusted_proxy_hosts=frozenset({"127.0.0.1", "::1", "testclient"}),
    )
    with TestClient(app_trusted_proxy) as client:
        r_no_hdr = client.get("/api/sealed-audit/results")
        assert r_no_hdr.status_code == 403

        r_wrong_user = client.get(
            "/api/sealed-audit/results",
            headers={"Tailscale-User-Login": "mallory@evil.com"},
        )
        assert r_wrong_user.status_code == 403

        r_ts_ok = client.get(
            "/api/sealed-audit/results",
            headers={"Tailscale-User-Login": "ALICE@osailabs.org"},
        )
        assert r_ts_ok.status_code == 200
        payload: dict[str, Any] = r_ts_ok.json()
        assert payload["items"] == []
