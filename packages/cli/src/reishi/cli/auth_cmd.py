"""Zero-export authentication CLI (`reishi auth status|login|init-secrets|set|unset|admin-token|worker-token`)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from reishi.common.auth import (
    ADMIN_TOKEN_KEY,
    RELAY_SECRET_KEY,
    LocalSecretStore,
    default_user_secrets_path,
    detect_tailscale_identity,
    ensure_local_reishi_secrets,
)
from reishi.common.config import ReishiConfig, default_config_path, load_config
from reishi.common.enums import ConnectorKind, StorageMode
from reishi.connectors.ephemeral_worker import WorkerLeaseManager, WorkerScope

auth_app = typer.Typer(
    name="auth",
    help="Manage OAuth/CLI credentials (`gh`, `hf`) and auto-generated local 0600 secrets.",
    no_args_is_help=True,
)

_DEFAULT_WORKER_SCOPES: tuple[WorkerScope, ...] = (
    WorkerScope.POLL_JOB,
    WorkerScope.FETCH_PATCH,
    WorkerScope.UPLOAD_TELEMETRY,
    WorkerScope.UPLOAD_CHECKPOINT,
    WorkerScope.HEARTBEAT,
)


def _target_store(repo_root: Path, use_global: bool) -> LocalSecretStore:
    if use_global:
        return LocalSecretStore(default_user_secrets_path())
    return LocalSecretStore(base_dir=repo_root.resolve())


def _collect_credential_names(cfg: ReishiConfig) -> list[str]:
    names: list[str] = [
        cfg.github.token_env,
        cfg.huggingface.token_env,
        ADMIN_TOKEN_KEY,
        RELAY_SECRET_KEY,
    ]
    for provider in cfg.model_providers.providers().values():
        if provider.api_key_env:
            names.append(provider.api_key_env)
    if cfg.profile.mode == StorageMode.REMOTE:
        names.extend(
            [
                cfg.metadata_db.orchestrator_url_env,
                cfg.metadata_db.mcp_operator_url_env,
                cfg.metadata_db.mcp_readonly_url_env,
                cfg.metadata_db.human_admin_url_env,
                cfg.analytics_db.s3_access_key_env,
                cfg.analytics_db.s3_secret_key_env,
            ]
        )
    deduped: list[str] = []
    seen: set[str] = set()
    for name in names:
        cleaned = name.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    return deduped


@auth_app.command("status")
def auth_status(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Show which credentials are configured and how they are resolved (never prints secrets)."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    statuses = [
        cfg.inspect_secret(name, base_dir=root)
        for name in _collect_credential_names(cfg)
    ]
    ts_identity = detect_tailscale_identity()

    payload = {
        "config_path": str(cfg_path),
        "secrets_store_path": str(LocalSecretStore(base_dir=root).path),
        "credentials": [s.model_dump(mode="json") for s in statuses],
        "tailscale": ts_identity.model_dump(mode="json") if ts_identity is not None else None,
        "tailscale_admin_enabled": bool(
            cfg.auth.trust_tailscale_proxy_headers and cfg.auth.tailscale_admin_logins
        ),
    }
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo("ReiShI Auth & Credential Discovery")
    typer.echo(f"  Local 0600 store: {payload['secrets_store_path']}")
    for status_item in statuses:
        tag = "OK  " if status_item.configured else "MISS"
        typer.echo(
            f"  [{tag}] {status_item.name:<28} source={status_item.source:<18} ({status_item.detail})"
        )
    if ts_identity is not None:
        typer.echo(
            f"  [TS  ] tailscale_state={ts_identity.backend_state or 'unknown'} "
            f"login={ts_identity.login_name or 'none'} dns={ts_identity.dns_name or 'none'}"
        )


@auth_app.command("login")
def auth_login(
    provider: Annotated[
        Literal["github", "hf"],
        typer.Argument(help="OAuth/CLI provider to authenticate: github or hf"),
    ],
) -> None:
    """Launch interactive OAuth/browser login via `gh` (GitHub) or `hf` (Hugging Face)."""
    if provider == "github":
        gh_exe = shutil.which("gh")
        if not gh_exe:
            typer.echo(
                "ERROR: GitHub CLI (`gh`) not found on PATH. Install from https://cli.github.com/ "
                "and re-run `reishi auth login github`.",
                err=True,
            )
            raise typer.Exit(code=1)
        proc = subprocess.run(
            [gh_exe, "auth", "login", "--web", "--git-protocol", "https"],
            check=False,
        )
        if proc.returncode != 0:
            raise typer.Exit(code=proc.returncode)
        typer.echo("GitHub OAuth login complete. ReiShI will now auto-resolve GITHUB_TOKEN via `gh`.")
        return

    hf_exe = shutil.which("hf")
    if hf_exe:
        cmd = [hf_exe, "auth", "login"]
    else:
        legacy_exe = shutil.which("huggingface-cli")
        if not legacy_exe:
            typer.echo(
                "ERROR: Hugging Face CLI (`hf` / `huggingface-cli`) not found on PATH. "
                "Install `huggingface_hub[cli]` and re-run `reishi auth login hf`.",
                err=True,
            )
            raise typer.Exit(code=1)
        cmd = [legacy_exe, "login"]

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)
    typer.echo("Hugging Face CLI login complete. ReiShI will auto-resolve HF_TOKEN from the HF token file.")


@auth_app.command("init-secrets")
def auth_init_secrets(
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    rotate: Annotated[
        bool,
        typer.Option("--rotate", help="Rotate existing REISHI_ADMIN_TOKEN and REISHI_RELAY_SECRET"),
    ] = False,
    global_store: Annotated[
        bool,
        typer.Option("--global", help="Store in user config dir (~/.config/reishi/secrets.json)"),
    ] = False,
) -> None:
    """Auto-generate local 0600 `REISHI_ADMIN_TOKEN` and `REISHI_RELAY_SECRET`."""
    store = _target_store(repo_root, global_store)
    results = ensure_local_reishi_secrets(secret_store=store, rotate=rotate)
    typer.echo(f"Local 0600 secret store: {store.path}")
    for key, (_val, changed) in results.items():
        action = "rotated" if (changed and rotate) else ("created" if changed else "unchanged")
        typer.echo(f"  {key}: {action}")


@auth_app.command("set")
def auth_set(
    key: Annotated[str, typer.Argument(help="Secret key name (e.g. REISHI_LOCAL_LLM_KEY)")],
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    global_store: Annotated[
        bool,
        typer.Option("--global", help="Store in user config dir (~/.config/reishi/secrets.json)"),
    ] = False,
    from_stdin: Annotated[
        bool,
        typer.Option("--from-stdin", help="Read secret value from stdin instead of interactive prompt"),
    ] = False,
) -> None:
    """Save a secret into ReiShI's local `0600` store (never passes secrets via CLI args)."""
    if from_stdin:
        value = sys.stdin.read().strip()
    else:
        value = str(typer.prompt(f"Enter value for {key}", hide_input=True)).strip()
    if not value:
        typer.echo("ERROR: secret value must not be empty.", err=True)
        raise typer.Exit(code=1)
    store = _target_store(repo_root, global_store)
    store.set(key, value)
    typer.echo(f"Saved {key} to {store.path} (mode 0600).")


@auth_app.command("unset")
def auth_unset(
    key: Annotated[str, typer.Argument(help="Secret key name to delete")],
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    global_store: Annotated[
        bool,
        typer.Option("--global", help="Delete from user config dir (~/.config/reishi/secrets.json)"),
    ] = False,
) -> None:
    """Delete a secret key from ReiShI's local `0600` store."""
    store = _target_store(repo_root, global_store)
    removed = store.delete(key)
    if removed:
        typer.echo(f"Removed {key} from {store.path}.")
    else:
        typer.echo(f"{key} was not present in {store.path}.")


@auth_app.command("admin-token")
def auth_admin_token(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
) -> None:
    """Print the active `REISHI_ADMIN_TOKEN` (auto-generating if absent and enabled)."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    token = cfg.resolve_secret(ADMIN_TOKEN_KEY, base_dir=root)
    if token is None:
        if cfg.auth.auto_generate_local_secrets:
            token, _ = LocalSecretStore(base_dir=root).ensure_generated(ADMIN_TOKEN_KEY)
        else:
            typer.echo(
                "ERROR: REISHI_ADMIN_TOKEN is not configured and auto_generate_local_secrets=false.",
                err=True,
            )
            raise typer.Exit(code=1)
    typer.echo(token)


@auth_app.command("worker-token")
def auth_worker_token(
    worker_id: Annotated[str, typer.Option(help="Worker node identifier")] = "colab-worker-1",
    kind: Annotated[
        ConnectorKind,
        typer.Option(help="Worker connector kind (colab_pull, kaggle_pull, bare_metal)"),
    ] = ConnectorKind.COLAB_PULL,
    ttl_sec: Annotated[int | None, typer.Option(help="Lease TTL in seconds")] = None,
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON token payload")] = False,
) -> None:
    """Mint a short-lived, scoped HMAC worker lease token without exposing REISHI_RELAY_SECRET."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    relay_secret = cfg.resolve_secret(RELAY_SECRET_KEY, base_dir=root)
    if relay_secret is None:
        if cfg.auth.auto_generate_local_secrets:
            relay_secret, _ = LocalSecretStore(base_dir=root).ensure_generated(RELAY_SECRET_KEY)
        else:
            typer.echo(
                "ERROR: REISHI_RELAY_SECRET is not configured and auto_generate_local_secrets=false.",
                err=True,
            )
            raise typer.Exit(code=1)

    relay_cfg = cfg.connectors.ephemeral_relay
    mgr = WorkerLeaseManager(
        signing_secret=relay_secret,
        default_ttl_sec=relay_cfg.worker_token_ttl_sec,
        preempt_handoff_margin_sec=relay_cfg.preempt_handoff_margin_sec,
    )
    token, claims = mgr.issue_token(
        node_id=worker_id,
        connector_kind=kind,
        scopes=_DEFAULT_WORKER_SCOPES,
        ttl_sec=ttl_sec,
    )
    if json_output:
        typer.echo(
            json.dumps(
                {
                    "worker_id": claims.node_id,
                    "connector_kind": claims.connector_kind.value,
                    "token": token,
                    "expires_at": claims.expires_at.isoformat(),
                    "scopes": [s.value for s in claims.scopes],
                },
                indent=2,
            )
        )
    else:
        typer.echo(token)
