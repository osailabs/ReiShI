"""ReiShI CLI entrypoint (`init`, `doctor`, `check`, `ingest`, `serve`, `mcp`, `daemon`)."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, cast

import typer

from reishi.cli.auth_cmd import auth_app
from reishi.cli.doctor import run_doctor
from reishi.cli.ingest import run_warm_start_ingest
from reishi.common.auth import (
    ADMIN_TOKEN_KEY,
    RELAY_SECRET_KEY,
    LocalSecretStore,
    ensure_local_reishi_secrets,
)
from reishi.common.config import default_config_path, load_config
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_text, resolve_path

app = typer.Typer(
    name="reishi",
    help="ReiShI — Autonomous RSI & Pretraining Research Harness CLI",
    no_args_is_help=True,
)
app.add_typer(auth_app, name="auth")


def _load_create_app() -> Callable[..., Any]:
    mod = importlib.import_module("reishi.api.app")
    return cast(Callable[..., Any], mod.create_app)


def _load_run_mcp_server() -> Callable[..., Any]:
    mod = importlib.import_module("reishi.mcp.server")
    return cast(Callable[..., Any], mod.run_mcp_server)


def _load_daemon_cls() -> type[Any]:
    mod = importlib.import_module("reishi.orchestrator.daemon")
    return cast(type[Any], mod.ReishiDaemon)


@app.command()
def init(
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    mode: Annotated[StorageMode, typer.Option(help="Storage mode: local or remote")] = StorageMode.LOCAL,
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing config/reishi.toml")] = False,
) -> None:
    """Initialize local `config/reishi.toml` (gitignored) and local data directories."""
    root = repo_root.resolve()
    example_path = root / "config" / "reishi.example.toml"
    target_path = root / "config" / "reishi.toml"

    if not example_path.exists():
        typer.echo(f"ERROR: template not found at {example_path}", err=True)
        raise typer.Exit(code=1)

    if target_path.exists() and not force:
        typer.echo(f"Config already exists at {target_path} (use --force to overwrite).")
    else:
        raw = example_path.read_text(encoding="utf-8")
        updated = re.sub(
            r'^mode\s*=\s*"(?:local|remote)"',
            f'mode = "{mode.value}"',
            raw,
            count=1,
            flags=re.MULTILINE,
        )
        atomic_write_text(target_path, updated)
        typer.echo(f"Wrote {target_path} (mode={mode.value}).")

    cfg = load_config(target_path)
    dirs_to_create = [
        resolve_path(cfg.analytics_db.local_parquet_root, base_dir=root),
        resolve_path(cfg.artifact_store.local_root, base_dir=root),
        resolve_path(cfg.telemetry_sync.spool_dir, base_dir=root),
        resolve_path(cfg.runner.worktree_root, base_dir=root),
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Ensured {len(dirs_to_create)} local data directories exist.")

    if cfg.auth.auto_generate_local_secrets:
        store = LocalSecretStore(base_dir=root)
        generated = ensure_local_reishi_secrets(secret_store=store)
        created_keys = [k for k, (_v, was_created) in generated.items() if was_created]
        if created_keys:
            typer.echo(
                f"Auto-generated {', '.join(created_keys)} in local 0600 store ({store.path})."
            )
        else:
            typer.echo(f"Verified local 0600 secrets in {store.path}.")

    gitignore = root / ".gitignore"
    if gitignore.exists():
        gi_text = gitignore.read_text(encoding="utf-8")
        if "config/reishi.toml" in gi_text:
            typer.echo("Verified `config/reishi.toml` is gitignored.")
        else:
            typer.echo("WARNING: `config/reishi.toml` is not listed in .gitignore!", err=True)
        if "config/.reishi.secrets.json" not in gi_text and "config/*.secrets.json" not in gi_text:
            typer.echo(
                "WARNING: `config/.reishi.secrets.json` is not listed in .gitignore!", err=True
            )
    else:
        typer.echo("WARNING: `.gitignore` not found!", err=True)


@app.command()
def doctor(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Inspect OS, toolchain, config, disk headroom, accelerators, and repo health."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    report = run_doctor(cfg_path, repo_root=root)

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(f"ReiShI Doctor — {report.os} ({report.arch}), Python {report.python_version}")
        typer.echo(f"Config: {report.config_path}")
        for chk in report.checks:
            tag = chk.status.upper().ljust(4)
            typer.echo(f"  [{tag}] {chk.name}: {chk.detail}")

    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def check(
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
) -> None:
    """Run the full cross-OS verification suite (layering, ruff, mypy, pytest)."""
    root = repo_root.resolve()
    commands: list[tuple[str, list[str]]] = [
        ("layering", [sys.executable, str(root / "tools" / "check_layering.py")]),
        ("ruff", [sys.executable, "-m", "ruff", "check", "."]),
        ("mypy", [sys.executable, "-m", "mypy", "packages", "tools"]),
        ("pytest", [sys.executable, "-m", "pytest"]),
    ]
    for label, cmd in commands:
        typer.echo(f"==> Running {label}...")
        proc = subprocess.run(cmd, cwd=root, check=False)
        if proc.returncode != 0:
            typer.echo(f"FAILED: {label} (exit {proc.returncode})", err=True)
            raise typer.Exit(code=proc.returncode)
    typer.echo("All ReiShI checks passed.")


@app.command()
def ingest(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    recipe_path: Annotated[
        Path | None, typer.Option(help="Override path to model1-recipe checkout")
    ] = None,
    skip_hf: Annotated[bool, typer.Option("--skip-hf", help="Skip Hugging Face Hub backfill")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Run idempotent warm-start backfill from `model1-recipe` and Hugging Face Hub."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    report = run_warm_start_ingest(
        cfg,
        recipe_path=recipe_path,
        include_hf=not skip_hf,
        base_dir=root,
    )

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo("ReiShI Warm-Start Ingest Summary")
        typer.echo(f"  Recipe path: {report.recipe_path} (git={report.recipe_git_sha or 'none'})")
        typer.echo(
            f"  Experiments: {report.experiments_created} created, {report.experiments_existing} existing"
        )
        typer.echo(f"  Eval suites upserted: {report.eval_suites_upserted}")
        typer.echo(f"  External models upserted: {report.external_models_upserted}")
        typer.echo(f"  HF assets upserted: {report.hf_assets_upserted}")
        typer.echo(f"  Dataset snapshots upserted: {report.dataset_snapshots_upserted}")
        typer.echo(f"  Parquet eval rows written: {report.parquet_eval_rows_written}")
        for warning in report.warnings:
            typer.echo(f"  [WARN] {warning}")


@app.command()
def serve(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    host: Annotated[str, typer.Option(help="Bind host address")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind TCP port")] = 8080,
    admin: Annotated[bool, typer.Option("--admin", help="Enable human admin endpoints")] = False,
    admin_token_env: Annotated[
        str, typer.Option(help="Environment variable holding the admin bearer token")
    ] = "REISHI_ADMIN_TOKEN",
) -> None:
    """Start the ReiShI FastAPI + Dashboard HTTP server."""
    import uvicorn

    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    admin_token: str | None = None
    if admin:
        admin_cred = cfg.resolve_credential(admin_token_env, base_dir=root)
        if admin_cred.value is not None:
            admin_token = admin_cred.value
            typer.echo(f"Sealed Audit admin auth: enabled via {admin_cred.source}.")
        elif cfg.auth.auto_generate_local_secrets:
            admin_token, _ = LocalSecretStore(base_dir=root).ensure_generated(
                admin_token_env or ADMIN_TOKEN_KEY
            )
            typer.echo(
                "Sealed Audit admin auth: auto-generated local 0600 token "
                "(run `reishi auth admin-token` to view)."
            )
        elif cfg.auth.trust_tailscale_proxy_headers and cfg.auth.tailscale_admin_logins:
            typer.echo("Sealed Audit admin auth: enabled via Tailscale identity proxy headers.")

    relay_cred = cfg.resolve_credential(RELAY_SECRET_KEY, base_dir=root)
    relay_secret = relay_cred.value
    if relay_secret is None and cfg.auth.auto_generate_local_secrets:
        relay_secret, _ = LocalSecretStore(base_dir=root).ensure_generated(RELAY_SECRET_KEY)

    dist_dir = root / "web" / "dist"
    static_dir = dist_dir if dist_dir.is_dir() else None

    create_app = _load_create_app()
    api_app = create_app(
        cfg,
        base_dir=root,
        enable_human_admin=admin,
        admin_token=admin_token,
        relay_secret=relay_secret,
        static_dist_dir=static_dir,
    )
    uvicorn.run(api_app, host=host, port=port)


@app.command()
def mcp(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    transport: Annotated[
        str | None, typer.Option(help="MCP transport: stdio or streamable-http")
    ] = None,
    host: Annotated[str | None, typer.Option(help="Bind host for streamable-http")] = None,
    port: Annotated[int | None, typer.Option(help="Bind port for streamable-http")] = None,
) -> None:
    """Start the ReiShI MCP operator server."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    resolved_transport = transport if transport is not None else cfg.mcp.transport
    if resolved_transport not in {"stdio", "streamable-http"}:
        raise typer.BadParameter(
            f"Unsupported transport '{resolved_transport}'. Expected 'stdio' or 'streamable-http'."
        )
    resolved_host = host if host is not None else cfg.mcp.bind_host
    resolved_port = port if port is not None else cfg.mcp.bind_port

    run_mcp_server = _load_run_mcp_server()
    run_mcp_server(
        cfg,
        transport=resolved_transport,
        host=resolved_host,
        port=resolved_port,
        base_dir=root,
    )


@app.command()
def daemon(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    once: Annotated[bool, typer.Option("--once", help="Run a single orchestrator tick and exit")] = False,
    interval: Annotated[float, typer.Option(help="Polling interval in seconds")] = 15.0,
) -> None:
    """Run the ReiShI autonomous orchestrator daemon loop."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    daemon_cls = _load_daemon_cls()
    daemon_instance = daemon_cls(cfg, base_dir=root)
    if once:
        daemon_instance.run_once()
    else:
        daemon_instance.run_forever(interval_sec=interval)


if __name__ == "__main__":
    app()
