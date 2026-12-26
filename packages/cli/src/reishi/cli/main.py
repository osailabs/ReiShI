"""ReiShI CLI entrypoint (`init`, `up`, `wrap`, `setup-mcp`, `sweep`, `autopilot`, `daemon`, `serve`, `mcp`, `ingest`, `doctor`, `check`, `audit`, `auto-ingest`, `export-dataset`, `auth`)."""

from __future__ import annotations

import importlib
import json
import math
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, cast

import typer

from reishi.cli.auth_cmd import auth_app
from reishi.cli.doctor import run_doctor
from reishi.cli.ingest import run_warm_start_ingest
from reishi.cli.setup_mcp import McpClientTarget, setup_mcp_client
from reishi.cli.wrap import WrapRunOptions, run_wrapped_command
from reishi.common.auth import (
    ADMIN_TOKEN_KEY,
    RELAY_SECRET_KEY,
    LocalSecretStore,
    ensure_local_reishi_secrets,
)
from reishi.common.config import ReishiConfig, default_config_path, load_config
from reishi.common.enums import ExperimentAxis, RunTier, StorageMode
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.connectors.auto_ingest import UniversalAutoIngester
from reishi.corpus.dataset_export import DatasetExportOptions, ExportFormat, RsiDatasetExporter
from reishi.orchestrator.integrity import IntegrityAuditor
from reishi.orchestrator.sweep_runner import SweepCoordinator
from reishi.orchestrator.sweeps import SearchDimension
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.telemetry_query import DuckDBTelemetryReader

_VALID_MCP_CLIENTS: tuple[McpClientTarget, ...] = (
    "claude-code",
    "claude-desktop",
    "cursor",
    "codex",
    "generic",
)
_VALID_SWEEP_STATUSES: frozenset[str] = frozenset({"active", "completed", "cancelled"})

app = typer.Typer(
    name="reishi",
    help="ReiShI — Autonomous RSI & Pretraining Research Harness CLI",
    no_args_is_help=True,
)
sweep_app = typer.Typer(
    name="sweep",
    help="Plan, inspect, and advance ASHA/BO hyperparameter sweeps",
    no_args_is_help=True,
)
app.add_typer(auth_app, name="auth")
app.add_typer(sweep_app, name="sweep")


def _load_create_app() -> Callable[..., Any]:
    mod = importlib.import_module("reishi.api.app")
    return cast(Callable[..., Any], mod.create_app)


def _load_run_mcp_server() -> Callable[..., Any]:
    mod = importlib.import_module("reishi.mcp.server")
    return cast(Callable[..., Any], mod.run_mcp_server)


def _load_daemon_cls() -> type[Any]:
    mod = importlib.import_module("reishi.orchestrator.daemon")
    return cast(type[Any], mod.ReishiDaemon)


def _ensure_local_dirs(cfg: ReishiConfig, root: Path) -> list[Path]:
    dirs_to_create = [
        resolve_path(cfg.analytics_db.local_parquet_root, base_dir=root),
        resolve_path(cfg.artifact_store.local_root, base_dir=root),
        resolve_path(cfg.telemetry_sync.spool_dir, base_dir=root),
        resolve_path(cfg.runner.worktree_root, base_dir=root),
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
    return dirs_to_create


def _ensure_local_schema(cfg: ReishiConfig, root: Path) -> None:
    if cfg.profile.mode != StorageMode.LOCAL:
        return
    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
        db.create_schema()


def _resolve_server_credentials(
    cfg: ReishiConfig,
    root: Path,
    *,
    admin: bool,
    admin_token_env: str = ADMIN_TOKEN_KEY,
) -> tuple[str | None, str | None, str]:
    admin_token: str | None = None
    admin_desc = "disabled"
    if admin:
        admin_cred = cfg.resolve_credential(admin_token_env, base_dir=root)
        if admin_cred.value is not None:
            admin_token = admin_cred.value
            admin_desc = f"enabled via {admin_cred.source}"
        elif cfg.auth.auto_generate_local_secrets:
            admin_token, _ = LocalSecretStore(base_dir=root).ensure_generated(
                admin_token_env or ADMIN_TOKEN_KEY
            )
            admin_desc = (
                "auto-generated local 0600 token "
                "(run `reishi auth admin-token` to view)"
            )
        elif cfg.auth.trust_tailscale_proxy_headers and cfg.auth.tailscale_admin_logins:
            admin_desc = "enabled via Tailscale identity proxy headers"
        else:
            admin_desc = "enabled (no admin token configured)"

    relay_cred = cfg.resolve_credential(RELAY_SECRET_KEY, base_dir=root)
    relay_secret = relay_cred.value
    if relay_secret is None and cfg.auth.auto_generate_local_secrets:
        relay_secret, _ = LocalSecretStore(base_dir=root).ensure_generated(RELAY_SECRET_KEY)

    return admin_token, relay_secret, admin_desc


def _echo_daemon_tick_summary(report: Any) -> None:
    if report is None:
        return
    typer.echo(
        f"ReiShI Daemon Tick @ {report.tick_at.isoformat()} | "
        f"reaped={len(report.reaped_runs)} pruned={len(report.pruned_runs)} "
        f"dispatched={len(report.dispatched_runs)} sweeps={len(report.sweeps_advanced)} "
        f"promoted={len(report.promoted_runs)} approvals={len(report.promotion_requests_created)} "
        f"ingested_files={report.auto_ingested_files} lit={report.literature_items_ingested} "
        f"alerts={len(report.watchdog_alerts)} errors={len(report.errors)}"
    )
    if report.autopilot_cycle is not None:
        action = report.autopilot_cycle.get("action_taken", "unknown")
        exp_id = report.autopilot_cycle.get("experiment_id")
        suffix = f" (experiment={exp_id})" if exp_id else ""
        typer.echo(f"  Autopilot: {action}{suffix}")
    for err in report.errors:
        typer.echo(f"  [ERROR] {err}", err=True)


def parse_search_dimension(spec: str) -> SearchDimension:
    """Parse a CLI `--dim` specification `'name:low:high[:log]'` into a `SearchDimension`."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) not in (3, 4):
        raise ValueError(
            f"Invalid --dim '{spec}'. Expected 'name:low:high' or 'name:low:high:log'."
        )
    name = parts[0]
    if not name:
        raise ValueError(f"Dimension name must not be empty in --dim '{spec}'.")
    try:
        low = float(parts[1])
        high = float(parts[2])
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric bounds in --dim '{spec}': low={parts[1]!r}, high={parts[2]!r}."
        ) from exc

    log_scale = False
    if len(parts) == 4:
        flag = parts[3].lower()
        if flag in {"log", "log10", "true", "1"}:
            log_scale = True
        elif flag in {"linear", "lin", "false", "0", ""}:
            log_scale = False
        else:
            raise ValueError(
                f"Invalid scale '{parts[3]}' in --dim '{spec}'. Expected 'log' or 'linear'."
            )
    return SearchDimension(name=name, low=low, high=high, log_scale=log_scale)


def parse_sweep_observation(spec: str) -> tuple[str, float, float]:
    """Parse a CLI `--observe` specification `'arm_id:resource:loss'`."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 3:
        raise ValueError(f"Invalid --observe '{spec}'. Expected 'arm_id:resource:loss'.")
    arm_id = parts[0]
    if not arm_id:
        raise ValueError(f"arm_id must not be empty in --observe '{spec}'.")
    try:
        resource = float(parts[1])
        loss = float(parts[2])
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric values in --observe '{spec}': "
            f"resource={parts[1]!r}, loss={parts[2]!r}."
        ) from exc
    if not math.isfinite(resource) or resource < 0.0:
        raise ValueError(f"Observation resource must be finite and >= 0 in --observe '{spec}'.")
    if not math.isfinite(loss):
        raise ValueError(f"Observation loss must be finite in --observe '{spec}'.")
    return arm_id, resource, loss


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
    dirs_to_create = _ensure_local_dirs(cfg, root)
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
    auto_loop: Annotated[
        bool,
        typer.Option("--auto-loop", help="Start background closed-loop recursion scheduler automatically"),
    ] = False,
    auto_loop_interval: Annotated[
        float | None,
        typer.Option("--auto-loop-interval", min=5.0, help="Seconds between background recursion cycles"),
    ] = None,
) -> None:
    """Start the ReiShI FastAPI + Dashboard HTTP server."""
    import uvicorn

    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    admin_token, relay_secret, admin_desc = _resolve_server_credentials(
        cfg,
        root,
        admin=admin,
        admin_token_env=admin_token_env,
    )
    if admin and admin_desc != "disabled":
        typer.echo(f"Sealed Audit admin auth: {admin_desc}.")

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
    if auto_loop:
        scheduler = getattr(api_app.state, "recursion_scheduler", None)
        if scheduler is not None:
            interval = auto_loop_interval or cfg.rsi.auto_recursion_interval_sec
            scheduler.configure(enabled=True, interval_sec=interval)
            typer.echo(f"Background recursion loop enabled (interval={interval:.0f}s).")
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
    autopilot: Annotated[
        bool,
        typer.Option("--autopilot", help="Enable autonomous multi-agent research cycle each tick"),
    ] = False,
    dispatch: Annotated[
        bool,
        typer.Option("--dispatch", help="Automatically route/dispatch queued runs each tick"),
    ] = False,
    auto_promote: Annotated[
        bool,
        typer.Option("--auto-promote", help="Automatically audit and promote winning runs to frontier"),
    ] = False,
    advance_sweeps: Annotated[
        bool,
        typer.Option("--advance-sweeps", help="Automatically advance active ASHA/BO sweeps each tick"),
    ] = False,
    literature_sync: Annotated[
        bool,
        typer.Option("--literature-sync", help="Enable external literature feed sync each tick"),
    ] = False,
    recursion: Annotated[
        bool,
        typer.Option("--recursion", help="Run closed-loop recursion cycle (Skeptic closure, memory distillation, ranker evolution) each tick"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable DaemonTickReport JSON when --once is set"),
    ] = False,
) -> None:
    """Run the ReiShI autonomous orchestrator daemon loop."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    _ensure_local_schema(cfg, root)

    daemon_cls = _load_daemon_cls()
    daemon_instance = daemon_cls(
        cfg,
        base_dir=root,
        enable_autopilot=autopilot,
        auto_dispatch_queued_runs=dispatch,
        auto_promote_winners=auto_promote,
        auto_advance_sweeps=advance_sweeps,
        enable_literature_sync=literature_sync,
        enable_recursion=recursion,
    )
    if once:
        report = daemon_instance.run_once()
        if report is not None:
            if json_output:
                typer.echo(report.model_dump_json(indent=2))
            else:
                _echo_daemon_tick_summary(report)
    else:
        try:
            daemon_instance.run_forever(interval_sec=interval)
        except KeyboardInterrupt:
            daemon_instance.stop()


@app.command()
def autopilot(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    once: Annotated[bool, typer.Option("--once", help="Run a single autonomous autopilot tick and exit")] = False,
    interval: Annotated[float, typer.Option(help="Polling interval in seconds")] = 15.0,
    auto_promote: Annotated[
        bool,
        typer.Option(
            "--auto-promote/--no-auto-promote",
            help="Automatically audit and promote winning runs to frontier",
        ),
    ] = True,
    literature_sync: Annotated[
        bool,
        typer.Option(
            "--literature-sync/--no-literature-sync",
            help="Enable external literature feed sync each tick",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable DaemonTickReport JSON when --once is set"),
    ] = False,
) -> None:
    """Run the full autonomous ReiShI research daemon (autopilot + dispatch + sweeps + promotion)."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    _ensure_local_schema(cfg, root)

    daemon_cls = _load_daemon_cls()
    daemon_instance = daemon_cls(
        cfg,
        base_dir=root,
        enable_autopilot=True,
        auto_dispatch_queued_runs=True,
        auto_advance_sweeps=True,
        auto_promote_winners=auto_promote,
        enable_literature_sync=literature_sync,
        enable_recursion=True,
    )
    if once:
        report = daemon_instance.run_once()
        if report is not None:
            if json_output:
                typer.echo(report.model_dump_json(indent=2))
            else:
                _echo_daemon_tick_summary(report)
    else:
        try:
            daemon_instance.run_forever(interval_sec=interval)
        except KeyboardInterrupt:
            daemon_instance.stop()


@app.command()
def recurse(
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview recursive feedback actions without persisting")] = False,
    stage_only: Annotated[
        bool,
        typer.Option(
            "--stage-only",
            help="Stage verified Zone-B harness edits for human review instead of auto-promoting via quorum",
        ),
    ] = False,
    skip_if_unchanged: Annotated[
        bool,
        typer.Option(
            "--skip-if-unchanged",
            help="Deterministically short-circuit if the input snapshot matches the previous output snapshot",
        ),
    ] = False,
    verify_determinism: Annotated[
        bool,
        typer.Option(
            "--verify-determinism",
            help="Run non-mutating 2-pass determinism, harness digest & hash-chain ledger verification instead of mutating",
        ),
    ] = False,
    k_folds: Annotated[
        int,
        typer.Option("--k-folds", min=2, max=10, help="K-fold cross-validation folds for OOS ranker audit"),
    ] = 5,
    sync_literature: Annotated[bool, typer.Option("--sync-literature", help="Include adaptive arXiv literature sync")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON output")] = False,
) -> None:
    """Run one deterministic, 8-point quorum-guarded closed-loop RSI recursion cycle (or verify determinism)."""
    from reishi.orchestrator.recursion import RecursionCycleOptions, RecursiveFeedbackEngine

    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)
    _ensure_local_schema(cfg, root)

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
        reader = DuckDBTelemetryReader.from_config(cfg, base_dir=root)
        try:
            engine = RecursiveFeedbackEngine(cfg, db, telemetry_reader=reader, base_dir=root)
            if verify_determinism:
                audit = engine.verify_determinism()
                if json_output:
                    typer.echo(audit.model_dump_json(indent=2))
                else:
                    typer.echo(f"ReiShI Determinism & Ledger Audit: {audit.summary}")
                    typer.echo(f"  Snapshot SHA-256: {audit.snapshot_digest[:16]}")
                    for chk in audit.checks:
                        tag_s = "PASS" if chk.passed else "FAIL"
                        typer.echo(f"  [{tag_s}] {chk.scope}:{chk.check_id}: {chk.summary}")
                if not audit.all_passed:
                    raise typer.Exit(code=2)
                return
            rec = engine.run_cycle(
                RecursionCycleOptions(
                    trigger="cli",
                    dry_run=dry_run,
                    promotion_mode="stage_only" if stage_only else None,
                    skip_if_unchanged=skip_if_unchanged,
                    k_folds=k_folds,
                    sync_literature=sync_literature,
                )
            )
        finally:
            reader.close()

    if json_output:
        typer.echo(rec.model_dump_json(indent=2))
    else:
        tag = "[DRY-RUN] " if rec.dry_run else ""
        typer.echo(
            f"{tag}ReiShI Recursion Cycle {rec.cycle_id} [{rec.promotion_mode}] | "
            f"snap={rec.input_snapshot_digest[:12]} | "
            f"harness {rec.harness_version_before} -> {rec.harness_version_after}"
        )
        for st in rec.stages:
            typer.echo(f"  [{st.status.upper():7s}] {st.stage}: {st.summary}")
        if rec.checks_and_balances:
            passed = sum(1 for c in rec.checks_and_balances if c.passed)
            typer.echo(
                f"  Checks & Balances Quorum: {passed}/{len(rec.checks_and_balances)} passed"
            )
            for chk in rec.checks_and_balances:
                if not chk.passed:
                    typer.echo(f"    [BLOCKED] {chk.scope}:{chk.check_id}: {chk.summary}")
        for err in rec.errors:
            typer.echo(f"  [ERROR] {err}", err=True)


@app.command(context_settings={"allow_interspersed_args": False})
def wrap(
    command: Annotated[
        list[str],
        typer.Argument(help="Training command to wrap (pass after --)"),
    ],
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    title: Annotated[str | None, typer.Option("--title", help="Experiment title")] = None,
    hypothesis: Annotated[
        str,
        typer.Option("--hypothesis", help="Experiment hypothesis"),
    ] = "Wrapped training command via reishi wrap.",
    axis: Annotated[
        ExperimentAxis,
        typer.Option("--axis", help="Experiment axis"),
    ] = ExperimentAxis.ARCHITECTURE,
    experiment: Annotated[
        str | None,
        typer.Option("--experiment", help="Existing experiment short_code to attach run to"),
    ] = None,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Explicit run_id override")] = None,
    tier: Annotated[RunTier, typer.Option("--tier", help="Run tier")] = RunTier.T1_PROXY,
    eval_suite: Annotated[
        str | None,
        typer.Option("--eval-suite", help="Override eval_suite_id for extracted BPB"),
    ] = None,
    hardware_sku: Annotated[
        str | None,
        typer.Option("--hardware-sku", help="Hardware SKU override"),
    ] = None,
    n_active_params: Annotated[
        int,
        typer.Option("--n-active-params", min=1, help="Active parameter count"),
    ] = 1,
    n_total_params: Annotated[
        int | None,
        typer.Option("--n-total-params", min=1, help="Total parameter count (defaults to active params)"),
    ] = None,
    target_tokens: Annotated[
        int,
        typer.Option("--target-tokens", min=1, help="Target training tokens"),
    ] = 1,
    cwd: Annotated[
        Path | None,
        typer.Option("--cwd", help="Working directory for the wrapped command"),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", help="Suppress live subprocess stdout/stderr echo"),
    ] = False,
    no_gpu_probe: Annotated[
        bool,
        typer.Option("--no-gpu-probe", help="Disable live ResourceProfiler host/GPU probing"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON receipt"),
    ] = False,
) -> None:
    """Wrap any training command with zero code changes (heartbeat, steering, telemetry, incidents)."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    resolved_total_params = n_total_params if n_total_params is not None else n_active_params
    opts = WrapRunOptions(
        title=title,
        hypothesis=hypothesis,
        axis=axis,
        experiment_short_code=experiment,
        run_id=run_id,
        tier=tier,
        eval_suite_id=eval_suite,
        hardware_sku=hardware_sku,
        n_active_params=n_active_params,
        n_total_params=max(n_active_params, resolved_total_params),
        target_tokens=target_tokens,
        cwd=cwd,
        echo_output=not (quiet or json_output),
        probe_gpu=not no_gpu_probe,
    )

    try:
        report = run_wrapped_command(cfg, command, options=opts, base_dir=root)
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo("ReiShI Wrap Summary")
        typer.echo(
            f"  Run: {report.run_id} (experiment={report.experiment_short_code}, "
            f"status={report.status}, exit={report.exit_code}, class={report.exit_classification})"
        )
        typer.echo(
            f"  Wallclock: {report.wallclock_sec:.2f}s | Pruned by steering: {report.pruned_by_steering}"
        )
        typer.echo(
            f"  Telemetry: steps={report.step_metrics_written}, evals={report.eval_results_written}, "
            f"profiles={report.resource_profiles_written}, anomalies={report.loss_anomalies_written}, "
            f"incidents={report.incidents_created_or_linked}"
        )
        if report.log_artifact_key is not None:
            typer.echo(f"  Log artifact: {report.log_artifact_key}")
        for warning in report.warnings:
            typer.echo(f"  [WARN] {warning}")

    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


@app.command("setup-mcp")
def setup_mcp(
    client: Annotated[
        str,
        typer.Option(
            "--client",
            help="Target MCP client: claude-code, claude-desktop, cursor, codex, or generic",
        ),
    ] = "generic",
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    config: Annotated[Path | None, typer.Option(help="Optional path to reishi.toml")] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional override path for client MCP config file"),
    ] = None,
    write: Annotated[
        bool,
        typer.Option("--write", help="Atomically merge/write client config (default is dry-run preview)"),
    ] = False,
    server_name: Annotated[
        str,
        typer.Option("--server-name", help="MCP server registration name"),
    ] = "reishi",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON receipt"),
    ] = False,
) -> None:
    """Generate or atomically install ReiShI MCP server config for AI coding clients."""
    cleaned_client = client.strip().lower()
    if cleaned_client not in _VALID_MCP_CLIENTS:
        allowed = ", ".join(_VALID_MCP_CLIENTS)
        raise typer.BadParameter(f"Unsupported client '{client}'. Expected one of: {allowed}.")

    try:
        result = setup_mcp_client(
            cleaned_client,
            repo_root.resolve(),
            reishi_config_path=config.resolve() if config is not None else None,
            output_path=output,
            write=write,
            server_name=server_name,
        )
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        tag = "WRITTEN" if result.written else "DRY-RUN PREVIEW"
        typer.echo(f"ReiShI MCP Setup [{tag}] — client={result.target}")
        if result.config_path is not None:
            typer.echo(f"  Config path: {result.config_path}")
        typer.echo(f"  Command: {result.command} {' '.join(result.args)}")
        typer.echo("")
        typer.echo(result.snippet.rstrip())
        typer.echo("")
        typer.echo(result.instructions)


@app.command()
def up(
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    host: Annotated[str, typer.Option(help="Bind host address")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind TCP port")] = 8080,
    admin: Annotated[
        bool,
        typer.Option("--admin/--no-admin", help="Enable human admin endpoints"),
    ] = True,
    daemon_enabled: Annotated[
        bool,
        typer.Option("--daemon/--no-daemon", help="Run background ReishiDaemon alongside API server"),
    ] = True,
    autopilot_enabled: Annotated[
        bool,
        typer.Option(
            "--autopilot",
            help="Enable autonomous autopilot, dispatch, sweep advancement, and promotion in background daemon",
        ),
    ] = False,
    daemon_interval: Annotated[
        float,
        typer.Option("--daemon-interval", min=0.0, help="Background daemon polling interval in seconds"),
    ] = 15.0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Initialize config/dirs/secrets and print startup plan without blocking"),
    ] = False,
) -> None:
    """Zero-friction one-command startup: bootstrap workspace, optional daemon, and FastAPI dashboard."""
    root = repo_root.resolve()
    default_target = root / "config" / "reishi.toml"
    cfg_path = config.resolve() if config is not None else default_target

    initialized_config = False
    if not cfg_path.exists():
        if cfg_path == default_target:
            example_path = root / "config" / "reishi.example.toml"
            if not example_path.exists():
                typer.echo(f"ERROR: template not found at {example_path}", err=True)
                raise typer.Exit(code=1)
            raw = example_path.read_text(encoding="utf-8")
            updated = re.sub(
                r'^mode\s*=\s*"(?:local|remote)"',
                f'mode = "{StorageMode.LOCAL.value}"',
                raw,
                count=1,
                flags=re.MULTILINE,
            )
            atomic_write_text(cfg_path, updated)
            initialized_config = True
        else:
            typer.echo(f"ERROR: config file not found at {cfg_path}", err=True)
            raise typer.Exit(code=1)

    cfg = load_config(cfg_path)
    _ensure_local_dirs(cfg, root)

    if cfg.auth.auto_generate_local_secrets:
        ensure_local_reishi_secrets(secret_store=LocalSecretStore(base_dir=root))

    _ensure_local_schema(cfg, root)

    admin_token, relay_secret, admin_desc = _resolve_server_credentials(
        cfg,
        root,
        admin=admin,
        admin_token_env=ADMIN_TOKEN_KEY,
    )

    dist_dir = root / "web" / "dist"
    static_dir = dist_dir if dist_dir.is_dir() else None

    if daemon_enabled:
        mode_str = "on (dispatch+sweeps+promote)" if autopilot_enabled else "off"
        daemon_summary = f"enabled (interval={daemon_interval:.1f}s, autopilot={mode_str})"
    else:
        daemon_summary = "disabled"

    header = "ReiShI Startup Plan (dry-run)" if dry_run else "Starting ReiShI"
    typer.echo(header)
    cfg_note = " (initialized from reishi.example.toml)" if initialized_config else ""
    typer.echo(f"  Config: {cfg_path}{cfg_note}")
    typer.echo(f"  Storage mode: {cfg.profile.mode.value}")
    typer.echo(f"  Dashboard URL: http://{host}:{port}")
    typer.echo(
        f"  Web UI bundle: {static_dir if static_dir is not None else 'API-only (web/dist not built)'}"
    )
    typer.echo(f"  Admin auth: {admin_desc}")
    typer.echo(f"  Background daemon: {daemon_summary}")

    if dry_run:
        return

    import uvicorn

    create_app = _load_create_app()
    api_app = create_app(
        cfg,
        base_dir=root,
        enable_human_admin=admin,
        admin_token=admin_token,
        relay_secret=relay_secret,
        static_dist_dir=static_dir,
    )

    daemon_instance: Any | None = None
    daemon_thread: threading.Thread | None = None
    if daemon_enabled:
        daemon_cls = _load_daemon_cls()
        daemon_instance = daemon_cls(
            cfg,
            base_dir=root,
            enable_autopilot=autopilot_enabled,
            auto_dispatch_queued_runs=autopilot_enabled,
            auto_advance_sweeps=autopilot_enabled,
            auto_promote_winners=autopilot_enabled,
        )
        daemon_thread = threading.Thread(
            target=daemon_instance.run_forever,
            kwargs={"interval_sec": daemon_interval},
            name="reishi-up-daemon",
            daemon=True,
        )
        daemon_thread.start()

    try:
        uvicorn.run(api_app, host=host, port=port)
    finally:
        if daemon_instance is not None:
            daemon_instance.stop()
        if daemon_thread is not None:
            daemon_thread.join(timeout=5.0)


@sweep_app.command("plan")
def sweep_plan(
    experiment_id: Annotated[
        str,
        typer.Option("--experiment-id", help="Experiment UUID or short_code"),
    ],
    dim: Annotated[
        list[str],
        typer.Option("--dim", help="Search dimension 'name:low:high[:log]' (repeatable)"),
    ],
    arms: Annotated[int, typer.Option("--arms", min=1, help="Number of hyperparameter arms")] = 6,
    min_resource: Annotated[
        float,
        typer.Option("--min-resource", help="Minimum ASHA rung resource"),
    ] = 100_000.0,
    max_resource: Annotated[
        float,
        typer.Option("--max-resource", help="Maximum ASHA rung resource"),
    ] = 900_000.0,
    reduction_factor: Annotated[
        int,
        typer.Option("--reduction-factor", min=2, help="ASHA reduction factor (eta)"),
    ] = 3,
    tier: Annotated[
        RunTier,
        typer.Option("--tier", help="Run tier for planned sweep arms"),
    ] = RunTier.OPT_LR_SWEEP,
    budget_cap_gpu_hours: Annotated[
        float | None,
        typer.Option("--budget-cap-gpu-hours", help="Budget cap in GPU-hours for the sweep"),
    ] = None,
    no_surrogate: Annotated[
        bool,
        typer.Option("--no-surrogate", help="Disable archive surrogate prior for arm selection"),
    ] = False,
    no_enqueue: Annotated[
        bool,
        typer.Option("--no-enqueue", help="Plan sweep without creating queued Run rows in DB"),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed")] = 42,
    title: Annotated[str | None, typer.Option("--title", help="Optional sweep title")] = None,
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Plan a budget-capped BO/ASHA hyperparameter sweep and persist its state."""
    try:
        dimensions = [parse_search_dimension(raw) for raw in dim]
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--dim") from exc

    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
        if cfg.profile.mode == StorageMode.LOCAL:
            db.create_schema()
        coordinator = SweepCoordinator(cfg, db, base_dir=root)
        try:
            state = coordinator.plan_sweep(
                experiment_id,
                dimensions,
                n_arms=arms,
                min_resource=min_resource,
                max_resource=max_resource,
                reduction_factor=reduction_factor,
                tier=tier,
                budget_cap_gpu_hours=budget_cap_gpu_hours,
                use_surrogate=not no_surrogate,
                enqueue_runs=not no_enqueue,
                seed=seed,
                title=title,
            )
        except (LookupError, ValueError) as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(state.model_dump_json(indent=2))
    else:
        typer.echo(f"Planned Sweep {state.sweep_id} — {state.title}")
        typer.echo(
            f"  Experiment: {state.experiment_id} | Tier: {state.tier} | "
            f"Arms: {len(state.arms)} | Rungs: {state.rungs} | "
            f"Budget cap: {state.budget_cap_gpu_hours:.2f} GPU-h"
        )
        for arm in state.arms:
            cfg_str = ", ".join(f"{k}={v:.6g}" for k, v in sorted(arm.config.items()))
            run_part = f" run={arm.run_id}" if arm.run_id else ""
            typer.echo(f"  - {arm.arm_id}{run_part}: {cfg_str}")


@sweep_app.command("list")
def sweep_list(
    status: Annotated[
        str | None,
        typer.Option("--status", help="Filter by status: active, completed, or cancelled"),
    ] = None,
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """List persisted hyperparameter sweeps."""
    status_filter: str | None = None
    if status is not None and status.strip():
        status_filter = status.strip().lower()
        if status_filter not in _VALID_SWEEP_STATUSES:
            raise typer.BadParameter(
                f"Invalid status '{status}'. Expected one of: active, completed, cancelled.",
                param_hint="--status",
            )

    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
        if cfg.profile.mode == StorageMode.LOCAL:
            db.create_schema()
        coordinator = SweepCoordinator(cfg, db, base_dir=root)
        sweeps = coordinator.list_sweeps(status=status_filter)

    if json_output:
        typer.echo(json.dumps([s.model_dump(mode="json") for s in sweeps], indent=2))
    elif not sweeps:
        typer.echo("No sweeps found.")
    else:
        for s in sweeps:
            best_str = (
                f"{s.best_arm_id} ({s.best_loss:.4f})"
                if s.best_arm_id is not None and s.best_loss is not None
                else "none"
            )
            typer.echo(
                f"{s.sweep_id} [{s.status}] arms={len(s.arms)} best={best_str} — {s.title}"
            )


@sweep_app.command("status")
def sweep_status(
    sweep_id: Annotated[str, typer.Argument(help="Sweep identifier")],
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Inspect detailed arm status, rungs, and best config for a sweep."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
        if cfg.profile.mode == StorageMode.LOCAL:
            db.create_schema()
        coordinator = SweepCoordinator(cfg, db, base_dir=root)
        try:
            state = coordinator.get_sweep(sweep_id)
        except (LookupError, ValueError) as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(state.model_dump_json(indent=2))
    else:
        typer.echo(f"Sweep {state.sweep_id} [{state.status}] — {state.title}")
        typer.echo(
            f"  Experiment: {state.experiment_id} | Tier: {state.tier} | "
            f"Rungs: {state.rungs} | Budget cap: {state.budget_cap_gpu_hours:.2f} GPU-h"
        )
        typer.echo(
            f"  Best: arm={state.best_arm_id or 'none'} loss={state.best_loss} | "
            f"LR basin width (log10): {state.lr_basin_width_log10:.3f}"
        )
        for arm in state.arms:
            cfg_str = ", ".join(f"{k}={v:.6g}" for k, v in sorted(arm.config.items()))
            typer.echo(
                f"  - {arm.arm_id} [{arm.status}] rung={arm.rung_index} "
                f"resource={arm.resource_spent:.0f} loss={arm.latest_loss} ({cfg_str})"
            )


@sweep_app.command("advance")
def sweep_advance(
    sweep_id: Annotated[str, typer.Argument(help="Sweep identifier to advance")],
    observe: Annotated[
        list[str] | None,
        typer.Option("--observe", help="Manual observation 'arm_id:resource:loss' (repeatable)"),
    ] = None,
    no_prune: Annotated[
        bool,
        typer.Option("--no-prune", help="Do not send PRUNE FileSteeringChannel commands"),
    ] = False,
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Advance an ASHA/BO sweep using DuckDB telemetry and optional manual `--observe` inputs."""
    observations: dict[str, tuple[float, float]] | None = None
    if observe:
        observations = {}
        for raw_obs in observe:
            try:
                arm_id, resource, loss = parse_sweep_observation(raw_obs)
            except ValueError as exc:
                raise typer.BadParameter(str(exc), param_hint="--observe") from exc
            observations[arm_id] = (resource, loss)

    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=root)
    try:
        with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
            if cfg.profile.mode == StorageMode.LOCAL:
                db.create_schema()
            coordinator = SweepCoordinator(
                cfg,
                db,
                telemetry_reader=reader,
                base_dir=root,
            )
            try:
                report = coordinator.advance_sweep(
                    sweep_id,
                    observations=observations,
                    issue_prune_commands=not no_prune,
                )
            except (LookupError, ValueError) as exc:
                typer.echo(f"ERROR: {exc}", err=True)
                raise typer.Exit(code=1) from exc
    finally:
        reader.close()

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(f"Advanced Sweep {report.sweep_id} [{report.status}]")
        typer.echo(
            f"  Best: arm={report.best_arm_id or 'none'} loss={report.best_loss} | "
            f"LR basin width (log10): {report.lr_basin_width_log10:.3f}"
        )
        typer.echo(
            f"  Promoted: {report.newly_promoted_arms} | Pruned: {report.newly_pruned_arms} | "
            f"Completed: {report.completed_arms} | Steering PRUNE cmds: {len(report.steering_commands_sent)}"
        )
        for arm_id, dec in sorted(report.decisions.items()):
            typer.echo(f"  - {arm_id}: {dec}")


@app.command("auto-ingest")
def auto_ingest(
    path: Annotated[
        Path | None,
        typer.Argument(help="File or directory of logs/JSON/JSONL/YAML/TOML/CSV to auto-ingest"),
    ] = None,
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview parsed rows without writing")] = False,
    force: Annotated[bool, typer.Option("--force", help="Re-ingest files even if unchanged")] = False,
    watch: Annotated[bool, typer.Option("--watch", help="Continuously watch and auto-ingest new/updated files")] = False,
    interval: Annotated[float, typer.Option(help="Watch poll interval in seconds")] = 10.0,
    eval_suite: Annotated[str | None, typer.Option(help="Override eval_suite_id for extracted BPB")] = None,
    axis: Annotated[str | None, typer.Option(help="Override experiment axis")] = None,
    s3: Annotated[bool, typer.Option("--s3", help="Scan remote S3/RustFS artifact bucket (runs/)")] = False,
    s3_prefix: Annotated[str, typer.Option("--s3-prefix", help="S3 key prefix to scan when --s3 is set")] = "runs/",
    sync_errors: Annotated[
        bool,
        typer.Option("--sync-errors/--no-sync-errors", help="Promote unlinked error_events to incidents"),
    ] = True,
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON")] = False,
) -> None:
    """Auto-populate ReiShI graphs & archive from training logs, JSON/JSONL, YAML, TOML, CSV, and remote S3 logs."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    axis_enum: ExperimentAxis | None = None
    if axis is not None and axis.strip():
        try:
            axis_enum = ExperimentAxis(axis.strip())
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid axis '{axis}'.") from exc

    ingester = UniversalAutoIngester(cfg, base_dir=root)
    try:
        while True:
            if s3:
                report = ingester.scan_s3_artifacts(
                    prefix=s3_prefix,
                    dry_run=dry_run,
                    force=force,
                    sync_error_events=sync_errors,
                )
            elif path is not None:
                report = ingester.scan_path(
                    path,
                    recursive=recursive,
                    dry_run=dry_run,
                    force=force,
                    eval_suite_id=eval_suite,
                    axis=axis_enum,
                )
                if sync_errors:
                    promoted = ingester.sync_unlinked_error_events_to_incidents(dry_run=dry_run)
                    if promoted:
                        report = report.model_copy(
                            update={"incidents_created_or_linked": report.incidents_created_or_linked + len(promoted)}
                        )
            else:
                report = ingester.scan_configured_watch_dirs(dry_run=dry_run)
                if sync_errors:
                    promoted = ingester.sync_unlinked_error_events_to_incidents(dry_run=dry_run)
                    if promoted:
                        report = report.model_copy(
                            update={"incidents_created_or_linked": report.incidents_created_or_linked + len(promoted)}
                        )

            if json_output:
                typer.echo(report.model_dump_json(indent=2))
            else:
                mode_tag = "DRY RUN" if report.dry_run else "INGESTED"
                typer.echo(
                    f"[{mode_tag}] files={report.files_processed} (skipped={report.files_skipped_unchanged}) "
                    f"runs=+{report.runs_created}/~{report.runs_updated} "
                    f"steps={report.step_metrics_written} evals={report.eval_results_written} "
                    f"profiles={report.resource_profiles_written} anomalies={report.loss_anomalies_written} "
                    f"incidents={report.incidents_created_or_linked}"
                )
                for warn in report.warnings:
                    typer.echo(f"  [WARN] {warn}")

            if not watch:
                break
            time.sleep(max(0.5, interval))
    except KeyboardInterrupt:
        return
    finally:
        ingester.close()


@app.command("export-dataset")
def export_dataset(
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Destination file path (.zip or .jsonl)")
    ] = Path("reishi_rsi_dataset.zip"),
    fmt: Annotated[
        str, typer.Option("--format", help="Export format: zip, jsonl, sft, or dpo")
    ] = "zip",
    config: Annotated[Path | None, typer.Option(help="Path to reishi.toml")] = None,
    repo_root: Annotated[Path, typer.Option(help="ReiShI repository root directory")] = Path("."),
    axis: Annotated[str | None, typer.Option(help="Optional filter to a single experiment axis")] = None,
    include_positive: Annotated[bool, typer.Option("--include-positive/--no-positive")] = True,
    include_negative: Annotated[bool, typer.Option("--include-negative/--no-negative")] = True,
    include_neutral: Annotated[bool, typer.Option("--include-neutral/--no-neutral")] = True,
    include_raw: Annotated[bool, typer.Option("--include-raw/--no-raw")] = True,
    max_raw_rows: Annotated[int, typer.Option(help="Max raw Parquet telemetry rows per table")] = 5000,
    json_output: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON receipt")] = False,
) -> None:
    """Export all non-sealed ReiShI positive, negative, incident, DPO, and raw signals as trainable data."""
    if fmt not in {"zip", "jsonl", "sft", "dpo"}:
        raise typer.BadParameter(f"Unsupported format '{fmt}'. Expected zip, jsonl, sft, or dpo.")
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    exporter = RsiDatasetExporter(cfg, base_dir=root)
    try:
        opts = DatasetExportOptions(
            include_positive=include_positive,
            include_negative=include_negative,
            include_neutral=include_neutral,
            include_raw=include_raw,
            axis=axis,
            max_raw_rows_per_table=max_raw_rows,
        )
        export_fmt = cast(ExportFormat, fmt)
        written_path, summary, sha256 = exporter.write_export_to_path(
            output, fmt=export_fmt, options=opts
        )
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "output_path": str(written_path),
                        "format": fmt,
                        "sha256": sha256,
                        "summary": summary.model_dump(mode="json"),
                    },
                    indent=2,
                )
            )
        else:
            typer.echo(f"Exported RSI dataset ({fmt}) -> {written_path}")
            typer.echo(f"  SHA-256: {sha256}")
            typer.echo(
                f"  Records: {summary.total_records} total "
                f"(+{summary.positive_signals} positive, -{summary.negative_signals} negative, "
                f"{summary.neutral_signals} neutral)"
            )
            typer.echo(
                f"  SFT examples: {summary.sft_examples} | DPO pairs: {summary.preference_pairs} | "
                f"Incidents: {summary.incidents_count} | Anomalies: {summary.anomalies_count} | "
                f"Raw rows: {summary.raw_telemetry_rows}"
            )
            typer.echo("  Sealed Audit: EXCLUDED (hard isolation enforced)")
    finally:
        exporter.close()


@app.command()
def audit(
    config: Annotated[Path | None, typer.Option("--config", help="Path to reishi.toml")] = None,
    repo_root: Annotated[
        Path, typer.Option("--repo-root", help="ReiShI repository root directory")
    ] = Path("."),
    json_output: Annotated[
        bool,
        typer.Option(
            "--json-output",
            "--json/--table",
            help="Emit machine-readable JSON instead of a summary table",
        ),
    ] = False,
    learn: Annotated[
        bool,
        typer.Option(
            "--learn/--no-learn",
            help="Re-fit and persist empirical project integrity baselines during audit",
        ),
    ] = True,
    persist_alerts: Annotated[
        bool,
        typer.Option(
            "--persist-alerts",
            help="Persist deduplicated critical integrity findings into watchdog_alerts",
        ),
    ] = False,
    include_info: Annotated[
        bool,
        typer.Option("--include-info", help="Include informational findings in report"),
    ] = False,
    fail_on_critical: Annotated[
        bool,
        typer.Option(
            "--fail-on-critical",
            help="Exit with code 2 when any active critical integrity finding is present",
        ),
    ] = False,
) -> None:
    """Run the deterministic static, dynamic, and adaptive-learned integrity audit across the archive."""
    root = repo_root.resolve()
    cfg_path = config.resolve() if config is not None else default_config_path(root)
    cfg = load_config(cfg_path)

    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=root)
    try:
        reader.refresh()
        with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=root) as db:
            if cfg.profile.mode == StorageMode.LOCAL:
                db.create_schema()
            auditor = IntegrityAuditor(
                db,
                telemetry_reader=reader,
                cfg=cfg,
                base_dir=root,
            )
            report = auditor.audit_archive(
                include_info=include_info,
                persist_alerts=persist_alerts,
                learn=learn,
            )
    finally:
        reader.close()

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        lm = report.learned_model
        baselines_fitted = (
            (1 if lm.bytes_per_token_profile is not None else 0)
            + len(lm.flops_ratio_by_axis)
            + len(lm.log_m_flop_by_axis)
            + len(lm.mfu_by_sku)
            + len(lm.gpu_hr_per_e18_flops_by_sku)
        )
        typer.echo("ReiShI Deterministic Integrity Audit")
        typer.echo(f"  Overall Trust Score: {report.overall_trust_score:.1f} / 100.0")
        typer.echo(
            f"  Audited: {report.total_experiments_audited} experiments, "
            f"{report.total_runs_audited} runs"
        )
        typer.echo(
            f"  Trust Breakdown: Verified={report.verified_count} | "
            f"Flagged={report.flagged_count} | Suspect={report.suspect_count}"
        )
        typer.echo(
            f"  Active Findings: critical={report.critical_count} | "
            f"warning={report.warning_count} | info={report.info_count} | "
            f"dismissed={report.dismissed_count}"
        )
        typer.echo(
            f"  Learned Baselines Fitted: {baselines_fitted} "
            f"(verified_runs={lm.verified_runs_fitted}, scans={lm.total_scans_learned}, "
            f"custom_rules={len(lm.custom_rules)}, calibrated_rules={len(lm.rule_calibrations)})"
        )
        if report.persisted_alert_ids:
            typer.echo(f"  Persisted Critical Alerts: {len(report.persisted_alert_ids)}")
        if report.findings:
            typer.echo("  Top Findings:")
            for finding in report.findings[:15]:
                sev_tag = finding.severity.upper().ljust(8)
                ref = finding.short_code or finding.entity_id
                typer.echo(
                    f"    [{sev_tag}] ({finding.layer}) {finding.rule_id} @ {ref}: {finding.title}"
                )
                if finding.claimed_value or finding.observed_value:
                    typer.echo(
                        f"               claimed={finding.claimed_value or '-'} | "
                        f"observed={finding.observed_value or '-'}"
                    )
        else:
            typer.echo("  Top Findings: none (archive clean)")

    if fail_on_critical and report.critical_count > 0:
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
