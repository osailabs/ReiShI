"""ReiShI CLI entrypoint (`reishi init`, `reishi doctor`, `reishi check`)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from reishi.cli.doctor import run_doctor
from reishi.common.config import default_config_path, load_config
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_text, resolve_path

app = typer.Typer(
    name="reishi",
    help="ReiShI — Autonomous RSI & Pretraining Research Harness CLI",
    no_args_is_help=True,
)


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

    gitignore = root / ".gitignore"
    if gitignore.exists() and "config/reishi.toml" in gitignore.read_text(encoding="utf-8"):
        typer.echo("Verified `config/reishi.toml` is gitignored.")
    else:
        typer.echo("WARNING: `config/reishi.toml` is not listed in .gitignore!", err=True)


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


if __name__ == "__main__":
    app()
