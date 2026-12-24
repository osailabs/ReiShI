#!/usr/bin/env python3
"""Enforce ReiShI's bottom-up package DAG, heavy-dep isolation, and cross-OS rules.

Run via:
    uv run python tools/check_layering.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# Bottom-up layer assignments for workspace packages under `packages/<pkg>/src/reishi/<pkg>/`
PACKAGE_LAYERS: dict[str, int] = {
    "common": 0,
    "storage": 1,
    "sdk": 2,
    "eval": 2,
    "corpus": 2,
    "connectors": 2,
    "orchestrator": 3,
    "mcp": 4,
    "api": 4,
    "cli": 5,
}

# Packages that must remain lightweight and cross-OS (no top-level accelerator/ML framework imports)
LIGHTWEIGHT_PACKAGES: set[str] = {"common", "storage", "orchestrator", "mcp", "api", "cli"}
FORBIDDEN_TOP_LEVEL_IMPORTS: set[str] = {
    "torch",
    "jax",
    "triton",
    "pynvml",
    "nvidia_ml_py",
    "ttnn",
    "vllm",
}

# POSIX-only attributes that break on Windows if referenced unconditionally
POSIX_ONLY_SIGNAL_ATTRS: set[str] = {"SIGUSR1", "SIGUSR2", "SIGHUP"}


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _extract_top_level_imports(tree: ast.AST) -> list[tuple[int, str]]:
    """Return (lineno, module_name) for module-level imports only (ignoring lazy imports in functions)."""
    imports: list[tuple[int, str]] = []
    if not isinstance(tree, ast.Module):
        return imports
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append((node.lineno, node.module))
    return imports


def _extract_all_reishi_imports(tree: ast.AST) -> list[tuple[int, str]]:
    """Return (lineno, subpackage) for every `reishi.<subpackage>` import anywhere in the file."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if len(parts) >= 2 and parts[0] == "reishi":
                    found.append((node.lineno, parts[1]))
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if len(parts) >= 2 and parts[0] == "reishi":
                found.append((node.lineno, parts[1]))
            elif parts == ["reishi"]:
                for alias in node.names:
                    found.append((node.lineno, alias.name))
    return found


def _check_unconditional_posix_signals(tree: ast.AST) -> list[tuple[int, str]]:
    """Detect bare `signal.SIGUSR1` attribute access (use `getattr(signal, 'SIGUSR1', None)`)."""
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "signal"
            and node.attr in POSIX_ONLY_SIGNAL_ATTRS
        ):
            violations.append((node.lineno, f"signal.{node.attr}"))
    return violations


def check_repo(repo_root: Path) -> list[str]:
    """Return a list of layering, dependency-isolation, or cross-OS violations."""
    errors: list[str] = []
    packages_dir = repo_root / "packages"
    if not packages_dir.exists():
        return errors

    for pkg_dir in sorted(p for p in packages_dir.iterdir() if p.is_dir()):
        pkg_name = pkg_dir.name
        src_dir = pkg_dir / "src"
        if not src_dir.exists():
            continue  # Placeholder directory without Python code yet

        if pkg_name not in PACKAGE_LAYERS:
            errors.append(f"Unregistered package '{pkg_name}' — add it to PACKAGE_LAYERS in tools/check_layering.py")
            continue

        my_layer = PACKAGE_LAYERS[pkg_name]

        for py_file in _iter_python_files(src_dir):
            rel = py_file.relative_to(repo_root).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)

            # 1. Layer DAG check (same-layer sibling imports are also disallowed to keep packages decoupled)
            for lineno, target_pkg in _extract_all_reishi_imports(tree):
                if target_pkg == pkg_name:
                    continue
                if target_pkg not in PACKAGE_LAYERS:
                    errors.append(f"{rel}:{lineno}: imports unknown workspace package 'reishi.{target_pkg}'")
                    continue
                target_layer = PACKAGE_LAYERS[target_pkg]
                if target_layer >= my_layer:
                    errors.append(
                        f"{rel}:{lineno}: layer violation — '{pkg_name}' (L{my_layer}) "
                        f"cannot import '{target_pkg}' (L{target_layer})"
                    )

            # 2. Heavy accelerator isolation check for lightweight core packages
            if pkg_name in LIGHTWEIGHT_PACKAGES:
                for lineno, mod_name in _extract_top_level_imports(tree):
                    top = mod_name.split(".")[0]
                    if top in FORBIDDEN_TOP_LEVEL_IMPORTS:
                        errors.append(
                            f"{rel}:{lineno}: lightweight package '{pkg_name}' must not "
                            f"top-level import heavy dependency '{top}'"
                        )

            # 3. Cross-OS signal hygiene check
            for lineno, sym in _check_unconditional_posix_signals(tree):
                errors.append(
                    f"{rel}:{lineno}: bare POSIX-only '{sym}' breaks on Windows — "
                    "use getattr(signal, ..., None) and prefer cross-OS IPC"
                )

    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    errors = check_repo(repo_root)
    if errors:
        print("ReiShI layering & portability check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("ReiShI layering & portability check OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
