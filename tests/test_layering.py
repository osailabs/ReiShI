"""Tests for tools/check_layering.py (DAG enforcement, heavy-dep isolation, cross-OS signal guard)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_checker() -> Any:
    spec = importlib.util.spec_from_file_location(
        "check_layering", REPO_ROOT / "tools" / "check_layering.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_real_repo_passes_layering_check() -> None:
    checker = _load_checker()
    errors = checker.check_repo(REPO_ROOT)
    assert errors == []


def test_detects_upward_layer_violation(tmp_path: Path) -> None:
    checker = _load_checker()
    bad_file = tmp_path / "packages" / "common" / "src" / "reishi" / "common" / "bad.py"
    bad_file.parent.mkdir(parents=True)
    bad_file.write_text("from reishi.cli import main\n", encoding="utf-8")

    errors = checker.check_repo(tmp_path)
    assert any("layer violation" in e for e in errors)


def test_detects_heavy_top_level_import_in_lightweight_pkg(tmp_path: Path) -> None:
    checker = _load_checker()
    bad_file = tmp_path / "packages" / "common" / "src" / "reishi" / "common" / "heavy.py"
    bad_file.parent.mkdir(parents=True)
    bad_file.write_text("import torch\n", encoding="utf-8")

    errors = checker.check_repo(tmp_path)
    assert any("heavy dependency 'torch'" in e for e in errors)


def test_detects_bare_posix_signal_attribute(tmp_path: Path) -> None:
    checker = _load_checker()
    bad_file = tmp_path / "packages" / "cli" / "src" / "reishi" / "cli" / "sig.py"
    bad_file.parent.mkdir(parents=True)
    bad_file.write_text("import signal\nSIG = signal.SIGUSR1\n", encoding="utf-8")

    errors = checker.check_repo(tmp_path)
    assert any("signal.SIGUSR1" in e for e in errors)
