"""Tests for `reishi.common.config` against the real `config/reishi.example.toml`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from reishi.common.config import default_config_path, load_config
from reishi.common.enums import ProviderKind, StorageMode

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_example_toml_parses_strictly() -> None:
    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    assert cfg.profile.mode == StorageMode.LOCAL
    assert cfg.profile.autonomous_mode is True
    assert cfg.budget.require_human_approval_tiers == []
    assert cfg.target_repo.repo_url == "https://github.com/osailabs/model1-recipe.git"
    assert cfg.huggingface.org == "OSAILABS"

    providers = cfg.model_providers.providers()
    assert providers["acp_agy"].kind == ProviderKind.ACP_AGY
    assert providers["local_vllm"].kind == ProviderKind.LOCAL_OPENAI_COMPAT
    assert "architect" in cfg.model_providers.role_routing


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('[profile]\nmode = "local"\ntypo_key = 123\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_resolve_env_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config(REPO_ROOT / "config" / "reishi.example.toml")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert cfg.resolve_env_secret("HF_TOKEN") is None
    monkeypatch.setenv("HF_TOKEN", "test_value_123")
    assert cfg.resolve_env_secret("HF_TOKEN") == "test_value_123"


def test_default_config_path_honors_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom.toml"
    monkeypatch.setenv("REISHI_CONFIG", str(custom))
    assert default_config_path(REPO_ROOT) == custom.resolve()
