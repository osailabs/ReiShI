"""Zero-export credential resolution, OAuth/CLI token discovery, and 0600 local secret store.

Resolution priority (highest to lowest):
1. Explicit environment variable (`os.environ[name]`).
2. ReiShI local `0600` secret store (`REISHI_SECRETS_FILE`, repo-local `config/.reishi.secrets.json`,
   or user config dir `secrets.json`).
3. OAuth / CLI provider stores (when enabled):
   - GitHub CLI OAuth (`gh auth token`) for `GITHUB_TOKEN` / `GH_TOKEN`.
   - Hugging Face CLI/OAuth token file (`$HF_TOKEN_PATH`, `$HF_HOME/token`,
     `~/.cache/huggingface/token`, `~/.huggingface/token`) for `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from platformdirs import user_config_dir
from pydantic import BaseModel, ConfigDict

CredentialSource = Literal[
    "env",
    "local_secret_store",
    "gh_cli_oauth",
    "hf_token_file",
    "missing",
]

GITHUB_TOKEN_ENV_NAMES: frozenset[str] = frozenset({"GITHUB_TOKEN", "GH_TOKEN"})
HF_TOKEN_ENV_NAMES: frozenset[str] = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})

ADMIN_TOKEN_KEY = "REISHI_ADMIN_TOKEN"
RELAY_SECRET_KEY = "REISHI_RELAY_SECRET"

_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


class CredentialStatus(BaseModel):
    """Non-sensitive status snapshot of a credential (never holds secret values)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    configured: bool
    source: CredentialSource
    detail: str


class ResolvedCredential(BaseModel):
    """Resolved credential with provenance; `__repr__` and `__str__` always redact `value`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    source: CredentialSource
    value: str | None = None
    detail: str = ""

    def to_status(self) -> CredentialStatus:
        """Convert to a secret-free status model safe for logs, CLI output, and APIs."""
        return CredentialStatus(
            name=self.name,
            configured=bool(self.value),
            source=self.source,
            detail=self.detail,
        )

    def __repr__(self) -> str:
        redacted = "<redacted>" if self.value else "None"
        return (
            f"ResolvedCredential(name={self.name!r}, source={self.source!r}, "
            f"value={redacted}, detail={self.detail!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


class TailscaleIdentity(BaseModel):
    """Non-sensitive local Tailscale node identity discovered from `tailscale status --json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    login_name: str | None = None
    dns_name: str | None = None
    backend_state: str = ""


def _external_discovery_disabled_by_env() -> bool:
    raw = os.environ.get("REISHI_DISABLE_EXTERNAL_AUTH_DISCOVERY", "").strip().lower()
    return raw in _TRUTHY_ENV_VALUES


def default_user_secrets_path() -> Path:
    """Return the cross-OS per-user secrets file path (e.g. `~/.config/reishi/secrets.json`)."""
    return Path(user_config_dir("reishi", appauthor=False)) / "secrets.json"


def default_repo_secrets_path(base_dir: Path) -> Path:
    """Return the gitignored repo-local secrets file path (`<base_dir>/config/.reishi.secrets.json`)."""
    return base_dir.expanduser().resolve() / "config" / ".reishi.secrets.json"


def resolve_secrets_store_path(base_dir: Path | None = None) -> Path:
    """Resolve the active writable `LocalSecretStore` path."""
    env_override = os.environ.get("REISHI_SECRETS_FILE", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    if base_dir is not None:
        return default_repo_secrets_path(base_dir)
    return default_user_secrets_path()


def _atomic_write_private_text(path: Path, text: str) -> None:
    """Atomically write `text` to `path` with owner-only `0600` permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(path.parent, 0o700)

    data = text.encode("utf-8")
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


class LocalSecretStore:
    """Owner-only (`0600`) JSON key-value store for ReiShI-managed local credentials."""

    def __init__(self, path: Path | None = None, *, base_dir: Path | None = None) -> None:
        self.path: Path = (
            path.expanduser().resolve()
            if path is not None
            else resolve_secrets_store_path(base_dir)
        )

    def _load_map(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, str] = {}
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                out[k] = v.strip()
        return out

    def _save_map(self, data: dict[str, str]) -> None:
        serialized = json.dumps(data, indent=2, sort_keys=True) + "\n"
        _atomic_write_private_text(self.path, serialized)

    def get(self, key: str) -> str | None:
        """Return stored secret for `key`, or `None` if absent."""
        return self._load_map().get(key)

    def set(self, key: str, value: str) -> None:
        """Store a non-empty secret value for `key` with atomic `0600` persistence."""
        cleaned_key = key.strip()
        cleaned_val = value.strip()
        if not cleaned_key:
            raise ValueError("Secret key must be non-empty.")
        if not cleaned_val:
            raise ValueError("Secret value must be non-empty.")
        data = self._load_map()
        data[cleaned_key] = cleaned_val
        self._save_map(data)

    def delete(self, key: str) -> bool:
        """Remove `key` from the store; returns True if it existed."""
        data = self._load_map()
        if key not in data:
            return False
        del data[key]
        self._save_map(data)
        return True

    def keys(self) -> list[str]:
        """Return sorted key names stored locally (never values)."""
        return sorted(self._load_map().keys())

    def ensure_generated(
        self,
        key: str,
        *,
        nbytes: int = 32,
        rotate: bool = False,
    ) -> tuple[str, bool]:
        """Return `(value, created_or_rotated)` ensuring a cryptographically random secret exists."""
        if nbytes < 16:
            raise ValueError("nbytes must be >= 16 for cryptographic secret strength.")
        data = self._load_map()
        existing = data.get(key)
        if existing and not rotate:
            return existing, False
        fresh = secrets.token_urlsafe(nbytes)
        data[key] = fresh
        self._save_map(data)
        return fresh, True


def resolve_github_cli_token(*, timeout_sec: float = 5.0) -> str | None:
    """Resolve an active GitHub OAuth token via `gh auth token` if GitHub CLI is logged in."""
    gh_exe = shutil.which("gh")
    if not gh_exe:
        return None
    try:
        proc = subprocess.run(
            [gh_exe, "auth", "token"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    token = proc.stdout.strip()
    return token or None


def resolve_hf_token_file() -> tuple[str | None, Path | None]:
    """Read a Hugging Face token saved by `hf auth login` / `huggingface-cli login`."""
    candidates: list[Path] = []
    explicit_path = os.environ.get("HF_TOKEN_PATH", "").strip()
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home).expanduser() / "token")
    home = Path.home()
    candidates.append(home / ".cache" / "huggingface" / "token")
    candidates.append(home / ".huggingface" / "token")

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        try:
            token = resolved.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if token:
            return token, resolved
    return None, None


def detect_tailscale_identity(*, timeout_sec: float = 3.0) -> TailscaleIdentity | None:
    """Discover local Tailscale login and MagicDNS hostname via `tailscale status --json`."""
    ts_exe = shutil.which("tailscale")
    if not ts_exe:
        return None
    try:
        proc = subprocess.run(
            [ts_exe, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload: Any = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    backend_state = str(payload.get("BackendState", ""))
    self_info = payload.get("Self")
    dns_name: str | None = None
    login_name: str | None = None
    if isinstance(self_info, dict):
        raw_dns = self_info.get("DNSName")
        if isinstance(raw_dns, str) and raw_dns.strip():
            dns_name = raw_dns.strip().rstrip(".")
        user_id = self_info.get("UserID")
        users = payload.get("User")
        if isinstance(users, dict) and user_id is not None:
            user_obj = users.get(str(user_id))
            if isinstance(user_obj, dict):
                raw_login = user_obj.get("LoginName")
                if isinstance(raw_login, str) and raw_login.strip():
                    login_name = raw_login.strip()

    return TailscaleIdentity(
        login_name=login_name,
        dns_name=dns_name,
        backend_state=backend_state,
    )


def resolve_credential(
    env_var_name: str | None,
    *,
    base_dir: Path | None = None,
    secret_store: LocalSecretStore | None = None,
    allow_external_cli: bool = True,
) -> ResolvedCredential:
    """Resolve a credential across env, ReiShI's local `0600` store, and CLI/OAuth stores."""
    if not env_var_name or not env_var_name.strip():
        return ResolvedCredential(
            name="",
            source="missing",
            value=None,
            detail="no credential name configured",
        )
    key = env_var_name.strip()

    # 1. Explicit environment variable always wins.
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return ResolvedCredential(
            name=key,
            source="env",
            value=env_val,
            detail=f"environment variable {key}",
        )

    # 2. Local 0600 secret store(s): explicit/env override, repo-local, then user-global.
    stores_to_check: list[LocalSecretStore] = []
    if secret_store is not None:
        stores_to_check.append(secret_store)
    else:
        env_store_file = os.environ.get("REISHI_SECRETS_FILE", "").strip()
        if env_store_file:
            stores_to_check.append(LocalSecretStore(Path(env_store_file)))
        else:
            if base_dir is not None:
                stores_to_check.append(LocalSecretStore(default_repo_secrets_path(base_dir)))
            stores_to_check.append(LocalSecretStore(default_user_secrets_path()))

    seen_paths: set[Path] = set()
    for store in stores_to_check:
        if store.path in seen_paths:
            continue
        seen_paths.add(store.path)
        stored_val = store.get(key)
        if stored_val:
            return ResolvedCredential(
                name=key,
                source="local_secret_store",
                value=stored_val,
                detail=f"local 0600 store ({store.path})",
            )

    # 3. External CLI / OAuth stores (gh CLI keyring, HF CLI token file).
    if allow_external_cli and not _external_discovery_disabled_by_env():
        if key in GITHUB_TOKEN_ENV_NAMES:
            gh_token = resolve_github_cli_token()
            if gh_token:
                return ResolvedCredential(
                    name=key,
                    source="gh_cli_oauth",
                    value=gh_token,
                    detail="GitHub CLI OAuth (`gh auth token`)",
                )
        if key in HF_TOKEN_ENV_NAMES:
            hf_token, hf_path = resolve_hf_token_file()
            if hf_token and hf_path is not None:
                return ResolvedCredential(
                    name=key,
                    source="hf_token_file",
                    value=hf_token,
                    detail=f"Hugging Face CLI token ({hf_path})",
                )

    return ResolvedCredential(
        name=key,
        source="missing",
        value=None,
        detail=f"{key} not configured",
    )


def ensure_local_reishi_secrets(
    *,
    base_dir: Path | None = None,
    secret_store: LocalSecretStore | None = None,
    rotate: bool = False,
) -> dict[str, tuple[str, bool]]:
    """Auto-generate `REISHI_ADMIN_TOKEN` and `REISHI_RELAY_SECRET` in the local `0600` store."""
    store = secret_store if secret_store is not None else LocalSecretStore(base_dir=base_dir)
    return {
        ADMIN_TOKEN_KEY: store.ensure_generated(ADMIN_TOKEN_KEY, rotate=rotate),
        RELAY_SECRET_KEY: store.ensure_generated(RELAY_SECRET_KEY, rotate=rotate),
    }
