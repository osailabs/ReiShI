"""Client setup helper for registering the ReiShI MCP server (`reishi setup-mcp`).

Supports Claude Code, Claude Desktop, Cursor, Codex (TOML), and generic MCP clients,
preserving existing client configuration keys and sibling MCP servers on write.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from reishi.common.paths import atomic_write_text

McpClientTarget = Literal["claude-code", "claude-desktop", "cursor", "codex", "generic"]

_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TOML_HEADER_LINE_RE = re.compile(r"^[ \t]*\[")


class SetupMcpResult(BaseModel):
    """Structured receipt emitted by `setup_mcp_client`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target: McpClientTarget
    config_path: str | None = None
    command: str
    args: list[str]
    written: bool
    snippet: str
    instructions: str


def detect_reishi_executable(repo_root: Path) -> tuple[str, list[str]]:
    """Locate `.venv` `reishi` executable, falling back to `sys.executable -m reishi.cli.main`."""
    root = repo_root.expanduser().resolve()
    candidates = (
        (root / ".venv" / "Scripts" / "reishi.exe", root / ".venv" / "bin" / "reishi")
        if os.name == "nt"
        else (root / ".venv" / "bin" / "reishi", root / ".venv" / "Scripts" / "reishi.exe")
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate), []
    return sys.executable, ["-m", "reishi.cli.main"]


def build_mcp_server_spec(
    repo_root: Path,
    *,
    config_path: Path | None = None,
) -> tuple[str, list[str]]:
    """Build `(command, args)` invoking `reishi mcp --repo-root <abs_repo_root>`."""
    abs_root = repo_root.expanduser().resolve()
    cmd, base_args = detect_reishi_executable(abs_root)
    args = [*base_args, "mcp", "--repo-root", str(abs_root)]
    if config_path is not None:
        args.extend(["--config", str(config_path.expanduser().resolve())])
    return cmd, args


def default_client_config_path(target: McpClientTarget) -> Path | None:
    """Return the conventional cross-OS MCP config path for `target`, or `None` for `generic`."""
    home = Path.home()
    if target == "claude-code":
        return home / ".claude.json"
    if target == "cursor":
        return home / ".cursor" / "mcp.json"
    if target == "codex":
        return home / ".codex" / "config.toml"
    if target == "claude-desktop":
        if sys.platform == "darwin":
            return (
                home
                / "Library"
                / "Application Support"
                / "Claude"
                / "claude_desktop_config.json"
            )
        if os.name == "nt" or sys.platform == "win32":
            appdata = os.environ.get("APPDATA", "").strip()
            base = Path(appdata) if appdata else (home / "AppData" / "Roaming")
            return base / "Claude" / "claude_desktop_config.json"
        return home / ".config" / "Claude" / "claude_desktop_config.json"
    return None


def _validate_server_name(server_name: str) -> str:
    cleaned = server_name.strip()
    if not cleaned:
        raise ValueError("server_name must be a non-empty string.")
    if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"Invalid server_name: {server_name!r}")
    return cleaned


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_key_segment(name: str) -> str:
    if _TOML_BARE_KEY_RE.fullmatch(name):
        return name
    return _toml_str(name)


def _render_codex_toml_block(server_name: str, command: str, args: Sequence[str]) -> str:
    key_seg = _toml_key_segment(server_name)
    args_rendered = ", ".join(_toml_str(arg) for arg in args)
    return (
        f"[mcp_servers.{key_seg}]\n"
        f"command = {_toml_str(command)}\n"
        f"args = [{args_rendered}]\n"
    )


def _merge_codex_toml(existing_text: str, server_name: str, new_block: str) -> str:
    """Replace an existing `[mcp_servers.<server_name>]` table or append cleanly."""
    if not existing_text.strip():
        merged = new_block
    else:
        key_seg = _toml_key_segment(server_name)
        escaped_bare = re.escape(server_name)
        escaped_key = re.escape(key_seg)
        header_re = re.compile(
            rf"^[ \t]*\[[ \t]*mcp_servers\.(?:{escaped_key}|{escaped_bare}|\"{escaped_bare}\"|'{escaped_bare}')[ \t]*\][ \t]*(?:#.*)?$"
        )

        lines = existing_text.splitlines(keepends=True)
        start_idx: int | None = None
        end_idx: int | None = None
        for idx, line in enumerate(lines):
            if start_idx is None:
                if header_re.match(line.rstrip("\r\n")):
                    start_idx = idx
            else:
                if _TOML_HEADER_LINE_RE.match(line):
                    end_idx = idx
                    break

        if start_idx is not None:
            if end_idx is None:
                end_idx = len(lines)
            replacement = new_block + ("\n" if end_idx < len(lines) else "")
            merged = "".join(lines[:start_idx]) + replacement + "".join(lines[end_idx:])
        else:
            merged = existing_text.rstrip() + "\n\n" + new_block

    # Verify the merged document is valid TOML before touching disk.
    tomllib.loads(merged)
    return merged


def _merge_json_mcp_config(
    existing_text: str | None,
    server_name: str,
    server_entry: dict[str, object],
    config_path: Path,
) -> str:
    if existing_text is not None and existing_text.strip():
        parsed = json.loads(existing_text)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected a JSON object in {config_path}, got {type(parsed).__name__}."
            )
        data: dict[str, object] = dict(parsed)
    else:
        data = {}

    raw_servers = data.get("mcpServers")
    if raw_servers is None:
        servers: dict[str, object] = {}
        data["mcpServers"] = servers
    elif isinstance(raw_servers, dict):
        servers = dict(raw_servers)
        data["mcpServers"] = servers
    else:
        raise ValueError(
            f"Expected 'mcpServers' in {config_path} to be a JSON object, "
            f"got {type(raw_servers).__name__}."
        )

    servers[server_name] = server_entry
    return json.dumps(data, indent=2) + "\n"


def _build_instructions(
    target: McpClientTarget,
    resolved_path: Path | None,
    *,
    written: bool,
    server_name: str,
) -> str:
    if target == "codex":
        if written and resolved_path is not None:
            return (
                f"Wrote [mcp_servers.{server_name}] into {resolved_path}. "
                "Restart Codex to load the ReiShI MCP tools."
            )
        dest = str(resolved_path) if resolved_path is not None else "~/.codex/config.toml"
        return (
            f"Add the TOML block above to {dest} (or re-run with --write) "
            "and restart Codex to enable the ReiShI MCP server."
        )

    if target == "generic":
        if written and resolved_path is not None:
            return (
                f"Wrote generic MCP server JSON entry '{server_name}' to {resolved_path}. "
                "Import or point your MCP client at this configuration."
            )
        return (
            "Paste the JSON snippet above into your MCP client's mcpServers configuration "
            "to connect to the ReiShI stdio MCP server."
        )

    client_labels = {
        "claude-code": "Claude Code",
        "claude-desktop": "Claude Desktop",
        "cursor": "Cursor",
    }
    label = client_labels[target]
    if written and resolved_path is not None:
        return (
            f"Merged mcpServers.{server_name} into {resolved_path}. "
            f"Restart or reload {label} to connect to the ReiShI MCP server."
        )
    dest = str(resolved_path) if resolved_path is not None else "your client MCP config"
    return (
        f"Merge the JSON snippet above into {dest} (or re-run with --write) "
        f"and restart {label} to enable ReiShI MCP tools."
    )


def setup_mcp_client(
    target: McpClientTarget,
    repo_root: Path,
    *,
    reishi_config_path: Path | None = None,
    output_path: Path | None = None,
    write: bool = False,
    server_name: str = "reishi",
) -> SetupMcpResult:
    """Generate (and optionally atomically merge/write) MCP client config for ReiShI."""
    clean_name = _validate_server_name(server_name)
    cmd, args = build_mcp_server_spec(repo_root, config_path=reishi_config_path)
    resolved_path = (
        output_path.expanduser().resolve()
        if output_path is not None
        else default_client_config_path(target)
    )

    if target == "codex":
        snippet = _render_codex_toml_block(clean_name, cmd, args)
        written = False
        if write:
            if resolved_path is None:
                raise ValueError("output_path is required when write=True.")
            existing = (
                resolved_path.read_text(encoding="utf-8") if resolved_path.is_file() else ""
            )
            merged = _merge_codex_toml(existing, clean_name, snippet)
            atomic_write_text(resolved_path, merged)
            written = True
    else:
        server_entry: dict[str, object] = {"command": cmd, "args": list(args)}
        snippet = json.dumps({"mcpServers": {clean_name: server_entry}}, indent=2) + "\n"
        written = False
        if write:
            if resolved_path is None:
                raise ValueError(
                    f"Cannot write config for target '{target}' without an explicit output_path."
                )
            existing_json = (
                resolved_path.read_text(encoding="utf-8") if resolved_path.is_file() else None
            )
            merged_json = _merge_json_mcp_config(
                existing_json, clean_name, server_entry, resolved_path
            )
            atomic_write_text(resolved_path, merged_json)
            written = True

    instructions = _build_instructions(
        target,
        resolved_path,
        written=written,
        server_name=clean_name,
    )
    return SetupMcpResult(
        target=target,
        config_path=str(resolved_path) if resolved_path is not None else None,
        command=cmd,
        args=list(args),
        written=written,
        snippet=snippet,
        instructions=instructions,
    )


__all__ = [
    "McpClientTarget",
    "SetupMcpResult",
    "build_mcp_server_spec",
    "default_client_config_path",
    "detect_reishi_executable",
    "setup_mcp_client",
]
