"""Cross-OS path resolution, atomic file writes, and Three-Zone path classification."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from reishi.common.enums import CodeZone


def resolve_path(raw: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve user-relative or repo-relative paths cleanly across Linux, macOS, and Windows."""
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    root = base_dir if base_dir is not None else Path.cwd()
    return (root / p).resolve()


def atomic_write_bytes(target: Path, data: bytes) -> Path:
    """Write bytes atomically via temp file + fsync + os.replace (safe against partial writes)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(target: Path, text: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(target, text.encode(encoding))


def _normalize_rel_posix(path_str: str) -> str:
    return PurePosixPath(path_str.replace("\\", "/").lstrip("./")).as_posix()


def _matches_prefix_or_file(rel_posix: str, pattern: str) -> bool:
    norm_pat = _normalize_rel_posix(pattern)
    if pattern.endswith("/"):
        return rel_posix == norm_pat or rel_posix.startswith(f"{norm_pat}/")
    return rel_posix == norm_pat or rel_posix.startswith(f"{norm_pat}/")


def classify_code_zone(
    changed_paths: Iterable[str],
    zone_c_immutable_paths: Iterable[str],
    zone_b_replay_paths: Iterable[str],
) -> tuple[CodeZone, list[str]]:
    """Classify a candidate diff into Zone A, Zone B, or Zone C (highest-restriction wins).

    Returns `(zone, matched_paths)` where `matched_paths` lists the paths triggering Zone C or B.
    """
    norm_files = [_normalize_rel_posix(p) for p in changed_paths]
    c_pats = list(zone_c_immutable_paths)
    b_pats = list(zone_b_replay_paths)

    zone_c_hits = [
        f for f in norm_files if any(_matches_prefix_or_file(f, pat) for pat in c_pats)
    ]
    if zone_c_hits:
        return CodeZone.ZONE_C_BLOCKED, zone_c_hits

    zone_b_hits = [
        f for f in norm_files if any(_matches_prefix_or_file(f, pat) for pat in b_pats)
    ]
    if zone_b_hits:
        return CodeZone.ZONE_B, zone_b_hits

    return CodeZone.ZONE_A, []
