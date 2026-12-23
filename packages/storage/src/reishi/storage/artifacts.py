"""Atomic artifact & checkpoint store with sidecar manifests and retention garbage collection."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_bytes, atomic_write_text, resolve_path

MANIFEST_SUFFIX = ".reishi_meta.json"
_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_BYTES_PER_GB = float(1024**3)


class RetentionPolicy(StrEnum):
    """Checkpoint & artifact lifecycle tiers enforced during garbage collection."""

    EPHEMERAL = "ephemeral"
    MILESTONE = "milestone"
    FRONTIER_PERMANENT = "frontier_permanent"


class ArtifactError(Exception):
    """Base exception for artifact store operations."""


class ArtifactNotFoundError(ArtifactError, FileNotFoundError):
    """Raised when a requested artifact or its manifest does not exist."""


class ArtifactIntegrityError(ArtifactError):
    """Raised when an artifact's computed SHA-256 digest does not match expected value."""


class ProtectedArtifactError(ArtifactError):
    """Raised when attempting to delete a `frontier_permanent` artifact without explicit override."""


class InvalidArtifactKeyError(ArtifactError, ValueError):
    """Raised when an artifact key is empty, absolute, attempts path traversal, or is reserved."""


class ArtifactRecord(BaseModel):
    """Immutable metadata record persisted in sidecar manifests alongside each artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    uri: str
    sha256: str
    size_bytes: int = Field(ge=0)
    retention_policy: RetentionPolicy
    run_id: str | None = None
    step: int | None = None
    kind: str = "generic"
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class GCReport(BaseModel):
    """Summary returned by retention garbage collection operations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    deleted_keys: list[str] = Field(default_factory=list)
    reclaimed_bytes: int = Field(default=0, ge=0)
    preserved_keys: list[str] = Field(default_factory=list)
    free_disk_gb_after: float | None = None


class ArtifactStore(Protocol):
    """Contract for atomic content-verified artifact/checkpoint storage backends."""

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        retention_policy: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        run_id: str | None = None,
        step: int | None = None,
        kind: str = "generic",
        metadata: dict[str, Any] | None = None,
        overwrite_permanent: bool = False,
    ) -> ArtifactRecord: ...

    def put_file(
        self,
        key: str,
        source_path: Path,
        *,
        retention_policy: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        run_id: str | None = None,
        step: int | None = None,
        kind: str = "generic",
        metadata: dict[str, Any] | None = None,
        overwrite_permanent: bool = False,
    ) -> ArtifactRecord: ...

    def get_bytes(self, key: str, *, verify_sha256: str | None = None) -> bytes: ...

    def read_to_path(
        self, key: str, dest_path: Path, *, verify_sha256: str | None = None
    ) -> Path: ...

    def verify(self, key: str, expected_sha256: str | None = None) -> bool: ...

    def set_retention_policy(self, key: str, policy: RetentionPolicy) -> ArtifactRecord: ...

    def list_artifacts(
        self,
        *,
        prefix: str = "",
        run_id: str | None = None,
        retention_policy: RetentionPolicy | None = None,
    ) -> list[ArtifactRecord]: ...

    def delete(self, key: str, *, allow_permanent: bool = False) -> bool: ...

    def prune_ephemeral_checkpoints(self, run_id: str, keep_latest: int = 2) -> GCReport: ...

    def gc_refuted_run_checkpoints(
        self,
        refuted_run_ids: set[str],
        *,
        older_than_hours: float = 24.0,
        now: datetime | None = None,
    ) -> GCReport: ...

    def enforce_disk_headroom(
        self,
        min_free_disk_gb: float,
        *,
        current_free_disk_gb: float | None = None,
    ) -> GCReport: ...


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _validate_key(key: str) -> str:
    """Validate and canonicalize a relative POSIX artifact key, blocking traversal attacks."""
    if not key or not key.strip():
        raise InvalidArtifactKeyError("Artifact key must not be empty.")
    if "\x00" in key:
        raise InvalidArtifactKeyError(f"Artifact key must not contain null bytes: {key!r}")
    if key.startswith("/") or key.startswith("\\"):
        raise InvalidArtifactKeyError(f"Artifact key must be relative, not absolute: {key!r}")
    win_path = PureWindowsPath(key)
    if win_path.is_absolute() or win_path.drive:
        raise InvalidArtifactKeyError(f"Artifact key must not contain a drive or root: {key!r}")
    normalized = key.replace("\\", "/")
    if PurePosixPath(normalized).is_absolute():
        raise InvalidArtifactKeyError(f"Artifact key must be relative: {key!r}")
    if normalized.endswith("/"):
        raise InvalidArtifactKeyError(f"Artifact key must not end with '/': {key!r}")

    parts = normalized.split("/")
    for part in parts:
        if part in {"", ".", ".."}:
            raise InvalidArtifactKeyError(
                f"Artifact key contains invalid path segment {part!r}: {key!r}"
            )
    canonical = "/".join(parts)
    if canonical.endswith(MANIFEST_SUFFIX):
        raise InvalidArtifactKeyError(
            f"Artifact key must not end with reserved suffix {MANIFEST_SUFFIX!r}: {key!r}"
        )
    return canonical


def _validate_prefix(prefix: str) -> str:
    """Validate an optional key prefix used for listing."""
    if not prefix:
        return ""
    if "\x00" in prefix:
        raise InvalidArtifactKeyError(f"Prefix must not contain null bytes: {prefix!r}")
    if prefix.startswith("/") or prefix.startswith("\\"):
        raise InvalidArtifactKeyError(f"Prefix must be relative: {prefix!r}")
    win_path = PureWindowsPath(prefix)
    if win_path.is_absolute() or win_path.drive:
        raise InvalidArtifactKeyError(f"Prefix must not contain a drive or root: {prefix!r}")
    normalized = prefix.replace("\\", "/")
    if any(part == ".." for part in normalized.split("/")):
        raise InvalidArtifactKeyError(f"Prefix must not contain '..': {prefix!r}")
    return normalized


def _sha256_file(path: Path) -> tuple[str, int]:
    """Stream-compute SHA-256 hex digest and byte count without loading the file into RAM."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_STREAM_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def _free_disk_gb(root: Path) -> float:
    return shutil.disk_usage(root).free / _BYTES_PER_GB


def _checkpoint_sort_key_newest_first(rec: ArtifactRecord) -> tuple[int, datetime, str]:
    step = rec.step if rec.step is not None else -1
    return (step, _to_utc(rec.created_at), rec.key)


def _ephemeral_sort_key_oldest_first(rec: ArtifactRecord) -> tuple[datetime, int, str]:
    step = rec.step if rec.step is not None else -1
    return (_to_utc(rec.created_at), step, rec.key)


def _stream_copy_and_hash(src_path: Path, dst_path: Path) -> tuple[str, int]:
    """Stream copy `src_path` to a temp file next to `dst_path`, fsync, replace, and hash."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst_path.name}.", suffix=".tmp", dir=dst_path.parent
    )
    tmp_path = Path(tmp_name)
    hasher = hashlib.sha256()
    total = 0
    try:
        with src_path.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
            while True:
                chunk = src_fh.read(_STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                dst_fh.write(chunk)
                hasher.update(chunk)
                total += len(chunk)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return hasher.hexdigest(), total


class LocalArtifactStore:
    """Filesystem-backed atomic artifact store with JSON sidecar manifests.

    Each stored artifact writes `<artifact>.reishi_meta.json` atomically next to the payload
    so retention policy, run ownership, step, and SHA-256 survive restarts and enable emergency
    disk GC without querying a database.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve_artifact_path(self, key: str) -> tuple[str, Path]:
        norm_key = _validate_key(key)
        candidate = (self.root / PurePosixPath(norm_key)).resolve()
        if candidate == self.root or not candidate.is_relative_to(self.root):
            raise InvalidArtifactKeyError(
                f"Artifact key escapes store root {self.root}: {key!r}"
            )
        return norm_key, candidate

    @staticmethod
    def _manifest_path(artifact_path: Path) -> Path:
        return artifact_path.with_name(f"{artifact_path.name}{MANIFEST_SUFFIX}")

    def _write_manifest(self, artifact_path: Path, record: ArtifactRecord) -> None:
        manifest_path = self._manifest_path(artifact_path)
        atomic_write_text(manifest_path, record.model_dump_json(indent=2))

    def _load_manifest(self, artifact_path: Path) -> ArtifactRecord | None:
        manifest_path = self._manifest_path(artifact_path)
        if not manifest_path.is_file():
            return None
        return ArtifactRecord.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    def _guard_overwrite(self, norm_key: str, target: Path, *, overwrite_permanent: bool) -> None:
        existing = self._load_manifest(target)
        if (
            existing is not None
            and existing.retention_policy == RetentionPolicy.FRONTIER_PERMANENT
            and not overwrite_permanent
        ):
            raise ProtectedArtifactError(
                f"Refusing to overwrite frontier_permanent artifact '{norm_key}' "
                "without overwrite_permanent=True."
            )

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        retention_policy: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        run_id: str | None = None,
        step: int | None = None,
        kind: str = "generic",
        metadata: dict[str, Any] | None = None,
        overwrite_permanent: bool = False,
    ) -> ArtifactRecord:
        norm_key, target = self._resolve_artifact_path(key)
        self._guard_overwrite(norm_key, target, overwrite_permanent=overwrite_permanent)
        expected_sha = hashlib.sha256(data).hexdigest()
        expected_size = len(data)

        atomic_write_bytes(target, data)
        actual_sha, actual_size = _sha256_file(target)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise ArtifactIntegrityError(
                f"Post-write verification failed for '{norm_key}': "
                f"expected ({expected_size}B, {expected_sha}), got ({actual_size}B, {actual_sha})."
            )

        record = ArtifactRecord(
            key=norm_key,
            uri=target.as_uri(),
            sha256=actual_sha,
            size_bytes=actual_size,
            retention_policy=retention_policy,
            run_id=run_id,
            step=step,
            kind=kind,
            created_at=datetime.now(UTC),
            metadata=dict(metadata) if metadata else {},
        )
        self._write_manifest(target, record)
        return record

    def put_file(
        self,
        key: str,
        source_path: Path,
        *,
        retention_policy: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        run_id: str | None = None,
        step: int | None = None,
        kind: str = "generic",
        metadata: dict[str, Any] | None = None,
        overwrite_permanent: bool = False,
    ) -> ArtifactRecord:
        norm_key, target = self._resolve_artifact_path(key)
        self._guard_overwrite(norm_key, target, overwrite_permanent=overwrite_permanent)
        src = source_path.expanduser().resolve()
        if not src.is_file():
            raise ArtifactNotFoundError(f"Source file does not exist: {src}")

        digest, size_bytes = _stream_copy_and_hash(src, target)
        actual_sha, actual_size = _sha256_file(target)
        if actual_size != size_bytes or actual_sha != digest:
            raise ArtifactIntegrityError(
                f"Post-write verification failed for '{norm_key}': "
                f"expected ({size_bytes}B, {digest}), got ({actual_size}B, {actual_sha})."
            )

        record = ArtifactRecord(
            key=norm_key,
            uri=target.as_uri(),
            sha256=actual_sha,
            size_bytes=actual_size,
            retention_policy=retention_policy,
            run_id=run_id,
            step=step,
            kind=kind,
            created_at=datetime.now(UTC),
            metadata=dict(metadata) if metadata else {},
        )
        self._write_manifest(target, record)
        return record

    def get_bytes(self, key: str, *, verify_sha256: str | None = None) -> bytes:
        norm_key, target = self._resolve_artifact_path(key)
        if not target.is_file():
            raise ArtifactNotFoundError(f"Artifact not found: '{norm_key}'")

        data = target.read_bytes()
        expected = verify_sha256
        if expected is None:
            record = self._load_manifest(target)
            expected = record.sha256 if record is not None else None

        if expected is not None:
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected.lower():
                raise ArtifactIntegrityError(
                    f"Integrity check failed for '{norm_key}': "
                    f"expected sha256={expected.lower()}, got {actual}."
                )
        return data

    def read_to_path(
        self, key: str, dest_path: Path, *, verify_sha256: str | None = None
    ) -> Path:
        norm_key, target = self._resolve_artifact_path(key)
        if not target.is_file():
            raise ArtifactNotFoundError(f"Artifact not found: '{norm_key}'")

        expected = verify_sha256
        if expected is None:
            record = self._load_manifest(target)
            expected = record.sha256 if record is not None else None

        dest = dest_path.expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        try:
            with target.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
                while True:
                    chunk = src_fh.read(_STREAM_CHUNK_SIZE)
                    if not chunk:
                        break
                    dst_fh.write(chunk)
                    hasher.update(chunk)
                dst_fh.flush()
                os.fsync(dst_fh.fileno())
            actual = hasher.hexdigest()
            if expected is not None and actual != expected.lower():
                raise ArtifactIntegrityError(
                    f"Integrity check failed for '{norm_key}': "
                    f"expected sha256={expected.lower()}, got {actual}."
                )
            os.replace(tmp_path, dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return dest

    def verify(self, key: str, expected_sha256: str | None = None) -> bool:
        _, target = self._resolve_artifact_path(key)
        if not target.is_file():
            return False

        expected = expected_sha256
        if expected is None:
            record = self._load_manifest(target)
            expected = record.sha256 if record is not None else None
        if expected is None:
            return False

        actual, _ = _sha256_file(target)
        return actual == expected.lower()

    def set_retention_policy(self, key: str, policy: RetentionPolicy) -> ArtifactRecord:
        norm_key, target = self._resolve_artifact_path(key)
        if not target.is_file():
            raise ArtifactNotFoundError(f"Artifact not found: '{norm_key}'")
        record = self._load_manifest(target)
        if record is None:
            raise ArtifactNotFoundError(f"Manifest not found for artifact: '{norm_key}'")
        updated = record.model_copy(update={"retention_policy": policy})
        self._write_manifest(target, updated)
        return updated

    def list_artifacts(
        self,
        *,
        prefix: str = "",
        run_id: str | None = None,
        retention_policy: RetentionPolicy | None = None,
    ) -> list[ArtifactRecord]:
        norm_prefix = _validate_prefix(prefix)
        records: list[ArtifactRecord] = []
        for manifest_path in self.root.rglob(f"*{MANIFEST_SUFFIX}"):
            if not manifest_path.is_file():
                continue
            artifact_name = manifest_path.name[: -len(MANIFEST_SUFFIX)]
            artifact_path = manifest_path.with_name(artifact_name)
            if not artifact_path.is_file():
                continue
            record = ArtifactRecord.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if norm_prefix and not record.key.startswith(norm_prefix):
                continue
            if run_id is not None and record.run_id != run_id:
                continue
            if retention_policy is not None and record.retention_policy != retention_policy:
                continue
            records.append(record)
        records.sort(key=lambda r: r.key)
        return records

    def delete(self, key: str, *, allow_permanent: bool = False) -> bool:
        norm_key, target = self._resolve_artifact_path(key)
        record = self._load_manifest(target)
        if (
            record is not None
            and record.retention_policy == RetentionPolicy.FRONTIER_PERMANENT
            and not allow_permanent
        ):
            raise ProtectedArtifactError(
                f"Refusing to delete frontier_permanent artifact '{norm_key}' "
                "without allow_permanent=True."
            )

        existed = target.exists()
        if existed:
            target.unlink()
        manifest_path = self._manifest_path(target)
        if manifest_path.exists():
            manifest_path.unlink()
        return existed

    def prune_ephemeral_checkpoints(self, run_id: str, keep_latest: int = 2) -> GCReport:
        if keep_latest < 0:
            raise ValueError("keep_latest must be >= 0.")

        run_records = self.list_artifacts(run_id=run_id)
        ephemeral_ckpts: list[ArtifactRecord] = []
        preserved: list[str] = []

        for rec in run_records:
            if rec.kind != "checkpoint":
                preserved.append(rec.key)
            elif rec.retention_policy == RetentionPolicy.EPHEMERAL:
                ephemeral_ckpts.append(rec)
            else:
                preserved.append(rec.key)

        ephemeral_ckpts.sort(key=_checkpoint_sort_key_newest_first, reverse=True)
        to_keep = ephemeral_ckpts[:keep_latest]
        to_delete = ephemeral_ckpts[keep_latest:]

        preserved.extend(rec.key for rec in to_keep)
        deleted: list[str] = []
        reclaimed = 0
        for rec in to_delete:
            if self.delete(rec.key):
                deleted.append(rec.key)
                reclaimed += rec.size_bytes

        return GCReport(
            deleted_keys=deleted,
            reclaimed_bytes=reclaimed,
            preserved_keys=sorted(preserved),
            free_disk_gb_after=_free_disk_gb(self.root),
        )

    def gc_refuted_run_checkpoints(
        self,
        refuted_run_ids: set[str],
        *,
        older_than_hours: float = 24.0,
        now: datetime | None = None,
    ) -> GCReport:
        if older_than_hours < 0.0:
            raise ValueError("older_than_hours must be >= 0.0.")

        if not refuted_run_ids:
            return GCReport(free_disk_gb_after=_free_disk_gb(self.root))

        ref_now = _to_utc(now) if now is not None else datetime.now(UTC)
        cutoff = ref_now - timedelta(hours=older_than_hours)

        deleted: list[str] = []
        preserved: list[str] = []
        reclaimed = 0

        for rec in self.list_artifacts():
            if rec.run_id not in refuted_run_ids:
                continue
            if rec.retention_policy != RetentionPolicy.EPHEMERAL:
                preserved.append(rec.key)
                continue
            if _to_utc(rec.created_at) <= cutoff:
                if self.delete(rec.key):
                    deleted.append(rec.key)
                    reclaimed += rec.size_bytes
            else:
                preserved.append(rec.key)

        return GCReport(
            deleted_keys=deleted,
            reclaimed_bytes=reclaimed,
            preserved_keys=sorted(preserved),
            free_disk_gb_after=_free_disk_gb(self.root),
        )

    def enforce_disk_headroom(
        self,
        min_free_disk_gb: float,
        *,
        current_free_disk_gb: float | None = None,
    ) -> GCReport:
        free_gb = (
            current_free_disk_gb if current_free_disk_gb is not None else _free_disk_gb(self.root)
        )
        all_records = self.list_artifacts()
        ephemeral: list[ArtifactRecord] = []
        preserved: list[str] = []

        for rec in all_records:
            if rec.retention_policy == RetentionPolicy.EPHEMERAL:
                ephemeral.append(rec)
            else:
                preserved.append(rec.key)

        ephemeral.sort(key=_ephemeral_sort_key_oldest_first)
        deleted: list[str] = []
        reclaimed = 0

        idx = 0
        while free_gb < min_free_disk_gb and idx < len(ephemeral):
            rec = ephemeral[idx]
            idx += 1
            if self.delete(rec.key):
                deleted.append(rec.key)
                reclaimed += rec.size_bytes
                if current_free_disk_gb is not None:
                    free_gb += rec.size_bytes / _BYTES_PER_GB
                else:
                    free_gb = _free_disk_gb(self.root)

        preserved.extend(rec.key for rec in ephemeral[idx:])
        return GCReport(
            deleted_keys=deleted,
            reclaimed_bytes=reclaimed,
            preserved_keys=sorted(preserved),
            free_disk_gb_after=free_gb,
        )


class S3ArtifactStore:
    """S3/MinIO-backed artifact store using lazily imported `boto3`.

    Stores sidecar manifests (`<key>.reishi_meta.json`) and object metadata tags alongside each
    object, verifying SHA-256 digests on upload and download.
    """

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        endpoint_url: str | None = None,
        region_name: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
    ) -> None:
        import boto3

        self.bucket = bucket
        self.prefix = _validate_prefix(prefix).strip("/")
        self._endpoint_url = endpoint_url or None
        client_kwargs: dict[str, Any] = {}
        if self._endpoint_url:
            client_kwargs["endpoint_url"] = self._endpoint_url
        if region_name:
            client_kwargs["region_name"] = region_name
        if access_key_id:
            client_kwargs["aws_access_key_id"] = access_key_id
        if secret_access_key:
            client_kwargs["aws_secret_access_key"] = secret_access_key
        self._client = boto3.client("s3", **client_kwargs)

    def _s3_key(self, key: str) -> tuple[str, str]:
        norm_key = _validate_key(key)
        full_key = f"{self.prefix}/{norm_key}" if self.prefix else norm_key
        return norm_key, full_key

    @staticmethod
    def _manifest_s3_key(full_key: str) -> str:
        return f"{full_key}{MANIFEST_SUFFIX}"

    def _uri(self, full_key: str) -> str:
        return f"s3://{self.bucket}/{full_key}"

    @staticmethod
    def _is_not_found_error(exc: Exception) -> bool:
        from botocore.exceptions import ClientError

        if isinstance(exc, ClientError):
            code = str(exc.response.get("Error", {}).get("Code", ""))
            return code in {"404", "NoSuchKey", "NotFound"}
        return False

    @staticmethod
    def _object_metadata(record: ArtifactRecord) -> dict[str, str]:
        meta: dict[str, str] = {
            "sha256": record.sha256,
            "retention_policy": record.retention_policy.value,
            "kind": record.kind,
            "created_at": _to_utc(record.created_at).isoformat(),
        }
        if record.run_id is not None:
            meta["run_id"] = record.run_id
        if record.step is not None:
            meta["step"] = str(record.step)
        return meta

    def _write_manifest(self, full_key: str, record: ArtifactRecord) -> None:
        self._client.put_object(
            Bucket=self.bucket,
            Key=self._manifest_s3_key(full_key),
            Body=record.model_dump_json(indent=2).encode("utf-8"),
            ContentType="application/json",
        )

    def _load_manifest(self, full_key: str) -> ArtifactRecord | None:
        try:
            resp = self._client.get_object(
                Bucket=self.bucket, Key=self._manifest_s3_key(full_key)
            )
            payload: bytes = resp["Body"].read()
            return ArtifactRecord.model_validate_json(payload.decode("utf-8"))
        except Exception as exc:
            if self._is_not_found_error(exc):
                return None
            raise

    def _iter_manifest_keys(self, prefix: str) -> Iterator[str]:
        search_prefix = self.prefix
        if prefix:
            search_prefix = f"{self.prefix}/{prefix}" if self.prefix else prefix
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=search_prefix):
            for obj in page.get("Contents", []):
                obj_key = str(obj["Key"])
                if obj_key.endswith(MANIFEST_SUFFIX):
                    yield obj_key

    def _guard_overwrite(
        self, norm_key: str, full_key: str, *, overwrite_permanent: bool
    ) -> None:
        existing = self._load_manifest(full_key)
        if (
            existing is not None
            and existing.retention_policy == RetentionPolicy.FRONTIER_PERMANENT
            and not overwrite_permanent
        ):
            raise ProtectedArtifactError(
                f"Refusing to overwrite frontier_permanent artifact '{norm_key}' "
                "without overwrite_permanent=True."
            )

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        retention_policy: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        run_id: str | None = None,
        step: int | None = None,
        kind: str = "generic",
        metadata: dict[str, Any] | None = None,
        overwrite_permanent: bool = False,
    ) -> ArtifactRecord:
        norm_key, full_key = self._s3_key(key)
        self._guard_overwrite(norm_key, full_key, overwrite_permanent=overwrite_permanent)
        sha256 = hashlib.sha256(data).hexdigest()
        record = ArtifactRecord(
            key=norm_key,
            uri=self._uri(full_key),
            sha256=sha256,
            size_bytes=len(data),
            retention_policy=retention_policy,
            run_id=run_id,
            step=step,
            kind=kind,
            created_at=datetime.now(UTC),
            metadata=dict(metadata) if metadata else {},
        )
        self._client.put_object(
            Bucket=self.bucket,
            Key=full_key,
            Body=data,
            Metadata=self._object_metadata(record),
        )
        self._write_manifest(full_key, record)
        return record

    def put_file(
        self,
        key: str,
        source_path: Path,
        *,
        retention_policy: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        run_id: str | None = None,
        step: int | None = None,
        kind: str = "generic",
        metadata: dict[str, Any] | None = None,
        overwrite_permanent: bool = False,
    ) -> ArtifactRecord:
        norm_key, full_key = self._s3_key(key)
        self._guard_overwrite(norm_key, full_key, overwrite_permanent=overwrite_permanent)
        src = source_path.expanduser().resolve()
        if not src.is_file():
            raise ArtifactNotFoundError(f"Source file does not exist: {src}")
        sha256, size_bytes = _sha256_file(src)
        record = ArtifactRecord(
            key=norm_key,
            uri=self._uri(full_key),
            sha256=sha256,
            size_bytes=size_bytes,
            retention_policy=retention_policy,
            run_id=run_id,
            step=step,
            kind=kind,
            created_at=datetime.now(UTC),
            metadata=dict(metadata) if metadata else {},
        )
        self._client.upload_file(
            Filename=str(src),
            Bucket=self.bucket,
            Key=full_key,
            ExtraArgs={"Metadata": self._object_metadata(record)},
        )
        self._write_manifest(full_key, record)
        return record

    def get_bytes(self, key: str, *, verify_sha256: str | None = None) -> bytes:
        norm_key, full_key = self._s3_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
        except Exception as exc:
            if self._is_not_found_error(exc):
                raise ArtifactNotFoundError(f"Artifact not found: '{norm_key}'") from exc
            raise
        data: bytes = resp["Body"].read()
        expected = verify_sha256
        if expected is None:
            record = self._load_manifest(full_key)
            expected = record.sha256 if record is not None else resp.get("Metadata", {}).get("sha256")
        if expected is not None:
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected.lower():
                raise ArtifactIntegrityError(
                    f"Integrity check failed for '{norm_key}': "
                    f"expected sha256={expected.lower()}, got {actual}."
                )
        return data

    def read_to_path(
        self, key: str, dest_path: Path, *, verify_sha256: str | None = None
    ) -> Path:
        norm_key, full_key = self._s3_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
        except Exception as exc:
            if self._is_not_found_error(exc):
                raise ArtifactNotFoundError(f"Artifact not found: '{norm_key}'") from exc
            raise

        expected = verify_sha256
        if expected is None:
            record = self._load_manifest(full_key)
            expected = record.sha256 if record is not None else resp.get("Metadata", {}).get("sha256")

        dest = dest_path.expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        body = resp["Body"]
        try:
            with os.fdopen(fd, "wb") as dst_fh:
                while True:
                    chunk: bytes = body.read(_STREAM_CHUNK_SIZE)
                    if not chunk:
                        break
                    dst_fh.write(chunk)
                    hasher.update(chunk)
                dst_fh.flush()
                os.fsync(dst_fh.fileno())
            actual = hasher.hexdigest()
            if expected is not None and actual != expected.lower():
                raise ArtifactIntegrityError(
                    f"Integrity check failed for '{norm_key}': "
                    f"expected sha256={expected.lower()}, got {actual}."
                )
            os.replace(tmp_path, dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return dest

    def verify(self, key: str, expected_sha256: str | None = None) -> bool:
        _, full_key = self._s3_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
        except Exception as exc:
            if self._is_not_found_error(exc):
                return False
            raise

        expected = expected_sha256
        if expected is None:
            record = self._load_manifest(full_key)
            expected = record.sha256 if record is not None else resp.get("Metadata", {}).get("sha256")
        if expected is None:
            return False

        hasher = hashlib.sha256()
        body = resp["Body"]
        while True:
            chunk: bytes = body.read(_STREAM_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
        return hasher.hexdigest() == expected.lower()

    def set_retention_policy(self, key: str, policy: RetentionPolicy) -> ArtifactRecord:
        norm_key, full_key = self._s3_key(key)
        record = self._load_manifest(full_key)
        if record is None:
            raise ArtifactNotFoundError(f"Manifest not found for artifact: '{norm_key}'")
        updated = record.model_copy(update={"retention_policy": policy})
        self._write_manifest(full_key, updated)
        return updated

    def list_artifacts(
        self,
        *,
        prefix: str = "",
        run_id: str | None = None,
        retention_policy: RetentionPolicy | None = None,
    ) -> list[ArtifactRecord]:
        norm_prefix = _validate_prefix(prefix)
        records: list[ArtifactRecord] = []
        for manifest_key in self._iter_manifest_keys(norm_prefix):
            resp = self._client.get_object(Bucket=self.bucket, Key=manifest_key)
            payload: bytes = resp["Body"].read()
            record = ArtifactRecord.model_validate_json(payload.decode("utf-8"))
            if norm_prefix and not record.key.startswith(norm_prefix):
                continue
            if run_id is not None and record.run_id != run_id:
                continue
            if retention_policy is not None and record.retention_policy != retention_policy:
                continue
            records.append(record)
        records.sort(key=lambda r: r.key)
        return records

    def delete(self, key: str, *, allow_permanent: bool = False) -> bool:
        norm_key, full_key = self._s3_key(key)
        record = self._load_manifest(full_key)
        if (
            record is not None
            and record.retention_policy == RetentionPolicy.FRONTIER_PERMANENT
            and not allow_permanent
        ):
            raise ProtectedArtifactError(
                f"Refusing to delete frontier_permanent artifact '{norm_key}' "
                "without allow_permanent=True."
            )
        existed = False
        try:
            self._client.head_object(Bucket=self.bucket, Key=full_key)
            existed = True
        except Exception as exc:
            if not self._is_not_found_error(exc):
                raise
        self._client.delete_object(Bucket=self.bucket, Key=full_key)
        self._client.delete_object(Bucket=self.bucket, Key=self._manifest_s3_key(full_key))
        return existed

    def prune_ephemeral_checkpoints(self, run_id: str, keep_latest: int = 2) -> GCReport:
        if keep_latest < 0:
            raise ValueError("keep_latest must be >= 0.")
        ephemeral_ckpts: list[ArtifactRecord] = []
        preserved: list[str] = []
        for rec in self.list_artifacts(run_id=run_id):
            if rec.kind != "checkpoint" or rec.retention_policy != RetentionPolicy.EPHEMERAL:
                preserved.append(rec.key)
            else:
                ephemeral_ckpts.append(rec)
        ephemeral_ckpts.sort(key=_checkpoint_sort_key_newest_first, reverse=True)
        to_keep = ephemeral_ckpts[:keep_latest]
        to_delete = ephemeral_ckpts[keep_latest:]
        preserved.extend(rec.key for rec in to_keep)
        deleted: list[str] = []
        reclaimed = 0
        for rec in to_delete:
            if self.delete(rec.key):
                deleted.append(rec.key)
                reclaimed += rec.size_bytes
        return GCReport(
            deleted_keys=deleted,
            reclaimed_bytes=reclaimed,
            preserved_keys=sorted(preserved),
            free_disk_gb_after=None,
        )

    def gc_refuted_run_checkpoints(
        self,
        refuted_run_ids: set[str],
        *,
        older_than_hours: float = 24.0,
        now: datetime | None = None,
    ) -> GCReport:
        if older_than_hours < 0.0:
            raise ValueError("older_than_hours must be >= 0.0.")
        if not refuted_run_ids:
            return GCReport(free_disk_gb_after=None)
        ref_now = _to_utc(now) if now is not None else datetime.now(UTC)
        cutoff = ref_now - timedelta(hours=older_than_hours)
        deleted: list[str] = []
        preserved: list[str] = []
        reclaimed = 0
        for rec in self.list_artifacts():
            if rec.run_id not in refuted_run_ids:
                continue
            if rec.retention_policy != RetentionPolicy.EPHEMERAL:
                preserved.append(rec.key)
            elif _to_utc(rec.created_at) <= cutoff:
                if self.delete(rec.key):
                    deleted.append(rec.key)
                    reclaimed += rec.size_bytes
            else:
                preserved.append(rec.key)
        return GCReport(
            deleted_keys=deleted,
            reclaimed_bytes=reclaimed,
            preserved_keys=sorted(preserved),
            free_disk_gb_after=None,
        )

    def enforce_disk_headroom(
        self,
        min_free_disk_gb: float,
        *,
        current_free_disk_gb: float | None = None,
    ) -> GCReport:
        all_records = self.list_artifacts()
        if current_free_disk_gb is None:
            return GCReport(
                preserved_keys=sorted(r.key for r in all_records),
                free_disk_gb_after=None,
            )
        free_gb = current_free_disk_gb
        ephemeral: list[ArtifactRecord] = []
        preserved: list[str] = []
        for rec in all_records:
            if rec.retention_policy == RetentionPolicy.EPHEMERAL:
                ephemeral.append(rec)
            else:
                preserved.append(rec.key)
        ephemeral.sort(key=_ephemeral_sort_key_oldest_first)
        deleted: list[str] = []
        reclaimed = 0
        idx = 0
        while free_gb < min_free_disk_gb and idx < len(ephemeral):
            rec = ephemeral[idx]
            idx += 1
            if self.delete(rec.key):
                deleted.append(rec.key)
                reclaimed += rec.size_bytes
                free_gb += rec.size_bytes / _BYTES_PER_GB
        preserved.extend(rec.key for rec in ephemeral[idx:])
        return GCReport(
            deleted_keys=deleted,
            reclaimed_bytes=reclaimed,
            preserved_keys=sorted(preserved),
            free_disk_gb_after=free_gb,
        )


def create_artifact_store(
    cfg: ReishiConfig, base_dir: Path | None = None
) -> LocalArtifactStore | S3ArtifactStore:
    """Instantiate the configured artifact store (`LocalArtifactStore` or `S3ArtifactStore`).

    In `StorageMode.LOCAL`, always returns `LocalArtifactStore` (even when `remote_uri` is
    pre-populated as in `config/reishi.example.toml`). In `StorageMode.REMOTE`, requires a
    valid `s3://<bucket>/...` `remote_uri` and returns `S3ArtifactStore`.
    """
    if cfg.profile.mode == StorageMode.LOCAL:
        root = resolve_path(cfg.artifact_store.local_root, base_dir=base_dir)
        return LocalArtifactStore(root)

    remote_uri = cfg.artifact_store.remote_uri.strip()
    if not remote_uri.startswith("s3://"):
        raise InvalidArtifactKeyError(
            "StorageMode.REMOTE requires artifact_store.remote_uri to be an 's3://<bucket>/...' URI; "
            f"got {remote_uri!r}."
        )
    parsed = urlparse(remote_uri)
    bucket = parsed.netloc
    if not bucket:
        raise InvalidArtifactKeyError(f"Invalid S3 remote_uri (missing bucket): {remote_uri!r}")
    prefix = parsed.path.lstrip("/")
    return S3ArtifactStore(
        bucket=bucket,
        prefix=prefix,
        endpoint_url=cfg.analytics_db.s3_endpoint or None,
        region_name=cfg.analytics_db.s3_region or None,
        access_key_id=cfg.resolve_secret(cfg.analytics_db.s3_access_key_env, base_dir=base_dir),
        secret_access_key=cfg.resolve_secret(cfg.analytics_db.s3_secret_key_env, base_dir=base_dir),
    )
