"""Lock-free Parquet telemetry spool writer and atomic publisher/sync flusher."""

from __future__ import annotations

import logging
import os
import secrets
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import resolve_path
from reishi.storage.parquet_schemas import (
    TABLE_PARTITION_KEY,
    TELEMETRY_TABLE_SCHEMAS,
    get_table_schema,
    normalize_rows_to_table,
)

logger = logging.getLogger(__name__)

# Critical tables that must NEVER be dropped or downsampled under spool backpressure.
CRITICAL_TABLES: frozenset[str] = frozenset({"step_metrics", "eval_results", "loss_anomalies"})
DOWNSAMPLE_TARGET_TABLE = "layer_metrics"

ParquetCompression = Literal["none", "snappy", "gzip", "lzo", "brotli", "lz4", "zstd"]


def _validate_partition_value(partition_key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Partition key '{partition_key}' must be a non-empty string, got {value!r}")
    if value in {".", ".."} or any(sep in value for sep in ("/", "\\", "=", "\x00")):
        raise ValueError(f"Unsafe partition value for '{partition_key}': {value!r}")
    return value


def _dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for path in root.rglob("*.parquet"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # A concurrent flusher removed the segment while scanning.
            continue
    return total


def _atomic_write_parquet(
    target_path: Path,
    table_name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    compression: ParquetCompression,
    row_group_size: int,
) -> int:
    arrow_table = normalize_rows_to_table(table_name, rows)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=target_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            pq.write_table(
                arrow_table,
                fh,
                compression=compression,
                row_group_size=row_group_size,
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path.stat().st_size


def _atomic_copy_and_verify_parquet(src: Path, dest: Path) -> int:
    expected_size = src.stat().st_size
    data = src.read_bytes()
    if len(data) != expected_size:
        raise OSError(f"Spool file changed size during read: {src}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    actual_size = dest.stat().st_size
    if actual_size != expected_size:
        raise OSError(
            f"Published Parquet size mismatch for {dest}: expected {expected_size}, got {actual_size}"
        )
    # Verify Parquet footer integrity before allowing spool deletion.
    pq.read_metadata(dest)
    return actual_size


class FlushReport(BaseModel):
    """Summary returned by `TelemetrySpoolFlusher.flush_once()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    files_flushed: int = 0
    bytes_flushed: int = 0
    failed_files: list[str] = Field(default_factory=list)


class ParquetTelemetryWriter:
    """Lock-free multi-writer Parquet telemetry sink with spool backpressure protection.

    Emits immutable Hive-partitioned ZSTD Parquet segments to:
        `<spool_dir>/<table_name>/<partition_key>=<partition_val>/part_<seq:06d>_<pid>_<rand>.parquet`
    using write-to-temp + `fsync` + `os.replace` so readers never observe partial files.
    """

    def __init__(
        self,
        spool_dir: Path,
        *,
        max_spool_bytes: int | None = None,
        max_spool_gb: float = 20.0,
        row_group_size: int = 4096,
        downsample_layer_metrics_on_backpressure: bool = True,
        downsample_factor: int = 4,
        compression: ParquetCompression = "zstd",
    ) -> None:
        if row_group_size <= 0:
            raise ValueError("row_group_size must be > 0")
        if downsample_factor < 2:
            raise ValueError("downsample_factor must be >= 2")
        if max_spool_bytes is not None:
            if max_spool_bytes <= 0:
                raise ValueError("max_spool_bytes must be > 0")
            self._max_spool_bytes = max_spool_bytes
        else:
            if max_spool_gb <= 0:
                raise ValueError("max_spool_gb must be > 0")
            self._max_spool_bytes = int(max_spool_gb * (1024**3))

        self.spool_dir = spool_dir.resolve()
        self.row_group_size = row_group_size
        self.downsample_layer_metrics_on_backpressure = downsample_layer_metrics_on_backpressure
        self.downsample_factor = downsample_factor
        self.compression = compression

        self._buffers: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._seq: int = 0
        self._layer_metrics_seen: int = 0
        self._cached_spool_bytes: int | None = _dir_bytes(self.spool_dir)

        self.downsampled_rows: int = 0
        self.backpressure_active: bool = self._cached_spool_bytes >= self._max_spool_bytes
        self.written_files: int = 0
        self.written_rows: int = 0

    @classmethod
    def from_config(
        cls,
        cfg: ReishiConfig,
        base_dir: Path | None = None,
        *,
        max_spool_bytes: int | None = None,
    ) -> ParquetTelemetryWriter:
        sync = cfg.telemetry_sync
        return cls(
            spool_dir=resolve_path(sync.spool_dir, base_dir),
            max_spool_bytes=max_spool_bytes,
            max_spool_gb=sync.max_spool_gb,
            row_group_size=sync.parquet_row_group_size,
            downsample_layer_metrics_on_backpressure=sync.downsample_layer_metrics_on_backpressure,
        )

    @property
    def max_spool_bytes(self) -> int:
        return self._max_spool_bytes

    def spool_bytes(self, *, refresh: bool = True) -> int:
        if refresh or self._cached_spool_bytes is None:
            self._cached_spool_bytes = _dir_bytes(self.spool_dir)
        return self._cached_spool_bytes

    def _is_under_backpressure(self, *, refresh: bool = False) -> bool:
        current = self.spool_bytes(refresh=refresh)
        active = current >= self._max_spool_bytes
        self.backpressure_active = active
        return active

    def write_row(self, table_name: str, row: Mapping[str, Any]) -> None:
        self.write_rows(table_name, (row,))

    def write_rows(self, table_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
        schema = get_table_schema(table_name)
        valid_cols = set(schema.names)
        partition_key = TABLE_PARTITION_KEY[table_name]
        if not rows:
            return

        check_backpressure = (
            table_name == DOWNSAMPLE_TARGET_TABLE
            and self.downsample_layer_metrics_on_backpressure
        )
        under_pressure = (
            self._is_under_backpressure(refresh=True) if check_backpressure else False
        )

        # Validate partition key & schema shape early before buffering.
        for row in rows:
            if partition_key not in row:
                raise ValueError(
                    f"Table '{table_name}' row missing partition key '{partition_key}'"
                )
            unknown = sorted(set(row.keys()) - valid_cols)
            if unknown:
                raise ValueError(
                    f"Table '{table_name}' row contains unknown column(s): {unknown}"
                )
            partition_val = _validate_partition_value(partition_key, row[partition_key])

            if check_backpressure and under_pressure:
                idx = self._layer_metrics_seen
                self._layer_metrics_seen += 1
                if idx % self.downsample_factor != 0:
                    self.downsampled_rows += 1
                    continue

            buf_key = (table_name, partition_val)
            buf = self._buffers[buf_key]
            buf.append(dict(row))
            if len(buf) >= self.row_group_size:
                self._flush_group(table_name, partition_val)
                if check_backpressure:
                    under_pressure = self.backpressure_active

    def _next_segment_path(self, table_name: str, partition_val: str) -> Path:
        partition_key = TABLE_PARTITION_KEY[table_name]
        self._seq += 1
        rand_hex = secrets.token_hex(4)
        filename = f"part_{self._seq:06d}_{os.getpid()}_{rand_hex}.parquet"
        return self.spool_dir / table_name / f"{partition_key}={partition_val}" / filename

    def _flush_group(self, table_name: str, partition_val: str) -> Path | None:
        buf_key = (table_name, partition_val)
        rows = self._buffers.get(buf_key)
        if not rows:
            return None

        target_path = self._next_segment_path(table_name, partition_val)
        size = _atomic_write_parquet(
            target_path,
            table_name,
            rows,
            compression=self.compression,
            row_group_size=self.row_group_size,
        )
        n_rows = len(rows)
        del self._buffers[buf_key]
        self.written_files += 1
        self.written_rows += n_rows
        if self._cached_spool_bytes is not None:
            self._cached_spool_bytes += size
        self.backpressure_active = (
            self._cached_spool_bytes is not None
            and self._cached_spool_bytes >= self._max_spool_bytes
        )
        return target_path

    def flush_table(self, table_name: str) -> list[Path]:
        get_table_schema(table_name)
        keys = [k for k in list(self._buffers) if k[0] == table_name]
        written: list[Path] = []
        for tbl, part_val in keys:
            path = self._flush_group(tbl, part_val)
            if path is not None:
                written.append(path)
        return written

    def flush(self) -> list[Path]:
        written: list[Path] = []
        for tbl, part_val in list(self._buffers):
            path = self._flush_group(tbl, part_val)
            if path is not None:
                written.append(path)
        return written

    def __enter__(self) -> ParquetTelemetryWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.flush()


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Expected s3://bucket/prefix URI, got {uri!r}")
    return parsed.netloc, parsed.path.strip("/")


class TelemetrySpoolFlusher:
    """Publishes finalized spool Parquet segments to local storage and optional S3/MinIO."""

    def __init__(
        self,
        spool_dir: Path,
        local_parquet_root: Path,
        *,
        remote_parquet_uri: str = "",
        s3_endpoint: str = "",
        s3_region: str = "us-east-1",
        s3_access_key: str | None = None,
        s3_secret_key: str | None = None,
        retry_backoff_max_sec: int = 60,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if retry_backoff_max_sec <= 0:
            raise ValueError("retry_backoff_max_sec must be > 0")
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if remote_parquet_uri:
            _parse_s3_uri(remote_parquet_uri)

        self.spool_dir = spool_dir.resolve()
        self.local_parquet_root = local_parquet_root.resolve()
        self.remote_parquet_uri = remote_parquet_uri.strip()
        self.s3_endpoint = s3_endpoint.strip()
        self.s3_region = s3_region
        self.s3_access_key = s3_access_key
        self.s3_secret_key = s3_secret_key
        self.retry_backoff_max_sec = retry_backoff_max_sec
        self.max_retries = max_retries
        self._sleep_fn = sleep_fn
        self._s3_client: Any | None = None

    @classmethod
    def from_config(
        cls,
        cfg: ReishiConfig,
        base_dir: Path | None = None,
    ) -> TelemetrySpoolFlusher:
        analytics = cfg.analytics_db
        sync = cfg.telemetry_sync
        if cfg.profile.mode == StorageMode.LOCAL:
            remote_uri = ""
        elif cfg.profile.mode == StorageMode.REMOTE:
            remote_uri = analytics.remote_parquet_uri.strip()
            if not remote_uri:
                raise ValueError(
                    "analytics_db.remote_parquet_uri must be a valid s3:// URI when profile.mode='remote'"
                )
            _parse_s3_uri(remote_uri)
        else:
            raise ValueError(f"Unsupported storage mode: {cfg.profile.mode!r}")

        return cls(
            spool_dir=resolve_path(sync.spool_dir, base_dir),
            local_parquet_root=resolve_path(analytics.local_parquet_root, base_dir),
            remote_parquet_uri=remote_uri,
            s3_endpoint=analytics.s3_endpoint,
            s3_region=analytics.s3_region,
            s3_access_key=cfg.resolve_secret(analytics.s3_access_key_env, base_dir=base_dir),
            s3_secret_key=cfg.resolve_secret(analytics.s3_secret_key_env, base_dir=base_dir),
            retry_backoff_max_sec=sync.retry_backoff_max_sec,
        )

    def _build_s3_client(self) -> Any:
        if self._s3_client is not None:
            return self._s3_client
        import boto3  # Lazy import so S3 stays an optional dependency.

        kwargs: dict[str, Any] = {"region_name": self.s3_region}
        if self.s3_endpoint:
            kwargs["endpoint_url"] = self.s3_endpoint
        if self.s3_access_key and self.s3_secret_key:
            kwargs["aws_access_key_id"] = self.s3_access_key
            kwargs["aws_secret_access_key"] = self.s3_secret_key
        self._s3_client = boto3.client("s3", **kwargs)
        return self._s3_client

    def _upload_with_backoff(self, src: Path, rel_posix: str) -> None:
        bucket, prefix = _parse_s3_uri(self.remote_parquet_uri)
        object_key = f"{prefix}/{rel_posix}" if prefix else rel_posix
        client = self._build_s3_client()

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                client.upload_file(str(src), bucket, object_key)
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = min(float(2**attempt), float(self.retry_backoff_max_sec))
                self._sleep_fn(delay)
        assert last_exc is not None
        raise last_exc

    def _discover_finalized_segments(self) -> list[Path]:
        if not self.spool_dir.exists():
            return []
        candidates: list[Path] = []
        for path in sorted(self.spool_dir.rglob("*.parquet")):
            if not path.is_file():
                continue
            # Strictly ignore temporary files and hidden dotfiles.
            if path.name.startswith(".") or path.name.endswith(".tmp"):
                continue
            rel = path.relative_to(self.spool_dir)
            if len(rel.parts) < 3 or rel.parts[0] not in TELEMETRY_TABLE_SCHEMAS:
                continue
            candidates.append(path)
        return candidates

    def flush_once(self) -> FlushReport:
        files_flushed = 0
        bytes_flushed = 0
        failed_files: list[str] = []

        for src in self._discover_finalized_segments():
            rel = src.relative_to(self.spool_dir)
            rel_posix = rel.as_posix()
            try:
                dest = self.local_parquet_root / rel
                published_bytes = _atomic_copy_and_verify_parquet(src, dest)
                if self.remote_parquet_uri:
                    self._upload_with_backoff(dest, rel_posix)
                src.unlink(missing_ok=True)
                files_flushed += 1
                bytes_flushed += published_bytes
            except Exception:
                logger.exception("Failed to flush spool segment %s", rel_posix)
                failed_files.append(rel_posix)

        return FlushReport(
            files_flushed=files_flushed,
            bytes_flushed=bytes_flushed,
            failed_files=failed_files,
        )
