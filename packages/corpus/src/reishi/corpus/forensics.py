"""Bad-batch forensics index backed by cross-OS WAL-mode SQLite."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.provenance import compute_sha256_hex


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BatchDocumentRef(_StrictModel):
    """Pointer to a single document slice inside a recorded training batch."""

    doc_id: str = Field(min_length=1)
    shard_uri: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    byte_offset: int = Field(default=0, ge=0)
    byte_length: int = Field(default=0, ge=0)
    token_count: int = Field(default=0, ge=0)
    quality_score: float | None = None
    mean_nll: float | None = None
    has_nonfinite_nll: bool = False


class BatchManifest(_StrictModel):
    """Immutable manifest linking `(run_id, step)` and deterministic `batch_hash` to documents."""

    run_id: str = Field(min_length=1)
    step: int = Field(ge=0)
    batch_hash: str = Field(min_length=1)
    documents: list[BatchDocumentRef]
    total_tokens: int = Field(ge=0)


def _sanitize_doc_for_storage(doc: BatchDocumentRef) -> BatchDocumentRef:
    """Ensure persisted JSON is strict RFC 8259 (no NaN/Infinity) without losing suspect flags."""
    updates: dict[str, object] = {}
    if doc.mean_nll is not None and not math.isfinite(doc.mean_nll):
        if math.isnan(doc.mean_nll) or doc.mean_nll == math.inf:
            updates["has_nonfinite_nll"] = True
        updates["mean_nll"] = None
    if doc.quality_score is not None and not math.isfinite(doc.quality_score):
        updates["quality_score"] = None
    return doc.model_copy(update=updates) if updates else doc


def _strict_canonical_json(data: object) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _rank_suspect_documents_key(
    doc: BatchDocumentRef,
) -> tuple[int, float, int, float, int, str]:
    is_nonfinite_suspect = doc.has_nonfinite_nll or (
        doc.mean_nll is not None and (math.isnan(doc.mean_nll) or doc.mean_nll == math.inf)
    )
    if is_nonfinite_suspect:
        nll_tier = 0
        nll_key = 0.0
    elif doc.mean_nll is not None and math.isfinite(doc.mean_nll):
        nll_tier = 1
        nll_key = -doc.mean_nll
    else:
        nll_tier = 2
        nll_key = 0.0

    has_quality = (
        0 if (doc.quality_score is not None and math.isfinite(doc.quality_score)) else 1
    )
    quality_key = (
        doc.quality_score if (has_quality == 0 and doc.quality_score is not None) else 0.0
    )
    return (nll_tier, nll_key, has_quality, quality_key, -doc.token_count, doc.doc_id)


def _deserialize_manifest(row: sqlite3.Row) -> BatchManifest:
    raw_docs = json.loads(row["documents_json"])
    docs = [BatchDocumentRef.model_validate(item) for item in raw_docs]
    return BatchManifest(
        run_id=str(row["run_id"]),
        step=int(row["step"]),
        batch_hash=str(row["batch_hash"]),
        documents=docs,
        total_tokens=int(row["total_tokens"]),
    )


class BadBatchForensicsIndex:
    """SQLite-backed index for instant O(log N) lookup of spike-step batch documents."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "batch_forensics.db"
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_manifests (
                    run_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    batch_hash TEXT NOT NULL,
                    documents_json TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    PRIMARY KEY (run_id, step)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_batch_manifests_hash
                ON batch_manifests (batch_hash)
                """
            )

    def record_batch(
        self,
        run_id: str,
        step: int,
        documents: Sequence[BatchDocumentRef],
    ) -> BatchManifest:
        """Persist a batch manifest with deterministic SHA-256 `batch_hash`."""
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")

        doc_list = [_sanitize_doc_for_storage(doc) for doc in documents]
        docs_payload = [doc.model_dump(mode="json") for doc in doc_list]
        batch_hash = compute_sha256_hex(_strict_canonical_json({"documents": docs_payload}))
        documents_json = _strict_canonical_json(docs_payload)
        total_tokens = sum(doc.token_count for doc in doc_list)

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO batch_manifests
                    (run_id, step, batch_hash, documents_json, total_tokens)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, step, batch_hash, documents_json, total_tokens),
            )

        return BatchManifest(
            run_id=run_id,
            step=step,
            batch_hash=batch_hash,
            documents=doc_list,
            total_tokens=total_tokens,
        )

    def lookup_by_step(self, run_id: str, step: int) -> BatchManifest | None:
        """Return the batch manifest for `(run_id, step)`, or `None` if absent."""
        cur = self._conn.execute(
            """
            SELECT run_id, step, batch_hash, documents_json, total_tokens
            FROM batch_manifests
            WHERE run_id = ? AND step = ?
            """,
            (run_id, step),
        )
        row = cur.fetchone()
        return _deserialize_manifest(row) if row is not None else None

    def lookup_by_hash(self, batch_hash: str) -> BatchManifest | None:
        """Return a batch manifest matching `batch_hash`, or `None` if absent."""
        cur = self._conn.execute(
            """
            SELECT run_id, step, batch_hash, documents_json, total_tokens
            FROM batch_manifests
            WHERE batch_hash = ?
            ORDER BY run_id, step
            LIMIT 1
            """,
            (batch_hash,),
        )
        row = cur.fetchone()
        return _deserialize_manifest(row) if row is not None else None

    @staticmethod
    def rank_suspect_documents(
        manifest: BatchManifest,
        *,
        top_k: int = 5,
    ) -> list[BatchDocumentRef]:
        """Rank likely offending documents in a spike batch.

        Ordering: highest `mean_nll` first, then lowest `quality_score`, then largest `token_count`.
        """
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if top_k == 0 or not manifest.documents:
            return []
        ranked = sorted(manifest.documents, key=_rank_suspect_documents_key)
        return ranked[:top_k]

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        self._conn.close()

    def __enter__(self) -> BadBatchForensicsIndex:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
