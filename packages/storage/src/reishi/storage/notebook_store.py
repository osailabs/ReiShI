"""Layer 1 shared nbformat 4.5 notebook persistence helpers for API, MCP, and Colab sessions."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from reishi.common.config import ReishiConfig
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy
from reishi.storage.database import DatabaseManager
from reishi.storage.models import Notebook


def _to_nb_source(text: str) -> list[str]:
    if not text:
        return []
    return text.splitlines(keepends=True)


def _from_nb_source(raw: Any) -> str:
    if isinstance(raw, list):
        return "".join(str(line) for line in raw)
    return str(raw) if raw is not None else ""


def build_nbformat_v45(
    cells: Sequence[Mapping[str, Any]],
    *,
    kernel_target: str,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a valid nbformat 4.5 JSON dictionary."""
    nb_cells: list[dict[str, Any]] = []
    for cell in cells:
        cell_type = str(cell.get("cell_type") or "code")
        source = str(cell.get("source") or "")
        entry: dict[str, Any] = {
            "id": str(cell.get("id") or uuid.uuid4().hex[:12]),
            "cell_type": cell_type,
            "metadata": dict(cell.get("metadata") or {}),
            "source": _to_nb_source(source),
        }
        if cell_type == "code":
            entry["execution_count"] = cell.get("execution_count")
            entry["outputs"] = list(cell.get("outputs") or [])
        nb_cells.append(entry)

    metadata: dict[str, Any] = {
        "kernelspec": {
            "display_name": f"ReiShI ({kernel_target})",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
        "reishi_kernel_target": kernel_target,
    }
    if extra_metadata:
        metadata["reishi_meta"] = dict(extra_metadata)

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": metadata,
        "cells": nb_cells,
    }


def make_stream_outputs(
    stdout: str,
    stderr: str,
    *,
    image_png_base64: str | None = None,
) -> list[dict[str, Any]]:
    """Build standard nbformat 4.5 cell outputs from stdout, stderr, and optional PNG."""
    outputs: list[dict[str, Any]] = []
    if stdout:
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": _to_nb_source(stdout),
            }
        )
    if stderr:
        outputs.append(
            {
                "output_type": "stream",
                "name": "stderr",
                "text": _to_nb_source(stderr),
            }
        )
    if image_png_base64:
        outputs.append(
            {
                "output_type": "display_data",
                "data": {"image/png": image_png_base64},
                "metadata": {},
            }
        )
    return outputs


def create_notebook_record(
    cfg: ReishiConfig,
    db: DatabaseManager,
    artifact_store: ArtifactStore,
    *,
    title: str,
    notebook_kind: str = "colab_worker",
    kernel_target: str = "local_jupyter",
    cells: Sequence[Mapping[str, Any]],
    linked_experiment_id: str | None = None,
    linked_run_id: str | None = None,
    linked_thread_id: str | None = None,
    summary: str | None = None,
    created_by: str = "operator",
    extra_metadata: Mapping[str, Any] | None = None,
) -> Notebook:
    """Create a `reishi.notebooks` row and persist its nbformat 4.5 `.ipynb` in `ArtifactStore`."""
    notebook_id = str(uuid.uuid4())
    prefix = cfg.notebooks.notebook_artifact_prefix.strip().lstrip("/")
    if prefix and not prefix.endswith("/"):
        prefix = f"{prefix}/"
    artifact_key = f"{prefix}{notebook_id}.ipynb"

    doc = build_nbformat_v45(
        cells,
        kernel_target=kernel_target,
        extra_metadata=extra_metadata,
    )
    payload = json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")
    artifact_store.put_bytes(
        artifact_key,
        payload,
        retention_policy=RetentionPolicy.MILESTONE,
        run_id=linked_run_id,
        kind="notebook",
        metadata={"notebook_id": notebook_id, "title": title, "kernel_target": kernel_target},
    )

    now = datetime.now(UTC)
    with db.session() as sess:
        row = Notebook(
            notebook_id=notebook_id,
            title=title,
            notebook_kind=notebook_kind,
            kernel_target=kernel_target,
            notebook_uri=artifact_key,
            linked_experiment_id=linked_experiment_id,
            linked_run_id=linked_run_id,
            linked_thread_id=linked_thread_id,
            created_by=created_by,
            summary=summary,
            created_at=now,
            updated_at=now,
        )
        sess.add(row)
        sess.flush()
        sess.refresh(row)
        return row


def append_executed_cell_to_notebook(
    db: DatabaseManager,
    artifact_store: ArtifactStore,
    notebook_id: str,
    *,
    source: str,
    cell_type: str = "code",
    stdout: str = "",
    stderr: str = "",
    image_png_base64: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> int:
    """Append an executed cell + outputs to an existing `.ipynb` artifact and update timestamps.

    Returns the 0-based index of the newly appended cell.
    """
    try:
        canonical_id = str(uuid.UUID(notebook_id))
    except ValueError as exc:
        raise LookupError(f"Notebook '{notebook_id}' not found.") from exc

    with db.session() as sess:
        row = sess.get(Notebook, canonical_id)
        if row is None:
            raise LookupError(f"Notebook '{notebook_id}' not found.")
        uri = row.notebook_uri
        kernel_target = row.kernel_target
        linked_run_id = row.linked_run_id
        title = row.title

    raw_bytes = artifact_store.get_bytes(uri)
    doc = json.loads(raw_bytes.decode("utf-8"))
    cells: list[dict[str, Any]] = list(doc.get("cells") or [])

    exec_count: int | None = None
    if cell_type == "code":
        prev_counts = [
            int(c["execution_count"])
            for c in cells
            if c.get("cell_type") == "code" and isinstance(c.get("execution_count"), int)
        ]
        exec_count = (max(prev_counts) + 1) if prev_counts else 1

    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "cell_type": cell_type,
        "metadata": dict(metadata or {}),
        "source": _to_nb_source(source),
    }
    if cell_type == "code":
        entry["execution_count"] = exec_count
        entry["outputs"] = make_stream_outputs(
            stdout,
            stderr,
            image_png_base64=image_png_base64,
        )

    cells.append(entry)
    doc["cells"] = cells
    cell_index = len(cells) - 1

    artifact_store.put_bytes(
        uri,
        json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8"),
        retention_policy=RetentionPolicy.MILESTONE,
        run_id=linked_run_id,
        kind="notebook",
        metadata={"notebook_id": canonical_id, "title": title, "kernel_target": kernel_target},
    )

    now = datetime.now(UTC)
    with db.session() as sess:
        row2 = sess.get(Notebook, canonical_id)
        if row2 is not None:
            row2.last_executed_at = now
            row2.updated_at = now
            sess.flush()

    return cell_index


def find_notebook_for_kernel_target(
    db: DatabaseManager,
    kernel_target: str,
) -> Notebook | None:
    """Return the most recently updated `Notebook` bound to `kernel_target`, if any."""
    import sqlalchemy as sa

    with db.session() as sess:
        return (
            sess.execute(
                sa.select(Notebook)
                .where(Notebook.kernel_target == kernel_target)
                .order_by(Notebook.updated_at.desc())
            )
            .scalars()
            .first()
        )


__all__ = [
    "append_executed_cell_to_notebook",
    "build_nbformat_v45",
    "create_notebook_record",
    "find_notebook_for_kernel_target",
    "make_stream_outputs",
]
