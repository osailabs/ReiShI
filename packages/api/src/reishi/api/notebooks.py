"""Built-in Notebook Workbench service persisting nbformat 4.5 `.ipynb` files in ArtifactStore."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import sqlalchemy as sa

from reishi.api.schemas import (
    GatewayStatusResponse,
    NotebookCellDetail,
    NotebookCellInput,
    NotebookDetail,
    NotebookExecuteResult,
    NotebookItem,
)
from reishi.common.config import ReishiConfig
from reishi.connectors.colab_cli import ColabCliError, ColabCliManager
from reishi.connectors.lightning_cli import (
    LightningCliError,
    LightningCliManager,
    parse_lightning_kernel_target,
)
from reishi.connectors.ssh_host import (
    RemoteSshHostError,
    RemoteSshHostManager,
    parse_ssh_kernel_target,
)
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy, create_artifact_store
from reishi.storage.database import DatabaseManager
from reishi.storage.models import Notebook


class NotebookNotFoundError(LookupError):
    """Raised when a notebook ID is not found in `reishi.notebooks`."""


class NotebookValidationError(ValueError):
    """Raised when notebook metadata, cell index, or cell type is invalid."""


_SAFE_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TMP",
        "TEMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
    }
)
_VALID_NOTEBOOK_KINDS: frozenset[str] = frozenset(
    {
        "workbench_analysis",
        "meta_model_probe",
        "colab_worker",
        "kaggle_worker",
        "human_audit",
    }
)


def _canonical_notebook_uuid(notebook_id: str) -> str | None:
    try:
        return str(uuid.UUID(notebook_id))
    except ValueError:
        return None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _to_nb_source(text: str) -> list[str]:
    if not text:
        return []
    return text.splitlines(keepends=True)


def _from_nb_source(raw: Any) -> str:
    if isinstance(raw, list):
        return "".join(str(line) for line in raw)
    return str(raw) if raw is not None else ""


def _notebook_to_item(row: Notebook) -> NotebookItem:
    return NotebookItem(
        notebook_id=row.notebook_id,
        title=row.title,
        notebook_kind=row.notebook_kind,
        kernel_target=row.kernel_target,
        notebook_uri=row.notebook_uri,
        linked_experiment_id=row.linked_experiment_id,
        linked_run_id=row.linked_run_id,
        linked_thread_id=row.linked_thread_id,
        created_by=row.created_by,
        summary=row.summary,
        last_executed_at=row.last_executed_at.isoformat() if row.last_executed_at else None,
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


def _default_starter_cells(
    title: str,
    *,
    experiment_id: str | None = None,
    run_id: str | None = None,
) -> list[NotebookCellInput]:
    context_lines = [f"# {title}", "", "ReiShI embedded analysis notebook."]
    if experiment_id:
        context_lines.append(f"- Linked experiment: `{experiment_id}`")
    if run_id:
        context_lines.append(f"- Linked run: `{run_id}`")

    code_lines = [
        "import os",
        "from pathlib import Path",
        "from reishi.storage import DatabaseManager, DuckDBTelemetryReader",
        "",
        "base_dir = Path(os.environ['REISHI_BASE_DIR']) if os.environ.get('REISHI_BASE_DIR') else Path.cwd()",
        "print('ReiShI workbench ready:', base_dir)",
    ]
    return [
        NotebookCellInput(cell_type="markdown", source="\n".join(context_lines)),
        NotebookCellInput(cell_type="code", source="\n".join(code_lines)),
    ]


def _build_nbformat_doc(
    cells: Sequence[NotebookCellInput],
    *,
    kernel_target: str,
) -> dict[str, Any]:
    nb_cells: list[dict[str, Any]] = []
    for cell in cells:
        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "cell_type": cell.cell_type,
            "metadata": {},
            "source": _to_nb_source(cell.source),
        }
        if cell.cell_type == "code":
            entry["execution_count"] = None
            entry["outputs"] = []
        nb_cells.append(entry)

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": f"Python 3 ({kernel_target})",
                "language": "python",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
        },
        "cells": nb_cells,
    }


def _parse_nb_cells(doc: dict[str, Any]) -> list[NotebookCellDetail]:
    raw_cells = doc.get("cells") or []
    result: list[NotebookCellDetail] = []
    for idx, raw in enumerate(raw_cells):
        cell_type = raw.get("cell_type", "code")
        if cell_type not in ("code", "markdown"):
            cell_type = "code"
        raw_outputs = raw.get("outputs")
        outputs = (
            [dict(out) for out in raw_outputs if isinstance(out, dict)]
            if isinstance(raw_outputs, list)
            else []
        )
        exec_count = raw.get("execution_count")
        result.append(
            NotebookCellDetail(
                cell_index=idx,
                cell_type=cell_type,
                source=_from_nb_source(raw.get("source", "")),
                execution_count=int(exec_count) if isinstance(exec_count, int) else None,
                outputs=outputs,
            )
        )
    return result


class NotebookWorkbenchService:
    """Manages persistent nbformat 4.5 notebooks and bounded Python cell execution."""

    def __init__(
        self,
        db: DatabaseManager,
        cfg: ReishiConfig,
        *,
        artifact_store: ArtifactStore | None = None,
        base_dir: Path | None = None,
        config_path: Path | None = None,
        colab_manager: ColabCliManager | None = None,
        ssh_host_manager: RemoteSshHostManager | None = None,
        lightning_manager: LightningCliManager | None = None,
        on_telemetry_ingested: Callable[[], None] | None = None,
    ) -> None:
        self._db = db
        self._cfg = cfg
        self._base_dir = base_dir.resolve() if base_dir is not None else None
        self._config_path = config_path.resolve() if config_path is not None else None
        self._colab_manager = colab_manager
        self._ssh_host_manager = ssh_host_manager
        self._lightning_manager = lightning_manager
        self._on_telemetry_ingested = on_telemetry_ingested
        self._artifact_store: ArtifactStore = (
            artifact_store
            if artifact_store is not None
            else create_artifact_store(cfg, base_dir=base_dir)
        )
        raw_prefix = cfg.notebooks.notebook_artifact_prefix.strip().replace("\\", "/").strip("/")
        self._prefix = raw_prefix or "notebooks"

    def _artifact_key(self, notebook_id: str) -> str:
        return f"{self._prefix}/{notebook_id}.ipynb"

    def _resolve_artifact_key(self, notebook_id: str, notebook_uri: str | None = None) -> str:
        if (
            notebook_uri
            and "://" not in notebook_uri
            and not notebook_uri.startswith(("/", "\\"))
        ):
            return notebook_uri
        return self._artifact_key(notebook_id)

    def _save_nb_doc(
        self,
        notebook_id: str,
        doc: dict[str, Any],
        *,
        notebook_uri: str | None = None,
    ) -> str:
        payload = json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")
        key = self._resolve_artifact_key(notebook_id, notebook_uri)
        record = self._artifact_store.put_bytes(
            key,
            payload,
            retention_policy=RetentionPolicy.MILESTONE,
            kind="notebook",
            metadata={"nbformat": "4.5"},
        )
        return record.key

    def _load_nb_doc(
        self,
        notebook_id: str,
        *,
        notebook_uri: str | None = None,
    ) -> dict[str, Any]:
        key = self._resolve_artifact_key(notebook_id, notebook_uri)
        raw = self._artifact_store.get_bytes(key)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise NotebookValidationError(f"Notebook '{notebook_id}' JSON root must be an object.")
        return parsed

    def _build_sandboxed_env(self) -> dict[str, str]:
        """Allowlist safe runtime variables and explicitly strip admin/sealed/relay secrets."""
        env: dict[str, str] = {}
        for key in _SAFE_SUBPROCESS_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        if self._base_dir is not None:
            env["REISHI_BASE_DIR"] = str(self._base_dir)
        if self._config_path is not None:
            env["REISHI_CONFIG_PATH"] = str(self._config_path)
        return env

    def create_notebook(
        self,
        *,
        title: str,
        kernel_target: str = "local_jupyter",
        experiment_id: str | None = None,
        run_id: str | None = None,
        thread_id: str | None = None,
        notebook_kind: str = "workbench_analysis",
        created_by: str = "human",
        summary: str | None = None,
        cells: Sequence[NotebookCellInput] | None = None,
    ) -> NotebookItem:
        """Create a real nbformat 4.5 notebook in ArtifactStore and register it in `reishi.notebooks`."""
        cleaned_title = title.strip()
        if not cleaned_title:
            raise NotebookValidationError("Notebook title must not be empty.")
        if notebook_kind not in _VALID_NOTEBOOK_KINDS:
            valid = ", ".join(sorted(_VALID_NOTEBOOK_KINDS))
            raise NotebookValidationError(
                f"Invalid notebook_kind {notebook_kind!r}; expected one of: {valid}"
            )

        notebook_id = str(uuid.uuid4())
        effective_cells = (
            list(cells)
            if cells is not None and len(cells) > 0
            else _default_starter_cells(
                cleaned_title,
                experiment_id=experiment_id,
                run_id=run_id,
            )
        )
        doc = _build_nbformat_doc(effective_cells, kernel_target=kernel_target)
        uri = self._save_nb_doc(notebook_id, doc)
        now = _utc_now()

        with self._db.session() as sess:
            row = Notebook(
                notebook_id=notebook_id,
                title=cleaned_title,
                notebook_kind=notebook_kind,
                kernel_target=kernel_target,
                notebook_uri=uri,
                linked_experiment_id=experiment_id,
                linked_run_id=run_id,
                linked_thread_id=thread_id,
                created_by=created_by,
                summary=summary,
                created_at=now,
                updated_at=now,
            )
            sess.add(row)
            sess.flush()
            sess.refresh(row)
            return _notebook_to_item(row)

    def list_notebooks(self) -> list[NotebookItem]:
        """List all notebooks ordered by most recently updated first."""
        stmt = sa.select(Notebook).order_by(Notebook.updated_at.desc(), Notebook.created_at.desc())
        with self._db.session() as sess:
            rows = list(sess.execute(stmt).scalars())
            return [_notebook_to_item(row) for row in rows]

    def get_notebook(self, notebook_id: str) -> NotebookDetail:
        """Load notebook metadata plus parsed nbformat 4.5 cells and outputs."""
        canonical_id = _canonical_notebook_uuid(notebook_id)
        if canonical_id is None:
            raise NotebookNotFoundError(f"Notebook '{notebook_id}' not found.")
        with self._db.session() as sess:
            row = sess.get(Notebook, canonical_id)
            if row is None:
                raise NotebookNotFoundError(f"Notebook '{notebook_id}' not found.")
            item = _notebook_to_item(row)
            row_uri = row.notebook_uri

        doc = self._load_nb_doc(canonical_id, notebook_uri=row_uri)
        return NotebookDetail(
            **item.model_dump(),
            nbformat=int(doc.get("nbformat", 4)),
            nbformat_minor=int(doc.get("nbformat_minor", 5)),
            cells=_parse_nb_cells(doc),
        )

    def execute_cell(
        self,
        notebook_id: str,
        cell_index: int,
        *,
        source: str | None = None,
        timeout_sec: float = 15.0,
    ) -> NotebookExecuteResult:
        """Execute a code cell on Colab (`colab:<session>`), SSH (`ssh:<host>:<session>`), Lightning (`lightning:<studio>`), or local Python."""
        canonical_id = _canonical_notebook_uuid(notebook_id)
        if canonical_id is None:
            raise NotebookNotFoundError(f"Notebook '{notebook_id}' not found.")
        with self._db.session() as sess:
            row = sess.get(Notebook, canonical_id)
            if row is None:
                raise NotebookNotFoundError(f"Notebook '{notebook_id}' not found.")
            kernel_target = row.kernel_target
            linked_run_id = row.linked_run_id
            row_uri = row.notebook_uri

        doc = self._load_nb_doc(canonical_id, notebook_uri=row_uri)
        raw_cells = doc.get("cells")
        if not isinstance(raw_cells, list) or cell_index < 0 or cell_index >= len(raw_cells):
            raise NotebookValidationError(
                f"cell_index {cell_index} out of range for notebook '{notebook_id}'."
            )
        cell = raw_cells[cell_index]
        if cell.get("cell_type") != "code":
            raise NotebookValidationError(
                f"Cell {cell_index} in notebook '{notebook_id}' is not a code cell."
            )

        if source is not None:
            cell["source"] = _to_nb_source(source)
        eff_source = _from_nb_source(cell.get("source", ""))

        image_png_base64: str | None = None
        if kernel_target.startswith("colab:"):
            session_name = kernel_target.removeprefix("colab:").strip()
            if not session_name:
                raise NotebookValidationError(
                    f"Colab notebook '{notebook_id}' has an empty session name in kernel_target."
                )
            if self._colab_manager is None:
                raise NotebookValidationError(
                    "Colab CLI manager is not configured for this notebook."
                )
            start = time.perf_counter()
            try:
                colab_res = self._colab_manager.exec_kernel(
                    session_name,
                    eff_source,
                    timeout_sec=float(timeout_sec),
                    notebook_id=canonical_id,
                    append_to_notebook=False,
                    run_id=linked_run_id,
                )
                stdout = colab_res.stdout
                stderr = colab_res.stderr
                returncode = colab_res.returncode
                elapsed_ms = colab_res.elapsed_ms
                image_png_base64 = colab_res.image_png_base64
                if (
                    (colab_res.ingested_steps > 0 or colab_res.ingested_evals > 0)
                    and self._on_telemetry_ingested is not None
                ):
                    self._on_telemetry_ingested()
            except (ColabCliError, ValueError) as exc:
                stdout = ""
                stderr = str(exc)
                returncode = 1
                elapsed_ms = (time.perf_counter() - start) * 1000.0
        elif kernel_target.startswith("ssh:"):
            parsed = parse_ssh_kernel_target(kernel_target)
            if parsed is None:
                raise NotebookValidationError(
                    f"Remote SSH notebook '{notebook_id}' has an invalid kernel_target "
                    f"{kernel_target!r}; expected 'ssh:<host_id>:<session_name>'."
                )
            host_id, session_name = parsed
            if self._ssh_host_manager is None:
                raise NotebookValidationError(
                    "Remote SSH host manager is not configured for this notebook."
                )
            start = time.perf_counter()
            try:
                ssh_res = self._ssh_host_manager.exec_cell(
                    host_id,
                    session_name,
                    eff_source,
                    timeout_sec=float(timeout_sec),
                    notebook_id=canonical_id,
                    append_to_notebook=False,
                    run_id=linked_run_id,
                )
                stdout = ssh_res.stdout
                stderr = ssh_res.stderr
                returncode = ssh_res.returncode
                elapsed_ms = ssh_res.elapsed_ms
                image_png_base64 = ssh_res.image_png_base64
                if (
                    (ssh_res.ingested_steps > 0 or ssh_res.ingested_evals > 0)
                    and self._on_telemetry_ingested is not None
                ):
                    self._on_telemetry_ingested()
            except (RemoteSshHostError, ValueError) as exc:
                stdout = ""
                stderr = str(exc)
                returncode = 1
                elapsed_ms = (time.perf_counter() - start) * 1000.0
        elif kernel_target.startswith("lightning:"):
            studio_name = parse_lightning_kernel_target(kernel_target)
            if studio_name is None:
                raise NotebookValidationError(
                    f"Lightning Studio notebook '{notebook_id}' has an invalid kernel_target "
                    f"{kernel_target!r}; expected 'lightning:<studio_name>'."
                )
            if self._lightning_manager is None:
                raise NotebookValidationError(
                    "Lightning CLI manager is not configured for this notebook."
                )
            start = time.perf_counter()
            try:
                lk_res = self._lightning_manager.exec_kernel(
                    studio_name,
                    eff_source,
                    timeout_sec=float(timeout_sec),
                    notebook_id=canonical_id,
                    append_to_notebook=False,
                    run_id=linked_run_id,
                )
                stdout = lk_res.stdout
                stderr = lk_res.stderr
                returncode = lk_res.returncode
                elapsed_ms = lk_res.elapsed_ms
                image_png_base64 = lk_res.image_png_base64
                if (
                    (lk_res.ingested_steps > 0 or lk_res.ingested_evals > 0)
                    and self._on_telemetry_ingested is not None
                ):
                    self._on_telemetry_ingested()
            except (LightningCliError, ValueError) as exc:
                stdout = ""
                stderr = str(exc)
                returncode = 1
                elapsed_ms = (time.perf_counter() - start) * 1000.0
        else:
            env = self._build_sandboxed_env()
            cwd = (
                str(self._base_dir)
                if self._base_dir is not None and self._base_dir.is_dir()
                else None
            )
            start = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", eff_source],
                    timeout=timeout_sec,
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=cwd,
                    check=False,
                )
                stdout = proc.stdout
                stderr = proc.stderr
                returncode = proc.returncode
            except subprocess.TimeoutExpired as exc:
                stdout = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                stderr_prefix = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                stderr = (
                    f"{stderr_prefix}\nCell execution timed out after {timeout_sec:.1f}s.".lstrip()
                )
                returncode = -1
            elapsed_ms = (time.perf_counter() - start) * 1000.0

        outputs: list[dict[str, Any]] = []
        if stdout:
            outputs.append({"output_type": "stream", "name": "stdout", "text": stdout})
        if stderr:
            outputs.append({"output_type": "stream", "name": "stderr", "text": stderr})
        if image_png_base64:
            outputs.append(
                {
                    "output_type": "display_data",
                    "data": {"image/png": image_png_base64},
                    "metadata": {},
                }
            )

        prev_count = cell.get("execution_count")
        cell["execution_count"] = (prev_count + 1) if isinstance(prev_count, int) else 1
        cell["outputs"] = outputs
        uri = self._save_nb_doc(canonical_id, doc, notebook_uri=row_uri)

        now = _utc_now()
        with self._db.session() as sess:
            row = sess.get(Notebook, canonical_id)
            if row is not None:
                row.notebook_uri = uri
                row.last_executed_at = now
                row.updated_at = now

        return NotebookExecuteResult(
            notebook_id=canonical_id,
            cell_index=cell_index,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            elapsed_ms=elapsed_ms,
            outputs=outputs,
        )

    def check_gateway_status(self) -> GatewayStatusResponse:
        """Probe the configured Jupyter Kernel Gateway with a short timeout."""
        nb_cfg = self._cfg.notebooks
        gateway_url = nb_cfg.jupyter_gateway_url.strip()
        if not nb_cfg.enable_embedded_workbench:
            return GatewayStatusResponse(
                enabled=False,
                gateway_url=gateway_url,
                reachable=False,
                detail="Embedded notebook workbench is disabled in config.",
            )
        if not gateway_url:
            return GatewayStatusResponse(
                enabled=True,
                gateway_url="",
                reachable=False,
                detail="No jupyter_gateway_url configured; using local subprocess execution.",
            )

        headers: dict[str, str] = {}
        token = self._cfg.resolve_secret(nb_cfg.jupyter_token_env, base_dir=self._base_dir)
        if token:
            headers["Authorization"] = f"token {token}"

        probe_url = f"{gateway_url.rstrip('/')}/api"
        try:
            resp = httpx.get(probe_url, headers=headers, timeout=1.5)
            if resp.status_code < 400:
                return GatewayStatusResponse(
                    enabled=True,
                    gateway_url=gateway_url,
                    reachable=True,
                    detail=f"Reachable (HTTP {resp.status_code}).",
                )
            return GatewayStatusResponse(
                enabled=True,
                gateway_url=gateway_url,
                reachable=False,
                detail=f"Gateway returned HTTP {resp.status_code}.",
            )
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return GatewayStatusResponse(
                enabled=True,
                gateway_url=gateway_url,
                reachable=False,
                detail=f"Gateway unreachable ({type(exc).__name__}: {exc}).",
            )


__all__ = [
    "NotebookNotFoundError",
    "NotebookValidationError",
    "NotebookWorkbenchService",
]
