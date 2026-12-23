"""Warm-start archive backfill ingester (`reishi ingest`).

Idempotently imports:
1. Local `osailabs/model1-recipe` experiments, RFCs, eval baselines, and eval runs.
2. Hugging Face Hub organization assets (`OSAILABS`) and dataset snapshots.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.paths import resolve_path
from reishi.common.provenance import compute_sha256_hex
from reishi.connectors.hf_connector import (
    HFAssetRecord,
    HuggingFaceConnector,
    HuggingFaceConnectorError,
)
from reishi.connectors.recipe_scanner import (
    ScannedEvalRun,
    ScannedExperiment,
    ScannedKernel,
    scan_recipe_repo,
)
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EvalSuiteCreate,
    EvalSuiteKind,
    ExperimentCreate,
    ExternalModelUpsert,
    HfAssetUpsert,
)
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import Experiment
from reishi.storage.parquet_sink import ParquetTelemetryWriter, TelemetrySpoolFlusher

_ZERO_SHA = "0" * 40
_DATASET_ASSET_KINDS: frozenset[str] = frozenset(
    {"pretrain_dataset", "primer_dataset", "eval_dataset"}
)
_SUPPORTED_EVAL_METRICS: frozenset[str] = frozenset({"bpb", "log_ppl"})
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


class IngestReport(BaseModel):
    """Structured summary emitted by `run_warm_start_ingest` and `reishi ingest`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe_path: str | None = None
    recipe_git_sha: str | None = None
    experiments_created: int = 0
    experiments_existing: int = 0
    eval_suites_upserted: int = 0
    external_models_upserted: int = 0
    hf_assets_upserted: int = 0
    dataset_snapshots_upserted: int = 0
    parquet_eval_rows_written: int = 0
    warnings: list[str] = Field(default_factory=list)


def _infer_eval_suite_kind(eval_suite_id: str) -> EvalSuiteKind:
    lower = eval_suite_id.lower()
    if "monorepo_pretrain" in lower or "pretrain-eval" in lower or "pretrain_eval" in lower:
        return "monorepo_pretrain"
    if (
        "monorepo_eval" in lower
        or "general-eval" in lower
        or "general_eval" in lower
        or "sft-eval" in lower
        or "sft_eval" in lower
    ):
        return "monorepo_eval"
    if "micro_probe" in lower or "micro-probe" in lower:
        return "micro_probes"
    if "execution" in lower:
        return "execution_verified"
    if "downstream" in lower:
        return "continuous_downstream"
    return "uncheatable"


def _build_diff_categories(
    exp: ScannedExperiment,
    kernels: list[ScannedKernel],
) -> list[str]:
    tags: set[str] = {"recipe_backfill", exp.axis.value}
    if exp.config_files:
        tags.add("has_config")
    if exp.rfc_files:
        tags.add("has_rfc")

    haystack_parts = [exp.handle, exp.title, exp.summary, *exp.config_files, *exp.rfc_files]
    haystack_lower = " ".join(haystack_parts).lower()
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(haystack_lower) if tok}
    for kernel in kernels:
        kernel_name_lower = kernel.name.lower()
        if kernel_name_lower in tokens or kernel_name_lower in haystack_lower:
            tags.add(f"kernel:{kernel.backend}")
            tags.add(kernel.name)
    return sorted(tags)


def _is_safe_partition_value(value: str) -> bool:
    if not value.strip():
        return False
    if value in {".", ".."}:
        return False
    return not any(sep in value for sep in ("/", "\\", "=", "\x00"))


def _partition_has_parquet(partition_dir: Path) -> bool:
    if not partition_dir.is_dir():
        return False
    return any(
        p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")
        for p in partition_dir.glob("*.parquet")
    )


def _extract_positive_int(obj: Any) -> int | None:
    if isinstance(obj, bool):
        return None
    if isinstance(obj, int) and obj > 0:
        return obj
    if isinstance(obj, float) and math.isfinite(obj) and obj > 0:
        return int(obj)
    return None


def _extract_dataset_token_count(asset: HFAssetRecord) -> tuple[int, bool]:
    """Return `(total_tokens, is_unknown_placeholder)` respecting `CHECK (total_tokens > 0)`."""
    meta = asset.metadata_json
    for key in ("total_tokens", "num_tokens", "tokens"):
        val = _extract_positive_int(meta.get(key))
        if val is not None:
            return val, False
    card_data = meta.get("card_data")
    if isinstance(card_data, dict):
        for key in ("total_tokens", "num_tokens", "tokens"):
            val = _extract_positive_int(card_data.get(key))
            if val is not None:
                return val, False
    return 1, True


def _eval_run_to_parquet_row(run: ScannedEvalRun, ts: datetime) -> dict[str, Any]:
    token_count = run.token_count
    direct_flops = float(run.direct_flops) if run.direct_flops is not None else 0.0
    row: dict[str, Any] = {
        "run_id": run.run_id,
        "step": 0,
        "ts": ts,
        "tokens_seen": token_count if token_count is not None else 0,
        "direct_flops": direct_flops,
        "all_in_flops": direct_flops,
        "wallclock_gpu_hours": 0.0,
        "schedule_phase": "decayed",
        "is_wsd_cooldown": False,
        "eval_suite_id": run.eval_suite_id,
        "domain": run.domain,
        "metric_name": run.metric_name.strip().lower(),
        "context_mode": "file",
        "value": float(run.value),
        "nll_sum": run.nll_sum,
        "byte_count": run.byte_count,
        "token_count": token_count,
    }
    return row


def _is_valid_eval_run(run: ScannedEvalRun) -> bool:
    metric = run.metric_name.strip().lower()
    if metric not in _SUPPORTED_EVAL_METRICS:
        return False
    return not isinstance(run.value, bool) and math.isfinite(run.value)


def _upsert_suite_once(
    archive: ArchiveRepository,
    seen_suites: set[str],
    eval_suite_id: str,
) -> int:
    if eval_suite_id in seen_suites:
        return 0
    archive.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id=eval_suite_id,
            suite_kind=_infer_eval_suite_kind(eval_suite_id),
            manifest_sha256=compute_sha256_hex(f"eval_suite:{eval_suite_id}"),
            is_active=True,
            notes="Seeded by reishi ingest warm-start backfill.",
        )
    )
    seen_suites.add(eval_suite_id)
    return 1


def _experiment_exists_by_idempotency_key(db: DatabaseManager, idempotency_key: str) -> bool:
    with db.session() as session:
        found = session.execute(
            sa.select(Experiment.experiment_id).where(
                Experiment.idempotency_key == idempotency_key
            )
        ).scalar_one_or_none()
        return found is not None


def run_warm_start_ingest(
    cfg: ReishiConfig,
    *,
    recipe_path: Path | None = None,
    include_hf: bool = True,
    hf_connector: HuggingFaceConnector | None = None,
    base_dir: Path | None = None,
) -> IngestReport:
    """Idempotently backfill the Research Archive and Parquet telemetry store."""
    warnings: list[str] = []
    experiments_created = 0
    experiments_existing = 0
    eval_suites_upserted = 0
    external_models_upserted = 0
    hf_assets_upserted = 0
    dataset_snapshots_upserted = 0
    parquet_eval_rows_written = 0
    recipe_git_sha: str | None = None

    resolved_recipe_path = (
        recipe_path.expanduser().resolve()
        if recipe_path is not None
        else resolve_path(cfg.target_repo.local_checkout, base_dir=base_dir)
    )
    local_parquet_root = resolve_path(cfg.analytics_db.local_parquet_root, base_dir=base_dir)
    spool_dir = resolve_path(cfg.telemetry_sync.spool_dir, base_dir=base_dir)

    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=base_dir) as db:
        db.create_schema()
        archive = ArchiveRepository(db)
        seen_suites: set[str] = set()

        # 1. Target recipe repository scan & backfill
        if resolved_recipe_path.is_dir():
            scan = scan_recipe_repo(resolved_recipe_path)
            recipe_git_sha = scan.git_sha
            warnings.extend(scan.warnings)
            base_git_sha = scan.git_sha or _ZERO_SHA

            for exp in scan.experiments:
                idemp_key = f"ingest:recipe:{exp.handle}"
                if _experiment_exists_by_idempotency_key(db, idemp_key):
                    experiments_existing += 1
                    continue

                summary_text = (
                    exp.summary.strip()
                    or exp.title.strip()
                    or f"Backfilled recipe experiment {exp.handle}"
                )
                diff_summary = exp.summary.strip() or f"Backfilled from {exp.recipe_path}"
                payload = ExperimentCreate(
                    title=exp.title,
                    axis=exp.axis,
                    hypothesis=summary_text,
                    minimal_diff_summary=diff_summary,
                    base_git_sha=base_git_sha,
                    idempotency_key=idemp_key,
                    source_origin="recipe_backfill",
                    recipe_path=exp.recipe_path,
                    architecture_diagram_uri=exp.architecture_diagram_uri,
                    diff_categories=_build_diff_categories(exp, scan.kernels),
                    config_json={
                        "recipe_config_hash": exp.config_hash,
                        "recipe_path": exp.recipe_path,
                        "config_files": list(exp.config_files),
                        "rfc_files": list(exp.rfc_files),
                    },
                    created_by="reishi-ingest",
                )
                archive.create_experiment(payload)
                experiments_created += 1

            for baseline in scan.eval_baselines:
                eval_suites_upserted += _upsert_suite_once(
                    archive, seen_suites, baseline.eval_suite_id
                )
                archive.upsert_external_model(
                    ExternalModelUpsert(
                        model_id=baseline.model_id,
                        eval_suite_id=baseline.eval_suite_id,
                        display_name=baseline.display_name,
                        organization=baseline.organization,
                        tokens_provenance=baseline.tokens_provenance,
                        estimated_pretraining_flops=baseline.estimated_pretraining_flops,
                        bpb=baseline.bpb,
                        notes=f"Backfilled from {baseline.source_file}",
                    )
                )
                external_models_upserted += 1

            grouped_runs: dict[str, list[ScannedEvalRun]] = defaultdict(list)
            for run in scan.eval_runs:
                if not _is_valid_eval_run(run):
                    continue
                eval_suites_upserted += _upsert_suite_once(archive, seen_suites, run.eval_suite_id)
                grouped_runs[run.run_id].append(run)

            if grouped_runs:
                now = datetime.now(UTC)
                wrote_any = False
                with ParquetTelemetryWriter.from_config(cfg, base_dir=base_dir) as writer:
                    for run_id, runs in sorted(grouped_runs.items()):
                        if not _is_safe_partition_value(run_id):
                            warnings.append(
                                f"Skipped eval run with unsafe partition run_id: {run_id!r}"
                            )
                            continue
                        dest_part = local_parquet_root / "eval_results" / f"run_id={run_id}"
                        spool_part = spool_dir / "eval_results" / f"run_id={run_id}"
                        if _partition_has_parquet(dest_part) or _partition_has_parquet(spool_part):
                            continue
                        rows = [_eval_run_to_parquet_row(r, now) for r in runs]
                        writer.write_rows("eval_results", rows)
                        parquet_eval_rows_written += len(rows)
                        wrote_any = True

                if wrote_any:
                    flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=base_dir)
                    flush_report = flusher.flush_once()
                    for failed in flush_report.failed_files:
                        warnings.append(f"Failed to flush telemetry segment: {failed}")
        else:
            warnings.append(f"Recipe repository path not found: {resolved_recipe_path}")

        # 2. Hugging Face Hub organization backfill
        if include_hf:
            owns_connector = hf_connector is None
            connector = (
                hf_connector
                if hf_connector is not None
                else HuggingFaceConnector.from_config(cfg)
            )
            try:
                assets = connector.list_org_assets()
            except (HuggingFaceConnectorError, OSError, ValueError) as exc:
                warnings.append(f"Hugging Face backfill skipped due to error: {exc}")
                assets = []
            finally:
                if owns_connector:
                    connector.close()

            for asset in assets:
                linked_snapshot_id: str | None = None
                if asset.asset_kind in _DATASET_ASSET_KINDS:
                    snapshot_id = f"hf:{asset.hf_repo_id}@{asset.hf_revision_sha[:12]}"
                    total_tokens, is_placeholder = _extract_dataset_token_count(asset)
                    diversity_metrics: dict[str, Any] = {
                        "source": "hf_backfill",
                        "asset_kind": asset.asset_kind,
                        "modality": asset.modality,
                    }
                    if is_placeholder:
                        diversity_metrics["token_count_unknown"] = True
                    archive.upsert_dataset_snapshot(
                        DatasetSnapshotCreate(
                            snapshot_id=snapshot_id,
                            name=asset.hf_repo_id,
                            hf_repo_id=asset.hf_repo_id,
                            hf_revision_sha=asset.hf_revision_sha,
                            tokenizer_id="unassigned",
                            tokenizer_hash=compute_sha256_hex(
                                f"hf_tokenizer:{asset.hf_repo_id}:{asset.hf_revision_sha}"
                            ),
                            total_tokens=total_tokens,
                            mixture_spec={asset.asset_kind: 1.0},
                            diversity_metrics=diversity_metrics,
                        )
                    )
                    dataset_snapshots_upserted += 1
                    linked_snapshot_id = snapshot_id

                archive.upsert_hf_asset(
                    HfAssetUpsert(
                        hf_repo_id=asset.hf_repo_id,
                        hf_revision_sha=asset.hf_revision_sha,
                        asset_kind=asset.asset_kind,
                        modality=asset.modality,
                        tags=list(asset.tags),
                        linked_snapshot_id=linked_snapshot_id,
                        card_summary=asset.card_summary,
                        metadata_json=dict(asset.metadata_json),
                    )
                )
                hf_assets_upserted += 1

    return IngestReport(
        recipe_path=str(resolved_recipe_path),
        recipe_git_sha=recipe_git_sha,
        experiments_created=experiments_created,
        experiments_existing=experiments_existing,
        eval_suites_upserted=eval_suites_upserted,
        external_models_upserted=external_models_upserted,
        hf_assets_upserted=hf_assets_upserted,
        dataset_snapshots_upserted=dataset_snapshots_upserted,
        parquet_eval_rows_written=parquet_eval_rows_written,
        warnings=warnings,
    )


__all__ = ["IngestReport", "run_warm_start_ingest"]
