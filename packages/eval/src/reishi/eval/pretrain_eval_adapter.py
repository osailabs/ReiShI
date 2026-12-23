"""Native adapter for `model1-recipe` eval submodules, external benchmark registry, and probes."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.flops import nll_to_bpb, nll_to_log_ppl
from reishi.storage.database import DatabaseManager
from reishi.storage.models import ExternalReferenceModel
from reishi.storage.parquet_sink import ParquetTelemetryWriter

DEFAULT_EVAL_SUBMODULES: tuple[str, ...] = (
    "evals/pretrain-eval",
    "evals/general-eval",
    "evals/sft-eval",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvalResultRow(_StrictModel):
    """Row model matching `eval_results` in `schemas/analytics/001_telemetry_tables.sql` 1-to-1."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    run_id: str
    step: int = Field(ge=0)
    ts: datetime
    tokens_seen: int = Field(ge=0)
    direct_flops: float = Field(ge=0.0)
    all_in_flops: float = Field(ge=0.0)
    wallclock_gpu_hours: float = Field(ge=0.0)
    schedule_phase: str = "decayed"
    is_wsd_cooldown: bool = False

    eval_suite_id: str
    domain: str
    metric_name: str
    context_mode: str = "file"
    eval_context_len: int | None = None
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n_samples: int | None = None
    nll_sum: float | None = None
    byte_count: int | None = None
    token_count: int | None = None

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a row mapping accepted by `ParquetTelemetryWriter.write_row('eval_results', ...)`."""
        ts_utc = self.ts.replace(tzinfo=UTC) if self.ts.tzinfo is None else self.ts.astimezone(UTC)
        return {
            "run_id": self.run_id,
            "step": self.step,
            "ts": ts_utc,
            "tokens_seen": self.tokens_seen,
            "direct_flops": self.direct_flops,
            "all_in_flops": self.all_in_flops,
            "wallclock_gpu_hours": self.wallclock_gpu_hours,
            "schedule_phase": self.schedule_phase,
            "is_wsd_cooldown": self.is_wsd_cooldown,
            "eval_suite_id": self.eval_suite_id,
            "domain": self.domain,
            "metric_name": self.metric_name,
            "context_mode": self.context_mode,
            "eval_context_len": self.eval_context_len,
            "value": self.value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_samples": self.n_samples,
            "nll_sum": self.nll_sum,
            "byte_count": self.byte_count,
            "token_count": self.token_count,
        }


class ExternalBenchmarkSpec(_StrictModel):
    """Specification matching `reishi.external_reference_models` for idempotent upsert."""

    model_id: str
    eval_suite_id: str
    display_name: str
    organization: str
    n_active_params: int | None = Field(default=None, gt=0)
    n_total_params: int | None = Field(default=None, gt=0)
    training_tokens: int | None = Field(default=None, gt=0)
    tokens_provenance: Literal["published", "estimated"]
    estimated_pretraining_flops: float = Field(gt=0.0)
    bpb: float
    monorepo_eval_log_ppl: float | None = None
    monorepo_eval_bpb: float | None = None
    evaluated_at: datetime | None = None
    notes: str | None = None


class MicroProbeResult(_StrictModel):
    """Deterministic scorer output for synthetic capability micro-probes."""

    probe_name: str
    score: float = Field(ge=0.0, le=1.0)
    n_items: int = Field(gt=0)
    details: dict[str, Any] = Field(default_factory=dict)


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected float or None, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Expected finite float or None, got {val!r}")
    return out


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected int or None, got {val!r}")
    return int(val)


def _build_rows_from_entry(
    entry: Mapping[str, Any],
    *,
    domain_override: str | None,
    defaults: Mapping[str, Any],
    run_id: str,
    step: int,
    ts: datetime,
    tokens_seen: int,
    direct_flops: float,
    all_in_flops: float,
    wallclock_gpu_hours: float,
    schedule_phase: str,
    is_wsd_cooldown: bool,
) -> list[EvalResultRow]:
    eval_suite_id = str(entry.get("eval_suite_id") or defaults["eval_suite_id"])
    domain = str(domain_override or entry.get("domain") or "overall")
    context_mode = str(entry.get("context_mode") or defaults["context_mode"])
    eval_context_len = _opt_int(entry.get("eval_context_len", defaults["eval_context_len"]))
    n_samples = _opt_int(entry.get("n_samples"))
    nll_sum = _opt_float(entry.get("nll_sum"))
    byte_count = _opt_int(entry.get("byte_count"))
    token_count = _opt_int(entry.get("token_count"))
    ci_low = _opt_float(entry.get("ci_low"))
    ci_high = _opt_float(entry.get("ci_high"))

    common_kwargs: dict[str, Any] = {
        "run_id": run_id,
        "step": step,
        "ts": ts,
        "tokens_seen": tokens_seen,
        "direct_flops": direct_flops,
        "all_in_flops": all_in_flops,
        "wallclock_gpu_hours": wallclock_gpu_hours,
        "schedule_phase": schedule_phase,
        "is_wsd_cooldown": is_wsd_cooldown,
        "eval_suite_id": eval_suite_id,
        "domain": domain,
        "context_mode": context_mode,
        "eval_context_len": eval_context_len,
        "n_samples": n_samples,
        "nll_sum": nll_sum,
        "byte_count": byte_count,
        "token_count": token_count,
    }

    explicit_metric = entry.get("metric_name")
    if explicit_metric is not None:
        metric_name = str(explicit_metric)
        raw_val = _opt_float(entry.get("value"))
        if raw_val is None:
            if metric_name == "bpb" and nll_sum is not None and byte_count is not None:
                raw_val = nll_to_bpb(nll_sum, byte_count)
            elif metric_name == "log_ppl" and nll_sum is not None and token_count is not None:
                raw_val = nll_to_log_ppl(nll_sum, token_count)
            else:
                raise ValueError(
                    f"Entry for suite={eval_suite_id!r} domain={domain!r} metric={metric_name!r} "
                    "is missing 'value' and sufficient raw NLL counts to compute it"
                )
        return [
            EvalResultRow(
                metric_name=metric_name,
                value=raw_val,
                ci_low=ci_low,
                ci_high=ci_high,
                **common_kwargs,
            )
        ]

    # Implicit domain-dict entry: compute exact BPB and/or log_ppl from raw NLL counts (or explicit fields).
    rows: list[EvalResultRow] = []
    explicit_bpb = _opt_float(entry.get("bpb"))
    explicit_log_ppl = _opt_float(entry.get("log_ppl"))
    explicit_val = _opt_float(entry.get("value"))

    if nll_sum is not None and byte_count is not None and byte_count > 0:
        bpb_val = nll_to_bpb(nll_sum, byte_count)
        rows.append(
            EvalResultRow(
                metric_name="bpb",
                value=bpb_val,
                ci_low=ci_low,
                ci_high=ci_high,
                **common_kwargs,
            )
        )
    elif explicit_bpb is not None:
        rows.append(
            EvalResultRow(
                metric_name="bpb",
                value=explicit_bpb,
                ci_low=ci_low,
                ci_high=ci_high,
                **common_kwargs,
            )
        )

    if nll_sum is not None and token_count is not None and token_count > 0:
        log_ppl_val = nll_to_log_ppl(nll_sum, token_count)
        rows.append(
            EvalResultRow(
                metric_name="log_ppl",
                value=log_ppl_val,
                ci_low=None if rows else ci_low,
                ci_high=None if rows else ci_high,
                **common_kwargs,
            )
        )
    elif explicit_log_ppl is not None:
        rows.append(
            EvalResultRow(
                metric_name="log_ppl",
                value=explicit_log_ppl,
                ci_low=None if rows else ci_low,
                ci_high=None if rows else ci_high,
                **common_kwargs,
            )
        )

    if not rows:
        if explicit_val is not None:
            rows.append(
                EvalResultRow(
                    metric_name="bpb",
                    value=explicit_val,
                    ci_low=ci_low,
                    ci_high=ci_high,
                    **common_kwargs,
                )
            )
        else:
            raise ValueError(
                f"Entry for suite={eval_suite_id!r} domain={domain!r} contains no computable metrics"
            )

    return rows


def write_eval_results_to_parquet(
    writer: ParquetTelemetryWriter,
    rows: Sequence[EvalResultRow],
) -> None:
    """Write validated `EvalResultRow` records into the Parquet `eval_results` table."""
    if not rows:
        return
    writer.write_rows("eval_results", [row.to_telemetry_row() for row in rows])


def register_external_reference_model(
    db: DatabaseManager,
    spec: ExternalBenchmarkSpec,
) -> ExternalReferenceModel:
    """Idempotently upsert an external reference model benchmark into `reishi.external_reference_models`."""
    evaluated_at = (
        spec.evaluated_at.replace(tzinfo=UTC)
        if spec.evaluated_at is not None and spec.evaluated_at.tzinfo is None
        else (spec.evaluated_at.astimezone(UTC) if spec.evaluated_at is not None else datetime.now(UTC))
    )
    with db.session() as sess:
        existing = sess.get(ExternalReferenceModel, (spec.model_id, spec.eval_suite_id))
        if existing is None:
            record = ExternalReferenceModel(
                model_id=spec.model_id,
                eval_suite_id=spec.eval_suite_id,
                display_name=spec.display_name,
                organization=spec.organization,
                n_active_params=spec.n_active_params,
                n_total_params=spec.n_total_params,
                training_tokens=spec.training_tokens,
                tokens_provenance=spec.tokens_provenance,
                estimated_pretraining_flops=spec.estimated_pretraining_flops,
                bpb=spec.bpb,
                monorepo_eval_log_ppl=spec.monorepo_eval_log_ppl,
                monorepo_eval_bpb=spec.monorepo_eval_bpb,
                evaluated_at=evaluated_at,
                notes=spec.notes,
            )
            sess.add(record)
            sess.flush()
            return record

        existing.display_name = spec.display_name
        existing.organization = spec.organization
        existing.n_active_params = spec.n_active_params
        existing.n_total_params = spec.n_total_params
        existing.training_tokens = spec.training_tokens
        existing.tokens_provenance = spec.tokens_provenance
        existing.estimated_pretraining_flops = spec.estimated_pretraining_flops
        existing.bpb = spec.bpb
        existing.monorepo_eval_log_ppl = spec.monorepo_eval_log_ppl
        existing.monorepo_eval_bpb = spec.monorepo_eval_bpb
        existing.evaluated_at = evaluated_at
        existing.notes = spec.notes
        sess.flush()
        return existing


def score_exact_match_probe(
    probe_name: str,
    predictions: Sequence[str],
    references: Sequence[str],
) -> MicroProbeResult:
    """Score exact-match predictions for deterministic capability micro-probes.

    Intended for real model outputs on induction, associative recall, arithmetic,
    state tracking, and NIAH/RULER exact retrieval tasks.
    """
    if not probe_name.strip():
        raise ValueError("probe_name must not be empty")
    n_items = len(predictions)
    if n_items == 0:
        raise ValueError("predictions must not be empty")
    if len(references) != n_items:
        raise ValueError("predictions and references must have equal length")

    correct = 0
    incorrect_indices: list[int] = []
    for idx, (pred, ref) in enumerate(zip(predictions, references, strict=True)):
        if pred.strip() == ref.strip():
            correct += 1
        else:
            incorrect_indices.append(idx)

    return MicroProbeResult(
        probe_name=probe_name,
        score=float(correct) / float(n_items),
        n_items=n_items,
        details={
            "correct": correct,
            "incorrect": n_items - correct,
            "incorrect_indices": incorrect_indices,
        },
    )


class PretrainEvalAdapter:
    """Native wrapper around pinned `model1-recipe` eval submodules (`evals/{pretrain,general,sft}-eval`)."""

    def __init__(
        self,
        target_repo_root: Path,
        *,
        required_submodules: Sequence[str] = DEFAULT_EVAL_SUBMODULES,
    ) -> None:
        self.target_repo_root = target_repo_root.resolve()
        self.required_submodules = tuple(required_submodules)

    def verify_submodules(self) -> dict[str, Path]:
        """Ensure every pinned eval submodule directory exists under `target_repo_root`."""
        resolved: dict[str, Path] = {}
        missing: list[str] = []
        for rel in self.required_submodules:
            sub_path = (self.target_repo_root / Path(rel)).resolve()
            if not sub_path.exists() or not sub_path.is_dir():
                missing.append(rel)
            else:
                resolved[rel] = sub_path
        if missing:
            raise FileNotFoundError(
                f"Missing required eval submodule(s) under {self.target_repo_root}: {missing}"
            )
        return resolved

    def get_eval_harness_sha(self, submodule: str = "evals/pretrain-eval") -> str:
        """Read the pinned git HEAD SHA of an eval submodule cleanly across OSes."""
        sub_path = (self.target_repo_root / Path(submodule)).resolve()
        if not sub_path.exists() or not sub_path.is_dir():
            raise FileNotFoundError(f"Eval submodule directory does not exist: {sub_path}")
        proc = subprocess.run(
            ["git", "-C", str(sub_path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        sha = proc.stdout.strip()
        if not sha:
            raise RuntimeError(f"Empty git HEAD SHA returned for submodule {sub_path}")
        return sha

    @staticmethod
    def parse_pretrain_eval_json(
        json_path: Path,
        *,
        run_id: str,
        step: int,
        tokens_seen: int,
        direct_flops: float,
        all_in_flops: float,
        wallclock_gpu_hours: float,
        schedule_phase: str = "decayed",
        is_wsd_cooldown: bool = False,
        default_eval_suite_id: str = "uncheatable_v1",
        ts: datetime | None = None,
    ) -> list[EvalResultRow]:
        """Parse canonical `pretrain-eval` result JSON into typed `EvalResultRow` records.

        Supports both:
        1. Flat domain-dict format: `{"eval_suite_id": ..., "domains": {"code": {...}}}`
        2. List-of-metrics format: `{"results": [...]}` or `{"metrics": [...]}` or bare `[...]`
        """
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        eval_ts = (
            ts.replace(tzinfo=UTC)
            if ts is not None and ts.tzinfo is None
            else (ts.astimezone(UTC) if ts is not None else datetime.now(UTC))
        )

        defaults: dict[str, Any] = {
            "eval_suite_id": default_eval_suite_id,
            "context_mode": "file",
            "eval_context_len": None,
        }
        rows: list[EvalResultRow] = []

        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, Mapping):
                    raise ValueError(f"Expected mapping entry in JSON list, got {type(entry).__name__}")
                rows.extend(
                    _build_rows_from_entry(
                        entry,
                        domain_override=None,
                        defaults=defaults,
                        run_id=run_id,
                        step=step,
                        ts=eval_ts,
                        tokens_seen=tokens_seen,
                        direct_flops=direct_flops,
                        all_in_flops=all_in_flops,
                        wallclock_gpu_hours=wallclock_gpu_hours,
                        schedule_phase=schedule_phase,
                        is_wsd_cooldown=is_wsd_cooldown,
                    )
                )
            return rows

        if not isinstance(raw, Mapping):
            raise ValueError(f"Unsupported pretrain-eval JSON root type: {type(raw).__name__}")

        defaults["eval_suite_id"] = str(raw.get("eval_suite_id") or default_eval_suite_id)
        defaults["context_mode"] = str(raw.get("context_mode") or "file")
        defaults["eval_context_len"] = _opt_int(raw.get("eval_context_len"))

        if "domains" in raw:
            domains = raw["domains"]
            if not isinstance(domains, Mapping):
                raise ValueError("'domains' field must be a mapping of domain -> metrics")
            for domain_name, payload in domains.items():
                if not isinstance(payload, Mapping):
                    raise ValueError(
                        f"Domain entry {domain_name!r} must be a mapping, got {type(payload).__name__}"
                    )
                rows.extend(
                    _build_rows_from_entry(
                        payload,
                        domain_override=str(domain_name),
                        defaults=defaults,
                        run_id=run_id,
                        step=step,
                        ts=eval_ts,
                        tokens_seen=tokens_seen,
                        direct_flops=direct_flops,
                        all_in_flops=all_in_flops,
                        wallclock_gpu_hours=wallclock_gpu_hours,
                        schedule_phase=schedule_phase,
                        is_wsd_cooldown=is_wsd_cooldown,
                    )
                )
            return rows

        list_key = "results" if "results" in raw else ("metrics" if "metrics" in raw else None)
        if list_key is not None:
            entries = raw[list_key]
            if not isinstance(entries, list):
                raise ValueError(f"'{list_key}' field must be a list of metric entries")
            for entry in entries:
                if not isinstance(entry, Mapping):
                    raise ValueError(
                        f"Expected mapping in '{list_key}', got {type(entry).__name__}"
                    )
                rows.extend(
                    _build_rows_from_entry(
                        entry,
                        domain_override=None,
                        defaults=defaults,
                        run_id=run_id,
                        step=step,
                        ts=eval_ts,
                        tokens_seen=tokens_seen,
                        direct_flops=direct_flops,
                        all_in_flops=all_in_flops,
                        wallclock_gpu_hours=wallclock_gpu_hours,
                        schedule_phase=schedule_phase,
                        is_wsd_cooldown=is_wsd_cooldown,
                    )
                )
            return rows

        raise ValueError(
            "Unrecognized pretrain-eval JSON schema: expected 'domains', 'results', 'metrics', or top-level list"
        )

    @staticmethod
    def write_eval_results_to_parquet(
        writer: ParquetTelemetryWriter,
        rows: Sequence[EvalResultRow],
    ) -> None:
        write_eval_results_to_parquet(writer, rows)

    @staticmethod
    def register_external_reference_model(
        db: DatabaseManager,
        spec: ExternalBenchmarkSpec,
    ) -> ExternalReferenceModel:
        return register_external_reference_model(db, spec)

    @staticmethod
    def score_exact_match_probe(
        probe_name: str,
        predictions: Sequence[str],
        references: Sequence[str],
    ) -> MicroProbeResult:
        return score_exact_match_probe(probe_name, predictions, references)


__all__ = [
    "DEFAULT_EVAL_SUBMODULES",
    "EvalResultRow",
    "ExternalBenchmarkSpec",
    "MicroProbeResult",
    "PretrainEvalAdapter",
    "register_external_reference_model",
    "score_exact_match_probe",
    "write_eval_results_to_parquet",
]
