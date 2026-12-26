"""Persistent Layer 1 store for closed-loop recursive feedback cycle telemetry.

Stores append-only JSONL `RecursionCycleRecord` logs locally (`./data/recursion/cycles.jsonl`)
and optionally mirrors them to the configured remote S3/RustFS `ArtifactStore` so every
recursive evolution cycle is auditable and exportable into RSI training datasets.
"""

from __future__ import annotations

import contextlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.common.provenance import compute_sha256_hex
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy, create_artifact_store

RECURSION_SCHEMA_VERSION = "reishi.recursion_cycle.v1"
RECURSION_REL_PATH = "data/recursion/cycles.jsonl"
RECURSION_ARTIFACT_KEY = "recursion/cycles.jsonl"
GENESIS_CYCLE_HASH = "0" * 64

RecursionTrigger = Literal["manual_api", "mcp", "daemon_tick", "scheduler", "cli"]
RecursionStageStatus = Literal["ok", "skipped", "error"]
RecursionPromotionMode = Literal["auto_quorum", "stage_only"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CheckBalanceResult(_StrictModel):
    """Single deterministic check-and-balance governance verdict inside a recursion cycle."""

    check_id: str = Field(min_length=1)
    scope: str = Field(default="global")
    passed: bool
    blocking: bool = True
    summary: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)


class PredictionCalibrationSummary(_StrictModel):
    """Archive-wide quantitative prediction accuracy & optimism-bias calibration."""

    n_scored: int = Field(default=0, ge=0)
    mae_m_flop: float | None = None
    mean_bias_m_flop: float | None = None
    bias_by_axis: dict[str, float] = Field(default_factory=dict)


class IdeaSourceHitRate(_StrictModel):
    """Realized hit rate of accepted ideas grouped by proposal origin."""

    source: str = Field(min_length=1)
    total_decided: int = Field(default=0, ge=0)
    confirmed: int = Field(default=0, ge=0)
    refuted: int = Field(default=0, ge=0)
    hit_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    priority_adjustment: float = 0.0


class OosRankerAudit(_StrictModel):
    """Out-of-sample cross-validated + temporal + permutation + deterministic replay audit."""

    k_folds: int = Field(default=5, ge=2)
    n_samples: int = Field(default=0, ge=0)
    incumbent_oos: float = 0.0
    candidate_oos: float = 0.0
    oos_delta: float = 0.0
    oos_se: float = Field(default=0.0, ge=0.0)
    oos_z: float = 0.0
    in_sample_delta: float = 0.0
    overfit_gap: float = 0.0
    temporal_oos_delta: float | None = None
    permutation_p_value: float | None = None
    n_permutations: int = Field(default=0, ge=0)
    deterministic_verified: bool = False
    id_invariance_max_diff: float = Field(default=0.0, ge=0.0)
    order_invariance_max_diff: float = Field(default=0.0, ge=0.0)
    adversarial_inputs_passed: bool = True
    shadow_rank_spearman: float | None = None
    shadow_top1_changed: bool = False


class LedgerIntegrityReport(_StrictModel):
    """Cryptographic hash-chain & state-transition verification over `cycles.jsonl`."""

    total_records: int = Field(default=0, ge=0)
    chained_records: int = Field(default=0, ge=0)
    legacy_unchained_records: int = Field(default=0, ge=0)
    chain_valid: bool = True
    broken_links: list[str] = Field(default_factory=list)
    tampered_record_ids: list[str] = Field(default_factory=list)
    external_transitions: int = Field(default=0, ge=0)
    latest_record_hash: str = ""


class RecursionStageOutcome(_StrictModel):
    """Structured outcome for a single closed-loop stage in a recursion cycle."""

    stage: str = Field(min_length=1)
    status: RecursionStageStatus = "ok"
    count: int = Field(default=0, ge=0)
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class CptLineageGain(_StrictModel):
    """Measured intra-checkpoint Stage-FLOPs compute multiplier between CPT siblings."""

    base_checkpoint_id: str = Field(min_length=1)
    eval_suite_id: str = Field(min_length=1)
    baseline_run_id: str = Field(min_length=1)
    winning_run_id: str = Field(min_length=1)
    stage_m_flop: float = Field(gt=0.0)
    best_bpb: float = Field(gt=0.0)
    baseline_best_bpb: float = Field(gt=0.0)
    step0_bpb: float | None = None
    delta_from_step0_bpb: float | None = None
    winning_stage_flops_at_target: float | None = None
    baseline_stage_flops_at_target: float | None = None
    run_count: int = Field(default=2, ge=1)


class RecursionCycleRecord(_StrictModel):
    """Immutable audit record of one full closed-loop recursion cycle."""

    schema_version: str = RECURSION_SCHEMA_VERSION
    cycle_id: str = Field(min_length=1)
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    completed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    trigger: RecursionTrigger = "manual_api"
    dry_run: bool = False
    promotion_mode: RecursionPromotionMode = "auto_quorum"
    input_snapshot_digest: str = ""
    output_snapshot_digest: str = ""
    prev_cycle_hash: str = ""
    record_hash: str = ""
    noop_skipped: bool = False
    external_mutation_detected: bool = False
    harness_version_before: str = "h0"
    harness_version_after: str = "h0"
    auto_ingested_files: int = Field(default=0, ge=0)
    runs_skeptic_audited: int = Field(default=0, ge=0)
    cpt_gains_detected: list[CptLineageGain] = Field(default_factory=list)
    ideas_synthesized: int = Field(default=0, ge=0)
    ideas_skipped_duplicate: int = Field(default=0, ge=0)
    ideas_outcome_closed: int = Field(default=0, ge=0)
    ideas_reranked: int = Field(default=0, ge=0)
    memory_distilled: bool = False
    memory_branch_id: str | None = None
    memory_promoted: bool = False
    guardrails_distilled: bool = False
    guardrails_branch_id: str | None = None
    guardrails_promoted: bool = False
    ranker_evolved: bool = False
    ranker_branch_id: str | None = None
    ranker_promoted: bool = False
    integrity_calibrations: int = Field(default=0, ge=0)
    custom_rules_mined: int = Field(default=0, ge=0)
    harness_rolled_back: bool = False
    rollback_target_version: str | None = None
    literature_items_ingested: int = Field(default=0, ge=0)
    dynamic_literature_queries: list[str] = Field(default_factory=list)
    prediction_calibration: PredictionCalibrationSummary | None = None
    idea_source_hit_rates: list[IdeaSourceHitRate] = Field(default_factory=list)
    oos_ranker_audit: OosRankerAudit | None = None
    checks_and_balances: list[CheckBalanceResult] = Field(default_factory=list)
    approval_requests_created: list[str] = Field(default_factory=list)
    stages: list[RecursionStageOutcome] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def compute_cycle_record_hash(record: RecursionCycleRecord) -> str:
    """Compute canonical SHA-256 tamper-evidence hash over a `RecursionCycleRecord`."""
    payload = record.model_dump(mode="json", exclude={"record_hash"})
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return compute_sha256_hex(blob)


class RecursionCycleStore:
    """Thread-safe local JSONL + optional S3 mirror store for `RecursionCycleRecord`s."""

    def __init__(
        self,
        cfg: ReishiConfig | None = None,
        *,
        base_dir: Path | None = None,
        log_path: Path | None = None,
        artifact_store: ArtifactStore | None = None,
        max_retained: int = 500,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._max_retained = max(10, int(max_retained))
        self._lock = threading.Lock()
        if log_path is not None:
            self._log_path = log_path.expanduser().resolve()
        elif cfg is not None:
            self._log_path = resolve_path(f"./{RECURSION_REL_PATH}", base_dir)
        else:
            root = base_dir if base_dir is not None else Path.cwd()
            self._log_path = (root / RECURSION_REL_PATH).resolve()

        self._artifact_store = artifact_store
        if (
            self._artifact_store is None
            and cfg is not None
            and cfg.profile.mode == StorageMode.REMOTE
        ):
            with contextlib.suppress(Exception):
                self._artifact_store = create_artifact_store(cfg, base_dir=base_dir)

    @property
    def log_path(self) -> Path:
        return self._log_path

    def _read_lines(self) -> list[RecursionCycleRecord]:
        raw_text: str | None = None
        if self._log_path.is_file():
            with contextlib.suppress(OSError):
                raw_text = self._log_path.read_text(encoding="utf-8")
        if raw_text is None and self._artifact_store is not None:
            with contextlib.suppress(Exception):
                raw_bytes = self._artifact_store.get_bytes(RECURSION_ARTIFACT_KEY)
                raw_text = raw_bytes.decode("utf-8", errors="replace")
                atomic_write_text(self._log_path, raw_text)
        if not raw_text:
            return []
        records: list[RecursionCycleRecord] = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            with contextlib.suppress(Exception):
                records.append(RecursionCycleRecord.model_validate_json(stripped))
        return records

    def list_recent(self, *, limit: int = 30) -> list[RecursionCycleRecord]:
        """Return most-recent recursion cycles first."""
        with self._lock:
            records = self._read_lines()
        if limit <= 0:
            return []
        return list(reversed(records[-limit:]))

    def verify_chain(self) -> LedgerIntegrityReport:
        """Verify tamper-evident cryptographic hash chain & snapshot continuity."""
        with self._lock:
            records = self._read_lines()

        if not records:
            return LedgerIntegrityReport(total_records=0, chain_valid=True)

        legacy = 0
        chained = 0
        broken_links: list[str] = []
        tampered: list[str] = []
        external_transitions = 0
        expected_prev: str | None = None
        latest_hash = ""
        prev_output_digest = ""

        for idx, rec in enumerate(records):
            if (
                idx > 0
                and prev_output_digest
                and rec.input_snapshot_digest
                and rec.input_snapshot_digest != prev_output_digest
            ):
                external_transitions += 1
            if rec.output_snapshot_digest:
                prev_output_digest = rec.output_snapshot_digest

            if not rec.record_hash:
                if chained > 0:
                    # An unhashed record appearing AFTER hash-chaining began is tampering!
                    tampered.append(rec.cycle_id)
                else:
                    legacy += 1
                continue

            chained += 1
            recomputed = compute_cycle_record_hash(rec)
            if recomputed != rec.record_hash:
                tampered.append(rec.cycle_id)

            if expected_prev is None:
                if rec.prev_cycle_hash not in {"", GENESIS_CYCLE_HASH}:
                    broken_links.append(
                        f"{rec.cycle_id}: unexpected initial prev_cycle_hash={rec.prev_cycle_hash[:12]}"
                    )
            elif rec.prev_cycle_hash != expected_prev:
                broken_links.append(
                    f"{rec.cycle_id}: expected prev={expected_prev[:12]}, got {rec.prev_cycle_hash[:12]}"
                )
            expected_prev = rec.record_hash
            latest_hash = rec.record_hash

        return LedgerIntegrityReport(
            total_records=len(records),
            chained_records=chained,
            legacy_unchained_records=legacy,
            chain_valid=(not broken_links and not tampered),
            broken_links=broken_links,
            tampered_record_ids=tampered,
            external_transitions=external_transitions,
            latest_record_hash=latest_hash,
        )

    def append(self, record: RecursionCycleRecord) -> RecursionCycleRecord:
        """Atomically hash-chain and append a cycle record locally and mirror to S3."""
        with self._lock:
            records = self._read_lines()
            prev_hash = GENESIS_CYCLE_HASH
            if records and records[-1].record_hash:
                prev_hash = records[-1].record_hash
            sealed = record.model_copy(update={"prev_cycle_hash": prev_hash, "record_hash": ""})
            sealed = sealed.model_copy(update={"record_hash": compute_cycle_record_hash(sealed)})
            records.append(sealed)
            if len(records) > self._max_retained:
                records = records[-self._max_retained :]
            payload = (
                "\n".join(
                    json.dumps(r.model_dump(mode="json"), separators=(",", ":"), sort_keys=True)
                    for r in records
                )
                + "\n"
            )
            atomic_write_text(self._log_path, payload)
            if self._artifact_store is not None:
                with contextlib.suppress(Exception):
                    self._artifact_store.put_bytes(
                        RECURSION_ARTIFACT_KEY,
                        payload.encode("utf-8"),
                        retention_policy=RetentionPolicy.MILESTONE,
                        kind="recursion_cycle_log",
                        metadata={"schema_version": RECURSION_SCHEMA_VERSION},
                    )
        return sealed


__all__ = [
    "GENESIS_CYCLE_HASH",
    "RECURSION_ARTIFACT_KEY",
    "RECURSION_REL_PATH",
    "RECURSION_SCHEMA_VERSION",
    "CheckBalanceResult",
    "CptLineageGain",
    "IdeaSourceHitRate",
    "LedgerIntegrityReport",
    "OosRankerAudit",
    "PredictionCalibrationSummary",
    "RecursionCycleRecord",
    "RecursionCycleStore",
    "RecursionPromotionMode",
    "RecursionStageOutcome",
    "RecursionStageStatus",
    "RecursionTrigger",
    "compute_cycle_record_hash",
]
