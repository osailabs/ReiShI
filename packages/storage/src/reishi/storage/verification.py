"""Safe, read-only projections of recorded verification checks and source identities."""

from __future__ import annotations

from typing import Any

from reishi.common.provenance import compute_sha256_hex
from reishi.storage.models import EnvFingerprint, EvalSuite, Experiment, Run

_FLAGS = {
    "layering_dag_passed": "layering_dag",
    "causality_check_passed": "future_token_causality",
    "gradcheck_passed": "gradcheck",
    "mup_check_passed": "mup_width_invariance",
    "kernel_equiv_passed": "kernel_numerical_equiv",
}


def recorded_checks(run: Run) -> dict[str, bool]:
    """Only emit actual boolean outcomes. Failed checks take precedence over summary flags."""
    report = run.preflight_report or {}
    checks: dict[str, bool] = {}

    def add(name: str, value: object) -> None:
        if isinstance(value, bool):
            checks[name] = value and checks.get(name, True)

    for field, name in _FLAGS.items():
        add(name, getattr(run, field))
        add(name, report.get(field))
    for source in (report, report.get("dispatch_preflight")):
        if not isinstance(source, dict):
            continue
        add("preflight", source.get("passed"))
        items = source.get("checks")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get("skipped"):
                continue
            check_name = item.get("name")
            if isinstance(check_name, str) and check_name:
                add(check_name, item.get("passed"))
    return checks


def manifest_digest(suite: EvalSuite | None) -> str | None:
    """Auto-ingestion uses a name-derived identifier when no manifest is available."""
    if suite is None or suite.manifest_sha256 == compute_sha256_hex(f"suite:{suite.eval_suite_id}"):
        return None
    return suite.manifest_sha256


def inferred_environment(fp: EnvFingerprint | None) -> bool:
    """The importer has no harness revision, tokenizer digest or measured seed."""
    return fp is not None and fp.eval_harness_sha == compute_sha256_hex("auto-ingest-harness")


def run_provenance(
    run: Run,
    exp: Experiment | None,
    fp: EnvFingerprint | None,
) -> dict[str, Any]:
    """Keep inferred importer identifiers distinct from observed harness and tokenizer hashes."""
    inferred = inferred_environment(fp)
    return {
        "experiment_id": run.experiment_id,
        "candidate_git_sha": exp.candidate_git_sha if exp else None,
        "config_hash": exp.config_hash if exp else None,
        "dataset_snapshot_id": run.dataset_snapshot_id,
        "checkpoint_sha256": run.checkpoint_sha256,
        "fingerprint_hash": run.fingerprint_hash,
        "environment_inferred": inferred,
        "tokenizer_hash": fp.tokenizer_hash if fp and not inferred else None,
        "eval_harness_sha": fp.eval_harness_sha if fp and not inferred else None,
        "dataloader_seed": fp.dataloader_seed if fp and not inferred else None,
        "recorded_checks": recorded_checks(run),
    }
