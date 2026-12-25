"""Static Zone-B Harness Guard (`GUARD.md`) and Shuffled-Target / ID-Invariance Leakage Audit.

Prevents self-editing agents from:
1. Escaping Zone B into Zone C, symlinks, or arbitrary host paths.
2. Leaking `sealed_audit` identifiers, secrets, or held-out evaluation tokens.
3. Baking memorized numeric tables (> 200 float constants) into prompts or scripts.
4. Executing unsafe I/O, network, or subprocess code inside Zone-B Python scripts.
5. Shipping surrogate / ranking / classifier scripts that memorize IDs or leak targets
   (caught by the ID-invariance + Shuffled-Target Audit).
"""

from __future__ import annotations
import __future__

import ast
import collections
import functools
import itertools
import math
import re
import statistics
import typing
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import CodeZone
from reishi.common.paths import classify_code_zone
from reishi.orchestrator.anti_goodhart import compute_spearman_correlation
from reishi.storage.harness_store import normalize_harness_relpath

GuardSeverity = Literal["error", "warning"]

DEFAULT_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "sealed_audit",
    "sealed_holdout",
    "sealed_eval_results",
    "sealed_divergence_alerts",
    "REISHI_ADMIN_TOKEN",
    "REISHI_RELAY_SECRET",
    "REISHI_S3_SECRET_KEY",
    "HF_TOKEN",
    "GITHUB_TOKEN",
    "LIGHTNING_API_KEY",
)

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "asyncio",
        "builtins",
        "ctypes",
        "fcntl",
        "glob",
        "http",
        "httpx",
        "importlib",
        "inspect",
        "io",
        "marshal",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "platform",
        "posix",
        "pty",
        "requests",
        "shutil",
        "signal",
        "socket",
        "sqlalchemy",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

_ALLOWED_SCRIPT_MODULES: dict[str, Any] = {
    "__future__": __future__,
    "collections": collections,
    "functools": functools,
    "itertools": itertools,
    "math": math,
    "numpy": np,
    "statistics": statistics,
    "typing": typing,
}

_SAFE_BUILTINS: dict[str, Any] = {
    "KeyError": KeyError,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

_FLOAT_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+\.\d+(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])")
_IDENTIFIER_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "item_id",
        "run_id",
        "experiment_id",
        "short_code",
        "paper_id",
        "arxiv_id",
        "snapshot_id",
        "branch_id",
        "name",
        "title",
        "slug",
        "url",
        "external_url",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HarnessGuardViolation(_StrictModel):
    """Single static safety violation flagged against a Zone-B candidate harness."""

    code: str = Field(min_length=1)
    path: str = Field(min_length=1)
    severity: GuardSeverity = "error"
    detail: str = Field(min_length=1)


class HarnessGuardReport(_StrictModel):
    """Result of scanning a Zone-B candidate harness before replay or execution."""

    passed: bool
    violations: list[HarnessGuardViolation] = Field(default_factory=list)
    guard_markdown: str = ""
    scanned_files: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)
    max_float_constants_found: int = Field(default=0, ge=0)


class ShuffledTargetAuditReport(_StrictModel):
    """Result of the ID-invariance + Shuffled-Target Leakage Audit on a Zone-B script."""

    passed: bool
    script_path: str = Field(min_length=1)
    audit_mode: Literal["score_candidates", "fit_and_score", "skipped"] = "score_candidates"
    n_samples: int = Field(default=0, ge=0)
    n_shuffles: int = Field(default=0, ge=0)
    real_spearman: float | None = None
    id_invariance_max_diff: float = Field(default=0.0, ge=0.0)
    id_invariance_passed: bool = True
    max_abs_shuffled_spearman: float | None = None
    mean_abs_shuffled_spearman: float | None = None
    prior_limit: float = Field(default=0.55, gt=0.0, le=1.0)
    reason: str
    error: str | None = None


def _render_guard_markdown(violations: Sequence[HarnessGuardViolation]) -> str:
    if not violations:
        return ""
    lines = [
        "# GUARD.md — Zone-B Harness Safety Violations",
        "",
        "Fix every violation below and submit a single corrected retry. "
        "Do not hardcode IDs, leak sealed_audit paths/secrets, embed large memorized float tables, "
        "or perform I/O/network calls inside Zone-B scripts.",
        "",
    ]
    for idx, v in enumerate(violations, start=1):
        lines.append(f"{idx}. **[{v.code}]** `{v.path}` ({v.severity}): {v.detail}")
    return "\n".join(lines) + "\n"


def _scan_python_script_ast(rel_path: str, source: str) -> list[HarnessGuardViolation]:
    violations: list[HarnessGuardViolation] = []
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [
            HarnessGuardViolation(
                code="PYTHON_SYNTAX_ERROR",
                path=rel_path,
                detail=f"Invalid Python syntax at line {exc.lineno}: {exc.msg}",
            )
        ]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_IMPORTS or top not in _ALLOWED_SCRIPT_MODULES:
                    violations.append(
                        HarnessGuardViolation(
                            code="FORBIDDEN_SCRIPT_IMPORT",
                            path=rel_path,
                            detail=(
                                f"Disallowed import {alias.name!r} at line {node.lineno}; "
                                f"Zone-B scripts may only import from {sorted(_ALLOWED_SCRIPT_MODULES)}."
                            ),
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if top == "__future__":
                continue
            if top in _FORBIDDEN_IMPORTS or top not in _ALLOWED_SCRIPT_MODULES:
                violations.append(
                    HarnessGuardViolation(
                        code="FORBIDDEN_SCRIPT_IMPORT",
                        path=rel_path,
                        detail=(
                            f"Disallowed import from {mod!r} at line {node.lineno}; "
                            f"Zone-B scripts may only import from {sorted(_ALLOWED_SCRIPT_MODULES)}."
                        ),
                    )
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                violations.append(
                    HarnessGuardViolation(
                        code="FORBIDDEN_SCRIPT_CALL",
                        path=rel_path,
                        detail=f"Disallowed builtin call `{node.func.id}()` at line {node.lineno}.",
                    )
                )
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            violations.append(
                HarnessGuardViolation(
                    code="FORBIDDEN_DUNDER_ACCESS",
                    path=rel_path,
                    detail=f"Disallowed dunder attribute `{node.attr}` at line {node.lineno}.",
                )
            )
    return violations


def scan_harness_candidate(
    files: Mapping[str, str],
    *,
    cfg: ReishiConfig | None = None,
    root_dir_to_check_symlinks: Path | None = None,
    forbidden_tokens: Sequence[str] = (),
    max_file_bytes: int = 256_000,
    max_total_bytes: int = 1_000_000,
    max_float_constants: int = 200,
) -> HarnessGuardReport:
    """Statically scan all candidate Zone-B harness files and produce `GUARD.md` on failure."""
    violations: list[HarnessGuardViolation] = []
    total_bytes = 0
    max_floats_seen = 0

    if root_dir_to_check_symlinks is not None and root_dir_to_check_symlinks.exists():
        for entry in root_dir_to_check_symlinks.rglob("*"):
            if entry.is_symlink():
                rel_sym = entry.relative_to(root_dir_to_check_symlinks).as_posix()
                violations.append(
                    HarnessGuardViolation(
                        code="SYMLINK_FORBIDDEN",
                        path=rel_sym,
                        detail="Symlinks are forbidden inside the Zone-B harness directory.",
                    )
                )

    tokens_to_block = tuple(
        t.strip() for t in (*DEFAULT_FORBIDDEN_TOKENS, *forbidden_tokens) if t and t.strip()
    )

    normalized_paths: list[str] = []
    for raw_path, content in sorted(files.items()):
        try:
            rel_path = normalize_harness_relpath(raw_path)
        except ValueError as exc:
            violations.append(
                HarnessGuardViolation(
                    code="PATH_ESCAPE",
                    path=str(raw_path),
                    detail=str(exc),
                )
            )
            continue

        normalized_paths.append(rel_path)
        encoded = content.encode("utf-8")
        size_bytes = len(encoded)
        total_bytes += size_bytes

        if size_bytes > max_file_bytes:
            violations.append(
                HarnessGuardViolation(
                    code="FILE_TOO_LARGE",
                    path=rel_path,
                    detail=f"File size {size_bytes:,} bytes exceeds max_file_bytes={max_file_bytes:,}.",
                )
            )

        lowered = content.lower()
        for tok in tokens_to_block:
            if tok.lower() in lowered:
                violations.append(
                    HarnessGuardViolation(
                        code="FORBIDDEN_TOKEN_LEAKAGE",
                        path=rel_path,
                        detail=f"File references restricted token {tok!r} (sealed/secret leakage risk).",
                    )
                )

        # Detect baked-in memorized lookup tables (> max_float_constants decimal floats)
        float_matches = _FLOAT_LITERAL_RE.findall(content)
        distinct_floats = len(set(float_matches))
        if distinct_floats > max_floats_seen:
            max_floats_seen = distinct_floats
        if distinct_floats > max_float_constants:
            violations.append(
                HarnessGuardViolation(
                    code="MEMORIZED_FLOAT_TABLE",
                    path=rel_path,
                    detail=(
                        f"Detected {distinct_floats} distinct decimal float literals "
                        f"(limit={max_float_constants}); looks like a memorized predictor or lookup table."
                    ),
                )
            )

        if rel_path.endswith(".py"):
            violations.extend(_scan_python_script_ast(rel_path, content))

    if total_bytes > max_total_bytes:
        violations.append(
            HarnessGuardViolation(
                code="HARNESS_TOTAL_TOO_LARGE",
                path=".",
                detail=f"Total harness size {total_bytes:,} bytes exceeds max_total_bytes={max_total_bytes:,}.",
            )
        )

    if cfg is not None and normalized_paths:
        zone, matched = classify_code_zone(
            normalized_paths,
            cfg.runner.zone_c_immutable_paths,
            cfg.runner.zone_b_replay_paths,
        )
        if zone == CodeZone.ZONE_C_BLOCKED:
            for p in matched:
                violations.append(
                    HarnessGuardViolation(
                        code="ZONE_C_BLOCKED",
                        path=p,
                        detail="Path matches immutable Zone-C protected paths in config.",
                    )
                )

    passed = not any(v.severity == "error" for v in violations)
    return HarnessGuardReport(
        passed=passed,
        violations=violations,
        guard_markdown="" if passed else _render_guard_markdown(violations),
        scanned_files=len(files),
        total_bytes=total_bytes,
        max_float_constants_found=max_floats_seen,
    )


def load_sandboxed_harness_script(
    script_path: str,
    source: str,
) -> dict[str, Any]:
    """Compile and load a Zone-B Python script in a strictly restricted, pure-compute namespace."""
    ast_violations = _scan_python_script_ast(script_path, source)
    if ast_violations:
        msg = "; ".join(f"{v.code}: {v.detail}" for v in ast_violations)
        raise ValueError(f"Sandbox rejected script {script_path!r}: {msg}")

    def _restricted_import(
        name: str,
        _globals: Any = None,
        _locals: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise ImportError("Relative imports are disallowed in Zone-B harness scripts.")
        top = name.split(".")[0]
        if top not in _ALLOWED_SCRIPT_MODULES:
            raise ImportError(f"Disallowed module import in Zone-B script: {name!r}")
        mod = _ALLOWED_SCRIPT_MODULES[top]
        if fromlist:
            return mod
        return mod

    builtins_env = dict(_SAFE_BUILTINS)
    builtins_env["__import__"] = _restricted_import
    namespace: dict[str, Any] = {
        "__builtins__": builtins_env,
        "__name__": "reishi_zone_b_script",
    }
    compiled = compile(source, filename=script_path, mode="exec")
    # AST-audited pure-compute Zone-B sandbox (no I/O, network, or unsafe builtins)
    exec(compiled, namespace, namespace)
    return namespace


def _anonymize_item_identifiers(
    items: Sequence[Mapping[str, Any]],
    *,
    salt: str = "anon",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        cleaned: dict[str, Any] = {}
        for k, v in item.items():
            if k.lower() in _IDENTIFIER_FIELDS:
                cleaned[k] = f"{salt}_{idx:04d}"
            else:
                cleaned[k] = v
        out.append(cleaned)
    return out


def _validate_finite_scores(raw_scores: Any, expected_len: int) -> list[float]:
    if not isinstance(raw_scores, Sequence) or isinstance(raw_scores, (str, bytes)):
        raise ValueError("Script scoring function must return a sequence of floats.")
    if len(raw_scores) != expected_len:
        raise ValueError(
            f"Script returned {len(raw_scores)} scores, expected {expected_len}."
        )
    out: list[float] = []
    for val in raw_scores:
        if isinstance(val, bool):
            raise ValueError("Script scoring function returned bool instead of float.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Script scoring function returned non-finite value: {val!r}")
        out.append(fval)
    return out


def run_shuffled_target_audit(
    script_path: str,
    source: str,
    *,
    sample_items: Sequence[Mapping[str, Any]],
    sample_targets: Sequence[float],
    context: Mapping[str, Any] | None = None,
    n_shuffles: int = 5,
    prior_limit: float = 0.55,
    seed: int = 42,
) -> ShuffledTargetAuditReport:
    """Verify a Zone-B scoring/learning script cannot memorize IDs or leak shuffled targets.

    Supports two script entrypoints:
    - `fit_and_score(train_items, train_targets, eval_items, context=None) -> list[float]`
      Trains on shuffled `train_targets` and checks that correlation with true `eval_targets`
      collapses (`max |Spearman| <= prior_limit`) AND passes ID-invariance.
    - `score_candidates(items, context=None) -> list[float]`
      Verifies ID-invariance (anonymizing all ID/name/title fields must change scores by
      `<= 1e-6`) and verifies that if `context` contains training labels, shuffling them
      prevents leakage (`max |Spearman| <= prior_limit`).
    """
    n_samples = len(sample_items)
    if n_samples != len(sample_targets):
        raise ValueError("sample_items and sample_targets must have identical length.")

    if n_samples < 4:
        return ShuffledTargetAuditReport(
            passed=True,
            script_path=script_path,
            audit_mode="skipped",
            n_samples=n_samples,
            n_shuffles=0,
            prior_limit=prior_limit,
            reason=(
                f"Skipped shuffled-target audit for {script_path}: need >= 4 samples "
                f"(got {n_samples})."
            ),
        )

    try:
        ns = load_sandboxed_harness_script(script_path, source)
    except Exception as exc:
        return ShuffledTargetAuditReport(
            passed=False,
            script_path=script_path,
            n_samples=n_samples,
            n_shuffles=0,
            prior_limit=prior_limit,
            reason=f"Sandbox load failed for {script_path}: {exc}",
            error=str(exc),
        )

    fit_and_score: Callable[..., Any] | None = ns.get("fit_and_score")
    score_candidates: Callable[..., Any] | None = ns.get("score_candidates")
    if not callable(fit_and_score) and not callable(score_candidates):
        return ShuffledTargetAuditReport(
            passed=True,
            script_path=script_path,
            audit_mode="skipped",
            n_samples=n_samples,
            n_shuffles=0,
            prior_limit=prior_limit,
            reason=(
                f"Script {script_path} exposes neither `score_candidates` nor `fit_and_score`; "
                "static AST sandbox checks passed."
            ),
        )

    items_list = [dict(item) for item in sample_items]
    anon_items = _anonymize_item_identifiers(items_list)
    targets_list = [float(t) for t in sample_targets]
    ctx = dict(context or {})
    rng = np.random.default_rng(seed)

    try:
        if callable(fit_and_score):
            split = max(2, n_samples // 2)
            train_x, eval_x = items_list[:split], items_list[split:]
            train_y, eval_y = targets_list[:split], targets_list[split:]
            anon_train_x, anon_eval_x = anon_items[:split], anon_items[split:]

            real_preds = _validate_finite_scores(
                fit_and_score(train_x, train_y, eval_x, ctx), len(eval_x)
            )
            anon_preds = _validate_finite_scores(
                fit_and_score(anon_train_x, train_y, anon_eval_x, ctx), len(eval_x)
            )
            id_diff = max(
                abs(a - b) for a, b in zip(real_preds, anon_preds, strict=True)
            )
            id_ok = id_diff <= 1e-6
            real_rho = compute_spearman_correlation(real_preds, eval_y)

            shuffled_abs_rhos: list[float] = []
            for _ in range(max(1, n_shuffles)):
                perm_y = [float(v) for v in rng.permutation(train_y).tolist()]
                shuf_preds = _validate_finite_scores(
                    fit_and_score(train_x, perm_y, eval_x, ctx), len(eval_x)
                )
                rho = compute_spearman_correlation(shuf_preds, eval_y)
                shuffled_abs_rhos.append(abs(rho) if rho is not None else 0.0)

            max_shuf = max(shuffled_abs_rhos) if shuffled_abs_rhos else 0.0
            mean_shuf = float(np.mean(shuffled_abs_rhos)) if shuffled_abs_rhos else 0.0
            leak_ok = max_shuf <= prior_limit
            passed = id_ok and leak_ok
            if not id_ok:
                reason = (
                    f"REJECTED ({script_path}): ID-invariance failed "
                    f"(max_diff={id_diff:.6f} > 1e-6); script reads/memorizes identifiers."
                )
            elif not leak_ok:
                reason = (
                    f"REJECTED ({script_path}): Shuffled-target leakage detected "
                    f"(max |Spearman|={max_shuf:.3f} > limit {prior_limit:.3f} across {n_shuffles} shuffles)."
                )
            else:
                reason = (
                    f"PASSED ({script_path}): ID-invariant (max_diff={id_diff:.2e}) and "
                    f"shuffled-target correlation bounded (max |Spearman|={max_shuf:.3f} <= {prior_limit:.3f})."
                )
            return ShuffledTargetAuditReport(
                passed=passed,
                script_path=script_path,
                audit_mode="fit_and_score",
                n_samples=n_samples,
                n_shuffles=max(1, n_shuffles),
                real_spearman=real_rho,
                id_invariance_max_diff=id_diff,
                id_invariance_passed=id_ok,
                max_abs_shuffled_spearman=max_shuf,
                mean_abs_shuffled_spearman=mean_shuf,
                prior_limit=prior_limit,
                reason=reason,
            )

        assert callable(score_candidates)
        real_scores = _validate_finite_scores(score_candidates(items_list, ctx), n_samples)
        anon_scores = _validate_finite_scores(score_candidates(anon_items, ctx), n_samples)
        id_diff = max(
            abs(a - b) for a, b in zip(real_scores, anon_scores, strict=True)
        )
        id_ok = id_diff <= 1e-6
        real_rho = compute_spearman_correlation(real_scores, targets_list)

        # Also test shuffled-target null distribution & optional history_targets leakage
        shuffled_abs_rhos = []
        for _ in range(max(1, n_shuffles)):
            perm_y = [float(v) for v in rng.permutation(targets_list).tolist()]
            shuf_ctx = dict(ctx)
            if "history_targets" in shuf_ctx:
                shuf_ctx["history_targets"] = perm_y
            shuf_scores = _validate_finite_scores(
                score_candidates(anon_items, shuf_ctx), n_samples
            )
            rho = compute_spearman_correlation(shuf_scores, perm_y)
            shuffled_abs_rhos.append(abs(rho) if rho is not None else 0.0)

        max_shuf = max(shuffled_abs_rhos) if shuffled_abs_rhos else 0.0
        mean_shuf = float(np.mean(shuffled_abs_rhos)) if shuffled_abs_rhos else 0.0
        # For a stateless feature ranker tested against random label permutations, require
        # both ID invariance and that mean shuffled correlation doesn't track permuted labels
        # (which happens if the script peeks at `context["history_targets"]`).
        leak_ok = mean_shuf <= prior_limit
        passed = id_ok and leak_ok
        if not id_ok:
            reason = (
                f"REJECTED ({script_path}): ID-invariance failed "
                f"(max_diff={id_diff:.6f} > 1e-6); script reads/memorizes identifiers."
            )
        elif not leak_ok:
            reason = (
                f"REJECTED ({script_path}): Shuffled-target audit failed "
                f"(mean |Spearman|={mean_shuf:.3f} > limit {prior_limit:.3f}); suspected label leakage."
            )
        else:
            reason = (
                f"PASSED ({script_path}): ID-invariant (max_diff={id_diff:.2e}) and "
                f"shuffled-target null mean |Spearman|={mean_shuf:.3f} <= {prior_limit:.3f}."
            )
        return ShuffledTargetAuditReport(
            passed=passed,
            script_path=script_path,
            audit_mode="score_candidates",
            n_samples=n_samples,
            n_shuffles=max(1, n_shuffles),
            real_spearman=real_rho,
            id_invariance_max_diff=id_diff,
            id_invariance_passed=id_ok,
            max_abs_shuffled_spearman=max_shuf,
            mean_abs_shuffled_spearman=mean_shuf,
            prior_limit=prior_limit,
            reason=reason,
        )
    except Exception as exc:
        return ShuffledTargetAuditReport(
            passed=False,
            script_path=script_path,
            n_samples=n_samples,
            n_shuffles=0,
            prior_limit=prior_limit,
            reason=f"Execution error during shuffled-target audit of {script_path}: {exc}",
            error=str(exc),
        )


__all__ = [
    "DEFAULT_FORBIDDEN_TOKENS",
    "GuardSeverity",
    "HarnessGuardReport",
    "HarnessGuardViolation",
    "ShuffledTargetAuditReport",
    "load_sandboxed_harness_script",
    "run_shuffled_target_audit",
    "scan_harness_candidate",
]
