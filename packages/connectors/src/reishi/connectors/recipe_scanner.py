"""Warm-start archive backfill scanner for `osailabs/model1-recipe` repositories."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.enums import ExperimentAxis
from reishi.common.provenance import compute_config_hash, compute_sha256_hex

KernelBackend = Literal["triton", "cuda", "pallas", "tt_metal"]

_KERNEL_BACKENDS: tuple[KernelBackend, ...] = ("triton", "cuda", "pallas", "tt_metal")
_CONFIG_SUFFIXES: frozenset[str] = frozenset({".yaml", ".yml", ".toml", ".json"})
_SKIP_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache"})
_WORD_SPLIT_RE = re.compile(r"[^a-z0-9]+")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScannedExperiment(_StrictModel):
    handle: str
    recipe_path: str
    title: str
    summary: str
    axis: ExperimentAxis
    architecture_diagram_uri: str | None = None
    config_files: list[str] = Field(default_factory=list)
    rfc_files: list[str] = Field(default_factory=list)
    config_hash: str
    source_origin: Literal["recipe_backfill"] = "recipe_backfill"


class ScannedKernel(_StrictModel):
    name: str
    backend: KernelBackend
    source_path: str
    has_reference_oracle: bool


class ScannedEvalBaseline(_StrictModel):
    model_id: str
    display_name: str
    organization: str
    eval_suite_id: str
    bpb: float
    estimated_pretraining_flops: float
    tokens_provenance: Literal["published", "estimated"]
    source_file: str


class ScannedEvalRun(_StrictModel):
    run_id: str
    eval_suite_id: str
    domain: str
    metric_name: str
    value: float
    nll_sum: float | None = None
    byte_count: int | None = None
    token_count: int | None = None
    direct_flops: float | None = None
    source_file: str


class RecipeScanReport(_StrictModel):
    repo_root: str
    git_sha: str | None = None
    experiments: list[ScannedExperiment] = Field(default_factory=list)
    kernels: list[ScannedKernel] = Field(default_factory=list)
    recipes: list[str] = Field(default_factory=list)
    eval_baselines: list[ScannedEvalBaseline] = Field(default_factory=list)
    eval_runs: list[ScannedEvalRun] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _should_skip_path(path: Path, base: Path) -> bool:
    rel_parts = path.relative_to(base).parts
    return any(part in _SKIP_DIR_NAMES or part.startswith(".") for part in rel_parts[:-1])


def _read_git_head_sha(repo_root: Path, warnings: list[str]) -> str | None:
    if not (repo_root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.append(f"Failed to read git HEAD SHA: {exc}")
        return None

    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        warnings.append(f"git rev-parse HEAD failed: {detail}")
        return None

    sha = result.stdout.strip()
    return sha or None


def _extract_readme_title_summary(readme_path: Path, fallback_title: str) -> tuple[str, str]:
    if not readme_path.is_file():
        return fallback_title, ""

    text = readme_path.read_text(encoding="utf-8", errors="replace")
    title = ""
    summary_lines: list[str] = []
    in_summary = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if in_summary and summary_lines:
                break
            continue
        if line.startswith("#"):
            if not title:
                title = line.lstrip("#").strip()
            elif in_summary and summary_lines:
                break
            continue
        if line.startswith(("![", "<!--", "---", "***", "```", "|")):
            continue
        in_summary = True
        summary_lines.append(line)

    final_title = title or fallback_title
    summary = " ".join(summary_lines).strip()
    if len(summary) > 500:
        summary = summary[:497].rstrip() + "..."
    return final_title, summary


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _WORD_SPLIT_RE.split(text.lower()) if tok}


def _match_axis_tokens(tokens: set[str]) -> ExperimentAxis | None:
    if tokens & {"cpt", "grokking", "weight", "weights", "spectral", "radar", "nudge", "soup"}:
        return ExperimentAxis.WEIGHT_SPACE
    if tokens & {"kernel", "kernels", "triton", "cuda", "pallas", "ttnn", "gemm", "flash"}:
        return ExperimentAxis.KERNELS
    if tokens & {"attn", "attention", "rope", "mla", "gqa", "covalent"}:
        return ExperimentAxis.ATTENTION
    if tokens & {"opt", "optim", "optimizer", "muon", "adam", "adamw", "schedule", "wsd", "cooldown"}:
        return ExperimentAxis.OPTIMIZER_SCHEDULE
    if tokens & {"data", "primer", "corpus", "curriculum", "dataset", "datasets", "mix", "mixture"}:
        return ExperimentAxis.CORPUS
    if tokens & {"arch", "architecture", "ncm", "byte", "patch", "trunk", "moe", "jepa"}:
        return ExperimentAxis.ARCHITECTURE
    return None


def _infer_experiment_axis(
    handle: str,
    title: str,
    summary: str,
    config_files: list[str],
    rfc_files: list[str],
) -> ExperimentAxis:
    # Prioritize explicit handle signals so README prose mentioning e.g. "weights"
    # or "Muon optimizer" cannot override an architecture experiment like `arch_v2`.
    handle_axis = _match_axis_tokens(_tokenize(handle))
    if handle_axis is not None:
        return handle_axis

    rfc_names = " ".join(Path(p).stem for p in rfc_files)
    rfc_axis = _match_axis_tokens(_tokenize(rfc_names))
    if rfc_axis is not None:
        return rfc_axis

    cfg_names = " ".join(Path(p).stem for p in config_files)
    cfg_axis = _match_axis_tokens(_tokenize(cfg_names))
    if cfg_axis is not None:
        return cfg_axis

    prose_axis = _match_axis_tokens(_tokenize(f"{title} {summary}"))
    if prose_axis is not None:
        return prose_axis

    return ExperimentAxis.ARCHITECTURE


def _is_rfc_or_spec(path: Path) -> bool:
    name_upper = path.name.upper()
    return name_upper.endswith(".MD") and (
        name_upper.startswith("RFC") or name_upper.endswith("_SPEC.MD")
    )


def _compute_experiment_config_hash(
    repo_root: Path,
    handle: str,
    config_files: list[str],
    rfc_files: list[str],
) -> str:
    file_digests: dict[str, str] = {}
    for rel_path in config_files:
        raw_bytes = (repo_root / Path(rel_path)).read_bytes()
        # Normalize CRLF to LF for deterministic cross-OS config hashes.
        normalized = raw_bytes.replace(b"\r\n", b"\n").decode("utf-8", errors="replace")
        file_digests[rel_path] = compute_sha256_hex(normalized)
    return compute_config_hash(
        {
            "handle": handle,
            "configs": file_digests,
            "rfcs": rfc_files,
        }
    )


def _scan_experiments(repo_root: Path, warnings: list[str]) -> list[ScannedExperiment]:
    experiments_dir = repo_root / "experiments"
    if not experiments_dir.is_dir():
        warnings.append(f"Directory not found: {experiments_dir.relative_to(repo_root).as_posix()}")
        return []

    results: list[ScannedExperiment] = []
    for exp_dir in sorted(p for p in experiments_dir.iterdir() if p.is_dir()):
        if exp_dir.name in _SKIP_DIR_NAMES or exp_dir.name.startswith("."):
            continue

        handle = exp_dir.name
        title, summary = _extract_readme_title_summary(exp_dir / "README.md", fallback_title=handle)

        arch_png = exp_dir / "architecture.png"
        architecture_diagram_uri = (
            arch_png.relative_to(repo_root).as_posix() if arch_png.is_file() else None
        )

        config_files: list[str] = []
        rfc_files: list[str] = []
        for entry in sorted(exp_dir.rglob("*")):
            if not entry.is_file() or _should_skip_path(entry, exp_dir):
                continue
            rel_posix = entry.relative_to(repo_root).as_posix()
            if entry.suffix.lower() in _CONFIG_SUFFIXES:
                config_files.append(rel_posix)
            if _is_rfc_or_spec(entry):
                rfc_files.append(rel_posix)

        axis = _infer_experiment_axis(handle, title, summary, config_files, rfc_files)
        cfg_hash = _compute_experiment_config_hash(repo_root, handle, config_files, rfc_files)
        results.append(
            ScannedExperiment(
                handle=handle,
                recipe_path=exp_dir.relative_to(repo_root).as_posix(),
                title=title,
                summary=summary,
                axis=axis,
                architecture_diagram_uri=architecture_diagram_uri,
                config_files=config_files,
                rfc_files=rfc_files,
                config_hash=cfg_hash,
            )
        )
    return results


def _scan_kernels(repo_root: Path, warnings: list[str]) -> list[ScannedKernel]:
    kernels_root = repo_root / "packages" / "kernels" / "src" / "model1" / "kernels"
    if not kernels_root.is_dir():
        warnings.append(f"Directory not found: {kernels_root.relative_to(repo_root).as_posix()}")
        return []

    reference_dir = kernels_root / "reference"
    reference_stems: set[str] = set()
    if reference_dir.is_dir():
        for ref_file in reference_dir.glob("*.py"):
            if ref_file.name != "__init__.py":
                reference_stems.add(ref_file.stem)

    results: list[ScannedKernel] = []
    for backend in _KERNEL_BACKENDS:
        backend_dir = kernels_root / backend
        if not backend_dir.is_dir():
            continue
        for py_file in sorted(backend_dir.glob("*.py")):
            if py_file.name == "__init__.py":
                continue
            stem = py_file.stem
            has_oracle = stem in reference_stems or f"{stem}_ref" in reference_stems
            results.append(
                ScannedKernel(
                    name=stem,
                    backend=backend,
                    source_path=py_file.relative_to(repo_root).as_posix(),
                    has_reference_oracle=has_oracle,
                )
            )
    return results


def _scan_recipes(repo_root: Path, warnings: list[str]) -> list[str]:
    recipes_dir = repo_root / "recipes"
    if not recipes_dir.is_dir():
        warnings.append(f"Directory not found: {recipes_dir.relative_to(repo_root).as_posix()}")
        return []

    found: list[str] = []
    for entry in sorted(recipes_dir.rglob("*")):
        if not entry.is_file() or _should_skip_path(entry, recipes_dir):
            continue
        if entry.suffix.lower() in _CONFIG_SUFFIXES:
            found.append(entry.relative_to(repo_root).as_posix())
    return found


def _load_json_file(path: Path, rel_path: str, warnings: list[str]) -> Any | None:
    try:
        raw_text = path.read_text(encoding="utf-8")
        return json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"Malformed or unreadable JSON '{rel_path}': {exc}")
        return None


def _extract_baseline_items(payload: Any) -> list[dict[str, Any]] | None:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)] if all(isinstance(x, dict) for x in payload) else None
    if isinstance(payload, dict):
        for key in ("baselines", "models", "results"):
            nested = payload.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
        return [payload]
    return None


def _scan_eval_baselines(repo_root: Path, warnings: list[str]) -> list[ScannedEvalBaseline]:
    baselines_dir = repo_root / "evals" / "pretrain-eval" / "results" / "baselines"
    if not baselines_dir.is_dir():
        warnings.append(f"Directory not found: {baselines_dir.relative_to(repo_root).as_posix()}")
        return []

    results: list[ScannedEvalBaseline] = []
    for json_file in sorted(baselines_dir.glob("*.json")):
        rel_path = json_file.relative_to(repo_root).as_posix()
        payload = _load_json_file(json_file, rel_path, warnings)
        if payload is None:
            continue

        items = _extract_baseline_items(payload)
        if items is None:
            warnings.append(f"Unexpected baseline JSON structure in '{rel_path}'")
            continue

        for idx, item in enumerate(items):
            try:
                model_id = str(item["model_id"]).strip()
                if not model_id:
                    raise ValueError("empty model_id")
                provenance_raw = str(item.get("tokens_provenance", "estimated")).strip().lower()
                if provenance_raw not in {"published", "estimated"}:
                    raise ValueError(f"invalid tokens_provenance '{provenance_raw}'")
                provenance: Literal["published", "estimated"] = (
                    "published" if provenance_raw == "published" else "estimated"
                )
                flops = float(item["estimated_pretraining_flops"])
                if flops <= 0.0:
                    raise ValueError("estimated_pretraining_flops must be > 0")
                bpb = float(item["bpb"])
                results.append(
                    ScannedEvalBaseline(
                        model_id=model_id,
                        display_name=str(item.get("display_name") or model_id),
                        organization=str(item.get("organization") or "unknown"),
                        eval_suite_id=str(item.get("eval_suite_id") or "pretrain-eval"),
                        bpb=bpb,
                        estimated_pretraining_flops=flops,
                        tokens_provenance=provenance,
                        source_file=rel_path,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                warnings.append(f"Invalid baseline entry {idx} in '{rel_path}': {exc}")
    return results


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid integer count")
    return int(value)


def _parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid float")
    return float(value)


def _extract_run_items(payload: Any) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if isinstance(payload, list):
        if not all(isinstance(x, dict) for x in payload):
            return None
        return list(payload), {}
    if isinstance(payload, dict):
        for key in ("metrics", "results"):
            nested = payload.get(key)
            if isinstance(nested, list):
                defaults = {
                    k: payload[k]
                    for k in ("run_id", "eval_suite_id", "domain", "direct_flops")
                    if k in payload
                }
                return [item for item in nested if isinstance(item, dict)], defaults
        return [payload], {}
    return None


def _scan_eval_runs(repo_root: Path, warnings: list[str]) -> list[ScannedEvalRun]:
    runs_dir = repo_root / "evals" / "pretrain-eval" / "results" / "runs"
    if not runs_dir.is_dir():
        warnings.append(f"Directory not found: {runs_dir.relative_to(repo_root).as_posix()}")
        return []

    results: list[ScannedEvalRun] = []
    for json_file in sorted(runs_dir.glob("*.json")):
        rel_path = json_file.relative_to(repo_root).as_posix()
        payload = _load_json_file(json_file, rel_path, warnings)
        if payload is None:
            continue

        extracted = _extract_run_items(payload)
        if extracted is None:
            warnings.append(f"Unexpected eval run JSON structure in '{rel_path}'")
            continue

        items, defaults = extracted
        for idx, raw_item in enumerate(items):
            item = {**defaults, **raw_item}
            try:
                run_id = str(item["run_id"]).strip()
                if not run_id:
                    raise ValueError("empty run_id")
                domain = str(item.get("domain") or "overall").strip()
                metric_name = str(item["metric_name"]).strip()
                if not metric_name:
                    raise ValueError("empty metric_name")
                results.append(
                    ScannedEvalRun(
                        run_id=run_id,
                        eval_suite_id=str(item.get("eval_suite_id") or "pretrain-eval"),
                        domain=domain,
                        metric_name=metric_name,
                        value=float(item["value"]),
                        nll_sum=_parse_optional_float(item.get("nll_sum")),
                        byte_count=_parse_optional_int(item.get("byte_count")),
                        token_count=_parse_optional_int(item.get("token_count")),
                        direct_flops=_parse_optional_float(item.get("direct_flops")),
                        source_file=rel_path,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                warnings.append(f"Invalid eval run entry {idx} in '{rel_path}': {exc}")
    return results


def scan_recipe_repo(repo_path: Path) -> RecipeScanReport:
    """Scan a local `model1-recipe`-compatible checkout for warm-start archive backfill."""
    repo_root = repo_path.expanduser().resolve()
    warnings: list[str] = []

    if not repo_root.exists() or not repo_root.is_dir():
        warnings.append(f"Repository path does not exist or is not a directory: {repo_root}")
        return RecipeScanReport(repo_root=str(repo_root), warnings=warnings)

    git_sha = _read_git_head_sha(repo_root, warnings)
    experiments = _scan_experiments(repo_root, warnings)
    kernels = _scan_kernels(repo_root, warnings)
    recipes = _scan_recipes(repo_root, warnings)
    eval_baselines = _scan_eval_baselines(repo_root, warnings)
    eval_runs = _scan_eval_runs(repo_root, warnings)

    return RecipeScanReport(
        repo_root=str(repo_root),
        git_sha=git_sha,
        experiments=experiments,
        kernels=kernels,
        recipes=recipes,
        eval_baselines=eval_baselines,
        eval_runs=eval_runs,
        warnings=warnings,
    )
