"""Tests for `reishi ingest`, full CLI commands, notebooks, and Tailscale compose stack."""

from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path

import httpx
import sqlalchemy as sa
import yaml
from typer.testing import CliRunner

from reishi.cli.ingest import run_warm_start_ingest
from reishi.cli.main import app
from reishi.common.config import load_config
from reishi.connectors.hf_connector import HuggingFaceConnector
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import (
    DatasetSnapshot,
    EvalSuite,
    Experiment,
    ExternalReferenceModel,
    HfAsset,
)
from reishi.storage.telemetry_query import DuckDBTelemetryReader

REPO_ROOT = Path(__file__).resolve().parent.parent
runner = CliRunner()


def _create_mock_recipe_repo(root: Path) -> Path:
    recipe = root / "model1-recipe"
    # Experiments
    arch_dir = recipe / "experiments" / "arch_v2"
    arch_dir.mkdir(parents=True)
    (arch_dir / "README.md").write_text(
        "# Architecture v2\n\nUses muon optimizer and fp8_linear kernels for scaling.\n",
        encoding="utf-8",
    )
    (arch_dir / "config.yaml").write_text("model: arch_v2\nprecision: fp8\n", encoding="utf-8")
    (arch_dir / "architecture.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    primer_dir = recipe / "experiments" / "primer_v2"
    primer_dir.mkdir(parents=True)
    (primer_dir / "README.md").write_text(
        "# Primer v2 Curriculum\n\nDevelopmental curriculum with grokking circuits.\n",
        encoding="utf-8",
    )
    (primer_dir / "RFC-0001_CURRICULUM.md").write_text("# RFC-0001\n", encoding="utf-8")

    # Kernels + reference oracle
    triton_dir = recipe / "packages" / "kernels" / "src" / "model1" / "kernels" / "triton"
    ref_dir = recipe / "packages" / "kernels" / "src" / "model1" / "kernels" / "reference"
    triton_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)
    (triton_dir / "fp8_linear.py").write_text("def kernel(): pass\n", encoding="utf-8")
    (ref_dir / "fp8_linear.py").write_text("def ref(): pass\n", encoding="utf-8")

    # Recipes directory
    recipes_dir = recipe / "recipes"
    recipes_dir.mkdir(parents=True)
    (recipes_dir / "model1_nano_p150a.yaml").write_text("name: nano\n", encoding="utf-8")

    # Eval baselines
    baselines_dir = recipe / "evals" / "pretrain-eval" / "results" / "baselines"
    baselines_dir.mkdir(parents=True)
    (baselines_dir / "refs.json").write_text(
        json.dumps(
            [
                {
                    "model_id": "llama-3-8b",
                    "display_name": "Llama 3 8B",
                    "organization": "Meta",
                    "eval_suite_id": "monorepo_pretrain_v1",
                    "bpb": 0.72,
                    "estimated_pretraining_flops": 7.2e23,
                    "tokens_provenance": "published",
                }
            ]
        ),
        encoding="utf-8",
    )

    # Eval runs
    runs_dir = recipe / "evals" / "pretrain-eval" / "results" / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / "seed_v0.json").write_text(
        json.dumps(
            {
                "run_id": "seed_v0_run1",
                "eval_suite_id": "monorepo_pretrain_v1",
                "direct_flops": 1.5e20,
                "metrics": [
                    {
                        "domain": "code",
                        "metric_name": "bpb",
                        "value": 0.85,
                        "nll_sum": 850.0,
                        "byte_count": 1000,
                        "token_count": 300,
                    },
                    {
                        "domain": "code",
                        "metric_name": "log_ppl",
                        "value": 1.92,
                        "token_count": 300,
                    },
                    {
                        "domain": "code",
                        "metric_name": "ignored_metric",
                        "value": 0.1,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return recipe


def _build_mock_hf_connector() -> HuggingFaceConnector:
    models_payload = [
        {
            "id": "OSAILABS/model1-quality-classifier-v1",
            "sha": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            "tags": ["classifier", "text-classification"],
            "pipeline_tag": "text-classification",
            "cardData": {"summary": "Pretraining data quality classifier."},
        },
        {
            "id": "OSAILABS/SIAN",
            "sha": "b2c3d4e5f60718293a4b5c6d7e8f901234567890",
            "tags": ["vision", "jepa", "sigreg"],
            "cardData": {"summary": "Vision JEPA backbone."},
        },
    ]
    datasets_payload = [
        {
            "id": "OSAILABS/model1-pretrain-code",
            "sha": "c3d4e5f60718293a4b5c6d7e8f90123456789012",
            "tags": ["code", "pretrain"],
            "cardData": {"summary": "Code pretraining corpus.", "total_tokens": 5000000000},
        },
        {
            "id": "OSAILABS/model1-primer-v1",
            "sha": "d4e5f60718293a4b5c6d7e8f9012345678901234",
            "tags": ["primer", "curriculum"],
            "cardData": {"summary": "Curriculum primer dataset."},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            return httpx.Response(200, json=models_payload)
        if request.url.path == "/api/datasets":
            return httpx.Response(200, json=datasets_payload)
        return httpx.Response(404, json={"error": "not found"})

    return HuggingFaceConnector(org="OSAILABS", transport=httpx.MockTransport(handler))


def _init_temp_workspace(tmp_path: Path) -> Path:
    (tmp_path / "config").mkdir()
    shutil.copy2(
        REPO_ROOT / "config" / "reishi.example.toml",
        tmp_path / "config" / "reishi.example.toml",
    )
    shutil.copy2(REPO_ROOT / ".gitignore", tmp_path / ".gitignore")
    res = runner.invoke(app, ["init", "--repo-root", str(tmp_path), "--mode", "local"])
    assert res.exit_code == 0, res.output
    return tmp_path / "config" / "reishi.toml"


def test_warm_start_ingest_end_to_end_and_idempotent(tmp_path: Path) -> None:
    cfg_path = _init_temp_workspace(tmp_path)
    cfg = load_config(cfg_path)
    recipe_dir = _create_mock_recipe_repo(tmp_path)

    with _build_mock_hf_connector() as hf:
        first = run_warm_start_ingest(
            cfg,
            recipe_path=recipe_dir,
            include_hf=True,
            hf_connector=hf,
            base_dir=tmp_path,
        )

    assert first.experiments_created == 2
    assert first.experiments_existing == 0
    assert first.eval_suites_upserted == 1
    assert first.external_models_upserted == 1
    assert first.hf_assets_upserted == 4
    assert first.dataset_snapshots_upserted == 2
    assert first.parquet_eval_rows_written == 2
    assert first.warnings == []

    # Verify DB rows
    with (
        DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_READONLY, base_dir=tmp_path) as db,
        db.session() as session,
    ):
        exps = list(session.execute(sa.select(Experiment)).scalars())
        suites = list(session.execute(sa.select(EvalSuite)).scalars())
        ext_models = list(session.execute(sa.select(ExternalReferenceModel)).scalars())
        hf_assets = list(session.execute(sa.select(HfAsset)).scalars())
        snapshots = list(session.execute(sa.select(DatasetSnapshot)).scalars())

    assert len(exps) == 2
    assert all(e.source_origin == "recipe_backfill" for e in exps)
    assert all(e.base_git_sha == "0" * 40 for e in exps)
    arch_exp = next(e for e in exps if e.recipe_path == "experiments/arch_v2")
    assert "kernel:triton" in arch_exp.diff_categories
    assert "fp8_linear" in arch_exp.diff_categories
    assert arch_exp.architecture_diagram_uri == "experiments/arch_v2/architecture.png"

    assert len(suites) == 1
    assert suites[0].suite_kind == "monorepo_pretrain"
    assert len(ext_models) == 1
    assert ext_models[0].model_id == "llama-3-8b"
    assert len(hf_assets) == 4
    assert len(snapshots) == 2
    linked_ids = {a.linked_snapshot_id for a in hf_assets if a.linked_snapshot_id is not None}
    assert linked_ids == {s.snapshot_id for s in snapshots}
    code_snap = next(s for s in snapshots if s.hf_repo_id == "OSAILABS/model1-pretrain-code")
    assert code_snap.total_tokens == 5000000000
    primer_snap = next(s for s in snapshots if s.hf_repo_id == "OSAILABS/model1-primer-v1")
    assert primer_snap.total_tokens == 1
    assert primer_snap.diversity_metrics.get("token_count_unknown") is True

    # Verify Parquet rows via DuckDBTelemetryReader
    reader = DuckDBTelemetryReader.from_config(cfg, base_dir=tmp_path)
    q_res = reader.query_metrics_sql(
        "SELECT run_id, domain, metric_name, value FROM eval_results ORDER BY metric_name"
    )
    assert q_res.row_count == 2
    assert {r[2] for r in q_res.rows} == {"bpb", "log_ppl"}

    # Second run MUST be 100% idempotent
    with _build_mock_hf_connector() as hf:
        second = run_warm_start_ingest(
            cfg,
            recipe_path=recipe_dir,
            include_hf=True,
            hf_connector=hf,
            base_dir=tmp_path,
        )

    assert second.experiments_created == 0
    assert second.experiments_existing == 2
    assert second.parquet_eval_rows_written == 0
    assert second.warnings == []

    with (
        DatabaseManager.from_config(cfg, role=DatabaseRole.MCP_READONLY, base_dir=tmp_path) as db,
        db.session() as session,
    ):
        assert len(list(session.execute(sa.select(Experiment)).scalars())) == 2
        assert len(list(session.execute(sa.select(ExternalReferenceModel)).scalars())) == 1
        assert len(list(session.execute(sa.select(HfAsset)).scalars())) == 4
        assert len(list(session.execute(sa.select(DatasetSnapshot)).scalars())) == 2

    q_res_after = reader.query_metrics_sql("SELECT COUNT(*) AS cnt FROM eval_results")
    assert q_res_after.rows == [[2]]


def test_cli_ingest_missing_recipe_warns_gracefully(tmp_path: Path) -> None:
    cfg_path = _init_temp_workspace(tmp_path)
    missing_dir = tmp_path / "does-not-exist"
    res = runner.invoke(
        app,
        [
            "ingest",
            "--config",
            str(cfg_path),
            "--repo-root",
            str(tmp_path),
            "--recipe-path",
            str(missing_dir),
            "--skip-hf",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["experiments_created"] == 0
    assert payload["hf_assets_upserted"] == 0
    assert any("not found" in w.lower() for w in payload["warnings"])


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_cli_help_lists_all_commands() -> None:
    res = runner.invoke(app, ["--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert res.exit_code == 0, res.output
    plain = _ANSI_ESCAPE_RE.sub("", res.output)
    for cmd in ("init", "doctor", "check", "ingest", "serve", "mcp", "daemon"):
        assert re.search(rf"\b{cmd}\b", plain), f"Missing command '{cmd}' in help output"


def test_notebooks_are_valid_nbformat_and_pure_python() -> None:
    expected = {
        "reishi_colab_worker.ipynb",
        "reishi_kaggle_worker.ipynb",
        "reishi_research_workbench.ipynb",
    }
    notebooks_dir = REPO_ROOT / "notebooks"
    found = {p.name for p in notebooks_dir.glob("*.ipynb")}
    assert expected.issubset(found)

    for name in sorted(expected):
        nb_path = notebooks_dir / name
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert data["nbformat_minor"] == 5
        assert "kernelspec" in data["metadata"]
        assert "language_info" in data["metadata"]
        cells = data["cells"]
        assert len(cells) >= 3

        seen_ids: set[str] = set()
        code_cells = 0
        for cell in cells:
            cell_id = cell["id"]
            assert cell_id not in seen_ids
            seen_ids.add(cell_id)
            source_raw = cell["source"]
            source = "".join(source_raw) if isinstance(source_raw, list) else str(source_raw)
            assert source.strip(), f"Empty cell {cell_id} in {name}"
            if cell["cell_type"] == "code":
                code_cells += 1
                ast.parse(source, filename=f"{name}:{cell_id}")
        assert code_cells >= 2, f"Expected at least 2 code cells in {name}"

    # Verify strict wire-contract alignment with packages/api/src/reishi/api/schemas.py
    for worker_nb in ("reishi_colab_worker.ipynb", "reishi_kaggle_worker.ipynb"):
        raw_nb = (notebooks_dir / worker_nb).read_text(encoding="utf-8")
        for key in ("table_name", "payload_base64", "worker_id", "token"):
            assert f'\\"{key}\\"' in raw_nb, f"Missing wire-contract key '{key}' in {worker_nb}"
        assert '\\"total_gpus\\"' in raw_nb
        assert '\\"handoff_margin_sec\\"' not in raw_nb

    kaggle_raw = (notebooks_dir / "reishi_kaggle_worker.ipynb").read_text(encoding="utf-8")
    assert '\\"weekly_quota_hours\\"' in kaggle_raw
    assert '\\"weekly_quota_used_hours\\"' in kaggle_raw
    assert '\\"weekly_quota_hours_limit\\"' not in kaggle_raw

    workbench_raw = (notebooks_dir / "reishi_research_workbench.ipynb").read_text(encoding="utf-8")
    assert "incidents.list_incidents" not in workbench_raw
    assert "incidents.search_incidents" in workbench_raw


def test_tailnet_docker_compose_schema_and_secret_hygiene() -> None:
    compose_path = REPO_ROOT / "infra" / "docker-compose.tailnet.yml"
    env_example_path = REPO_ROOT / "infra" / ".env.tailnet.example"
    assert compose_path.is_file()
    assert env_example_path.is_file()

    raw = compose_path.read_text(encoding="utf-8")
    compose = yaml.safe_load(raw)
    services = compose["services"]
    assert {"postgres", "minio", "minio-init", "tailscale"}.issubset(services.keys())
    assert services["tailscale"]["profiles"] == ["tailnet"]

    pg_volumes = services["postgres"]["volumes"]
    schema_mount = next(v for v in pg_volumes if "001_research_archive.sql" in v)
    host_rel = schema_mount.split(":", 1)[0]
    resolved_schema = (compose_path.parent / host_rel).resolve()
    assert resolved_schema.is_file()
    assert resolved_schema == (REPO_ROOT / "schemas" / "postgres" / "001_research_archive.sql").resolve()

    # Ensure required credentials use strict env interpolation (no hardcoded secrets)
    for var in (
        "REISHI_PG_USER",
        "REISHI_PG_PASSWORD",
        "REISHI_S3_ACCESS_KEY",
        "REISHI_S3_SECRET_KEY",
    ):
        assert f"${{{var}:?" in raw, f"Missing required secret interpolation for {var}"
    # Optional tailnet sidecar uses non-fatal interpolation so Compose v5 works without --profile tailnet
    assert "${TS_AUTHKEY:-}" in raw

    env_raw = env_example_path.read_text(encoding="utf-8")
    for var in (
        "REISHI_BIND_IP",
        "REISHI_PG_USER",
        "REISHI_PG_PASSWORD",
        "REISHI_PG_DB",
        "REISHI_S3_ACCESS_KEY",
        "REISHI_S3_SECRET_KEY",
        "TS_AUTHKEY",
    ):
        assert f"{var}=" in env_raw
