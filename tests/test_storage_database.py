"""Comprehensive tests for ReiShI Metadata Database & 3-Tier Role Isolation."""

from __future__ import annotations

import re
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql.base import PGDialect
from sqlalchemy.dialects.sqlite.base import SQLiteDialect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable

from reishi.common.config import MetadataDBConfig, ProfileConfig, ReishiConfig
from reishi.common.enums import StorageMode
from reishi.storage.database import (
    DatabaseManager,
    DatabaseRole,
    RolePermissionError,
    _enforce_sql_for_role,
)
from reishi.storage.models import (
    AgentReview,
    ClusterNode,
    DatasetSnapshot,
    EnvFingerprint,
    ErrorEvent,
    EvalSuite,
    Experiment,
    FrontierAnchor,
    HfAsset,
    IdeaInbox,
    Incident,
    ModelProvider,
    MultiplierWaterfall,
    Notebook,
    OperatorJournal,
    OperatorVersion,
    ReishiBase,
    ResearchThread,
    Run,
    SealedAuditBase,
    SealedDivergenceAlert,
    SealedEvalResult,
    WeightIntervention,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_SQL_PATH = REPO_ROOT / "schemas" / "postgres" / "001_research_archive.sql"


def _parse_sql_schema(sql_text: str) -> dict[str, list[str]]:
    """Parse `CREATE TABLE schema.table (...)` blocks into `{qualified_table: [columns]}`."""
    tables: dict[str, list[str]] = {}
    constraint_keywords = {"PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT"}
    for match in re.finditer(r"CREATE TABLE\s+(\w+\.\w+)\s*\((.*?)\n\);", sql_text, re.DOTALL):
        table_name, body = match.group(1), match.group(2)
        columns: list[str] = []
        depth = 0
        for line in body.splitlines():
            clean = line.split("--", 1)[0].strip()
            if not clean:
                continue
            if depth == 0:
                first_tok = clean.split()[0].rstrip(",").upper()
                if first_tok not in constraint_keywords and first_tok[0].isalpha():
                    columns.append(clean.split()[0].lower())
            depth += clean.count("(") - clean.count(")")
        tables[table_name] = columns
    return tables


def _seed_minimal_graph(db: DatabaseManager) -> dict[str, str]:
    """Insert minimal valid FK chain: suite -> snapshot -> fingerprint -> thread -> exp -> run."""
    with db.session() as sess:
        suite = EvalSuite(
            eval_suite_id="uncheatable_code_v1",
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
        )
        snapshot = DatasetSnapshot(
            snapshot_id="ds_2026_12_v1",
            name="Pretrain Code v1",
            tokenizer_id="osai-tok-v1",
            tokenizer_hash="b" * 64,
            total_tokens=10_000_000_000,
            mixture_spec={"code": 0.6, "math": 0.4},
        )
        fp = EnvFingerprint(
            fingerprint_hash="c" * 64,
            hardware_sku="1xRTX5060-8GB",
            accelerator_family="nvidia_gpu",
            framework_backend="pytorch_cuda",
            gpu_count=1,
            gpu_cost_per_hour_usd=0.35,
            interconnect="PCIe5",
            container_digest="sha256:deadbeef",
            framework_version="torch-2.7",
            driver_or_runtime_version="cuda-12.8",
            dataset_snapshot_id=snapshot.snapshot_id,
            tokenizer_hash="b" * 64,
            eval_harness_sha="d" * 64,
            dataloader_seed=42,
        )
        thread = ResearchThread(
            title="Muon LR Schedule Tuning",
            axis="optimizer_schedule",
            conjecture="Cosine decay with lower min LR improves BPB.",
        )
        sess.add_all([suite, snapshot, fp, thread])
        sess.flush()

        exp = Experiment(
            short_code="EXP-0001",
            thread_id=thread.thread_id,
            title="Baseline AdamW Proxy",
            axis="optimizer_schedule",
            hypothesis="Baseline run establishes initial anchor.",
            minimal_diff_summary="none (baseline)",
            base_git_sha="e" * 40,
            config_hash="f" * 64,
            config_json={"lr": 3e-4, "batch_tokens": 65536},
        )
        sess.add(exp)
        sess.flush()

        run = Run(
            run_id="run_20261223_0001",
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp.fingerprint_hash,
            dataset_snapshot_id=snapshot.snapshot_id,
            runner_adapter="bare_metal_torchrun",
            hardware_sku="1xRTX5060-8GB",
            tier="T1_proxy",
            n_active_params=125_000_000,
            n_total_params=125_000_000,
            target_tokens=1_000_000_000,
        )
        sess.add(run)
        sess.flush()

        return {
            "eval_suite_id": suite.eval_suite_id,
            "snapshot_id": snapshot.snapshot_id,
            "fingerprint_hash": fp.fingerprint_hash,
            "thread_id": thread.thread_id,
            "experiment_id": exp.experiment_id,
            "run_id": run.run_id,
        }


# ---------------------------------------------------------------------------
# 1. Schema Parity & Dual-Dialect DDL Compilation
# ---------------------------------------------------------------------------


def test_schema_parity_with_postgres_sql() -> None:
    sql_text = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    sql_tables = _parse_sql_schema(sql_text)

    reishi_tables = dict(ReishiBase.metadata.tables)
    sealed_tables = dict(SealedAuditBase.metadata.tables)
    combined = {**reishi_tables, **sealed_tables}

    assert len(reishi_tables) == 29
    assert len(sealed_tables) == 2
    assert set(sql_tables.keys()) == set(combined.keys()), (
        f"Missing={set(sql_tables) - set(combined)}, Extra={set(combined) - set(sql_tables)}"
    )

    for qualified_name, expected_cols in sql_tables.items():
        actual_cols = [c.name for c in combined[qualified_name].columns]
        assert set(expected_cols) == set(actual_cols), (
            f"Column mismatch on {qualified_name}: "
            f"missing={set(expected_cols) - set(actual_cols)}, "
            f"extra={set(actual_cols) - set(expected_cols)}"
        )

    # Verify all 7 deferred ALTER TABLE FKs are modeled.
    deferred_fks = re.findall(
        r"ALTER TABLE\s+(\w+\.\w+)\s+ADD CONSTRAINT\s+\w+\s+"
        r"FOREIGN KEY\s*\((\w+)\)\s*REFERENCES\s+(\w+\.\w+)\((\w+)\)",
        sql_text,
    )
    assert len(deferred_fks) == 7
    for src_tbl, src_col, dst_tbl, dst_col in deferred_fks:
        fk_targets = {fk.target_fullname for fk in combined[src_tbl].c[src_col].foreign_keys}
        assert f"{dst_tbl}.{dst_col}" in fk_targets


def test_dual_dialect_ddl_compilation() -> None:
    pg_dialect = PGDialect()  # type: ignore[no-untyped-call]
    sqlite_dialect = SQLiteDialect()

    for tbl in [*ReishiBase.metadata.sorted_tables, *SealedAuditBase.metadata.sorted_tables]:
        pg_ddl = str(CreateTable(tbl).compile(dialect=pg_dialect))
        sq_ddl = str(CreateTable(tbl).compile(dialect=sqlite_dialect))
        assert tbl.name in pg_ddl
        assert tbl.name in sq_ddl

    pg_cluster = str(
        CreateTable(ReishiBase.metadata.tables["reishi.cluster_nodes"]).compile(dialect=pg_dialect)
    )
    assert "TEXT[] DEFAULT '{}'" in pg_cluster or "allowed_tiers TEXT[]" in pg_cluster
    assert 'DEFAULT \'["T0_kernel_bench"' not in pg_cluster

    sq_cluster = str(
        CreateTable(ReishiBase.metadata.tables["reishi.cluster_nodes"]).compile(
            dialect=sqlite_dialect
        )
    )
    assert "DEFAULT '[]'" in sq_cluster

    pg_exp = str(
        CreateTable(ReishiBase.metadata.tables["reishi.experiments"]).compile(dialect=pg_dialect)
    )
    assert "JSONB" in pg_exp
    assert "UUID" in pg_exp


# ---------------------------------------------------------------------------
# 2. SQLite Creation, PRAGMAs, Constraints & Round-Trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_file", [False, True])
def test_sqlite_creation_pragmas_and_fk_enforcement(tmp_path: Path, use_file: bool) -> None:
    if use_file:
        db_file = tmp_path / "archive.db"
        url = f"sqlite:///{db_file.as_posix()}"
    else:
        db_file = None
        url = "sqlite:///:memory:"

    with DatabaseManager.from_url(url, role=DatabaseRole.ORCHESTRATOR) as db:
        db.create_schema()

        with db.session() as sess:
            fk_enabled = sess.execute(sa.text("PRAGMA foreign_keys")).scalar()
            assert fk_enabled == 1
            if use_file:
                journal_mode = sess.execute(sa.text("PRAGMA journal_mode")).scalar()
                assert str(journal_mode).lower() == "wal"

        # Invalid FK MUST fail due to PRAGMA foreign_keys=ON.
        with pytest.raises(IntegrityError), db.session() as sess:
            sess.add(
                EnvFingerprint(
                    fingerprint_hash="1" * 64,
                    hardware_sku="1xCPU",
                    gpu_count=1,
                    interconnect="none",
                    container_digest="sha256:0",
                    framework_version="torch-2.7",
                    driver_or_runtime_version="cpu",
                    dataset_snapshot_id="nonexistent_snapshot",
                    tokenizer_hash="0" * 64,
                    eval_harness_sha="0" * 64,
                    dataloader_seed=1,
                )
            )

        # CHECK constraint enforcement.
        with pytest.raises(IntegrityError), db.session() as sess:
            sess.add(
                DatasetSnapshot(
                    snapshot_id="bad_ds",
                    name="Invalid Tokens",
                    tokenizer_id="tok",
                    tokenizer_hash="h",
                    total_tokens=0,  # violates total_tokens > 0
                    mixture_spec={},
                )
            )

    if db_file is not None:
        assert db_file.exists()
        sealed_file = tmp_path / "archive_sealed_audit.db"
        assert not sealed_file.exists()


def test_core_tables_full_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "roundtrip.db"
    url = f"sqlite:///{db_file.as_posix()}"
    naive_ts = datetime(2026, 12, 23, 12, 30, 0)
    offset_ts = datetime(2026, 12, 23, 14, 30, 0, tzinfo=timezone(timedelta(hours=2)))
    sample_uuid = uuid.uuid4()
    sample_vec = [0.125, -0.5, 0.75, 1.0]

    with DatabaseManager.from_url(url, role=DatabaseRole.HUMAN_ADMIN) as db:
        db.create_schema()
        ids = _seed_minimal_graph(db)

        with db.session() as sess:
            op_ver = OperatorVersion(
                operator_version_id="op_v001",
                base_model_name="gemini-2.5-pro",
                role_config_json={"skeptic": {"strict": True}},
                status="active",
                promoted_at=offset_ts,
            )
            hf = HfAsset(
                hf_repo_id="OSAILABS/model1-quality-classifier-v1",
                hf_revision_sha="abc123",
                asset_kind="quality_classifier",
                modality="code",
                tags=["quality", "code"],
                linked_run_id=ids["run_id"],
                linked_snapshot_id=ids["snapshot_id"],
                metadata_json={"f1": 0.94},
            )
            sess.add_all([op_ver, hf])
            sess.flush()

            exp2 = Experiment(
                short_code="EXP-0002",
                thread_id=ids["thread_id"],
                parent_experiment_id=ids["experiment_id"],
                operator_version_id=op_ver.operator_version_id,
                title="Attention Variant",
                axis="attention",
                hypothesis="GQA reduces KV cache bytes per token.",
                quantitative_prediction={"m_flop": 1.12},
                closest_precedent_ids=[str(sample_uuid)],
                minimal_diff_summary="Switch MHA to GQA-4",
                diff_categories=["attention", "kv_cache"],
                base_git_sha="a" * 40,
                config_hash="b" * 64,
                config_json={"n_kv_heads": 4},
                failure_mode_tags=[],
                idea_embedding=sample_vec,
                created_at=naive_ts,
            )
            sess.add(exp2)
            sess.flush()

            run2 = Run(
                run_id="run_20261223_0002",
                experiment_id=exp2.experiment_id,
                fingerprint_hash=ids["fingerprint_hash"],
                dataset_snapshot_id=ids["snapshot_id"],
                runner_adapter="bare_metal_torchrun",
                hardware_sku="1xRTX5060-8GB",
                tier="T1_proxy",
                allocated_gpu_indices=[0, 1],
                n_active_params=125_000_000,
                n_total_params=125_000_000,
                target_tokens=2_000_000_000,
                numeric_precision_spec={"weights": "bf16", "gemm": "fp8"},
                optimizer_spec={"2d_hidden": "muon"},
                is_pareto_frontier=True,
            )
            sess.add(run2)
            sess.flush()

            anchor = FrontierAnchor(
                version_tag="frontier-v001",
                fingerprint_hash=ids["fingerprint_hash"],
                hardware_sku="any",
                eval_suite_id=ids["eval_suite_id"],
                axis_type="direct_flops",
                schedule_phase="decayed",
                promoted_from_run_id=run2.run_id,
                contributing_run_ids=[ids["run_id"], run2.run_id],
                curve_fit_params={"alpha": 0.07},
                interpolated_surface={"points": [[1e18, 2.4]]},
                noise_model_params={"sigma": 0.008},
                is_active=True,
            )
            wf1 = MultiplierWaterfall(
                promoted_run_id=ids["run_id"],
                experiment_id=ids["experiment_id"],
                axis="optimizer_schedule",
                label="Baseline",
                incremental_m_flop=1.0,
                incremental_m_wallclock=1.0,
                cumulative_m_flop=1.0,
                cumulative_m_wallclock=1.0,
            )
            wf2 = MultiplierWaterfall(
                promoted_run_id=run2.run_id,
                experiment_id=exp2.experiment_id,
                axis="attention",
                label="GQA-4",
                incremental_m_flop=1.12,
                incremental_m_wallclock=1.18,
                cumulative_m_flop=1.12,
                cumulative_m_wallclock=1.18,
            )
            intervention = WeightIntervention(
                run_id=run2.run_id,
                step=500,
                intervention_kind="spectral_clamp_edit",
                target_layers=["layers.0.attn", "layers.1.attn"],
                opt_state_policy="damp_momentum",
                nudge_rel_norm=0.015,
            )
            review = AgentReview(
                run_id=run2.run_id,
                experiment_id=exp2.experiment_id,
                operator_version_id=op_ver.operator_version_id,
                verdict="approve_promotion",
                checks_json={"leakage_free": True},
                objections=["verify at T2"],
                summary="Looks clean at T1.",
            )
            incident = Incident(
                short_code="INC-0001",
                title="Dataloader CPU bottleneck",
                category="perf_degradation",
                symptoms_summary="tok/s dropped 35%",
                hardware_skus=["1xRTX5060-8GB"],
                framework_backends=["pytorch_cuda"],
                affected_components=["packages/data/loader.py"],
                symptom_embedding=[0.25, 0.5, -0.25],
            )
            sess.add_all([anchor, wf1, wf2, intervention, review, incident])
            sess.flush()

            err_evt = ErrorEvent(
                incident_id=incident.incident_id,
                run_id=run2.run_id,
                experiment_id=exp2.experiment_id,
                phase="training",
                error_type="PerfAnomaly",
                error_fingerprint="deadbeef" * 8,
                error_message="Throughput dropped below threshold",
                context_metrics_json={"tok_s": 14200},
            )
            node = ClusterNode(
                node_id="gpu-box-01",
                hardware_sku="1xRTX5060-8GB",
                total_gpus=1,
                free_gpus=0,
                active_run_ids=[run2.run_id],
                live_telemetry={"util_pct": 98.5},
            )
            provider = ModelProvider(
                provider_id="local_ollama",
                provider_kind="local_openai_compat",
                endpoint_or_command="http://127.0.0.1:11434/v1",
                default_model="qwen2.5-coder:32b",
                assigned_roles=["implementer", "skeptic"],
                billing_mode="local_free",
            )
            nb = Notebook(
                title="GQA Probe Analysis",
                notebook_kind="workbench_analysis",
                notebook_uri="notebooks/gqa_probe.ipynb",
                linked_experiment_id=exp2.experiment_id,
                linked_run_id=run2.run_id,
                linked_thread_id=ids["thread_id"],
            )
            journal = OperatorJournal(
                session_id="sess_01",
                operator_version_id=op_ver.operator_version_id,
                action_type="verdict_recorded",
                summary="Recorded EXP-0002",
                rationale="BPB improved cleanly.",
                pending_followups=["run T2 sweep"],
                related_experiment_ids=[exp2.experiment_id],
                related_run_ids=[run2.run_id],
            )
            idea = IdeaInbox(
                axis="attention",
                title="Try MLA compression",
                description="Test latent KV compression on T1 proxy.",
                spawned_experiment_id=exp2.experiment_id,
            )
            sess.add_all([err_evt, node, provider, nb, journal, idea])

        # Verify read-back in a fresh session.
        with db.session() as sess:
            loaded_exp = sess.execute(
                sa.select(Experiment).where(Experiment.short_code == "EXP-0002")
            ).scalar_one()
            assert loaded_exp.closest_precedent_ids == [str(sample_uuid)]
            assert loaded_exp.diff_categories == ["attention", "kv_cache"]
            assert loaded_exp.idea_embedding == sample_vec
            assert loaded_exp.created_at.tzinfo == UTC
            assert loaded_exp.created_at == datetime(2026, 12, 23, 12, 30, 0, tzinfo=UTC)

            loaded_op = sess.get(OperatorVersion, "op_v001")
            assert loaded_op is not None
            assert loaded_op.promoted_at == datetime(2026, 12, 23, 12, 30, 0, tzinfo=UTC)

            loaded_run = sess.get(Run, "run_20261223_0002")
            assert loaded_run is not None
            assert loaded_run.allocated_gpu_indices == [0, 1]
            assert loaded_run.numeric_precision_spec == {"weights": "bf16", "gemm": "fp8"}

            wfs = sess.execute(
                sa.select(MultiplierWaterfall).order_by(MultiplierWaterfall.generation_seq)
            ).scalars().all()
            assert [w.generation_seq for w in wfs] == [1, 2]

            loaded_node = sess.get(ClusterNode, "gpu-box-01")
            assert loaded_node is not None
            assert "T0_probe" in loaded_node.allowed_tiers
            assert loaded_node.active_run_ids == ["run_20261223_0002"]

            loaded_inc = sess.execute(
                sa.select(Incident).where(Incident.short_code == "INC-0001")
            ).scalar_one()
            assert loaded_inc.symptom_embedding == [0.25, 0.5, -0.25]

        # Partial unique index allows only one active frontier anchor per key.
        with pytest.raises(IntegrityError), db.session() as sess:
            sess.add(
                FrontierAnchor(
                    version_tag="frontier-v002",
                    fingerprint_hash=ids["fingerprint_hash"],
                    hardware_sku="any",
                    eval_suite_id=ids["eval_suite_id"],
                    axis_type="direct_flops",
                    schedule_phase="decayed",
                    promoted_from_run_id="run_20261223_0002",
                    curve_fit_params={},
                    interpolated_surface={},
                    noise_model_params={},
                    is_active=True,
                )
            )
            sess.flush()


# ---------------------------------------------------------------------------
# 3. Exhaustive 4-Role Isolation Tests
# ---------------------------------------------------------------------------


def test_role_mcp_readonly(tmp_path: Path) -> None:
    db_file = tmp_path / "roles.db"
    url = f"sqlite:///{db_file.as_posix()}"

    with DatabaseManager.from_url(url, role=DatabaseRole.HUMAN_ADMIN) as admin:
        admin.create_schema()
        ids = _seed_minimal_graph(admin)

    with DatabaseManager.from_url(url, role=DatabaseRole.MCP_READONLY) as ro:
        # Read allowed.
        with ro.session() as sess:
            rows = sess.execute(sa.select(Experiment)).scalars().all()
            assert len(rows) == 1
            assert rows[0].experiment_id == ids["experiment_id"]

        # ORM insert blocked.
        with pytest.raises(RolePermissionError), ro.session() as sess:
            sess.add(
                EvalSuite(
                    eval_suite_id="ro_fail",
                    suite_kind="uncheatable",
                    manifest_sha256="x" * 64,
                )
            )
            sess.flush()

        # ORM update blocked.
        with pytest.raises(RolePermissionError), ro.session() as sess:
            exp = sess.get(Experiment, ids["experiment_id"])
            assert exp is not None
            exp.title = "Mutated by RO"
            sess.flush()

        # ORM delete blocked.
        with pytest.raises(RolePermissionError), ro.session() as sess:
            exp = sess.get(Experiment, ids["experiment_id"])
            assert exp is not None
            sess.delete(exp)
            sess.flush()

        # Raw SQL write / DDL / PRAGMA / sealed_audit / ATTACH blocked.
        for bad_sql in [
            "INSERT INTO eval_suites (eval_suite_id, suite_kind, manifest_sha256) VALUES ('x', 'uncheatable', 'y')",
            "UPDATE experiments SET title = 'hack'",
            "DELETE FROM experiments",
            "DROP TABLE experiments",
            "PRAGMA foreign_keys = OFF",
            "PRAGMA writable_schema = ON",
            "SELECT * FROM sealed_audit.eval_results",
            "ATTACH DATABASE 'roles_sealed_audit.db' AS sealed_audit",
        ]:
            with pytest.raises(RolePermissionError), ro.session() as sess:
                sess.execute(sa.text(bad_sql))

        # Schema creation blocked for MCP_READONLY.
        with pytest.raises(RolePermissionError):
            ro.create_schema()

        # Sealed ORM select blocked.
        with pytest.raises(RolePermissionError), ro.session() as sess:
            sess.execute(sa.select(SealedEvalResult))

        # Sealed session & engine blocked.
        with pytest.raises(RolePermissionError), ro.sealed_session():
            pass
        with pytest.raises(RolePermissionError):
            _ = ro.sealed_audit_engine


def test_role_mcp_operator(tmp_path: Path) -> None:
    db_file = tmp_path / "operator.db"
    url = f"sqlite:///{db_file.as_posix()}"

    with DatabaseManager.from_url(url, role=DatabaseRole.HUMAN_ADMIN) as admin:
        admin.create_schema()
        ids = _seed_minimal_graph(admin)

    with DatabaseManager.from_url(url, role=DatabaseRole.MCP_OPERATOR) as op:
        # Allowed writes: experiments, incidents, error_events, operator_journal.
        with op.session() as sess:
            exp = sess.get(Experiment, ids["experiment_id"])
            assert exp is not None
            exp.diagnosis = "Healthy baseline"

            inc = Incident(
                short_code="INC-0100",
                title="OOM on microbatch 16",
                category="oom_memory",
                symptoms_summary="CUDA OOM",
            )
            sess.add(inc)
            sess.flush()

            sess.add(
                ErrorEvent(
                    incident_id=inc.incident_id,
                    run_id=ids["run_id"],
                    experiment_id=ids["experiment_id"],
                    phase="training",
                    error_type="OutOfMemoryError",
                    error_fingerprint="a" * 64,
                    error_message="OOM",
                )
            )
            # String literal mentioning 'sealed_audit' must NOT false-positive.
            sess.add(
                OperatorJournal(
                    session_id="op_sess",
                    action_type="handoff_note",
                    summary="Confirmed sealed_audit isolation in review",
                    rationale="Verified role policy holds.",
                )
            )

        # Blocked ORM DELETE on experiments and runs.
        with pytest.raises(RolePermissionError), op.session() as sess:
            exp = sess.get(Experiment, ids["experiment_id"])
            assert exp is not None
            sess.delete(exp)
            sess.flush()

        with pytest.raises(RolePermissionError), op.session() as sess:
            run = sess.get(Run, ids["run_id"])
            assert run is not None
            sess.delete(run)
            sess.flush()

        # Blocked ORM INSERT on frontier_anchors & multiplier_waterfall.
        with pytest.raises(RolePermissionError), op.session() as sess:
            sess.add(
                FrontierAnchor(
                    version_tag="frontier-hack",
                    fingerprint_hash=ids["fingerprint_hash"],
                    hardware_sku="any",
                    eval_suite_id=ids["eval_suite_id"],
                    axis_type="direct_flops",
                    promoted_from_run_id=ids["run_id"],
                    curve_fit_params={},
                    interpolated_surface={},
                    noise_model_params={},
                )
            )
            sess.flush()

        with pytest.raises(RolePermissionError), op.session() as sess:
            sess.add(
                MultiplierWaterfall(
                    promoted_run_id=ids["run_id"],
                    experiment_id=ids["experiment_id"],
                    axis="attention",
                    label="Unauthorized",
                    incremental_m_flop=2.0,
                    incremental_m_wallclock=2.0,
                    cumulative_m_flop=2.0,
                    cumulative_m_wallclock=2.0,
                )
            )
            sess.flush()

        # Blocked raw SQL mutations on immutable/frontier tables, PRAGMA, sealed_audit & DDL.
        for bad_sql in [
            "DELETE FROM experiments WHERE short_code = 'EXP-0001'",
            "DELETE FROM runs WHERE run_id = 'run_20261223_0001'",
            "UPDATE frontier_anchors SET is_active = 0",
            "DELETE FROM frontier_anchors",
            "UPDATE multiplier_waterfall SET cumulative_m_flop = 999.0",
            "DELETE FROM multiplier_waterfall",
            "DROP TABLE incidents",
            "PRAGMA foreign_keys = OFF",
            "PRAGMA writable_schema = ON",
            "SELECT * FROM sealed_audit.divergence_alerts",
            "ATTACH DATABASE 'operator_sealed_audit.db' AS sealed_audit",
        ]:
            with pytest.raises(RolePermissionError), op.session() as sess:
                sess.execute(sa.text(bad_sql))

        # Schema creation blocked for MCP_OPERATOR.
        with pytest.raises(RolePermissionError):
            op.create_schema()

        with pytest.raises(RolePermissionError), op.sealed_session():
            pass


def test_sql_guard_blocks_nested_writable_ctes_and_pragmas() -> None:
    delete_cte = "WITH d AS (DELETE FROM experiments RETURNING *) SELECT * FROM d"
    update_frontier_cte = (
        "WITH u AS (UPDATE frontier_anchors SET is_active = false RETURNING *) SELECT * FROM u"
    )
    pragma_off = "PRAGMA foreign_keys = OFF"

    # Both MCP_READONLY and MCP_OPERATOR must reject nested writable CTEs and PRAGMA writes.
    with pytest.raises(RolePermissionError):
        _enforce_sql_for_role(DatabaseRole.MCP_READONLY, delete_cte, "postgresql")
    with pytest.raises(RolePermissionError):
        _enforce_sql_for_role(DatabaseRole.MCP_OPERATOR, delete_cte, "postgresql")
    with pytest.raises(RolePermissionError):
        _enforce_sql_for_role(DatabaseRole.MCP_OPERATOR, update_frontier_cte, "postgresql")
    with pytest.raises(RolePermissionError):
        _enforce_sql_for_role(DatabaseRole.MCP_READONLY, pragma_off, "sqlite")
    with pytest.raises(RolePermissionError):
        _enforce_sql_for_role(DatabaseRole.MCP_OPERATOR, pragma_off, "sqlite")

    # Sanity check: a pure read CTE stays allowed for both roles.
    read_cte = "WITH e AS (SELECT short_code FROM experiments) SELECT * FROM e"
    _enforce_sql_for_role(DatabaseRole.MCP_READONLY, read_cte, "postgresql")
    _enforce_sql_for_role(DatabaseRole.MCP_OPERATOR, read_cte, "postgresql")


def test_role_orchestrator_and_human_admin_physical_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "lab.db"
    sealed_file = tmp_path / "lab_sealed_audit.db"
    url = f"sqlite:///{db_file.as_posix()}"

    with DatabaseManager.from_url(url, role=DatabaseRole.ORCHESTRATOR) as orch:
        orch.create_schema()
        assert not sealed_file.exists()

        ids = _seed_minimal_graph(orch)
        with orch.session() as sess:
            anchor = FrontierAnchor(
                version_tag="frontier-v001",
                fingerprint_hash=ids["fingerprint_hash"],
                hardware_sku="any",
                eval_suite_id=ids["eval_suite_id"],
                axis_type="direct_flops",
                promoted_from_run_id=ids["run_id"],
                curve_fit_params={"a": 1.0},
                interpolated_surface={},
                noise_model_params={},
            )
            wf = MultiplierWaterfall(
                promoted_run_id=ids["run_id"],
                experiment_id=ids["experiment_id"],
                axis="optimizer_schedule",
                label="Baseline Anchor",
                incremental_m_flop=1.0,
                incremental_m_wallclock=1.0,
                cumulative_m_flop=1.0,
                cumulative_m_wallclock=1.0,
            )
            sess.add_all([anchor, wf])

        with pytest.raises(RolePermissionError), orch.sealed_session():
            pass
        with pytest.raises(RolePermissionError), orch.session() as sess:
            sess.execute(sa.text("SELECT * FROM sealed_audit.eval_results"))
        with pytest.raises(RolePermissionError), orch.session() as sess:
            sess.execute(sa.select(SealedDivergenceAlert))
        with pytest.raises(RolePermissionError), orch.session() as sess:
            sess.execute(sa.text(f"ATTACH DATABASE '{sealed_file.as_posix()}' AS sealed_audit"))

    with DatabaseManager.from_url(url, role=DatabaseRole.HUMAN_ADMIN) as admin:
        admin.create_schema()
        assert sealed_file.exists()

        with admin.sealed_session() as s_sess:
            s_sess.add(
                SealedEvalResult(
                    run_id=ids["run_id"],
                    step=1000,
                    sealed_suite_id="holdout_secret_v1",
                    eval_harness_sha="1" * 40,
                    trigger_reason="promotion_candidate",
                    bpb=2.14,
                    log_ppl=1.48,
                    dev_vs_sealed_gap_bpb=0.03,
                )
            )
            s_sess.add(
                SealedDivergenceAlert(
                    run_id=ids["run_id"],
                    sealed_suite_id="holdout_secret_v1",
                    dev_bpb=2.11,
                    sealed_bpb=2.14,
                    gap_delta_bpb=0.03,
                    severity="warning",
                )
            )

        with admin.sealed_session() as s_sess:
            res = s_sess.execute(sa.select(SealedEvalResult)).scalars().all()
            alerts = s_sess.execute(sa.select(SealedDivergenceAlert)).scalars().all()
            assert len(res) == 1
            assert res[0].sealed_suite_id == "holdout_secret_v1"
            assert len(alerts) == 1
            assert alerts[0].severity == "warning"

    # Verify physical isolation directly via raw sqlite3.
    main_conn = sqlite3.connect(db_file)
    sealed_conn = sqlite3.connect(sealed_file)
    try:
        main_tables = {
            row[0]
            for row in main_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        sealed_tables = {
            row[0]
            for row in sealed_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "eval_results" not in main_tables
        assert "divergence_alerts" not in main_tables
        assert sealed_tables == {"eval_results", "divergence_alerts"}
    finally:
        main_conn.close()
        sealed_conn.close()


# ---------------------------------------------------------------------------
# 4. `DatabaseManager.from_config` (Local & Remote Modes)
# ---------------------------------------------------------------------------


def test_from_config_local_creates_parent_dirs(tmp_path: Path) -> None:
    cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.LOCAL),
        metadata_db=MetadataDBConfig(local_url="sqlite:///./nested/dir/reishi_local.db"),
    )
    with DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path) as db:
        db.create_schema()
        _seed_minimal_graph(db)
        with db.session() as sess:
            count = sess.execute(sa.select(sa.func.count()).select_from(Experiment)).scalar_one()
            assert count == 1

    expected_db = tmp_path / "nested" / "dir" / "reishi_local.db"
    assert expected_db.exists()


@pytest.mark.parametrize(
    ("role", "env_attr"),
    [
        (DatabaseRole.ORCHESTRATOR, "orchestrator_url_env"),
        (DatabaseRole.MCP_OPERATOR, "mcp_operator_url_env"),
        (DatabaseRole.MCP_READONLY, "mcp_readonly_url_env"),
        (DatabaseRole.HUMAN_ADMIN, "human_admin_url_env"),
    ],
)
def test_from_config_remote_env_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: DatabaseRole,
    env_attr: str,
) -> None:
    cfg = ReishiConfig(profile=ProfileConfig(mode=StorageMode.REMOTE))
    env_var: str = getattr(cfg.metadata_db, env_attr)
    monkeypatch.delenv(env_var, raising=False)

    with pytest.raises(ValueError, match=env_var):
        DatabaseManager.from_config(cfg, role=role, base_dir=tmp_path)

    remote_stand_in: Any = f"sqlite:///{(tmp_path / f'{role.value}.db').as_posix()}"
    monkeypatch.setenv(env_var, remote_stand_in)
    with DatabaseManager.from_config(cfg, role=role, base_dir=tmp_path) as db:
        assert db.role == role
        if role in (DatabaseRole.ORCHESTRATOR, DatabaseRole.HUMAN_ADMIN):
            db.create_schema()
        else:
            with pytest.raises(RolePermissionError):
                db.create_schema()
