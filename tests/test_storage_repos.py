"""End-to-end CPU-only tests for ArchiveRepository and IncidentRepository."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
import sqlalchemy as sa
from pydantic import ValidationError

from reishi.common.enums import (
    ExperimentAxis,
    IncidentCategory,
    IncidentStatus,
    NoveltyStatus,
    RunStatus,
    RunTier,
    Verdict,
)
from reishi.common.provenance import compute_error_fingerprint
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    EvalSuiteCreate,
    ExperimentCreate,
    ExperimentUpdate,
    ExternalModelUpsert,
    FrontierAnchorCreate,
    HfAssetUpsert,
    IdeaCreate,
    JournalEntryCreate,
    PriorArtQuery,
    RunCreate,
    RunSummaryUpdate,
    WaterfallEntryCreate,
)
from reishi.storage.database import DatabaseManager, DatabaseRole, RolePermissionError
from reishi.storage.incident_repo import (
    ErrorEventCreate,
    IncidentRepository,
    IncidentResolution,
    IncidentUpsert,
)
from reishi.storage.models import Experiment, Incident


def _seed_registry(repo: ArchiveRepository) -> tuple[str, str, str]:
    suite = repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id="uncheatable_code_v1",
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
            notes="Primary code evaluation suite",
        )
    )
    snap = repo.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="snap_code_v1",
            name="Code Corpus v1",
            tokenizer_id="reishi-bpe-64k",
            tokenizer_hash="b" * 64,
            total_tokens=10_000_000_000,
            mixture_spec={"python": 0.5, "rust": 0.5},
        )
    )
    env = repo.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash="c" * 64,
            hardware_sku="H100-SXM5-80GB",
            gpu_count=8,
            interconnect="nvlink",
            container_digest="sha256:deadbeef",
            framework_version="jax-0.5.0",
            driver_or_runtime_version="cuda-12.6",
            dataset_snapshot_id=snap.snapshot_id,
            tokenizer_hash="b" * 64,
            eval_harness_sha="d" * 64,
            dataloader_seed=42,
            is_calibrated=True,
        )
    )
    return suite.eval_suite_id, snap.snapshot_id, env.fingerprint_hash


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "reishi_repos.db"


@pytest.fixture()
def db(db_path: Path) -> Iterator[DatabaseManager]:
    manager = DatabaseManager.from_url(
        f"sqlite:///{db_path.as_posix()}",
        role=DatabaseRole.ORCHESTRATOR,
    )
    manager.create_schema()
    yield manager
    manager.dispose()


def test_archive_experiment_crud_idempotency_and_short_codes(db: DatabaseManager) -> None:
    repo = ArchiveRepository(db)

    exp1, report1 = repo.create_experiment(
        ExperimentCreate(
            title="Baseline WSD Trunk with RoPE",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Standard baseline trunk provides stable scaling reference.",
            minimal_diff_summary="Baseline dense transformer with RoPE and SwiGLU.",
            base_git_sha="1111111",
            config_json={"d_model": 768, "layers": 12, "rope": True},
            idempotency_key="idem-exp-1",
            diff_categories=["arch.rope", "arch.swiglu"],
        )
    )
    assert exp1.short_code == "EXP-0001"
    assert exp1.idea_embedding is not None
    assert len(exp1.idea_embedding) == 1536
    assert report1.classification == "novel"
    assert report1.duplicate_warning is False

    # Idempotent retry returns the exact same record without creating EXP-0002.
    exp1_retry, retry_report = repo.create_experiment(
        ExperimentCreate(
            title="Baseline WSD Trunk with RoPE",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Standard baseline trunk provides stable scaling reference.",
            minimal_diff_summary="Baseline dense transformer with RoPE and SwiGLU.",
            base_git_sha="1111111",
            config_json={"d_model": 768, "layers": 12, "rope": True},
            idempotency_key="idem-exp-1",
            diff_categories=["arch.rope", "arch.swiglu"],
        )
    )
    assert exp1_retry.experiment_id == exp1.experiment_id
    assert exp1_retry.short_code == "EXP-0001"
    assert retry_report.classification == "novel"

    # Custom short code does not break sequential numbering for auto-assigned codes.
    exp_custom, _ = repo.create_experiment(
        ExperimentCreate(
            title="Custom Backfilled Recipe",
            axis=ExperimentAxis.CORPUS,
            hypothesis="Upweighting formal math improves reasoning BPB.",
            minimal_diff_summary="Double formal_math share.",
            base_git_sha="2222222",
            config_json={"math_weight": 0.4},
            short_code="EXP-CUSTOM-BACKFILL",
            source_origin="recipe_backfill",
        )
    )
    assert exp_custom.short_code == "EXP-CUSTOM-BACKFILL"

    exp2, _ = repo.create_experiment(
        ExperimentCreate(
            title="Triton Fused Cross-Entropy Loss",
            axis=ExperimentAxis.KERNELS,
            hypothesis="Fused CE eliminates logits materialization and cuts VRAM by 11%.",
            minimal_diff_summary="Replace eager CE with chunked Triton fused linear CE.",
            base_git_sha="3333333",
            config_json={"fused_ce": True, "chunk_size": 1024},
            diff_categories=["kernel.fused_ce"],
        )
    )
    assert exp2.short_code == "EXP-0002"

    # Lookup by UUID and short_code both work.
    assert repo.get_experiment(exp1.experiment_id) is not None
    fetched_by_code = repo.get_experiment("EXP-0002")
    assert fetched_by_code is not None
    assert fetched_by_code.experiment_id == exp2.experiment_id

    # Partial update refreshes embedding when title/hypothesis change.
    old_embedding = exp2.idea_embedding
    updated = repo.update_experiment(
        exp2.experiment_id,
        ExperimentUpdate(
            title="Triton Fused Linear Cross-Entropy with Online Softmax",
            human_notes="Needs register spill check on Hopper.",
            is_confounded=False,
        ),
    )
    assert updated.title == "Triton Fused Linear Cross-Entropy with Online Softmax"
    assert updated.human_notes == "Needs register spill check on Hopper."
    assert updated.idea_embedding != old_embedding

    # Non-terminal verdict keeps decided_at as None; terminal verdict sets decided_at.
    running_exp = repo.record_verdict(exp2.experiment_id, Verdict.RUNNING)
    assert running_exp.verdict == Verdict.RUNNING.value
    assert running_exp.decided_at is None

    confirmed_exp = repo.record_verdict(
        exp2.experiment_id,
        Verdict.CONFIRMED,
        diagnosis="Saved 11.4% peak VRAM with identical loss curve.",
    )
    assert confirmed_exp.verdict == Verdict.CONFIRMED.value
    assert confirmed_exp.decided_at is not None

    # List filters
    assert [e.short_code for e in repo.list_experiments(axis=ExperimentAxis.KERNELS)] == ["EXP-0002"]
    assert [e.short_code for e in repo.list_experiments(verdicts=[Verdict.CONFIRMED])] == ["EXP-0002"]
    assert [e.short_code for e in repo.list_experiments(source_origin="recipe_backfill")] == [
        "EXP-CUSTOM-BACKFILL"
    ]
    assert repo.list_experiments(verdicts=[]) == []


def test_archive_threads_inbox_journal_upserts_and_frontier_promotion(
    db: DatabaseManager,
) -> None:
    repo = ArchiveRepository(db)
    suite_id, snap_id, fp_hash = _seed_registry(repo)

    # Re-running registry upserts updates in place without duplicating.
    repo.upsert_eval_suite(
        EvalSuiteCreate(
            eval_suite_id=suite_id,
            suite_kind="uncheatable",
            manifest_sha256="a" * 64,
            notes="Updated notes",
        )
    )
    repo.upsert_hf_asset(
        HfAssetUpsert(
            hf_repo_id="osailabs/reishi-base-150m",
            hf_revision_sha="rev001",
            asset_kind="base_model",
            modality="code",
            tags=["150m", "rope"],
            card_summary="Initial card",
        )
    )
    asset_v2 = repo.upsert_hf_asset(
        HfAssetUpsert(
            hf_repo_id="osailabs/reishi-base-150m",
            hf_revision_sha="rev001",
            asset_kind="base_model",
            modality="code",
            tags=["150m", "rope", "verified"],
            card_summary="Updated card summary",
        )
    )
    assert asset_v2.card_summary == "Updated card summary"
    assert asset_v2.tags == ["150m", "rope", "verified"]

    ext_model = repo.upsert_external_model(
        ExternalModelUpsert(
            model_id="deepseek-v4-pro",
            eval_suite_id=suite_id,
            display_name="DeepSeek-V4 Pro",
            organization="DeepSeek",
            tokens_provenance="estimated",
            estimated_pretraining_flops=3.0e22,
            bpb=0.3490,
        )
    )
    assert ext_model.display_name == "DeepSeek-V4 Pro"

    # Threads, Idea Inbox, Operator Journal
    thread = repo.create_thread(
        title="Optimizer Scaling Axis",
        axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
        conjecture="Orthogonalized updates improve compute efficiency past 150M.",
        priority_rank=10,
    )
    assert [t.thread_id for t in repo.list_threads(status="active")] == [thread.thread_id]

    low_idea = repo.enqueue_idea(
        IdeaCreate(title="Low priority tweak", description="Minor WD adjustment", priority=20)
    )
    high_idea = repo.enqueue_idea(
        IdeaCreate(
            title="QK-norm with Muon",
            description="Prevent logit spikes under orthogonalized momentum.",
            source="human",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            priority=95,
        )
    )
    queued = repo.list_idea_inbox(status="queued")
    assert [i.idea_id for i in queued] == [high_idea.idea_id, low_idea.idea_id]

    accepted = repo.update_idea_status(
        high_idea.idea_id,
        "accepted",
        prior_art_report={"classification": "closest_precedent_found"},
    )
    assert accepted.status == "accepted"
    assert accepted.processed_at is not None

    j1 = repo.record_journal_entry(
        JournalEntryCreate(
            session_id="sess-1",
            action_type="hypothesis_created",
            summary="Queued QK-norm + Muon test",
            rationale="Targets logit spikes seen in prior Muon runs.",
            pending_followups=["Launch T1 proxy sweep"],
        )
    )
    j2 = repo.record_journal_entry(
        JournalEntryCreate(
            session_id="sess-1",
            action_type="handoff_note",
            summary="Ready for next operator turn",
            rationale="Budget remains healthy.",
        )
    )
    recent = repo.recent_journal_entries(limit=2)
    assert {e.decision_id for e in recent} == {j1.decision_id, j2.decision_id}

    # Runs: validation, idempotency, summary update
    exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Frontier Candidate v1",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Baseline candidate run",
            minimal_diff_summary="Initial config",
            base_git_sha="aaaaaaa",
            config_json={"lr": 1e-3},
            thread_id=thread.thread_id,
        )
    )
    with pytest.raises(ValidationError):
        RunCreate(
            run_id="bad-run",
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=200_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000_000,
        )

    run1 = repo.create_run(
        RunCreate(
            run_id="run_001",
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=3_000_000_000,
            idempotency_key="idem-run-1",
        )
    )
    run1_retry = repo.create_run(
        RunCreate(
            run_id="run_001_dup",
            experiment_id=exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=3_000_000_000,
            idempotency_key="idem-run-1",
        )
    )
    assert run1_retry.run_id == run1.run_id

    updated_run = repo.update_run(
        run1.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=3_000_000_000,
            m_flop=1.24,
            m_wallclock=1.18,
            final_uncheatable_bpb=0.3510,
            ended_at=datetime.now(UTC),
        ),
    )
    assert updated_run.status == RunStatus.COMPLETED.value
    assert updated_run.m_flop == pytest.approx(1.24)
    assert len(repo.list_runs(experiment_id=exp.experiment_id, status=RunStatus.COMPLETED)) == 1

    # Atomic frontier anchor promotion replaces previous active anchor cleanly.
    anchor_v1 = repo.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v001",
            fingerprint_hash=fp_hash,
            hardware_sku="any",
            eval_suite_id=suite_id,
            axis_type="direct_flops",
            schedule_phase="decayed",
            promoted_from_run_id=run1.run_id,
            contributing_run_ids=[run1.run_id],
            curve_fit_params={"a": 1.2, "b": 0.1},
            interpolated_surface={"points": []},
            noise_model_params={"sigma": 0.002},
        )
    )
    anchor_v2 = repo.promote_frontier_anchor(
        FrontierAnchorCreate(
            version_tag="frontier-v002",
            fingerprint_hash=fp_hash,
            hardware_sku="any",
            eval_suite_id=suite_id,
            axis_type="direct_flops",
            schedule_phase="decayed",
            promoted_from_run_id=run1.run_id,
            contributing_run_ids=[run1.run_id],
            curve_fit_params={"a": 1.15, "b": 0.11},
            interpolated_surface={"points": []},
            noise_model_params={"sigma": 0.0018},
        )
    )
    assert anchor_v2.anchor_id != anchor_v1.anchor_id
    active = repo.get_active_frontier_anchor(suite_id, "direct_flops", "decayed", "any")
    assert active is not None
    assert active.version_tag == "frontier-v002"

    wf1 = repo.append_waterfall_entry(
        WaterfallEntryCreate(
            promoted_run_id=run1.run_id,
            experiment_id=exp.experiment_id,
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            label="Baseline Muon",
            incremental_m_flop=1.24,
            incremental_m_wallclock=1.18,
            cumulative_m_flop=1.24,
            cumulative_m_wallclock=1.18,
        )
    )
    wf2 = repo.append_waterfall_entry(
        WaterfallEntryCreate(
            promoted_run_id=run1.run_id,
            experiment_id=exp.experiment_id,
            axis=ExperimentAxis.KERNELS,
            label="Fused Linear CE",
            incremental_m_flop=1.08,
            incremental_m_wallclock=1.22,
            cumulative_m_flop=1.34,
            cumulative_m_wallclock=1.44,
        )
    )
    waterfall = repo.get_multiplier_waterfall()
    assert [w.waterfall_id for w in waterfall] == [wf1.waterfall_id, wf2.waterfall_id]
    assert waterfall[0].generation_seq < waterfall[1].generation_seq


def test_prior_art_gate_all_three_outcomes_and_archive_search(db: DatabaseManager) -> None:
    repo = ArchiveRepository(db)
    _, snap_id, fp_hash = _seed_registry(repo)

    # Seed a refuted precedent experiment with a completed run.
    muon_exp, _ = repo.create_experiment(
        ExperimentCreate(
            title="Muon optimizer with cosine-free WSD schedule",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Replace AdamW with Muon orthogonalized updates under WSD schedule.",
            minimal_diff_summary="Muon without QK-norm under WSD schedule.",
            base_git_sha="1234567",
            config_json={"optimizer": "muon", "qk_norm": False, "schedule": "wsd"},
            diff_categories=["opt.muon", "sched.wsd"],
        )
    )
    muon_run = repo.create_run(
        RunCreate(
            run_id="run_muon_01",
            experiment_id=muon_exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=150_000_000,
            n_total_params=150_000_000,
            target_tokens=3_000_000_000,
        )
    )
    repo.update_run(
        muon_run.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            realized_tokens=3_000_000_000,
            m_flop=0.98,
            m_wallclock=0.94,
        ),
    )
    repo.record_verdict(
        muon_exp.experiment_id,
        Verdict.REFUTED,
        diagnosis="Attention logit spike at step 4.2k; QK-norm was not tested.",
        failure_mode_tags=["logit_spike", "stability"],
        failed_scale_regime="150M / 3B tok",
    )

    # Also confirm that on-the-fly fallback embedding works when idea_embedding is None.
    with db.session() as session:
        raw_exp = Experiment(
            short_code="EXP-NULL-EMB",
            title="Flash attention sink tokens at 16k context",
            axis=ExperimentAxis.ATTENTION.value,
            hypothesis="Adding global sink tokens stabilizes long context extrapolation.",
            minimal_diff_summary="Reserve 4 global sink tokens.",
            base_git_sha="9999999",
            config_json={"sink_tokens": 4, "context_len": 16384},
            config_hash="e" * 64,
            verdict=Verdict.CONFIRMED.value,
            idea_embedding=None,
        )
        session.add(raw_exp)

    # 1. already_done (near-duplicate triggers duplicate_warning=True)
    dup_report = repo.check_idea_prior_art(
        PriorArtQuery(
            title="Muon optimizer with cosine-free WSD schedule",
            hypothesis="Replace AdamW with Muon orthogonalized updates under WSD schedule.",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            diff_categories=["opt.muon", "sched.wsd"],
            config_diff={"optimizer": "muon", "qk_norm": False, "schedule": "wsd"},
        )
    )
    assert dup_report.classification == "already_done"
    assert dup_report.duplicate_warning is True
    assert dup_report.exact_or_near_duplicate is not None
    assert dup_report.exact_or_near_duplicate.short_code == "EXP-0001"
    assert dup_report.exact_or_near_duplicate.best_m_flop == pytest.approx(0.98)
    assert dup_report.exact_or_near_duplicate.scale_tested == "150M / 3B tok"

    # Creating a duplicate via create_experiment also surfaces duplicate_warning=True immediately.
    _, create_dup_report = repo.create_experiment(
        ExperimentCreate(
            title="Muon optimizer with cosine-free WSD schedule",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            hypothesis="Replace AdamW with Muon orthogonalized updates under WSD schedule.",
            minimal_diff_summary="Muon without QK-norm under WSD schedule.",
            base_git_sha="1234567",
            config_json={"optimizer": "muon", "qk_norm": False, "schedule": "wsd"},
            diff_categories=["opt.muon", "sched.wsd"],
        )
    )
    assert create_dup_report.duplicate_warning is True
    assert create_dup_report.classification == "already_done"

    # 2. closest_precedent_found (related refinement recommends REFINES_PRECEDENT)
    related_report = repo.check_idea_prior_art(
        PriorArtQuery(
            title="Muon optimizer with QK-norm clamping and WSD",
            hypothesis="Adding QK-norm fixes attention logit explosion seen with Muon under WSD.",
            axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
            diff_categories=["opt.muon", "arch.qk_norm"],
            config_diff={"optimizer": "muon", "qk_norm": True, "schedule": "wsd"},
        )
    )
    assert related_report.classification == "closest_precedent_found"
    assert related_report.duplicate_warning is False
    assert related_report.exact_or_near_duplicate is None
    assert related_report.recommended_novelty_status == NoveltyStatus.REFINES_PRECEDENT
    top_prec = related_report.closest_precedents[0]
    assert top_prec.short_code == "EXP-0001"
    assert top_prec.best_m_flop == pytest.approx(0.98)
    assert top_prec.scale_tested == "150M / 3B tok"
    assert top_prec.diagnosis == "Attention logit spike at step 4.2k; QK-norm was not tested."

    # 3. novel (completely unrelated corpus/tokenizer topic)
    novel_report = repo.check_idea_prior_art(
        PriorArtQuery(
            title="Byte-latent dynamic patching tokenizer for binary executables",
            hypothesis="Dynamic entropy patching compresses disassembly streams without fixed BPE.",
            axis=ExperimentAxis.CORPUS,
            diff_categories=["corpus.binary_patching"],
            config_diff={"byte_latent": True, "entropy_threshold": 0.4},
        )
    )
    assert novel_report.classification == "novel"
    assert novel_report.duplicate_warning is False
    assert novel_report.recommended_novelty_status == NoveltyStatus.NOVEL

    # Hybrid archive search including / excluding negative results + failure_mode_tags.
    with_neg = repo.search_archive("muon attention logit spike", include_negative_results=True)
    assert any(r.short_code == "EXP-0001" for r in with_neg)
    assert any(r.diagnosis == "Attention logit spike at step 4.2k; QK-norm was not tested." for r in with_neg)

    without_neg = repo.search_archive("muon attention logit spike", include_negative_results=False)
    assert all(r.verdict != Verdict.REFUTED.value for r in without_neg)

    tagged = repo.search_archive("logit", failure_mode_tags=["LOGIT_SPIKE"])
    assert len(tagged) >= 1
    assert all("logit_spike" in r.failure_mode_tags for r in tagged)

    # Confirm null-embedding fallback row is searchable too.
    sink_hits = repo.search_archive("global sink tokens 16k context")
    assert sink_hits[0].short_code == "EXP-NULL-EMB"


def test_role_isolation_through_repositories(db_path: Path, db: DatabaseManager) -> None:
    orch_repo = ArchiveRepository(db)
    suite_id, snap_id, fp_hash = _seed_registry(orch_repo)
    base_exp, _ = orch_repo.create_experiment(
        ExperimentCreate(
            title="Seed Experiment",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Seed for role test",
            minimal_diff_summary="Seed",
            base_git_sha="abcdef0",
            config_json={"seed": 1},
        )
    )
    seed_run = orch_repo.create_run(
        RunCreate(
            run_id="run_seed_role",
            experiment_id=base_exp.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000_000,
        )
    )

    op_db = DatabaseManager.from_url(
        f"sqlite:///{db_path.as_posix()}",
        role=DatabaseRole.MCP_OPERATOR,
    )
    ro_db = DatabaseManager.from_url(
        f"sqlite:///{db_path.as_posix()}",
        role=DatabaseRole.MCP_READONLY,
    )
    try:
        op_archive = ArchiveRepository(op_db)
        op_incidents = IncidentRepository(op_db)

        # MCP_OPERATOR can create experiments and log error events.
        op_exp, _ = op_archive.create_experiment(
            ExperimentCreate(
                title="Operator Proposed Idea",
                axis=ExperimentAxis.KERNELS,
                hypothesis="Fusing RMSNorm cuts kernel launch overhead.",
                minimal_diff_summary="Fuse RMSNorm + residual add.",
                base_git_sha="abcdef1",
                config_json={"fused_rmsnorm": True},
            )
        )
        assert op_exp.short_code == "EXP-0002"

        ev, _ = op_incidents.log_error_event(
            ErrorEventCreate(
                phase="dev_local",
                error_type="RuntimeError",
                error_message="CUDA out of memory at 0x7f00deadbeef",
            )
        )
        assert ev.event_id

        # MCP_OPERATOR CANNOT promote frontier anchors or append to multiplier_waterfall.
        with pytest.raises(RolePermissionError):
            op_archive.promote_frontier_anchor(
                FrontierAnchorCreate(
                    version_tag="frontier-hack",
                    fingerprint_hash=fp_hash,
                    hardware_sku="any",
                    eval_suite_id=suite_id,
                    axis_type="direct_flops",
                    schedule_phase="decayed",
                    promoted_from_run_id=seed_run.run_id,
                    curve_fit_params={},
                    interpolated_surface={},
                    noise_model_params={},
                )
            )
        with pytest.raises(RolePermissionError):
            op_archive.append_waterfall_entry(
                WaterfallEntryCreate(
                    promoted_run_id=seed_run.run_id,
                    experiment_id=base_exp.experiment_id,
                    axis=ExperimentAxis.KERNELS,
                    label="Unauthorized",
                    incremental_m_flop=2.0,
                    incremental_m_wallclock=2.0,
                    cumulative_m_flop=2.0,
                    cumulative_m_wallclock=2.0,
                )
            )

        # MCP_READONLY can read, cannot write.
        ro_archive = ArchiveRepository(ro_db)
        assert ro_archive.get_experiment("EXP-0002") is not None
        with pytest.raises(RolePermissionError):
            ro_archive.create_experiment(
                ExperimentCreate(
                    title="Blocked Write",
                    axis=ExperimentAxis.CORPUS,
                    hypothesis="Should fail",
                    minimal_diff_summary="None",
                    base_git_sha="abcdef2",
                    config_json={},
                )
            )
    finally:
        op_db.dispose()
        ro_db.dispose()


def test_incident_repo_fingerprinting_autolink_resolution_search_and_telemetry(
    db: DatabaseManager,
) -> None:
    repo = IncidentRepository(db)

    # Create first incident with sequential INC-0001 and quantitative telemetry rules.
    inc1 = repo.upsert_incident(
        IncidentUpsert(
            title="High CPU and throughput drop from forked dataloader + Triton JIT cache",
            category=IncidentCategory.PERF_DEGRADATION,
            severity="high",
            symptoms_summary="CPU pegged high and tok/s dropped sharply with dataloader + Triton workers.",
            symptom_metrics_json={"cpu_util_pct": ">90", "tok_s_drop_pct": ">30"},
            exception_type="TritonCacheError",
            error_signature_regex=r"triton.*cache.*lock",
            hardware_skus=["H100-SXM5-80GB"],
            affected_components=["packages/data/dataloader", "packages/kernels/triton"],
            first_seen_git_sha="git_v1",
        )
    )
    assert inc1.short_code == "INC-0001"
    assert inc1.occurrence_count == 1

    # Second incident has malformed regex (must not crash search!) and overlapping partial rule.
    inc2 = repo.upsert_incident(
        IncidentUpsert(
            title="NCCL collective timeout during all-reduce",
            category=IncidentCategory.DISTRIBUTED_NCCL,
            severity="critical",
            symptoms_summary="Rank 3 hangs during gradient all-reduce barrier.",
            symptom_metrics_json={"cpu_util_pct": ">90", "gpu_util_pct": "<10"},
            error_signature_regex="[unclosed(regex",
            affected_components=["packages/distributed"],
        )
    )
    assert inc2.short_code == "INC-0002"

    # Update inc1 in place by short_code preserves identity.
    inc1_updated = repo.upsert_incident(
        IncidentUpsert(
            short_code="INC-0001",
            title="High CPU and throughput drop from forked dataloader + Triton JIT cache",
            category=IncidentCategory.PERF_DEGRADATION,
            severity="high",
            symptoms_summary="CPU pegged high and tok/s dropped sharply with dataloader + Triton workers.",
            symptom_metrics_json={"cpu_util_pct": ">90", "tok_s_drop_pct": ">30"},
            exception_type="TritonCacheError",
            error_signature_regex=r"triton.*cache.*lock",
            hardware_skus=["H100-SXM5-80GB"],
            affected_components=["packages/data/dataloader", "packages/kernels/triton"],
            investigation_notes="Confirmed flock contention inside ~/.triton/cache.",
        )
    )
    assert inc1_updated.incident_id == inc1.incident_id

    # Cross-OS error events produce identical error_fingerprint and auto-link + bump occurrence_count.
    ev_linux, linked1 = repo.log_error_event(
        ErrorEventCreate(
            phase="training",
            error_type="TritonCacheError",
            error_message=(
                "2026-12-23T10:15:22Z Triton cache lock contention at 0x7fff1234abcd "
                "in /home/alice/reishi/loader.py line 142"
            ),
            stack_trace='File "/home/alice/reishi/loader.py", line 142, in next_batch',
            git_sha="git_v1",
        )
    )
    ev_win, linked2 = repo.log_error_event(
        ErrorEventCreate(
            phase="training",
            error_type="TritonCacheError",
            error_message=(
                "2026-12-24T04:01:09Z Triton cache lock contention at 0x0000cafe9999 "
                "in C:\\Users\\bob\\reishi\\loader.py line 888"
            ),
            stack_trace='File "C:\\Users\\bob\\reishi\\loader.py", line 888, in next_batch',
            git_sha="git_v1",
        )
    )
    assert ev_linux.error_fingerprint == ev_win.error_fingerprint
    assert ev_linux.error_fingerprint == compute_error_fingerprint(
        ev_linux.error_type, ev_linux.error_message, ev_linux.stack_trace
    )
    assert linked1 is not None and linked1.incident_id == inc1.incident_id
    assert linked2 is not None and linked2.incident_id == inc1.incident_id
    assert linked2.occurrence_count == 3

    # Resolve incident with before/after verified metrics and prevention guard.
    resolved = repo.resolve_incident(
        "INC-0001",
        IncidentResolution(
            root_cause="Forked DataLoader workers inherited Triton JIT cache file locks.",
            resolution_summary="Pre-warm Triton cache before fork and isolate TRITON_CACHE_DIR per worker.",
            fixed_in_git_sha="git_v2",
            fix_patch_uri="artifacts/patches/inc0001.diff",
            verified_impact_json={"tok_s_before": 42000, "tok_s_after": 78000, "cpu_util_after_pct": 38},
            prevention_guard="tests/test_dataloader_triton_isolation.py",
        ),
    )
    assert resolved.status == IncidentStatus.RESOLVED.value
    assert resolved.resolved_at is not None
    assert resolved.verified_impact_json["tok_s_after"] == 78000
    assert resolved.prevention_guard == "tests/test_dataloader_triton_isolation.py"

    # Hybrid search finds INC-0001 by semantic + component + fingerprint lookup.
    sem_matches = repo.search_incidents(
        "CPU pegged high and tok/s dropped with dataloader + Triton",
        affected_components=["dataloader", "packages/kernels/triton"],
    )
    assert len(sem_matches) >= 1
    assert sem_matches[0].short_code == "INC-0001"
    assert "semantic" in sem_matches[0].matched_by
    assert "component" in sem_matches[0].matched_by

    fp_matches = repo.search_incidents(error_fingerprint=ev_linux.error_fingerprint)
    assert len(fp_matches) == 1
    assert fp_matches[0].short_code == "INC-0001"
    assert "error_fingerprint" in fp_matches[0].matched_by

    # Regex match works and ignores broken regex on INC-0002 gracefully.
    rx_matches = repo.search_incidents("hit triton JIT cache lock timeout")
    assert rx_matches[0].short_code == "INC-0001"
    assert "regex" in rx_matches[0].matched_by

    # Live telemetry symptom matching ranks full resolved rule match above partial match.
    live_hits = repo.match_live_telemetry_symptoms(
        {"cpu_util_pct": 96.0, "tok_s_drop_pct": 42.0, "gpu_util_pct": 55.0},
        hardware_sku="H100-SXM5-80GB",
    )
    assert live_hits[0].short_code == "INC-0001"
    assert live_hits[0].match_score == pytest.approx(1.0)
    assert live_hits[0].matched_by == ["metric:cpu_util_pct", "metric:tok_s_drop_pct"]
    assert live_hits[1].short_code == "INC-0002"
    assert live_hits[1].match_score == pytest.approx(0.5)

    # SKU filter excludes INC-0001 (scoped to H100) while keeping global INC-0002.
    a100_hits = repo.match_live_telemetry_symptoms(
        {"cpu_util_pct": 96.0, "tok_s_drop_pct": 42.0},
        hardware_sku="A100-80GB",
    )
    assert all(h.short_code != "INC-0001" for h in a100_hits)

    # Recurrence on a newer git_sha flips RESOLVED -> REGRESSED rather than hiding the regression.
    _, regressed = repo.log_error_event(
        ErrorEventCreate(
            phase="training",
            error_type="TritonCacheError",
            error_message=(
                "2026-12-25T10:00:00Z Triton cache lock contention at 0xdeadbeef "
                "in /home/charlie/reishi/loader.py line 10"
            ),
            stack_trace='File "/home/charlie/reishi/loader.py", line 10, in next_batch',
            git_sha="git_v3_regression",
        )
    )
    assert regressed is not None
    assert regressed.status == IncidentStatus.REGRESSED.value
    assert regressed.occurrence_count == 4

    with db.session() as session:
        total_events = session.execute(sa.select(sa.func.count(Incident.incident_id))).scalar_one()
        assert total_events == 2


def test_match_live_telemetry_operators_and_bool_rules(db: DatabaseManager) -> None:
    repo = IncidentRepository(db)
    repo.upsert_incident(
        IncidentUpsert(
            title="Thermal throttle with NaN loss",
            category=IncidentCategory.HARDWARE_DRIVER,
            symptoms_summary="GPU clocks drop while NaN flag trips.",
            symptom_metrics_json={
                "sm_clock_mhz": "<1500",
                "mfu": "<=0.25",
                "nan_detected": "==true",
                "temp_c": {"gte": 83, "lt": 100},
            },
        )
    )
    hits = repo.match_live_telemetry_symptoms(
        {
            "sm_clock_mhz": 1200,
            "mfu": 0.25,
            "nan_detected": True,
            "temp_c": 88,
        }
    )
    assert len(hits) == 1
    assert hits[0].match_score == pytest.approx(1.0)
    assert set(hits[0].matched_by) == {
        "metric:sm_clock_mhz",
        "metric:mfu",
        "metric:nan_detected",
        "metric:temp_c",
    }

    # Bool False should not match ==true, and int/float rules should not match bools.
    partial_hits = repo.match_live_telemetry_symptoms(
        {"sm_clock_mhz": True, "nan_detected": False}
    )
    assert partial_hits == []


class _VectorMapEmbedder:
    """Deterministic test embedder returning exact unit vectors keyed by text prefix."""

    def __init__(self, vectors: dict[str, list[float]], dim: int = 2) -> None:
        self.vectors = vectors
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        for prefix, vec in self.vectors.items():
            if text.startswith(prefix):
                return vec
        return [0.0] * self.dim

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def test_review_regressions_threshold_blank_idempotency_and_nonfinite_metrics(
    db: DatabaseManager,
) -> None:
    # 1. Custom duplicate_cosine_threshold=0.98 governs both semantic and hybrid similarity.
    embedder = _VectorMapEmbedder(
        {
            "Base idea": [1.0, 0.0],
            "Near match": [0.95, math.sqrt(1.0 - 0.95**2)],
        }
    )
    repo = ArchiveRepository(db, embedder=embedder)
    _, snap_id, fp_hash = _seed_registry(repo)

    exp_a, _ = repo.create_experiment(
        ExperimentCreate(
            title="Base idea",
            axis=ExperimentAxis.ARCHITECTURE,
            hypothesis="Baseline hypothesis",
            minimal_diff_summary="Baseline diff",
            base_git_sha="aaaaaaa",
            config_json={},
            idempotency_key="",
        )
    )
    # 2. Blank/whitespace idempotency_key normalizes to None on ExperimentCreate and RunCreate.
    exp_b, _ = repo.create_experiment(
        ExperimentCreate(
            title="Unrelated idea",
            axis=ExperimentAxis.CORPUS,
            hypothesis="Different corpus filter",
            minimal_diff_summary="Filter low-quality docs",
            base_git_sha="bbbbbbb",
            config_json={"filter": "strict"},
            idempotency_key="   ",
        )
    )
    assert exp_a.idempotency_key is None
    assert exp_b.idempotency_key is None
    assert exp_a.experiment_id != exp_b.experiment_id

    run_a = repo.create_run(
        RunCreate(
            run_id="run_blank_idem_1",
            experiment_id=exp_a.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000_000,
            idempotency_key="",
        )
    )
    run_b = repo.create_run(
        RunCreate(
            run_id="run_blank_idem_2",
            experiment_id=exp_b.experiment_id,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id=snap_id,
            runner_adapter="local",
            hardware_sku="H100-SXM5-80GB",
            tier=RunTier.T1_PROXY,
            n_active_params=100_000_000,
            n_total_params=100_000_000,
            target_tokens=1_000_000_000,
            idempotency_key="   ",
        )
    )
    assert run_a.idempotency_key is None
    assert run_b.idempotency_key is None
    assert run_a.run_id != run_b.run_id

    # Similarity is exactly 0.95: triggers already_done at default 0.92, not at 0.98.
    default_report = repo.check_idea_prior_art(
        PriorArtQuery(
            title="Near match",
            hypothesis="Almost identical hypothesis",
            duplicate_cosine_threshold=0.92,
        )
    )
    assert default_report.classification == "already_done"
    assert default_report.duplicate_warning is True
    assert default_report.closest_precedents[0].similarity == pytest.approx(0.95)

    strict_report = repo.check_idea_prior_art(
        PriorArtQuery(
            title="Near match",
            hypothesis="Almost identical hypothesis",
            duplicate_cosine_threshold=0.98,
        )
    )
    assert strict_report.classification == "closest_precedent_found"
    assert strict_report.duplicate_warning is False
    assert strict_report.exact_or_near_duplicate is None

    # 3. Non-finite NaN / Inf live telemetry must never trigger != (or any numeric) rules.
    inc_repo = IncidentRepository(db)
    inc_repo.upsert_incident(
        IncidentUpsert(
            title="Unexpected error code",
            category=IncidentCategory.HARDWARE_DRIVER,
            symptoms_summary="Non-zero status reported by GPU health check.",
            symptom_metrics_json={"status_code": "!=0", "temp_c": ">80"},
        )
    )
    assert inc_repo.match_live_telemetry_symptoms({"status_code": float("nan")}) == []
    assert inc_repo.match_live_telemetry_symptoms({"status_code": float("inf")}) == []
    assert inc_repo.match_live_telemetry_symptoms({"temp_c": float("inf")}) == []
    finite_hits = inc_repo.match_live_telemetry_symptoms({"status_code": 2})
    assert len(finite_hits) == 1
    assert finite_hits[0].matched_by == ["metric:status_code"]
