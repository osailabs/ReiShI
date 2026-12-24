"""Offline end-to-end tests for arXiv compute-multiplier search, ar5iv sections, cross-paper synthesis, dataset export, MCP, and REST API."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from reishi.api.app import create_app
from reishi.common.config import ReishiConfig
from reishi.common.enums import (
    AcceleratorFamily,
    ExperimentAxis,
    FrameworkBackend,
    RunStatus,
    RunTier,
    Verdict,
)
from reishi.common.provenance import compute_sha256_hex
from reishi.connectors.literature_feed import (
    ExternalLiteratureIngester,
    build_arxiv_search_query,
    extract_compute_multiplier_signals,
    extract_mechanism_tags,
    parse_ar5iv_html_sections,
)
from reishi.corpus.dataset_export import DatasetExportOptions, RsiDatasetExporter
from reishi.mcp.tools import ReishiMcpService
from reishi.orchestrator.literature_recommender import LiteratureRecommender
from reishi.storage.archive_repo import (
    ArchiveRepository,
    DatasetSnapshotCreate,
    EnvFingerprintCreate,
    ExperimentCreate,
    RunCreate,
    RunSummaryUpdate,
)
from reishi.storage.artifacts import LocalArtifactStore
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.literature_store import LiteratureKnowledgeStore

_SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2502.11111v1</id>
    <published>2025-02-18T18:00:00Z</published>
    <title>Muon-Scale: Orthogonalized Momentum Yields a 2.3x Compute Multiplier in LLM Pretraining</title>
    <summary>We show Newton-Schulz orthogonalized Muon momentum with warmup-stable-decay schedules achieves 2.3x fewer FLOPs and 40% faster convergence than AdamW at iso-FLOP parity across Chinchilla scaling laws.</summary>
    <author><name>Alice Researcher</name></author>
    <author><name>Bob Optimizer</name></author>
    <category term="cs.LG"/>
    <category term="cs.CL"/>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2502.11111"/>
    <link title="pdf" rel="related" type="application/pdf" href="https://arxiv.org/pdf/2502.11111.pdf"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2502.22222v1</id>
    <published>2025-02-19T12:00:00Z</published>
    <title>Gated DeltaNet-FP8: Sub-Quadratic Linear Attention with Stable NVFP4/FP8 Training</title>
    <summary>Combining Gated DeltaNet linear attention with MXFP8/NVFP4 low-precision training reduces KV cache memory footprint by 60% and delivers 1.9x throughput speedup in fused Triton kernels without loss spikes.</summary>
    <author><name>Carol Kernel</name></author>
    <category term="cs.LG"/>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2502.22222"/>
  </entry>
</feed>
"""

_SAMPLE_HF_DAILY = [
    {
        "paper": {
            "id": "2502.11111",
            "title": "Muon-Scale: Orthogonalized Momentum Yields a 2.3x Compute Multiplier in LLM Pretraining",
            "summary": "We show Newton-Schulz orthogonalized Muon momentum achieves 2.3x fewer FLOPs.",
            "authors": [{"name": "Alice Researcher"}],
            "upvotes": 142,
            "publishedAt": "2025-02-18T18:00:00Z",
        }
    }
]

_SAMPLE_AR5IV_HTML = """<!doctype html>
<html>
<head><title>Muon-Scale</title><style>.hidden{display:none}</style></head>
<body>
  <nav>Navigation links should be ignored</nav>
  <h2>1 Introduction</h2>
  <p>Pretraining large language models is compute-bound and demands higher value per FLOP across every training step.</p>
  <h2>2 Method: Orthogonalized Momentum</h2>
  <p>We apply five Newton-Schulz iterations to orthogonalize the 2D weight gradient update while keeping 1D norms and embeddings in AdamW, cutting training FLOPs by 2.3x at matched validation BPB.</p>
  <h2>3 Scaling Law Experiments</h2>
  <p>Across 100M to 7B models, Muon shifts the iso-FLOP Pareto frontier downward by 0.04 BPB and improves sample efficiency by 38%.</p>
  <h2>References</h2>
  <p>Should not be extracted as technical methodology.</p>
</body>
</html>
"""


def _mock_transport() -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "export.arxiv.org/api/query" in url:
            return httpx.Response(200, text=_SAMPLE_ARXIV_ATOM)
        if "huggingface.co/api/daily_papers" in url:
            return httpx.Response(200, json=_SAMPLE_HF_DAILY)
        if "ar5iv.labs.arxiv.org/html/" in url:
            return httpx.Response(200, text=_SAMPLE_AR5IV_HTML)
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(_handler)


def _seed_confirmed_archive(db: DatabaseManager) -> tuple[ArchiveRepository, str, str]:
    archive = ArchiveRepository(db)
    archive.upsert_dataset_snapshot(
        DatasetSnapshotCreate(
            snapshot_id="snap-v1",
            name="TinyStories-200M",
            tokenizer_id="bpe-32k",
            tokenizer_hash=compute_sha256_hex("tok"),
            total_tokens=200_000_000,
            mixture_spec={"stories": 1.0},
        )
    )
    fp_hash = compute_sha256_hex("test-fp-lit")
    archive.upsert_env_fingerprint(
        EnvFingerprintCreate(
            fingerprint_hash=fp_hash,
            hardware_sku="NVIDIA_RTX_PRO_6000",
            gpu_count=1,
            interconnect="pcie",
            container_digest=compute_sha256_hex("container"),
            accelerator_family=AcceleratorFamily.NVIDIA_GPU,
            framework_backend=FrameworkBackend.PYTORCH_CUDA,
            framework_version="2.6.0",
            driver_or_runtime_version="570.0",
            dataset_snapshot_id="snap-v1",
            tokenizer_hash=compute_sha256_hex("tok"),
            eval_harness_sha=compute_sha256_hex("harness"),
            dataloader_seed=42,
        )
    )
    exp, _ = archive.create_experiment(
        ExperimentCreate(
            title="RingConvNeXt1D + Loop-MoE Frontier Backbone",
            hypothesis="Fused RingConvNeXt1D with Loop-MoE improves BPB per FLOP.",
            axis=ExperimentAxis.ARCHITECTURE,
            minimal_diff_summary="Add RingConvNeXt1D + Loop-MoE",
            diff_categories=["architecture", "moe"],
            base_git_sha="a" * 40,
            config_json={"backbone": "ring_convnext", "moe": True},
        )
    )
    archive.record_verdict(
        exp.experiment_id,
        verdict=Verdict.CONFIRMED,
        diagnosis="Beat frontier by 1.32x M_FLOP.",
    )
    run = archive.create_run(
        RunCreate(
            run_id="frontier-c5-confirmed",
            experiment_id=exp.experiment_id,
            tier=RunTier.T2_SWEEP,
            fingerprint_hash=fp_hash,
            dataset_snapshot_id="snap-v1",
            hardware_sku="NVIDIA_RTX_PRO_6000",
            runner_adapter="bare_metal",
            n_total_params=75_000_000,
            n_active_params=28_000_000,
            target_tokens=200_000_000,
            optimizer_spec={"name": "adamw"},
            numeric_precision_spec={"compute": "bf16"},
        )
    )
    archive.update_run(
        run.run_id,
        RunSummaryUpdate(
            status=RunStatus.COMPLETED,
            direct_flops=2.1e16,
            all_in_flops=2.1e16,
            wallclock_gpu_hours=0.12,
            final_uncheatable_bpb=0.95,
            m_flop=1.32,
            m_wallclock=1.98,
            is_pareto_frontier=True,
        ),
    )
    return archive, exp.experiment_id, fp_hash


def test_query_builder_signals_mechanisms_and_ar5iv_parser() -> None:
    q = build_arxiv_search_query(query="muon fp8", focus="compute_multipliers")
    assert "muon" in q and "compute-optimal" in q and "cat:cs.LG" in q

    raw_q = build_arxiv_search_query(query="ti:Muon AND cat:cs.LG")
    assert raw_q == "(ti:Muon AND cat:cs.LG)"

    mechs = extract_mechanism_tags(
        "Muon + Gated DeltaNet in NVFP4",
        "Newton-Schulz orthogonalized momentum with Triton fused kernels.",
    )
    assert "muon" in mechs
    assert "deltanet" in mechs
    assert "fp4_nvfp4" in mechs
    assert "triton_kernel" in mechs

    signals, score, claims = extract_compute_multiplier_signals(
        "2.3x Compute Multiplier via Muon",
        "Achieves 2.3x fewer FLOPs and 40% faster convergence on scaling laws.",
    )
    assert score > 0.7
    assert any(s.category == "flop_efficiency" for s in signals)
    assert any("2.3x fewer FLOPs" in c for c in claims)

    sections = parse_ar5iv_html_sections(_SAMPLE_AR5IV_HTML)
    titles = [s.section_title for s in sections]
    assert any("Method" in t for t in titles)
    assert any("Scaling Law" in t for t in titles)
    assert not any("References" in t for t in titles)


def test_recommender_synthesis_export_mcp_and_api_e2e(tmp_path: Path) -> None:
    cfg = ReishiConfig()
    db = DatabaseManager.from_config(cfg, role=DatabaseRole.ORCHESTRATOR, base_dir=tmp_path)
    db.create_schema()
    archive, confirmed_exp_id, fp_hash = _seed_confirmed_archive(db)
    artifact_store = LocalArtifactStore(tmp_path / "artifacts")
    lit_store = LiteratureKnowledgeStore(
        cfg,
        base_dir=tmp_path,
        artifact_store=artifact_store,
        sync_to_artifact_store=True,
    )

    try:
        with ExternalLiteratureIngester(transport=_mock_transport()) as ingester:
            recommender = LiteratureRecommender(
                cfg,
                db,
                archive,
                literature_store=lit_store,
                ingester=ingester,
                base_dir=tmp_path,
            )

            # 1. Search arXiv + merge HF Daily Papers upvotes + persist to store & artifact mirror
            search_res = recommender.search_and_ingest_arxiv(
                query="muon linear attention",
                focus="compute_multipliers",
                include_hf_daily=True,
                max_results=10,
                persist=True,
            )
            assert search_res.fetched_count == 2
            assert search_res.stored_new_count == 2
            muon_paper = next(p for p in search_res.papers if p.arxiv_id == "2502.11111")
            assert muon_paper.hf_upvotes == 142
            assert muon_paper.compute_multiplier_score >= 0.7
            assert "muon" in muon_paper.mechanism_tags
            assert artifact_store.get_bytes("literature/papers.jsonl")

            # 2. Fetch ar5iv Method & Scaling sections on demand
            detailed = recommender.fetch_paper_details("2502.11111", fetch_sections=True, persist=True)
            assert len(detailed.extracted_sections) >= 2
            assert any("Newton-Schulz" in s.content for s in detailed.extracted_sections)

            # 3. Archive-grounded single-paper compute-multiplier recommendation
            rec_batch = recommender.recommend_papers(
                goal="reduce total pretraining FLOPs on Blackwell",
                focus="compute_multipliers",
                top_k=5,
                persist=True,
            )
            assert len(rec_batch.recommendations) == 2
            assert rec_batch.recommendations[0].compute_multiplier_score > 0.6

            # 4. Cross-paper synthesis (Muon x DeltaNet-FP8 -> detects fp8+muon interaction risk!)
            combo_batch = recommender.synthesize_cross_paper_recommendations(
                paper_ids=["arxiv:2502.11111", "arxiv:2502.22222"],
                goal="stack optimizer and low-precision linear attention multipliers",
                combine_with_archive=True,
                max_combos=4,
                enqueue_to_inbox=False,
                persist=True,
            )
            assert len(combo_batch.recommendations) == 2
            cross_rec = next(r for r in combo_batch.recommendations if r.kind == "cross_paper_combo")
            archive_rec = next(r for r in combo_batch.recommendations if r.kind == "paper_x_archive")
            assert set(cross_rec.source_paper_ids) == {"arxiv:2502.11111", "arxiv:2502.22222"}
            assert any("FP32" in risk for risk in cross_rec.interaction_risks)
            assert archive_rec.source_experiment_ids == [confirmed_exp_id]

            # 5. Queue winning cross-paper combo to Idea Inbox & link to a confirmed experiment;
            #    dismiss another rec so dataset export produces grounded DPO preference pairs!
            queued = recommender.queue_recommendation_to_inbox(cross_rec.recommendation_id)
            assert queued.status == "queued" and queued.linked_idea_id is not None
            lit_store.update_recommendation(
                queued.recommendation_id,
                linked_experiment_id=confirmed_exp_id,
            )
            dismissed = recommender.dismiss_recommendation(rec_batch.recommendations[-1].recommendation_id)
            assert dismissed.status == "dismissed"

            # 6. Verify RSI dataset export contains papers.jsonl, paper_recommendations.jsonl & DPO pairs
            exporter = RsiDatasetExporter(
                cfg,
                db=db,
                base_dir=tmp_path,
                literature_store=lit_store,
            )
            try:
                payload = exporter.build_dataset(DatasetExportOptions(include_raw=False))
                assert payload.summary.academic_papers_count == 2
                assert payload.summary.paper_recommendations_count >= 3
                assert any(r.record_type == "academic_paper" for r in payload.signals)
                assert any(
                    r.record_type == "paper_recommendation" and r.signal_polarity == "positive"
                    for r in payload.signals
                )
                assert any(
                    p.pair_kind == "paper_recommendation_outcome"
                    for p in payload.preference_pairs
                )
                zip_bytes, _, _, _ = exporter.serialize_export("zip", DatasetExportOptions(include_raw=False))
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    assert "papers.jsonl" in zf.namelist()
                    assert "paper_recommendations.jsonl" in zf.namelist()
                    paper_lines = [
                        json.loads(line) for line in zf.read("papers.jsonl").decode().splitlines() if line
                    ]
                    assert any(r["record_type"] == "academic_paper" for r in paper_lines)
            finally:
                exporter.close()

            # 7. Verify MCP tools work cleanly (including idempotency)
            with ReishiMcpService(cfg, base_dir=tmp_path) as svc:
                mcp_search = svc.search_arxiv_papers(
                    query="muon",
                    focus="compute_multipliers",
                    _ingester=ingester,
                )
                assert mcp_search["fetched_count"] == 2
                assert "compute_multipliers" in mcp_search["available_focus_presets"]

                mcp_detail = svc.fetch_arxiv_paper_details("2502.11111", _ingester=ingester)
                assert mcp_detail["arxiv_id"] == "2502.11111"

                mcp_rec = svc.recommend_from_literature(goal="fewer flops", _ingester=ingester)
                assert len(mcp_rec["recommendations"]) >= 2

                mcp_syn_1 = svc.synthesize_paper_combo(
                    idempotency_key="syn-k1",
                    paper_ids=["2502.11111", "2502.22222"],
                    enqueue_to_inbox=True,
                    _ingester=ingester,
                )
                mcp_syn_2 = svc.synthesize_paper_combo(
                    idempotency_key="syn-k1",
                    paper_ids=["2502.11111", "2502.22222"],
                    enqueue_to_inbox=True,
                    _ingester=ingester,
                )
                assert mcp_syn_1 == mcp_syn_2
                assert len(mcp_syn_1["recommendations"]) >= 1

            # 8. Verify FastAPI /api/literature/* endpoints end-to-end
            app = create_app(
                cfg,
                base_dir=tmp_path,
                literature_recommender=recommender,
            )
            with TestClient(app) as client:
                r_presets = client.get("/api/literature/presets")
                assert r_presets.status_code == 200
                assert any(p["preset_id"] == "compute_multipliers" for p in r_presets.json()["presets"])

                r_search = client.post(
                    "/api/literature/search",
                    json={"query": "muon", "focus": "compute_multipliers", "include_hf_daily": True},
                )
                assert r_search.status_code == 200
                assert r_search.json()["fetched_count"] == 2

                r_list = client.get("/api/literature/papers")
                assert r_list.status_code == 200
                assert r_list.json()["count"] == 2

                r_sec = client.post("/api/literature/papers/arxiv:2502.11111/fetch-sections")
                assert r_sec.status_code == 200
                assert len(r_sec.json()["extracted_sections"]) >= 2

                r_syn = client.post(
                    "/api/literature/synthesize",
                    json={"paper_ids": ["arxiv:2502.11111", "arxiv:2502.22222"]},
                )
                assert r_syn.status_code == 200
                syn_recs = r_syn.json()["recommendations"]
                assert len(syn_recs) >= 1

                r_queue = client.post(
                    f"/api/literature/recommendations/{syn_recs[0]['recommendation_id']}/queue",
                    json={},
                )
                assert r_queue.status_code == 200
                assert r_queue.json()["status"] == "queued"

                r_exp_sum = client.get("/api/export/summary")
                assert r_exp_sum.status_code == 200
                assert r_exp_sum.json()["academic_papers_count"] == 2
                assert r_exp_sum.json()["paper_recommendations_count"] >= 3
    finally:
        db.dispose()
        assert fp_hash
