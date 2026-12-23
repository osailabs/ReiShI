"""CPU-only unit tests for Wave 4 external service connectors."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import yaml

from reishi.common.config import HuggingFaceConfig, ModelProvidersConfig, ReishiConfig
from reishi.common.enums import ExperimentAxis, ProviderKind
from reishi.connectors import (
    ExternalLiteratureIngester,
    GitHubConnector,
    GitHubConnectorError,
    GitHubReleaseRecord,
    HFArtifactPublisher,
    HFModelCardMetadata,
    HuggingFaceConnectorError,
    LiteratureFeedError,
    ModelProviderRouter,
    infer_axis_tags,
    parse_arxiv_atom_xml,
    render_model_card,
    resolve_pretrain_dataset_specs,
)

# ---------------------------------------------------------------------------
# 1. GitHub Automation Connector
# ---------------------------------------------------------------------------


def test_github_connector_branch_pr_checks_releases_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_999")
    seen_requests: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path, dict(request.headers)))
        assert request.headers.get("Accept") == "application/vnd.github+json"
        assert request.headers.get("X-GitHub-Api-Version") == "2022-11-28"
        assert request.headers.get("Authorization") == "Bearer ghp_test_token_999"

        if request.method == "GET" and request.url.path == "/repos/osailabs/model1-recipe/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "abc123def456"}})

        if request.method == "POST" and request.url.path == "/repos/osailabs/model1-recipe/git/refs":
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"ref": "refs/heads/grad/exp-042", "sha": "abc123def456"}
            return httpx.Response(201, json={"ref": body["ref"], "object": {"sha": body["sha"]}})

        if request.method == "POST" and request.url.path == "/repos/osailabs/model1-recipe/pulls":
            body = json.loads(request.content.decode("utf-8"))
            assert body["head"] == "grad/exp-042"
            assert body["base"] == "main"
            assert body["draft"] is False
            assert "EXP-042" in body["body"]
            assert "Skeptic approved" in body["body"]
            return httpx.Response(
                201,
                json={
                    "number": 77,
                    "title": body["title"],
                    "html_url": "https://github.com/osailabs/model1-recipe/pull/77",
                    "state": "open",
                },
            )

        if request.method == "GET" and request.url.path == "/repos/osailabs/model1-recipe/commits/sha-pass/check-runs":
            return httpx.Response(
                200,
                json={
                    "check_runs": [
                        {"name": "ruff", "status": "completed", "conclusion": "success"},
                        {"name": "mypy", "status": "completed", "conclusion": "neutral"},
                        {"name": "pytest", "status": "completed", "conclusion": "skipped"},
                    ]
                },
            )

        if request.method == "GET" and request.url.path == "/repos/osailabs/model1-recipe/commits/sha-fail/check-runs":
            return httpx.Response(
                200,
                json={
                    "check_runs": [
                        {"name": "ruff", "status": "completed", "conclusion": "success"},
                        {"name": "layering", "status": "completed", "conclusion": "failure"},
                        {"name": "gpu-smoke", "status": "in_progress", "conclusion": None},
                        {"name": "bench", "status": "completed", "conclusion": "timed_out"},
                    ]
                },
            )

        if request.method == "GET" and request.url.path == "/repos/triton-lang/triton/releases":
            assert request.url.params.get("per_page") == "5"
            return httpx.Response(
                200,
                json=[
                    {
                        "tag_name": "v3.2.0",
                        "name": "Triton 3.2.0",
                        "html_url": "https://github.com/triton-lang/triton/releases/tag/v3.2.0",
                        "body": "Faster FP8 kernels and TMA warp specialization.",
                        "published_at": "2026-12-20T12:00:00Z",
                    }
                ],
            )

        if request.method == "GET" and request.url.path == "/repos/osailabs/model1-recipe/commits":
            assert request.url.params.get("sha") == "main"
            assert request.url.params.get("per_page") == "2"
            return httpx.Response(
                200,
                json=[
                    {
                        "sha": "deadbeef1234",
                        "html_url": "https://github.com/osailabs/model1-recipe/commit/deadbeef1234",
                        "commit": {
                            "message": "Promote Muon schedule",
                            "author": {
                                "name": "ReiShI Bot",
                                "date": "2026-12-21T08:30:00Z",
                            },
                        },
                    }
                ],
            )

        return httpx.Response(404, text=f"unexpected route {request.method} {request.url.path}")

    cfg = ReishiConfig()
    with GitHubConnector.from_config(cfg, transport=httpx.MockTransport(handler)) as gh:
        ref = gh.get_branch_sha("main")
        assert ref.repo == "osailabs/model1-recipe"
        assert ref.branch == "main"
        assert ref.sha == "abc123def456"

        created = gh.create_branch("grad/exp-042", ref.sha)
        assert created.branch == "grad/exp-042"
        assert created.sha == "abc123def456"

        body = gh.format_graduation_pr_body(
            experiment_short_code="EXP-042",
            run_id="run_42",
            axis="kernels",
            m_flop=1.18,
            m_wallclock=1.24,
            bpb=0.712345,
            summary="Fused Triton RMSNorm + RoPE kernel.",
            skeptic_summary="Skeptic approved after parity check.",
        )
        assert "0.712345" in body
        assert "1.1800" in body
        assert "1.2400" in body

        pr = gh.open_graduation_pr(
            title="Promote EXP-042 fused kernel",
            head_branch="grad/exp-042",
            body=body,
        )
        assert pr.number == 77
        assert pr.state == "open"
        assert pr.head_branch == "grad/exp-042"
        assert pr.base_branch == "main"

        pass_checks = gh.get_commit_checks("sha-pass")
        assert pass_checks.total_checks == 3
        assert pass_checks.passed == 3
        assert pass_checks.failed == 0
        assert pass_checks.pending == 0
        assert pass_checks.all_passed is True
        assert pass_checks.failed_names == []

        fail_checks = gh.get_commit_checks("sha-fail")
        assert fail_checks.total_checks == 4
        assert fail_checks.passed == 1
        assert fail_checks.failed == 2
        assert fail_checks.pending == 1
        assert fail_checks.all_passed is False
        assert fail_checks.failed_names == ["layering", "bench"]

        releases = gh.list_releases("triton-lang/triton", limit=5)
        assert len(releases) == 1
        assert releases[0].tag_name == "v3.2.0"
        assert releases[0].published_at == datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)

        commits = gh.list_commits("osailabs/model1-recipe", branch="main", limit=2)
        assert len(commits) == 1
        assert commits[0].sha == "deadbeef1234"
        assert commits[0].author == "ReiShI Bot"
        assert commits[0].committed_at == datetime(2026, 12, 21, 8, 30, 0, tzinfo=UTC)

    assert len(seen_requests) == 7


def test_github_connector_errors_and_validation() -> None:
    def err_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="rate limit exceeded")

    with (
        GitHubConnector(transport=httpx.MockTransport(err_handler)) as gh,
        pytest.raises(GitHubConnectorError, match="HTTP 403"),
    ):
        gh.get_branch_sha("main")

    def empty_checks_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"check_runs": []})

    with GitHubConnector(transport=httpx.MockTransport(empty_checks_handler)) as gh:
        summary = gh.get_commit_checks("sha-empty")
        assert summary.total_checks == 0
        assert summary.all_passed is False

    with pytest.raises(ValueError, match="owner/name"):
        GitHubConnector(default_repo="invalid-repo-name")


# ---------------------------------------------------------------------------
# 2. External Literature Feed & Distiller
# ---------------------------------------------------------------------------

_SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/2612.01234v1</id>
    <updated>2026-12-21T00:00:00Z</updated>
    <published>2026-12-20T18:00:00Z</published>
    <title>
      Muon-FP8: Stabilizing Fused Triton
      Kernels for Pretraining
    </title>
    <summary>
      We combine the Muon optimizer with FP8 mixed precision and custom
      Triton FlashAttention kernels to prevent loss spikes at scale.
    </summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Grace Hopper</name></author>
    <link href="http://arxiv.org/pdf/2612.01234v1" rel="related" type="application/pdf"/>
    <link href="http://arxiv.org/abs/2612.01234v1" rel="alternate" type="text/html"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.05678v1</id>
    <published>2026-12-19T10:00:00Z</published>
    <title>Releasing AcmeOpen-7B: An Open-Weight Base Model with GRPO RLVR</title>
    <summary>
      We release open weights for AcmeOpen-7B trained on a curated deduplicated
      corpus and refined with verifiable reward RLVR post-training using GQA attention.
    </summary>
    <author><name>Acme Research</name></author>
    <link href="http://arxiv.org/abs/2612.05678v1" rel="alternate" type="text/html"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/empty</id>
    <title>   </title>
    <summary>Ignored entry without title.</summary>
  </entry>
</feed>
"""


def test_parse_arxiv_atom_xml_and_axis_inference() -> None:
    items = parse_arxiv_atom_xml(_SAMPLE_ARXIV_ATOM)
    assert len(items) == 2

    first = items[0]
    assert first.source_kind == "arxiv"
    assert first.raw_id == "2612.01234v1"
    assert first.external_url == "http://arxiv.org/abs/2612.01234v1"
    assert first.title == "Muon-FP8: Stabilizing Fused Triton Kernels for Pretraining"
    assert first.authors == ["Ada Lovelace", "Grace Hopper"]
    assert first.published_at == datetime(2026, 12, 20, 18, 0, 0, tzinfo=UTC)
    assert "kernels" in first.axis_tags
    assert "precision_stability" in first.axis_tags
    assert "optimizer_schedule" in first.axis_tags
    assert "attention" in first.axis_tags

    second = items[1]
    assert "posttrain_rlvr" in second.axis_tags
    assert "corpus" in second.axis_tags
    assert "attention" in second.axis_tags

    assert infer_axis_tags("Model Soup and SVD Spectral Merging", "EMA checkpoint average") == [
        "weight_space"
    ]
    assert parse_arxiv_atom_xml("   ") == []
    with pytest.raises(ValueError, match="Invalid arXiv Atom XML"):
        parse_arxiv_atom_xml("<feed><unclosed></feed>")


def test_literature_ingester_fetch_releases_and_deterministic_distill() -> None:
    def arxiv_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "export.arxiv.org"
        assert request.url.path == "/api/query"
        assert request.url.params.get("max_results") == "2"
        return httpx.Response(200, text=_SAMPLE_ARXIV_ATOM)

    releases = [
        GitHubReleaseRecord(
            repo="triton-lang/triton",
            tag_name="v3.2.0",
            name="Triton 3.2.0",
            html_url="https://github.com/triton-lang/triton/releases/tag/v3.2.0",
            body="New fused FP8 matmul kernel for Hopper GPUs.",
            published_at=datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC),
        ),
        GitHubReleaseRecord(
            repo="osailabs/open-llm",
            tag_name="v1.0.0",
            name="OpenLM 3B Release",
            html_url="https://github.com/osailabs/open-llm/releases/tag/v1.0.0",
            body="Open-weight base model release with Apache-2.0 license.",
            published_at=datetime(2026, 12, 21, 9, 0, 0, tzinfo=UTC),
        ),
    ]

    with ExternalLiteratureIngester(transport=httpx.MockTransport(arxiv_handler)) as ingester:
        arxiv_items = ingester.fetch_arxiv_feed("cat:cs.LG", max_results=2)
        rel_items = ingester.items_from_github_releases(releases)
        assert rel_items[0].source_kind == "kernel_release"
        assert rel_items[0].raw_id == "triton-lang/triton@v3.2.0"
        assert "kernels" in rel_items[0].axis_tags
        assert rel_items[1].source_kind == "github_repo"

        batch = ingester.distill_items([*arxiv_items, *rel_items], use_llm=False)

    assert len(batch.items) == 4
    assert len(batch.distilled_hypotheses) == 4
    assert batch.distilled_hypotheses[0].axis in {
        ExperimentAxis.KERNELS,
        ExperimentAxis.PRECISION_STABILITY,
        ExperimentAxis.OPTIMIZER_SCHEDULE,
    }
    assert all(0.0 <= h.relevance_score <= 1.0 for h in batch.distilled_hypotheses)

    candidate_names = {c.display_name for c in batch.external_model_candidates}
    assert any("7B" in name for name in candidate_names)
    assert any("3B" in name for name in candidate_names)

    def fail_arxiv(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    with (
        ExternalLiteratureIngester(transport=httpx.MockTransport(fail_arxiv)) as ingester,
        pytest.raises(LiteratureFeedError, match="HTTP 502"),
    ):
        ingester.fetch_arxiv_feed("cat:cs.LG")


def test_literature_ingester_mocked_llm_and_fallback() -> None:
    calls = 0

    def llm_handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            content = json.dumps(
                {
                    "distilled_hypotheses": [
                        {
                            "title": "Test Muon-FP8 kernel",
                            "hypothesis": "Fused Muon-FP8 step cuts memory bandwidth by 2x.",
                            "axis": "kernels",
                            "diff_categories": ["kernels", "precision_stability"],
                            "relevance_score": 0.91,
                            "source_url": "http://arxiv.org/abs/2612.01234v1",
                            "source_title": "Muon-FP8: Stabilizing Fused Triton Kernels for Pretraining",
                        }
                    ],
                    "external_model_candidates": [
                        {
                            "model_id": "acme/acmeopen-7b",
                            "display_name": "AcmeOpen 7B",
                            "organization": "Acme",
                            "source_url": "http://arxiv.org/abs/2612.05678v1",
                            "notes": "Strong open-weight RLVR baseline.",
                        }
                    ],
                }
            )
            return httpx.Response(
                200,
                json={
                    "model": "mock-distiller",
                    "choices": [{"message": {"role": "assistant", "content": f"```json\n{content}\n```"}}],
                },
            )
        # Second call returns malformed JSON to exercise deterministic fallback.
        return httpx.Response(
            200,
            json={
                "model": "mock-distiller",
                "choices": [{"message": {"role": "assistant", "content": "not valid json"}}],
            },
        )

    cfg = ReishiConfig(
        model_providers=ModelProvidersConfig.model_validate(
            {
                "distill_llm": {
                    "kind": ProviderKind.LOCAL_OPENAI_COMPAT.value,
                    "base_url": "http://127.0.0.1:9000/v1",
                    "default_model": "mock-distiller",
                    "billing_mode": "local_free",
                },
                "role_routing": {"literature_distiller": ["distill_llm"]},
            }
        )
    )
    items = parse_arxiv_atom_xml(_SAMPLE_ARXIV_ATOM)
    with (
        ModelProviderRouter.from_config(
            cfg, transports={"distill_llm": httpx.MockTransport(llm_handler)}
        ) as router,
        ExternalLiteratureIngester(router=router) as ingester,
    ):
        llm_batch = ingester.distill_items(items, use_llm=True)
        assert len(llm_batch.distilled_hypotheses) == 1
        assert llm_batch.distilled_hypotheses[0].title == "Test Muon-FP8 kernel"
        assert llm_batch.distilled_hypotheses[0].relevance_score == pytest.approx(0.91)
        assert llm_batch.external_model_candidates[0].model_id == "acme/acmeopen-7b"

        fallback_batch = ingester.distill_items(items, use_llm=True)
        assert len(fallback_batch.distilled_hypotheses) == 2
        assert fallback_batch.distilled_hypotheses[0].title.startswith("Explore:")


# ---------------------------------------------------------------------------
# 3. Bidirectional Hugging Face Dataset Streaming & Artifact Publisher
# ---------------------------------------------------------------------------


def test_resolve_pretrain_dataset_specs_and_model_card() -> None:
    cfg = ReishiConfig(
        huggingface=HuggingFaceConfig(
            org="OSAILABS",
            pretrain_dataset_repos=["OSAILABS/model1-pretrain-web", "OSAILABS/model1-primer-v1"],
            quality_classifier_repo="OSAILABS/model1-quality-classifier-v1",
        )
    )
    specs = resolve_pretrain_dataset_specs(cfg)
    assert len(specs) == 3
    assert specs[0].role == "pretrain_dataset"
    assert specs[0].streaming_url == "https://huggingface.co/datasets/OSAILABS/model1-pretrain-web/resolve/main"
    assert specs[1].repo_id == "OSAILABS/model1-primer-v1"
    assert specs[2].role == "quality_classifier"
    assert specs[2].streaming_url == "https://huggingface.co/OSAILABS/model1-quality-classifier-v1/resolve/main"

    meta = HFModelCardMetadata(
        model_name="Model1 Frontier v3",
        repo_id="OSAILABS/model1-frontier-v3",
        base_git_sha="deadbeef999",
        run_id="run_900",
        experiment_short_code="EXP-900",
        eval_suite_id="uncheatable_v1",
        bpb=0.684321,
        m_flop=1.31,
        m_wallclock=1.22,
        dataset_snapshot_id="snap_2026_12",
        env_fingerprint_hash="sha256:env123",
        tags=["pretraining", "muon", "pretraining"],
    )
    card = render_model_card(meta)
    assert card.startswith("---\n")
    _, frontmatter_raw, body = card.split("---", 2)
    fm = yaml.safe_load(frontmatter_raw)
    assert fm["license"] == "apache-2.0"
    assert fm["library_name"] == "reishi"
    assert fm["tags"] == ["pretraining", "muon"]
    assert "0.684321" in body
    assert "1.3100" in body
    assert "1.2200" in body
    assert "snap_2026_12" in body
    assert "sha256:env123" in body


def test_hf_publisher_plan_dry_run_missing_token_and_live_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights_file = tmp_path / "model.safetensors"
    weights_bytes = b"fake-safetensors-payload-0123456789"
    weights_file.write_bytes(weights_bytes)
    expected_weights_sha = hashlib.sha256(weights_bytes).hexdigest()

    meta = HFModelCardMetadata(
        model_name="Model1 Candidate",
        repo_id="OSAILABS/model1-candidate",
        base_git_sha="abc123",
        run_id="run_7",
        experiment_short_code="EXP-007",
        eval_suite_id="pretrain-eval-v1",
        bpb=0.75,
        m_flop=1.09,
    )

    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        assert request.headers.get("Authorization") == "Bearer hf_write_secret"
        if request.url.path == "/api/repos/create":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload == {
                "type": "model",
                "name": "model1-candidate",
                "organization": "OSAILABS",
                "private": True,
            }
            return httpx.Response(201, json={"url": "https://huggingface.co/OSAILABS/model1-candidate"})
        if request.url.path == "/api/models/OSAILABS/model1-candidate/commit/main":
            payload = json.loads(request.content.decode("utf-8"))
            ops = {op["value"]["path"]: op["value"] for op in payload["operations"]}
            assert set(ops.keys()) == {"README.md", "model.safetensors"}
            decoded_weights = base64.b64decode(ops["model.safetensors"]["content"])
            assert decoded_weights == weights_bytes
            return httpx.Response(
                200,
                json={"commitUrl": "https://huggingface.co/OSAILABS/model1-candidate/commit/c0ffee"},
            )
        return httpx.Response(404)

    # Dry-run succeeds without token and makes zero HTTP requests.
    with HFArtifactPublisher(token=None, transport=httpx.MockTransport(handler)) as pub:
        plan = pub.build_publish_plan(
            "OSAILABS/model1-candidate",
            [weights_file],
            card_meta=meta,
            repo_type="model",
            private=True,
        )
        assert plan.total_bytes == len(weights_bytes) + len(plan.model_card_markdown.encode("utf-8"))

        dry_receipt = pub.publish(plan, dry_run=True)
        assert dry_receipt.dry_run is True
        assert dry_receipt.created_repo is False
        assert dry_receipt.commit_url is None
        assert dry_receipt.uploaded_files == ["README.md", "model.safetensors"]
        assert dry_receipt.sha256_by_file["model.safetensors"] == expected_weights_sha
        assert called_urls == []

        with pytest.raises(ValueError, match="token"):
            pub.publish(plan, dry_run=False)

    # Live publish with token via from_config creates repo and commits artifacts.
    monkeypatch.setenv("HF_TOKEN", "hf_write_secret")
    cfg = ReishiConfig()
    with HFArtifactPublisher.from_config(cfg, transport=httpx.MockTransport(handler)) as pub:
        live_receipt = pub.publish(plan, dry_run=False)
        assert live_receipt.dry_run is False
        assert live_receipt.created_repo is True
        assert live_receipt.commit_url == "https://huggingface.co/OSAILABS/model1-candidate/commit/c0ffee"
        assert live_receipt.sha256_by_file["model.safetensors"] == expected_weights_sha
        assert len(called_urls) == 2

    # 409 repo-already-exists is tolerated and marks created_repo=False.
    def conflict_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/repos/create":
            return httpx.Response(409, text="already exists")
        if request.url.path == "/api/models/OSAILABS/model1-candidate/commit/main":
            return httpx.Response(200, json={"commit_url": "https://huggingface.co/OSAILABS/model1-candidate/commit/deadbeef"})
        return httpx.Response(500)

    with HFArtifactPublisher(
        token="hf_write_secret", transport=httpx.MockTransport(conflict_handler)
    ) as pub:
        receipt_existing = pub.publish(plan, dry_run=False)
        assert receipt_existing.created_repo is False
        assert receipt_existing.commit_url == "https://huggingface.co/OSAILABS/model1-candidate/commit/deadbeef"

    # Server error during commit raises HuggingFaceConnectorError.
    def error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/repos/create":
            return httpx.Response(201, json={})
        return httpx.Response(500, text="upload failed")

    with (
        HFArtifactPublisher(token="hf_write_secret", transport=httpx.MockTransport(error_handler)) as pub,
        pytest.raises(HuggingFaceConnectorError, match="HTTP 500"),
    ):
        pub.publish(plan, dry_run=False)

    # Tampering with local file after building plan fails integrity check.
    weights_file.write_bytes(b"tampered")
    with (
        HFArtifactPublisher(token=None) as pub,
        pytest.raises(ValueError, match="SHA-256 mismatch"),
    ):
        pub.publish(plan, dry_run=True)
