"""Unit tests for Layer 2 connectors (`reishi.connectors`)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from reishi.common.config import ModelProvidersConfig, ReishiConfig
from reishi.common.enums import ConnectorKind, ExperimentAxis, ProviderKind
from reishi.connectors import (
    AcpAgyCliProvider,
    ChatMessage,
    HuggingFaceConnector,
    HuggingFaceConnectorError,
    LeaseAuthError,
    ModelCompletionRequest,
    ModelProviderRouter,
    OpenAICompatProvider,
    ProviderError,
    ProviderRateLimitError,
    WorkerLeaseManager,
    WorkerScope,
    classify_hf_asset,
    scan_recipe_repo,
)

# ---------------------------------------------------------------------------
# 1. model1-recipe warm-start scanner
# ---------------------------------------------------------------------------


def _write_file(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def test_scan_recipe_repo_realistic_tree(tmp_path: Path) -> None:
    repo = tmp_path / "model1-recipe"
    repo.mkdir()

    # Initialize a real git repo so HEAD SHA parsing is exercised end-to-end.
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@osailabs.local"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "ReiShI Test"],
        check=True,
        capture_output=True,
    )

    _write_file(
        repo / "experiments" / "arch_v2" / "README.md",
        (
            "# Arch V2\n\n![diagram](architecture.png)\n\n"
            "Next-gen hybrid trunk using pretrained weights, attention, data mixture, and Muon optimizer.\n"
        ),
    )
    _write_file(repo / "experiments" / "arch_v2" / "architecture.png", b"\x89PNG\r\n\x1a\n")
    _write_file(repo / "experiments" / "arch_v2" / "config.yaml", "depth: 24\nwidth: 1024\n")
    _write_file(repo / "experiments" / "arch_v2" / "RFC-0002.md", "# RFC 0002\n")

    _write_file(
        repo / "experiments" / "seed_v0_cpt" / "README.md",
        "# Seed V0 CPT\n\nContinual pretraining with analytical grokking radar.\n",
    )
    _write_file(
        repo / "experiments" / "seed_v0_cpt" / "GROKKING_RADAR_SPEC.md",
        "# Grokking Radar Spec\n",
    )
    _write_file(repo / "experiments" / "seed_v0_cpt" / "cpt.toml", "steps = 1000\n")

    _write_file(repo / "experiments" / "primer_v2" / "README.md", "# Primer V2\n\nCurriculum mix.\n")
    _write_file(repo / "experiments" / "primer_v2" / "mix.yml", "web: 0.5\ncode: 0.5\n")

    _write_file(repo / "experiments" / "muon_opt" / "opt.json", '{"lr": 0.01}\n')
    _write_file(repo / "experiments" / "attn_mla" / "README.md", "# MLA Attention\n")
    _write_file(repo / "experiments" / "triton_flash" / "README.md", "# Flash Kernel\n")

    # Kernels (one with reference oracle, one without).
    _write_file(repo / "packages" / "kernels" / "src" / "model1" / "kernels" / "triton" / "__init__.py", "")
    _write_file(repo / "packages" / "kernels" / "src" / "model1" / "kernels" / "triton" / "muon.py", "# muon\n")
    _write_file(repo / "packages" / "kernels" / "src" / "model1" / "kernels" / "reference" / "muon.py", "# ref\n")
    _write_file(repo / "packages" / "kernels" / "src" / "model1" / "kernels" / "cuda" / "custom_op.py", "# cuda\n")

    # Recipes.
    _write_file(repo / "recipes" / "model1_nano_p150a.toml", "batch_size = 8\n")
    _write_file(repo / "recipes" / "data" / "pretrain.yaml", "sources: [web, code]\n")

    # Eval baselines (single object + wrapped list + malformed JSON).
    _write_file(
        repo / "evals" / "pretrain-eval" / "results" / "baselines" / "llama.json",
        json.dumps(
            {
                "model_id": "meta-llama/llama-3-8b",
                "display_name": "Llama 3 8B",
                "organization": "Meta",
                "eval_suite_id": "pretrain-eval-v1",
                "bpb": 0.742,
                "estimated_pretraining_flops": 7.2e23,
                "tokens_provenance": "published",
            }
        ),
    )
    _write_file(
        repo / "evals" / "pretrain-eval" / "results" / "baselines" / "batch.json",
        json.dumps(
            {
                "baselines": [
                    {
                        "model_id": "qwen/qwen2-1.5b",
                        "bpb": 0.89,
                        "estimated_pretraining_flops": 6.3e22,
                    }
                ]
            }
        ),
    )
    _write_file(
        repo / "evals" / "pretrain-eval" / "results" / "baselines" / "malformed.json",
        "{not valid json",
    )

    # Eval runs (wrapped metrics list + invalid entry).
    _write_file(
        repo / "evals" / "pretrain-eval" / "results" / "runs" / "run_001.json",
        json.dumps(
            {
                "run_id": "run_001",
                "eval_suite_id": "pretrain-eval-v1",
                "direct_flops": 1.5e20,
                "metrics": [
                    {
                        "domain": "code",
                        "metric_name": "bpb",
                        "value": 0.81,
                        "nll_sum": 1234.5,
                        "byte_count": 2200,
                        "token_count": 600,
                    },
                    {
                        "domain": "web",
                        "metric_name": "bpb",
                        "value": 0.95,
                    },
                ],
            }
        ),
    )
    _write_file(
        repo / "evals" / "pretrain-eval" / "results" / "runs" / "bad.json",
        json.dumps({"run_id": "bad_run"}),
    )

    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "seed fixture"],
        check=True,
        capture_output=True,
    )
    expected_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    report = scan_recipe_repo(repo)
    assert report.git_sha == expected_sha
    assert len(report.experiments) == 6

    by_handle = {exp.handle: exp for exp in report.experiments}
    arch = by_handle["arch_v2"]
    assert arch.title == "Arch V2"
    assert "hybrid trunk" in arch.summary
    assert arch.axis == ExperimentAxis.ARCHITECTURE
    assert arch.architecture_diagram_uri == "experiments/arch_v2/architecture.png"
    assert arch.config_files == ["experiments/arch_v2/config.yaml"]
    assert arch.rfc_files == ["experiments/arch_v2/RFC-0002.md"]
    assert arch.source_origin == "recipe_backfill"

    cpt = by_handle["seed_v0_cpt"]
    assert cpt.axis == ExperimentAxis.WEIGHT_SPACE
    assert cpt.rfc_files == ["experiments/seed_v0_cpt/GROKKING_RADAR_SPEC.md"]
    assert cpt.architecture_diagram_uri is None

    assert by_handle["primer_v2"].axis == ExperimentAxis.CORPUS
    assert by_handle["muon_opt"].axis == ExperimentAxis.OPTIMIZER_SCHEDULE
    assert by_handle["attn_mla"].axis == ExperimentAxis.ATTENTION
    assert by_handle["triton_flash"].axis == ExperimentAxis.KERNELS

    assert len(report.kernels) == 2
    by_kernel = {k.name: k for k in report.kernels}
    assert by_kernel["muon"].backend == "triton"
    assert by_kernel["muon"].has_reference_oracle is True
    assert by_kernel["custom_op"].backend == "cuda"
    assert by_kernel["custom_op"].has_reference_oracle is False

    assert report.recipes == [
        "recipes/data/pretrain.yaml",
        "recipes/model1_nano_p150a.toml",
    ]

    assert len(report.eval_baselines) == 2
    assert report.eval_baselines[0].model_id == "qwen/qwen2-1.5b"
    assert report.eval_baselines[0].tokens_provenance == "estimated"
    assert report.eval_baselines[1].model_id == "meta-llama/llama-3-8b"
    assert report.eval_baselines[1].tokens_provenance == "published"

    assert len(report.eval_runs) == 2
    assert report.eval_runs[0].domain == "code"
    assert report.eval_runs[0].nll_sum == pytest.approx(1234.5)
    assert report.eval_runs[0].byte_count == 2200
    assert report.eval_runs[0].direct_flops == pytest.approx(1.5e20)

    # Malformed baseline JSON and invalid run entry should produce warnings, not crashes.
    assert any("malformed.json" in w for w in report.warnings)
    assert any("bad.json" in w for w in report.warnings)


def test_scan_recipe_repo_config_hash_deterministic_across_line_endings(tmp_path: Path) -> None:
    repo_lf = tmp_path / "repo_lf"
    repo_crlf = tmp_path / "repo_crlf"
    _write_file(repo_lf / "experiments" / "exp1" / "cfg.yaml", b"a: 1\nb: 2\n")
    _write_file(repo_crlf / "experiments" / "exp1" / "cfg.yaml", b"a: 1\r\nb: 2\r\n")

    r1 = scan_recipe_repo(repo_lf)
    r2 = scan_recipe_repo(repo_crlf)
    assert r1.git_sha is None
    assert r1.experiments[0].config_hash == r2.experiments[0].config_hash


def test_scan_recipe_repo_empty_and_missing(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    report_empty = scan_recipe_repo(empty)
    assert report_empty.git_sha is None
    assert report_empty.experiments == []
    assert report_empty.kernels == []
    assert report_empty.recipes == []
    assert report_empty.eval_baselines == []
    assert report_empty.eval_runs == []
    assert len(report_empty.warnings) >= 5

    missing = tmp_path / "does_not_exist"
    report_missing = scan_recipe_repo(missing)
    assert report_missing.experiments == []
    assert any("does not exist" in w for w in report_missing.warnings)


# ---------------------------------------------------------------------------
# 2. Hugging Face Hub connector
# ---------------------------------------------------------------------------


def test_hf_connector_lists_and_classifies_osailabs_assets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_123")
    seen_auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth_headers.append(request.headers.get("Authorization"))
        assert request.url.params.get("author") == "OSAILABS"
        assert request.url.params.get("full") == "true"

        if request.url.path == "/api/models":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "OSAILABS/model1-quality-classifier-v1",
                        "sha": "aaa111",
                        "pipeline_tag": "text-classification",
                        "tags": ["quality", "classifier", "pretraining"],
                        "cardData": {"description": "Pretraining data quality scorer."},
                    },
                    {
                        "id": "OSAILABS/SIAN",
                        "sha": "bbb222",
                        "tags": ["vision", "jepa", "sigreg"],
                        "cardData": {"summary": "Vision JEPA encoder trained with SIGReg."},
                    },
                    {
                        "id": "OSAILABS/model1-rvq-tokenizer",
                        "sha": "ccc333",
                        "tags": ["tokenizer", "rvq"],
                    },
                    {
                        "id": "OSAILABS/model1-sft-instruct",
                        "sha": "ddd444",
                        "tags": ["instruct", "sft"],
                    },
                    {
                        "id": "OSAILABS/model1-base-1b",
                        "sha": "eee555",
                        "tags": ["text-generation"],
                    },
                ],
            )
        if request.url.path == "/api/datasets":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "OSAILABS/model1-pretrain-code",
                        "sha": "fff666",
                        "tags": ["code", "pretraining"],
                        "cardData": {"pretty_name": "Model1 Pretrain Code"},
                    },
                    {
                        "id": "OSAILABS/model1-primer-v1",
                        "sha": "ggg777",
                        "tags": ["curriculum", "primer"],
                    },
                    {
                        "id": "OSAILABS/model1-eval-suite",
                        "sha": "hhh888",
                        "tags": ["benchmark", "eval"],
                    },
                ],
            )
        return httpx.Response(404)

    cfg = ReishiConfig()
    with HuggingFaceConnector.from_config(cfg, transport=httpx.MockTransport(handler)) as conn:
        assets = conn.list_org_assets()

    assert seen_auth_headers == ["Bearer hf_test_secret_123", "Bearer hf_test_secret_123"]
    by_id = {a.hf_repo_id: a for a in assets}
    assert len(by_id) == 8

    assert by_id["OSAILABS/model1-quality-classifier-v1"].asset_kind == "quality_classifier"
    assert by_id["OSAILABS/model1-quality-classifier-v1"].hf_revision_sha == "aaa111"
    assert by_id["OSAILABS/model1-quality-classifier-v1"].card_summary == "Pretraining data quality scorer."

    assert by_id["OSAILABS/SIAN"].asset_kind == "vision_jepa"
    assert by_id["OSAILABS/SIAN"].modality == "vision"
    assert by_id["OSAILABS/SIAN"].hf_revision_sha == "bbb222"

    assert by_id["OSAILABS/model1-rvq-tokenizer"].asset_kind == "tokenizer"
    assert by_id["OSAILABS/model1-sft-instruct"].asset_kind == "posttrained_model"
    assert by_id["OSAILABS/model1-base-1b"].asset_kind == "base_model"

    assert by_id["OSAILABS/model1-pretrain-code"].asset_kind == "pretrain_dataset"
    assert by_id["OSAILABS/model1-pretrain-code"].modality == "code"
    assert by_id["OSAILABS/model1-primer-v1"].asset_kind == "primer_dataset"
    assert by_id["OSAILABS/model1-primer-v1"].modality == "text"
    assert by_id["OSAILABS/model1-eval-suite"].asset_kind == "eval_dataset"


def test_hf_connector_error_handling() -> None:
    def http_err(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    with (
        HuggingFaceConnector(transport=httpx.MockTransport(http_err)) as conn,
        pytest.raises(HuggingFaceConnectorError, match="HTTP 503"),
    ):
        conn.list_org_assets()

    def missing_sha(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"id": "OSAILABS/no-sha"}])

    with (
        HuggingFaceConnector(transport=httpx.MockTransport(missing_sha)) as conn,
        pytest.raises(HuggingFaceConnectorError, match="missing revision sha"),
    ):
        conn.list_org_assets()

    def bad_shape(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "not a list"})

    with (
        HuggingFaceConnector(transport=httpx.MockTransport(bad_shape)) as conn,
        pytest.raises(HuggingFaceConnectorError, match="unexpected payload"),
    ):
        conn.list_org_assets()


def test_classify_hf_asset_omni_and_tabular() -> None:
    assert classify_hf_asset("OSAILABS/omni-model", "model", ["multimodal"]) == (
        "base_model",
        "omni",
    )
    assert classify_hf_asset("OSAILABS/sales-data", "dataset", ["tabular"]) == (
        "pretrain_dataset",
        "tabular",
    )
    # "quality" without "classifier" must NOT be misclassified as quality_classifier.
    assert classify_hf_asset("OSAILABS/high-quality-base-v1", "model", ["text-generation"]) == (
        "base_model",
        "text",
    )


def test_hf_connector_link_pagination() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/api/models" and "cursor" not in request.url.params:
            return httpx.Response(
                200,
                json=[{"id": "OSAILABS/model1-a", "sha": "sha1", "tags": []}],
                headers={
                    "Link": '<https://huggingface.co/api/models?author=OSAILABS&full=true&cursor=page2>; rel="next"'
                },
            )
        if request.url.path == "/api/models" and request.url.params.get("cursor") == "page2":
            return httpx.Response(
                200,
                json=[{"id": "OSAILABS/high-quality-base-v1", "sha": "sha2", "tags": []}],
            )
        if request.url.path == "/api/datasets":
            return httpx.Response(
                200,
                json=[{"id": "OSAILABS/model1-primer-v1", "sha": "sha3", "tags": ["primer"]}],
            )
        return httpx.Response(404)

    with HuggingFaceConnector(transport=httpx.MockTransport(handler)) as conn:
        assets = conn.list_org_assets()

    assert [a.hf_repo_id for a in assets] == [
        "OSAILABS/model1-a",
        "OSAILABS/high-quality-base-v1",
        "OSAILABS/model1-primer-v1",
    ]
    assert assets[1].asset_kind == "base_model"
    assert len(seen_urls) == 3
    assert seen_urls[1] == "https://huggingface.co/api/models?author=OSAILABS&full=true&cursor=page2"


# ---------------------------------------------------------------------------
# 3. Model providers & failover router
# ---------------------------------------------------------------------------


def test_openai_compat_provider_complete_and_health() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer local-key"
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen-local"}]})
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen-local"
        assert body["max_tokens"] == 128
        return httpx.Response(
            200,
            json={
                "model": "qwen-local",
                "choices": [{"message": {"role": "assistant", "content": "ok-response"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            },
        )

    provider = OpenAICompatProvider(
        "local_vllm",
        "http://llm.local:8000/v1/",
        "qwen-local",
        api_key="local-key",
        transport=httpx.MockTransport(handler),
    )
    with provider:
        health = provider.health_check()
        assert health.status == "healthy"
        resp = provider.complete(
            ModelCompletionRequest(
                messages=[ChatMessage(role="user", content="ping")],
                max_tokens=128,
            )
        )
        assert resp.provider_id == "local_vllm"
        assert resp.content == "ok-response"
        assert resp.input_tokens == 12
        assert resp.output_tokens == 5


def test_openai_compat_provider_rate_limit_and_errors() -> None:
    def handler_429(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "42"}, text="quota exhausted")

    with OpenAICompatProvider(
        "primary",
        "http://llm.local:8000/v1",
        "m1",
        transport=httpx.MockTransport(handler_429),
    ) as provider:
        with pytest.raises(ProviderRateLimitError) as exc_info:
            provider.complete(ModelCompletionRequest(messages=[ChatMessage(role="user", content="hi")]))
        assert exc_info.value.provider_id == "primary"
        assert exc_info.value.retry_after_sec == pytest.approx(42.0)

        health = provider.health_check()
        assert health.status == "rate_limited"
        assert health.quota_window_reset_at is not None

    def handler_500(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal failure")

    with OpenAICompatProvider(
        "broken",
        "http://llm.local:8000/v1",
        "m1",
        transport=httpx.MockTransport(handler_500),
    ) as provider:
        with pytest.raises(ProviderError, match="HTTP 500"):
            provider.complete(ModelCompletionRequest(messages=[ChatMessage(role="user", content="hi")]))
        assert provider.health_check().status == "offline"


def test_acp_agy_cli_provider_cross_os(tmp_path: Path) -> None:
    ok_script = tmp_path / "echo_agent.py"
    _write_file(
        ok_script,
        "import sys\n"
        "data = sys.stdin.read() if len(sys.argv) < 2 else sys.argv[1]\n"
        "print('ECHO:' + data.strip())\n",
    )
    rl_script = tmp_path / "rl_agent.py"
    _write_file(
        rl_script,
        "import sys\n"
        "sys.stderr.write('Rate limit exceeded. Retry-After: 15\\n')\n"
        "sys.exit(1)\n",
    )
    fail_script = tmp_path / "fail_agent.py"
    _write_file(
        fail_script,
        "import sys\n"
        "sys.stderr.write('boom')\n"
        "sys.exit(2)\n",
    )

    stdin_provider = AcpAgyCliProvider(
        "acp_stdin",
        f"{sys.executable} {ok_script.as_posix()}",
        default_model="agy-sub",
    )
    assert stdin_provider.health_check().status == "healthy"
    resp = stdin_provider.complete(
        ModelCompletionRequest(messages=[ChatMessage(role="user", content="hello world")])
    )
    assert resp.content == "ECHO:hello world"
    assert resp.model == "agy-sub"

    argv_provider = AcpAgyCliProvider(
        "acp_argv",
        f"{sys.executable} {ok_script.as_posix()}",
        pass_via_stdin=False,
    )
    resp_argv = argv_provider.complete(
        ModelCompletionRequest(messages=[ChatMessage(role="user", content="via-arg")])
    )
    assert resp_argv.content == "ECHO:via-arg"

    rl_provider = AcpAgyCliProvider("acp_rl", f"{sys.executable} {rl_script.as_posix()}")
    with pytest.raises(ProviderRateLimitError) as rl_exc:
        rl_provider.complete(ModelCompletionRequest(messages=[ChatMessage(role="user", content="x")]))
    assert rl_exc.value.retry_after_sec == pytest.approx(15.0)

    fail_provider = AcpAgyCliProvider("acp_fail", f"{sys.executable} {fail_script.as_posix()}")
    with pytest.raises(ProviderError, match="boom"):
        fail_provider.complete(ModelCompletionRequest(messages=[ChatMessage(role="user", content="x")]))

    missing_provider = AcpAgyCliProvider("missing", "reishi-nonexistent-binary-xyz")
    assert missing_provider.health_check().status == "offline"


def test_model_provider_router_fallback_and_cooldown_recovery() -> None:
    current_time = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)
    primary_calls = 0
    secondary_calls = 0

    def primary_handler(_: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return httpx.Response(429, headers={"Retry-After": "30"}, text="busy")
        return httpx.Response(
            200,
            json={
                "model": "primary-model",
                "choices": [{"message": {"role": "assistant", "content": "from-primary"}}],
            },
        )

    def secondary_handler(_: httpx.Request) -> httpx.Response:
        nonlocal secondary_calls
        secondary_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "fallback-model",
                "choices": [{"message": {"role": "assistant", "content": "from-secondary"}}],
            },
        )

    cfg = ReishiConfig(
        model_providers=ModelProvidersConfig.model_validate(
            {
                "primary_api": {
                    "kind": ProviderKind.DIRECT_API.value,
                    "base_url": "https://primary.example/v1",
                    "default_model": "primary-model",
                    "billing_mode": "per_token_api",
                },
                "local_backup": {
                    "kind": ProviderKind.LOCAL_OPENAI_COMPAT.value,
                    "base_url": "http://127.0.0.1:8000/v1",
                    "default_model": "fallback-model",
                    "billing_mode": "local_free",
                },
                "role_routing": {
                    "architect": ["primary_api", "local_backup"],
                },
            }
        )
    )
    router = ModelProviderRouter.from_config(
        cfg,
        transports={
            "primary_api": httpx.MockTransport(primary_handler),
            "local_backup": httpx.MockTransport(secondary_handler),
        },
        clock=lambda: current_time,
    )
    req = ModelCompletionRequest(messages=[ChatMessage(role="user", content="design idea")])

    # 1. Primary returns 429 -> falls back seamlessly to local_backup.
    r1 = router.complete_for_role("architect", req)
    assert r1.provider_id == "local_backup"
    assert r1.content == "from-secondary"
    assert primary_calls == 1
    assert secondary_calls == 1

    statuses = {s.provider_id: s for s in router.provider_statuses()}
    assert statuses["primary_api"].status == "rate_limited"
    assert statuses["local_backup"].status == "healthy"

    # 2. Within cooldown (+10s), router skips primary completely without hitting it.
    current_time += timedelta(seconds=10)
    r2 = router.complete_for_role("architect", req)
    assert r2.provider_id == "local_backup"
    assert primary_calls == 1
    assert secondary_calls == 2

    # 3. After cooldown expires (+31s total), router recovers and uses primary again.
    current_time += timedelta(seconds=21)
    r3 = router.complete_for_role("architect", req)
    assert r3.provider_id == "primary_api"
    assert r3.content == "from-primary"
    assert primary_calls == 2

    statuses_after = {s.provider_id: s for s in router.provider_statuses()}
    assert statuses_after["primary_api"].status == "healthy"
    assert statuses_after["primary_api"].quota_window_reset_at is None

    with pytest.raises(ProviderError, match="No providers configured"):
        router.complete_for_role("unknown_role", req)


def test_model_provider_router_mark_rate_limited_non429_fallback_and_close() -> None:
    current_time = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)
    primary_calls = 0

    def primary_handler(_: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        return httpx.Response(503, text="temporarily down")

    def secondary_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "backup-model",
                "choices": [{"message": {"role": "assistant", "content": "from-backup"}}],
                # Booleans are subclasses of int in Python and must be ignored as token counts.
                "usage": {"prompt_tokens": True, "completion_tokens": False},
            },
        )

    cfg = ReishiConfig(
        model_providers=ModelProvidersConfig.model_validate(
            {
                "primary": {
                    "kind": ProviderKind.DIRECT_API.value,
                    "base_url": "https://primary.example/v1",
                    "default_model": "m1",
                    "billing_mode": "per_token_api",
                },
                "backup": {
                    "kind": ProviderKind.LOCAL_OPENAI_COMPAT.value,
                    "base_url": "http://127.0.0.1:8000/v1",
                    "default_model": "backup-model",
                    "billing_mode": "local_free",
                },
                "role_routing": {"skeptic": ["primary", "backup"]},
            }
        )
    )
    req = ModelCompletionRequest(messages=[ChatMessage(role="user", content="check")])

    with ModelProviderRouter.from_config(
        cfg,
        transports={
            "primary": httpx.MockTransport(primary_handler),
            "backup": httpx.MockTransport(secondary_handler),
        },
        clock=lambda: current_time,
    ) as router:
        # Non-429 ProviderError falls back to backup and strips bool usage counts.
        r1 = router.complete_for_role("skeptic", req)
        assert r1.provider_id == "backup"
        assert r1.input_tokens is None
        assert r1.output_tokens is None
        assert primary_calls == 1

        # Explicit mark_rate_limited skips primary during cooldown window.
        router.mark_rate_limited("primary", retry_after_sec=45.0, detail="manual cooldown")
        r2 = router.complete_for_role("skeptic", req)
        assert r2.provider_id == "backup"
        assert primary_calls == 1

        statuses = {s.provider_id: s for s in router.provider_statuses()}
        assert statuses["primary"].status == "rate_limited"
        assert statuses["primary"].detail == "manual cooldown"
        assert statuses["primary"].quota_window_reset_at == current_time + timedelta(seconds=45)

        primary_adapter = router._providers["primary"]
        backup_adapter = router._providers["backup"]
        assert isinstance(primary_adapter, OpenAICompatProvider)
        assert isinstance(backup_adapter, OpenAICompatProvider)
        assert primary_adapter._client.is_closed is False
        assert backup_adapter._client.is_closed is False

    assert primary_adapter._client.is_closed is True
    assert backup_adapter._client.is_closed is True


# ---------------------------------------------------------------------------
# 4. Ephemeral worker lease manager & Kaggle quota enforcement
# ---------------------------------------------------------------------------


def test_worker_lease_manager_roundtrip_and_security() -> None:
    now = datetime(2026, 12, 23, 10, 0, 0, tzinfo=UTC)
    mgr = WorkerLeaseManager("super-secret-signing-key", default_ttl_sec=3600, preempt_handoff_margin_sec=600)

    token, claims = mgr.issue_token(
        node_id="colab-t4-01",
        connector_kind=ConnectorKind.COLAB_PULL,
        scopes=[WorkerScope.POLL_JOB, WorkerScope.UPLOAD_TELEMETRY, WorkerScope.POLL_JOB],
        run_id="run_42",
        now=now,
    )
    assert claims.scopes == [WorkerScope.POLL_JOB, WorkerScope.UPLOAD_TELEMETRY]
    assert claims.expires_at == now + timedelta(seconds=3600)

    verified = mgr.verify_token(
        token,
        required_scope=WorkerScope.UPLOAD_TELEMETRY,
        required_run_id="run_42",
        now=now + timedelta(seconds=60),
    )
    assert verified == claims

    # Tampered signature rejected.
    payload_part, sig_part = token.split(".")
    bad_sig = ("0" if sig_part[0] != "0" else "1") + sig_part[1:]
    with pytest.raises(LeaseAuthError, match="signature"):
        mgr.verify_token(f"{payload_part}.{bad_sig}", now=now)

    # Wrong signing key rejected.
    other_mgr = WorkerLeaseManager("different-secret")
    with pytest.raises(LeaseAuthError, match="signature"):
        other_mgr.verify_token(token, now=now)

    # Malformed token rejected.
    with pytest.raises(LeaseAuthError, match="Malformed"):
        mgr.verify_token("not-a-valid-token", now=now)

    # Expired token rejected (exact boundary and past).
    with pytest.raises(LeaseAuthError, match="expired"):
        mgr.verify_token(token, now=claims.expires_at)

    # Missing scope rejected.
    with pytest.raises(LeaseAuthError, match="scope"):
        mgr.verify_token(token, required_scope=WorkerScope.UPLOAD_CHECKPOINT, now=now)

    # Mismatched run_id rejected.
    with pytest.raises(LeaseAuthError, match="run_id"):
        mgr.verify_token(token, required_run_id="run_99", now=now)


def test_worker_lease_manager_handoff_and_kaggle_quota() -> None:
    now = datetime(2026, 12, 23, 10, 0, 0, tzinfo=UTC)
    mgr = WorkerLeaseManager("secret", preempt_handoff_margin_sec=600)

    assert mgr.should_handoff_before_expiry(now + timedelta(seconds=601), now=now) is False
    assert mgr.should_handoff_before_expiry(now + timedelta(seconds=600), now=now) is True
    assert mgr.should_handoff_before_expiry(now + timedelta(seconds=120), now=now) is True
    assert mgr.should_handoff_before_expiry(now - timedelta(seconds=5), now=now) is True

    allowed, remaining = mgr.check_kaggle_quota(30.0, 22.5, 4.0)
    assert allowed is True
    assert remaining == pytest.approx(7.5)

    allowed_exact, remaining_exact = mgr.check_kaggle_quota(30.0, 25.0, 5.0)
    assert allowed_exact is True
    assert remaining_exact == pytest.approx(5.0)

    allowed_over, remaining_over = mgr.check_kaggle_quota(30.0, 28.0, 3.0)
    assert allowed_over is False
    assert remaining_over == pytest.approx(2.0)

    allowed_exhausted, remaining_exhausted = mgr.check_kaggle_quota(30.0, 31.0, 0.5)
    assert allowed_exhausted is False
    assert remaining_exhausted == pytest.approx(0.0)

    with pytest.raises(ValueError, match="non-negative"):
        mgr.check_kaggle_quota(30.0, -1.0, 1.0)
