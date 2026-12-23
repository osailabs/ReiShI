"""Tests for provenance hashing, error fingerprinting, atomic writes, and Three-Zone guard."""

from __future__ import annotations

from pathlib import Path

from reishi.common.enums import AcceleratorFamily, CodeZone, FrameworkBackend
from reishi.common.paths import atomic_write_text, classify_code_zone
from reishi.common.provenance import (
    EnvFingerprintInput,
    compute_config_hash,
    compute_env_fingerprint,
    compute_error_fingerprint,
)


def test_env_fingerprint_is_deterministic_and_sensitive() -> None:
    base = EnvFingerprintInput(
        hardware_sku="8xB200",
        accelerator_family=AcceleratorFamily.NVIDIA_GPU,
        framework_backend=FrameworkBackend.JAX_GPU,
        gpu_count=8,
        interconnect="NVLink5+IB-NDR",
        container_digest="sha256:abc",
        framework_version="jax-0.6+torch-2.7",
        driver_or_runtime_version="cuda-12.8",
        dataset_snapshot_id="ds_v1",
        tokenizer_hash="tok_123",
        eval_harness_sha="eval_sha_1",
        dataloader_seed=42,
    )
    h1 = compute_env_fingerprint(base)
    h2 = compute_env_fingerprint(base)
    assert h1 == h2 and len(h1) == 64

    drifted = base.model_copy(update={"driver_or_runtime_version": "cuda-12.9"})
    assert compute_env_fingerprint(drifted) != h1


def test_config_hash_ignores_key_order() -> None:
    assert compute_config_hash({"b": 2, "a": {"y": 1, "x": 0}}) == compute_config_hash(
        {"a": {"x": 0, "y": 1}, "b": 2}
    )


def test_error_fingerprint_groups_cross_os_same_bug() -> None:
    linux_trace = 'File "/home/user/repo/packages/data/sluice.py", line 42, in load\n  RuntimeError: lock at 0x7f9a1234'
    win_trace = 'File "C:\\Users\\cam\\repo\\packages\\data\\sluice.py", line 99, in load\n  RuntimeError: lock at 0x0000cafe'
    fp_linux = compute_error_fingerprint(
        "RuntimeError", "Triton cache lock at 0x7f9a1234 on 2026-12-23T10:00:00Z", linux_trace
    )
    fp_win = compute_error_fingerprint(
        "RuntimeError", "Triton cache lock at 0xdeadbeef on 2026-12-24T11:30:00Z", win_trace
    )
    assert fp_linux == fp_win


def test_atomic_write_text_replaces_cleanly(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.txt"
    atomic_write_text(target, "v1")
    assert target.read_text(encoding="utf-8") == "v1"
    atomic_write_text(target, "v2")
    assert target.read_text(encoding="utf-8") == "v2"
    # No leftover temp files
    assert list(target.parent.iterdir()) == [target]


def test_three_zone_classification_cross_os_paths() -> None:
    zone_c = ["evals/pretrain-eval/", "packages/common/src/reishi/common/flops.py", "schemas/"]
    zone_b = ["packages/mcp/prompts/", "packages/orchestrator/surrogates/"]

    z_a, hits_a = classify_code_zone(["experiments/arch_v3/attention.py"], zone_c, zone_b)
    assert z_a == CodeZone.ZONE_A and hits_a == []

    z_b, hits_b = classify_code_zone(
        ["experiments/arch_v3/model.py", "packages\\mcp\\prompts\\architect.md"], zone_c, zone_b
    )
    assert z_b == CodeZone.ZONE_B and hits_b == ["packages/mcp/prompts/architect.md"]

    # Zone C dominates Zone B & Zone A
    z_c, hits_c = classify_code_zone(
        ["packages/mcp/prompts/a.md", "evals\\pretrain-eval\\runner.py"], zone_c, zone_b
    )
    assert z_c == CodeZone.ZONE_C_BLOCKED and hits_c == ["evals/pretrain-eval/runner.py"]
