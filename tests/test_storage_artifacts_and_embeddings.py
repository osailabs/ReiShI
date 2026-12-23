"""Tests for atomic artifact/checkpoint store, retention GC, and semantic embeddings."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from reishi.common.config import ArtifactStoreConfig, ProfileConfig, ReishiConfig, load_config
from reishi.common.enums import StorageMode
from reishi.storage.artifacts import (
    MANIFEST_SUFFIX,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    InvalidArtifactKeyError,
    LocalArtifactStore,
    ProtectedArtifactError,
    RetentionPolicy,
    create_artifact_store,
)
from reishi.storage.embeddings import (
    LocalSemanticEmbedder,
    OpenAICompatEmbedder,
    compute_prior_art_similarity,
    config_overlap_similarity,
    cosine_similarity,
    jaccard_similarity,
    rank_top_k,
)


def _rewrite_created_at(store: LocalArtifactStore, key: str, ts: datetime) -> None:
    artifact_path = store.root / key
    manifest_path = artifact_path.with_name(f"{artifact_path.name}{MANIFEST_SUFFIX}")
    record = store._load_manifest(artifact_path)
    assert record is not None
    updated = record.model_copy(update={"created_at": ts})
    manifest_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# LocalArtifactStore tests
# ---------------------------------------------------------------------------


def test_put_bytes_persists_manifest_across_instances(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    payload = b"checkpoint-weights-v1"
    expected_sha = hashlib.sha256(payload).hexdigest()

    rec = store.put_bytes(
        "runs/r1/step_100.bin",
        payload,
        retention_policy=RetentionPolicy.MILESTONE,
        run_id="r1",
        step=100,
        kind="checkpoint",
        metadata={"bpb": 0.412},
    )
    assert rec.key == "runs/r1/step_100.bin"
    assert rec.sha256 == expected_sha
    assert rec.size_bytes == len(payload)
    assert rec.retention_policy == RetentionPolicy.MILESTONE
    assert rec.metadata == {"bpb": 0.412}

    # No lingering .tmp files
    assert not list((tmp_path / "artifacts").rglob("*.tmp"))

    # Reload via a brand-new store instance
    reloaded = LocalArtifactStore(tmp_path / "artifacts")
    listed = reloaded.list_artifacts(run_id="r1", retention_policy=RetentionPolicy.MILESTONE)
    assert len(listed) == 1
    assert listed[0].sha256 == expected_sha
    assert reloaded.verify("runs/r1/step_100.bin") is True
    assert reloaded.verify("runs/r1/step_100.bin", expected_sha256=expected_sha) is True
    assert reloaded.verify("runs/r1/step_100.bin", expected_sha256="0" * 64) is False
    assert reloaded.get_bytes("runs/r1/step_100.bin") == payload


def test_put_file_streams_and_reads_to_path_with_verification(tmp_path: Path) -> None:
    src = tmp_path / "large_ckpt.bin"
    # > 2 MiB to exercise multi-chunk 1 MiB streaming loop
    chunk = (b"0123456789abcdef" * 1024)
    src_data = chunk * 160  # 2.5 MiB
    src.write_bytes(src_data)
    expected_sha = hashlib.sha256(src_data).hexdigest()

    store = LocalArtifactStore(tmp_path / "artifacts")
    rec = store.put_file(
        "runs/r2/ckpt_200.bin",
        src,
        run_id="r2",
        step=200,
        kind="checkpoint",
    )
    assert rec.size_bytes == len(src_data)
    assert rec.sha256 == expected_sha
    assert store.verify("runs/r2/ckpt_200.bin") is True

    dest = tmp_path / "restored" / "ckpt_200.bin"
    returned = store.read_to_path("runs/r2/ckpt_200.bin", dest, verify_sha256=expected_sha)
    assert returned == dest.resolve()
    assert dest.read_bytes() == src_data


def test_tamper_detection_raises_integrity_error(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    store.put_bytes("runs/r1/weights.bin", b"legit-bytes", run_id="r1", kind="checkpoint")

    # Tamper directly on disk
    (store.root / "runs/r1/weights.bin").write_bytes(b"corrupt-byt")

    assert store.verify("runs/r1/weights.bin") is False
    with pytest.raises(ArtifactIntegrityError):
        store.get_bytes("runs/r1/weights.bin")

    dest = tmp_path / "out.bin"
    with pytest.raises(ArtifactIntegrityError):
        store.read_to_path("runs/r1/weights.bin", dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        "../escape.bin",
        "runs/../../escape.bin",
        "/abs/path.bin",
        "\\win\\abs.bin",
        "C:\\windows\\system32\\x.bin",
        "runs/a//b.bin",
        "runs/./b.bin",
        "runs/dir/",
        f"runs/file.bin{MANIFEST_SUFFIX}",
    ],
)
def test_path_traversal_and_invalid_keys_rejected(tmp_path: Path, bad_key: str) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    with pytest.raises(InvalidArtifactKeyError):
        store.put_bytes(bad_key, b"nope")


def test_missing_artifact_and_set_retention_policy(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ArtifactNotFoundError):
        store.get_bytes("does/not/exist.bin")
    assert store.verify("does/not/exist.bin") is False

    rec = store.put_bytes(
        "runs/win/ckpt.bin",
        b"winner",
        retention_policy=RetentionPolicy.EPHEMERAL,
        run_id="win",
        step=500,
        kind="checkpoint",
    )
    assert rec.retention_policy == RetentionPolicy.EPHEMERAL

    promoted = store.set_retention_policy("runs/win/ckpt.bin", RetentionPolicy.FRONTIER_PERMANENT)
    assert promoted.retention_policy == RetentionPolicy.FRONTIER_PERMANENT

    with pytest.raises(ProtectedArtifactError):
        store.delete("runs/win/ckpt.bin")
    assert store.verify("runs/win/ckpt.bin") is True

    # Explicit override deletes permanent artifact
    assert store.delete("runs/win/ckpt.bin", allow_permanent=True) is True
    assert store.verify("runs/win/ckpt.bin") is False


def test_prune_ephemeral_checkpoints_keeps_latest_k(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    base = datetime(2026, 12, 23, 8, 0, tzinfo=UTC)

    for step in (100, 200, 300, 400):
        key = f"runs/r1/step_{step}.bin"
        store.put_bytes(key, b"x" * 100, run_id="r1", step=step, kind="checkpoint")
        _rewrite_created_at(store, key, base + timedelta(minutes=step))

    store.put_bytes(
        "runs/r1/milestone_50.bin",
        b"m" * 50,
        retention_policy=RetentionPolicy.MILESTONE,
        run_id="r1",
        step=50,
        kind="checkpoint",
    )
    store.put_bytes(
        "runs/r1/frontier_10.bin",
        b"f" * 50,
        retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
        run_id="r1",
        step=10,
        kind="checkpoint",
    )
    # Non-checkpoint ephemeral artifact should not be touched
    store.put_bytes("runs/r1/logs.txt", b"log", run_id="r1", kind="log")

    report = store.prune_ephemeral_checkpoints("r1", keep_latest=2)
    assert set(report.deleted_keys) == {"runs/r1/step_100.bin", "runs/r1/step_200.bin"}
    assert report.reclaimed_bytes == 200
    assert {
        "runs/r1/step_300.bin",
        "runs/r1/step_400.bin",
        "runs/r1/milestone_50.bin",
        "runs/r1/frontier_10.bin",
        "runs/r1/logs.txt",
    }.issubset(set(report.preserved_keys))
    assert report.free_disk_gb_after is not None and report.free_disk_gb_after >= 0.0
    assert store.verify("runs/r1/step_100.bin") is False
    assert store.verify("runs/r1/step_300.bin") is True
    assert store.verify("runs/r1/milestone_50.bin") is True
    assert store.verify("runs/r1/frontier_10.bin") is True


def test_gc_refuted_run_checkpoints_respects_age_and_retention(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    store.put_bytes("runs/bad/old_eph.bin", b"a" * 64, run_id="bad", kind="checkpoint")
    _rewrite_created_at(store, "runs/bad/old_eph.bin", now - timedelta(hours=30))

    store.put_bytes("runs/bad/new_eph.bin", b"b" * 64, run_id="bad", kind="checkpoint")
    _rewrite_created_at(store, "runs/bad/new_eph.bin", now - timedelta(hours=6))

    store.put_bytes(
        "runs/bad/old_milestone.bin",
        b"c" * 64,
        retention_policy=RetentionPolicy.MILESTONE,
        run_id="bad",
        kind="checkpoint",
    )
    _rewrite_created_at(store, "runs/bad/old_milestone.bin", now - timedelta(hours=72))

    store.put_bytes(
        "runs/bad/old_perm.bin",
        b"d" * 64,
        retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
        run_id="bad",
        kind="checkpoint",
    )
    _rewrite_created_at(store, "runs/bad/old_perm.bin", now - timedelta(hours=72))

    store.put_bytes("runs/good/old_eph.bin", b"e" * 64, run_id="good", kind="checkpoint")
    _rewrite_created_at(store, "runs/good/old_eph.bin", now - timedelta(hours=72))

    report = store.gc_refuted_run_checkpoints({"bad"}, older_than_hours=24.0, now=now)
    assert report.deleted_keys == ["runs/bad/old_eph.bin"]
    assert report.reclaimed_bytes == 64
    assert set(report.preserved_keys) == {
        "runs/bad/new_eph.bin",
        "runs/bad/old_milestone.bin",
        "runs/bad/old_perm.bin",
    }
    assert store.verify("runs/good/old_eph.bin") is True


def test_enforce_disk_headroom_deletes_oldest_ephemeral_only(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    big_chunk = b"z" * (1024 * 1024)  # 1 MiB
    store.put_bytes("runs/a/oldest.bin", big_chunk, run_id="a", kind="checkpoint")
    _rewrite_created_at(store, "runs/a/oldest.bin", now - timedelta(hours=10))

    store.put_bytes("runs/b/middle.bin", big_chunk, run_id="b", kind="checkpoint")
    _rewrite_created_at(store, "runs/b/middle.bin", now - timedelta(hours=5))

    store.put_bytes(
        "runs/c/perm.bin",
        big_chunk,
        retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
        run_id="c",
        kind="checkpoint",
    )
    _rewrite_created_at(store, "runs/c/perm.bin", now - timedelta(hours=20))

    store.put_bytes(
        "runs/d/mile.bin",
        big_chunk,
        retention_policy=RetentionPolicy.MILESTONE,
        run_id="d",
        kind="checkpoint",
    )
    _rewrite_created_at(store, "runs/d/mile.bin", now - timedelta(hours=15))

    # Deficit of 0.5 MiB should delete only the oldest ephemeral artifact (1 MiB)
    one_mib_gb = (1024 * 1024) / (1024**3)
    report = store.enforce_disk_headroom(
        min_free_disk_gb=100.0, current_free_disk_gb=100.0 - 0.5 * one_mib_gb
    )
    assert report.deleted_keys == ["runs/a/oldest.bin"]
    assert report.reclaimed_bytes == len(big_chunk)
    assert set(report.preserved_keys) == {
        "runs/b/middle.bin",
        "runs/c/perm.bin",
        "runs/d/mile.bin",
    }
    assert report.free_disk_gb_after is not None and report.free_disk_gb_after >= 100.0


def test_overwrite_permanent_artifact_blocked_by_default(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    original = b"frontier-weights-v1"
    store.put_bytes(
        "runs/frontier/best.bin",
        original,
        retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
        run_id="frontier",
        step=1000,
        kind="checkpoint",
    )

    with pytest.raises(ProtectedArtifactError):
        store.put_bytes("runs/frontier/best.bin", b"clobber", retention_policy=RetentionPolicy.EPHEMERAL)
    assert store.get_bytes("runs/frontier/best.bin") == original

    replacement_src = tmp_path / "replacement.bin"
    replacement_src.write_bytes(b"clobber-file")
    with pytest.raises(ProtectedArtifactError):
        store.put_file("runs/frontier/best.bin", replacement_src, retention_policy=RetentionPolicy.EPHEMERAL)
    assert store.get_bytes("runs/frontier/best.bin") == original

    # Explicit override succeeds via both put_bytes and put_file
    updated = store.put_bytes(
        "runs/frontier/best.bin",
        b"frontier-weights-v2",
        retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
        run_id="frontier",
        step=2000,
        kind="checkpoint",
        overwrite_permanent=True,
    )
    assert store.get_bytes("runs/frontier/best.bin") == b"frontier-weights-v2"
    assert updated.step == 2000

    store.put_file(
        "runs/frontier/best.bin",
        replacement_src,
        retention_policy=RetentionPolicy.FRONTIER_PERMANENT,
        run_id="frontier",
        step=3000,
        kind="checkpoint",
        overwrite_permanent=True,
    )
    assert store.get_bytes("runs/frontier/best.bin") == b"clobber-file"


def test_create_artifact_store_respects_profile_mode(tmp_path: Path) -> None:
    # Real example config sets mode = "local" alongside a populated remote_uri
    example_cfg_path = Path(__file__).resolve().parent.parent / "config" / "reishi.example.toml"
    example_cfg = load_config(example_cfg_path)
    assert example_cfg.profile.mode == StorageMode.LOCAL
    assert example_cfg.artifact_store.remote_uri.startswith("s3://")

    local_store = create_artifact_store(example_cfg, base_dir=tmp_path)
    assert isinstance(local_store, LocalArtifactStore)
    assert local_store.root == (tmp_path / example_cfg.artifact_store.local_root).resolve()

    # Remote mode requires a valid s3://<bucket>/... remote_uri
    remote_empty_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        artifact_store=ArtifactStoreConfig(remote_uri=""),
    )
    with pytest.raises((InvalidArtifactKeyError, ValueError)):
        create_artifact_store(remote_empty_cfg, base_dir=tmp_path)

    remote_bad_scheme_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        artifact_store=ArtifactStoreConfig(remote_uri="gcs://bucket/prefix"),
    )
    with pytest.raises((InvalidArtifactKeyError, ValueError)):
        create_artifact_store(remote_bad_scheme_cfg, base_dir=tmp_path)

    remote_no_bucket_cfg = ReishiConfig(
        profile=ProfileConfig(mode=StorageMode.REMOTE),
        artifact_store=ArtifactStoreConfig(remote_uri="s3:///prefix"),
    )
    with pytest.raises((InvalidArtifactKeyError, ValueError)):
        create_artifact_store(remote_no_bucket_cfg, base_dir=tmp_path)


# ---------------------------------------------------------------------------
# LocalSemanticEmbedder & similarity helper tests
# ---------------------------------------------------------------------------


def test_local_semantic_embedder_determinism_norm_and_dim() -> None:
    embedder = LocalSemanticEmbedder(dim=1536)
    text = "QK-norm with Muon optimizer and cosine-free WSD schedule"
    v1 = embedder.embed(text)
    v2 = embedder.embed(text)

    assert len(v1) == 1536
    assert v1 == v2
    norm = math.sqrt(sum(x * x for x in v1))
    assert math.isclose(norm, 1.0, rel_tol=1e-9, abs_tol=1e-9)

    batch = embedder.embed_batch([text, ""])
    assert batch[0] == v1
    assert len(batch[1]) == 1536 and all(x == 0.0 for x in batch[1])


def test_local_semantic_embedder_ranks_incidents_and_hypotheses() -> None:
    embedder = LocalSemanticEmbedder(dim=1536)

    # Realistic engineering incident query
    inc_query = embedder.embed("high CPU usage and low tok/s during data loading with triton")
    inc_match = embedder.embed(
        "CPU pegged at 98%, dataloader tok/s dropped with Triton cache contention"
    )
    inc_unrelated = embedder.embed("Muon optimizer learning rate warmup on 16k context")

    sim_match = cosine_similarity(inc_query, inc_match)
    sim_unrelated = cosine_similarity(inc_query, inc_unrelated)
    assert sim_match > sim_unrelated + 0.15

    # Sub-token matching across snake_case and slash forms
    sub_a = embedder.embed("tok_s_drop_pct caused by triton_kernel quantization")
    sub_b = embedder.embed("tok/s regression in triton quantize kernel")
    sub_c = embedder.embed("periodic eval checkpoint retention garbage collector")
    assert cosine_similarity(sub_a, sub_b) > cosine_similarity(sub_a, sub_c) + 0.15

    # Realistic ML research hypothesis ranking
    hyp_query = embedder.embed("QK-norm with Muon optimizer and cosine-free WSD cooldown")
    hyp_close = embedder.embed("Muon optimizer without QK-norm caused attention logit spikes in WSD")
    hyp_far = embedder.embed("NVMe page-cache contention in parquet telemetry flush daemon")
    assert cosine_similarity(hyp_query, hyp_close) > cosine_similarity(hyp_query, hyp_far) + 0.15


def test_similarity_helpers_and_edge_cases() -> None:
    # Cosine similarity edge cases
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([], [])
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])

    # Jaccard similarity
    assert jaccard_similarity([], []) == 0.0
    assert jaccard_similarity(["opt.Muon", "arch.qk_norm"], ["opt.muon", "data.code"]) == pytest.approx(
        1.0 / 3.0
    )

    # Config overlap similarity (nested dicts, exact key+value)
    assert config_overlap_similarity({}, {}) == 0.0
    cfg_a = {"opt": {"name": "muon", "lr": 0.001}, "qk_norm": True}
    cfg_b = {"opt": {"name": "muon", "lr": 0.002}, "qk_norm": True}
    assert config_overlap_similarity(cfg_a, cfg_b) == pytest.approx(2.0 / 3.0)

    # Hybrid prior-art similarity
    embedder = LocalSemanticEmbedder(dim=1536)
    v_q = embedder.embed("Muon optimizer with QK-norm")
    v_c = embedder.embed("Muon optimizer without QK-norm")
    score_full = compute_prior_art_similarity(
        v_q,
        v_c,
        query_tags=["opt.muon", "arch.qk_norm"],
        candidate_tags=["opt.muon"],
        query_config={"opt": {"name": "muon", "lr": 1e-3}},
        candidate_config={"opt": {"name": "muon", "lr": 1e-3}},
    )
    assert score_full.tag_jaccard == pytest.approx(0.5)
    assert score_full.config_overlap == pytest.approx(1.0)
    expected = 0.60 * score_full.semantic + 0.25 * 0.5 + 0.15 * 1.0
    assert score_full.combined == pytest.approx(expected)

    # Without tags/config, renormalizes to semantic weight
    score_sem_only = compute_prior_art_similarity(v_q, v_c)
    assert score_sem_only.combined == pytest.approx(score_sem_only.semantic)

    # rank_top_k
    ranked = rank_top_k(
        [1.0, 0.0],
        [
            ("c_low", [0.2, 0.98]),
            ("c_best", [1.0, 0.0]),
            ("c_neg", [-1.0, 0.0]),
            ("c_mid", [0.7, 0.7]),
        ],
        top_k=2,
        min_score=0.1,
    )
    assert [cid for cid, _ in ranked] == ["c_best", "c_mid"]
    assert rank_top_k([1.0, 0.0], [("a", [1.0, 0.0])], top_k=0) == []
    assert rank_top_k([1.0, 0.0], [], top_k=5) == []


def test_openai_compat_embedder_parsing_normalization_and_errors() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, object], float]] = []

    def fake_transport(
        url: str, headers: dict[str, str], payload: bytes, timeout_sec: float
    ) -> tuple[int, bytes]:
        captured.append((url, headers, json.loads(payload.decode("utf-8")), timeout_sec))
        # Intentionally return items out of order to verify sorting by index
        body = {
            "data": [
                {"index": 1, "embedding": [0.0, 3.0, 4.0, 0.0]},
                {"index": 0, "embedding": [3.0, 4.0, 0.0, 0.0]},
            ]
        }
        return 200, json.dumps(body).encode("utf-8")

    embedder = OpenAICompatEmbedder(
        "http://127.0.0.1:8000/v1/",
        "text-embedding-3-small",
        dim=4,
        api_key="test-key",
        timeout_sec=12.5,
        transport=fake_transport,
    )
    vecs = embedder.embed_batch(["first", "second"])
    assert len(vecs) == 2
    assert vecs[0] == pytest.approx([0.6, 0.8, 0.0, 0.0])
    assert vecs[1] == pytest.approx([0.0, 0.6, 0.8, 0.0])
    assert len(captured) == 1
    url, headers, req_body, timeout = captured[0]
    assert url == "http://127.0.0.1:8000/v1/embeddings"
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["Content-Type"] == "application/json"
    assert req_body == {"model": "text-embedding-3-small", "input": ["first", "second"]}
    assert timeout == 12.5

    # Empty batch skips transport call
    assert embedder.embed_batch([]) == []
    assert len(captured) == 1

    # Single embed() helper & no Authorization header when api_key is None
    def single_transport(
        url: str, headers: dict[str, str], payload: bytes, timeout_sec: float
    ) -> tuple[int, bytes]:
        assert "Authorization" not in headers
        return 200, json.dumps({"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0, 0.0]}]}).encode()

    single = OpenAICompatEmbedder(
        "http://localhost:11434/v1", "nomic-embed", dim=4, transport=single_transport
    )
    assert single.embed("empty") == [0.0, 0.0, 0.0, 0.0]

    # Dimension mismatch
    def bad_dim_transport(
        url: str, headers: dict[str, str], payload: bytes, timeout_sec: float
    ) -> tuple[int, bytes]:
        return 200, json.dumps({"data": [{"index": 0, "embedding": [1.0, 2.0]}]}).encode()

    bad_dim = OpenAICompatEmbedder("http://localhost/v1", "m", dim=4, transport=bad_dim_transport)
    with pytest.raises(ValueError, match="dimension mismatch"):
        bad_dim.embed("hello")

    # Count mismatch
    def bad_count_transport(
        url: str, headers: dict[str, str], payload: bytes, timeout_sec: float
    ) -> tuple[int, bytes]:
        return 200, json.dumps({"data": []}).encode()

    bad_count = OpenAICompatEmbedder(
        "http://localhost/v1", "m", dim=4, transport=bad_count_transport
    )
    with pytest.raises(ValueError, match="Expected 1 embeddings"):
        bad_count.embed("hello")

    # HTTP error
    def error_transport(
        url: str, headers: dict[str, str], payload: bytes, timeout_sec: float
    ) -> tuple[int, bytes]:
        return 503, b"service unavailable"

    errored = OpenAICompatEmbedder("http://localhost/v1", "m", dim=4, transport=error_transport)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        errored.embed("hello")
