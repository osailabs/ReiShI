"""Unit and FastAPI integration tests for ReiShI HTTP response TTL cache middleware."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reishi.api import create_app
from reishi.api.cache import (
    CacheEntry,
    ResponseTtlCache,
    is_readonly_post,
    resolve_cache_ttl,
)
from reishi.common.config import ReishiConfig
from reishi.connectors.colab_cli import ColabAuthStatus, ColabCliManager


def _make_config(tmp_path: Path) -> ReishiConfig:
    return ReishiConfig.model_validate(
        {
            "profile": {"mode": "local", "lab_name": "cache-test-lab", "autonomous_mode": True},
            "metadata_db": {"local_url": f"sqlite:///{(tmp_path / 'archive.db').as_posix()}"},
            "analytics_db": {"local_parquet_root": (tmp_path / "parquet").as_posix()},
            "artifact_store": {"local_root": (tmp_path / "artifacts").as_posix()},
            "telemetry_sync": {"spool_dir": (tmp_path / "spool").as_posix()},
        }
    )


class _MutableClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class _StubColabManager(ColabCliManager):
    """Minimal Colab manager stub whose OAuth state can be toggled deterministically."""

    def __init__(self, cfg: ReishiConfig, *, base_dir: Path) -> None:
        super().__init__(cfg, base_dir=base_dir)
        self.oauth_state: str = "pending_consent"
        self.auth_calls: int = 0

    def get_auth_status(self, *, include_usage: bool = True) -> ColabAuthStatus:
        _ = include_usage
        self.auth_calls += 1
        if self.oauth_state == "pending_consent":
            return ColabAuthStatus(
                cli_installed=True,
                cli_path="/usr/bin/colab",
                cli_version="0.8.2",
                authenticated=False,
                oauth_flow_state="pending_consent",
                oauth_auth_url="https://accounts.google.com/o/oauth2/v2/auth?state=test",
                detail="Waiting for browser OAuth consent.",
            )
        return ColabAuthStatus(
            cli_installed=True,
            cli_path="/usr/bin/colab",
            cli_version="0.8.2",
            authenticated=True,
            email="researcher@lab.org",
            keychain_backed=True,
            oauth_flow_state="authenticated",
            detail="Authenticated.",
        )


def test_response_ttl_cache_expiry_and_stats() -> None:
    clock = _MutableClock(10.0)
    cache = ResponseTtlCache(max_entries=8, default_ttl_sec=5.0, clock=clock)

    assert cache.get("missing") is None
    assert cache.stats() == {"entries": 0, "hits": 0, "misses": 1, "invalidations": 0}

    cache.set("k1", body=b'{"ok":true}', media_type="application/json")
    clock.advance(2.5)
    hit = cache.get("k1")
    assert hit is not None
    entry, age = hit
    assert isinstance(entry, CacheEntry)
    assert entry.body == b'{"ok":true}'
    assert entry.media_type == "application/json"
    assert entry.status_code == 200
    assert entry.ttl_sec == 5.0
    assert age == pytest.approx(2.5)
    assert cache.stats() == {"entries": 1, "hits": 1, "misses": 1, "invalidations": 0}

    # Exact expiry removes the stale entry and counts as a miss.
    clock.advance(2.5)
    assert cache.get("k1") is None
    assert cache.stats() == {"entries": 0, "hits": 1, "misses": 2, "invalidations": 0}


def test_response_ttl_cache_lru_eviction_and_size_guard() -> None:
    clock = _MutableClock(1.0)
    cache = ResponseTtlCache(
        max_entries=2,
        default_ttl_sec=60.0,
        max_entry_bytes=16,
        clock=clock,
    )

    cache.set("a", body=b"1234", media_type="application/json")
    cache.set("b", body=b"5678", media_type="application/json")
    # Touch "a" so "b" becomes LRU.
    assert cache.get("a") is not None

    cache.set("c", body=b"9012", media_type="application/json")
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None

    # Oversized payload (> 16 bytes) must be skipped without evicting existing entries.
    cache.set("oversized", body=b"x" * 17, media_type="application/json")
    assert cache.get("oversized") is None
    assert cache.stats()["entries"] == 2

    # invalidate_all clears all entries and returns cleared count.
    cleared = cache.invalidate_all()
    assert cleared == 2
    assert cache.stats()["entries"] == 0
    assert cache.stats()["invalidations"] == 1
    assert cache.get("a") is None
    assert cache.get("c") is None


def test_response_ttl_cache_thread_safety() -> None:
    cache = ResponseTtlCache(max_entries=32, default_ttl_sec=60.0)
    errors: list[Exception] = []

    def _worker(worker_idx: int) -> None:
        try:
            for i in range(150):
                key = f"/api/item/{(worker_idx * 7 + i) % 40}"
                cache.set(key, body=f'{{"w":{worker_idx},"i":{i}}}'.encode(), media_type="application/json")
                _ = cache.get(key)
                if i % 37 == 0:
                    cache.invalidate_all()
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert errors == []
    st = cache.stats()
    assert st["entries"] <= 32
    assert st["invalidations"] >= 8
    assert st["hits"] + st["misses"] == 8 * 150


def test_resolve_cache_ttl_and_is_readonly_post() -> None:
    # Never-cache paths
    assert resolve_cache_ttl("/") is None
    assert resolve_cache_ttl("/assets/index.js") is None
    assert resolve_cache_ttl("/api") is None
    assert resolve_cache_ttl("/api/sealed-audit") is None
    assert resolve_cache_ttl("/api/sealed-audit/results") is None
    assert resolve_cache_ttl("/api/sealed-audit/alerts") is None
    assert resolve_cache_ttl("/api/events/stream") is None
    assert resolve_cache_ttl("/api/export/dataset") is None
    assert resolve_cache_ttl("/api/relay/") is None
    assert resolve_cache_ttl("/api/relay/register") is None
    assert resolve_cache_ttl("/api/health", base_ttl_sec=0.0) is None

    # Heavier analytical views get max(base * 2, 30.0)
    assert resolve_cache_ttl("/api/views/frontier", base_ttl_sec=15.0) == 30.0
    assert resolve_cache_ttl("/api/views/monorepo", base_ttl_sec=10.0) == 30.0
    assert resolve_cache_ttl("/api/views/headroom", base_ttl_sec=20.0) == 40.0
    assert resolve_cache_ttl("/api/integrity/report", base_ttl_sec=15.0) == 30.0

    # Standard /api/* GET routes get base_ttl_sec
    for path in (
        "/api/health",
        "/api/experiments",
        "/api/runs",
        "/api/incidents",
        "/api/idea-inbox",
        "/api/notebooks",
        "/api/connectors",
        "/api/providers",
        "/api/auth/status",
        "/api/colab/auth/status",
        "/api/lightning/auth/status",
        "/api/remote-hosts",
        "/api/export/summary",
        "/api/ingest/status",
        "/api/integrity/runs/run-1",
        "/api/integrity/experiments/EXP-0001",
    ):
        assert resolve_cache_ttl(path, base_ttl_sec=12.0) == 12.0

    # Read-only POST allowlist
    assert is_readonly_post("/api/experiments/prior-art") is True
    assert is_readonly_post("/api/incidents/match-symptoms") is True
    assert is_readonly_post("/api/experiments") is False
    assert is_readonly_post("/api/telemetry/refresh") is False
    assert is_readonly_post("/api/incidents") is False
    assert is_readonly_post("/api/idea-inbox") is False


def test_http_cache_hit_miss_bypass_and_invalidation(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path)
    assert isinstance(app.state.response_cache, ResponseTtlCache)

    with TestClient(app) as client:
        # 1. /api/views/frontier and /api/health return MISS then HIT (preserving CORS headers)
        f1 = client.get("/api/views/frontier", headers={"Origin": "http://localhost:5173"})
        assert f1.status_code == 200
        assert f1.headers["X-Reishi-Cache"] == "MISS"
        assert f1.headers["access-control-allow-origin"] == "http://localhost:5173"

        f2 = client.get("/api/views/frontier", headers={"Origin": "http://localhost:5173"})
        assert f2.status_code == 200
        assert f2.headers["X-Reishi-Cache"] == "HIT"
        assert float(f2.headers["X-Reishi-Cache-Age"]) >= 0.0
        assert f2.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert f2.json() == f1.json()

        h1 = client.get("/api/health")
        assert h1.status_code == 200
        assert h1.headers["X-Reishi-Cache"] == "MISS"
        assert h1.json()["experiment_count"] == 0

        h2 = client.get("/api/health")
        assert h2.status_code == 200
        assert h2.headers["X-Reishi-Cache"] == "HIT"
        assert h2.json() == h1.json()

        # Different query params are cached under distinct keys.
        f_wall = client.get("/api/views/frontier?x_axis=wallclock")
        assert f_wall.status_code == 200
        assert f_wall.headers["X-Reishi-Cache"] == "MISS"

        # 2. Bypass headers & query params return BYPASS
        b1 = client.get("/api/health", headers={"X-Reishi-No-Cache": "1"})
        assert b1.status_code == 200
        assert b1.headers["X-Reishi-Cache"] == "BYPASS"

        b2 = client.get("/api/health?fresh=1")
        assert b2.status_code == 200
        assert b2.headers["X-Reishi-Cache"] == "BYPASS"

        b3 = client.get("/api/health?fresh=true")
        assert b3.status_code == 200
        assert b3.headers["X-Reishi-Cache"] == "BYPASS"

        b4 = client.get("/api/health", headers={"Cache-Control": "no-cache"})
        assert b4.status_code == 200
        assert b4.headers["X-Reishi-Cache"] == "BYPASS"

        b5 = client.get("/api/health", headers={"Authorization": "Bearer fake-token"})
        assert b5.status_code == 200
        assert b5.headers["X-Reishi-Cache"] == "BYPASS"

        # 3. Read-only POST does NOT invalidate cached GET responses
        pa = client.post(
            "/api/experiments/prior-art",
            json={
                "title": "Muon schedule check",
                "hypothesis": "Read-only prior-art lookup",
                "axis": "optimizer_schedule",
            },
        )
        assert pa.status_code == 200
        h_still_hit = client.get("/api/health")
        assert h_still_hit.status_code == 200
        assert h_still_hit.headers["X-Reishi-Cache"] == "HIT"

        # 4. Creating an experiment via POST /api/experiments immediately invalidates cache
        created = client.post(
            "/api/experiments",
            json={
                "title": "Cache invalidation experiment",
                "axis": "kernels",
                "hypothesis": "Mutating POST clears cached responses",
            },
        )
        assert created.status_code == 201

        h_after_create = client.get("/api/health")
        assert h_after_create.status_code == 200
        assert h_after_create.headers["X-Reishi-Cache"] == "MISS"
        assert h_after_create.json()["experiment_count"] == 1

        # Next GET is a HIT again
        h_cached_again = client.get("/api/health")
        assert h_cached_again.headers["X-Reishi-Cache"] == "HIT"

        # 5. POST /api/telemetry/refresh immediately invalidates cache
        refreshed = client.post("/api/telemetry/refresh")
        assert refreshed.status_code == 200

        h_after_refresh = client.get("/api/health")
        assert h_after_refresh.status_code == 200
        assert h_after_refresh.headers["X-Reishi-Cache"] == "MISS"

        f_after_refresh = client.get("/api/views/frontier")
        assert f_after_refresh.status_code == 200
        assert f_after_refresh.headers["X-Reishi-Cache"] == "MISS"


def test_sealed_audit_and_streaming_routes_never_cached(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    token = "sealed-audit-test-secret"
    app = create_app(
        cfg,
        base_dir=tmp_path,
        enable_human_admin=True,
        admin_token=token,
    )

    with TestClient(app) as client:
        # Sealed audit denied -> BYPASS
        denied = client.get("/api/sealed-audit/results")
        assert denied.status_code == 403
        assert denied.headers["X-Reishi-Cache"] == "BYPASS"

        # Sealed audit authorized -> BYPASS on repeated requests, never stored in cache
        ok1 = client.get(
            "/api/sealed-audit/results",
            headers={"X-Reishi-Admin-Token": token},
        )
        assert ok1.status_code == 200
        assert ok1.headers["X-Reishi-Cache"] == "BYPASS"

        ok2 = client.get(
            "/api/sealed-audit/results",
            headers={"X-Reishi-Admin-Token": token},
        )
        assert ok2.status_code == 200
        assert ok2.headers["X-Reishi-Cache"] == "BYPASS"

        # SSE stream and dataset export -> BYPASS
        sse = client.get("/api/events/stream?once=true")
        assert sse.status_code == 200
        assert sse.headers["X-Reishi-Cache"] == "BYPASS"

        export = client.get("/api/export/dataset?format=jsonl")
        assert export.status_code == 200
        assert export.headers["X-Reishi-Cache"] == "BYPASS"

        assert app.state.response_cache.stats()["entries"] == 0


def test_colab_oauth_pending_consent_is_never_cached(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    colab_stub = _StubColabManager(cfg, base_dir=tmp_path)
    app = create_app(cfg, base_dir=tmp_path, colab_manager=colab_stub)

    with TestClient(app) as client:
        r1 = client.get("/api/colab/auth/status")
        assert r1.status_code == 200
        assert r1.headers["X-Reishi-Cache"] == "MISS"
        assert r1.json()["oauth_flow_state"] == "pending_consent"
        assert app.state.response_cache.stats()["entries"] == 0

        # Repeated poll while pending_consent must NOT serve from cache.
        r2 = client.get("/api/colab/auth/status")
        assert r2.status_code == 200
        assert r2.headers["X-Reishi-Cache"] == "MISS"
        assert r2.json()["oauth_flow_state"] == "pending_consent"
        assert colab_stub.auth_calls == 2
        assert app.state.response_cache.stats()["entries"] == 0

        # Once OAuth finishes in background, the very next GET sees authenticated immediately.
        colab_stub.oauth_state = "authenticated"
        r3 = client.get("/api/colab/auth/status")
        assert r3.status_code == 200
        assert r3.headers["X-Reishi-Cache"] == "MISS"
        assert r3.json()["oauth_flow_state"] == "authenticated"
        assert r3.json()["authenticated"] is True
        assert colab_stub.auth_calls == 3

        # Now that OAuth is settled, subsequent GETs are cached.
        r4 = client.get("/api/colab/auth/status")
        assert r4.status_code == 200
        assert r4.headers["X-Reishi-Cache"] == "HIT"
        assert r4.json()["oauth_flow_state"] == "authenticated"
        assert colab_stub.auth_calls == 3


def test_disable_response_cache_option(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, base_dir=tmp_path, enable_response_cache=False)
    assert isinstance(app.state.response_cache, ResponseTtlCache)

    with TestClient(app) as client:
        r1 = client.get("/api/health")
        r2 = client.get("/api/health")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert "X-Reishi-Cache" not in r1.headers
        assert "X-Reishi-Cache" not in r2.headers
        assert app.state.response_cache.stats()["entries"] == 0
