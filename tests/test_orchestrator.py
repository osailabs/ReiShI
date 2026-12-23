"""Comprehensive CPU-runnable tests for `reishi.orchestrator` (Layer 3)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest
from numpy.typing import NDArray

from reishi.common.config import (
    ArtifactStoreConfig,
    BareMetalTorchrunConfig,
    BudgetConfig,
    ReishiConfig,
    RunnerConfig,
    ScalingConfig,
)
from reishi.common.enums import (
    CodeZone,
    ExecutionLane,
    ExitClassification,
    ExperimentAxis,
    HardwareValidityFlag,
    MultiplierTrend,
    RunStatus,
    RunTier,
    SchedulePhase,
)
from reishi.common.flops import PowerLawFrontier
from reishi.orchestrator import (
    BareMetalRunnerAdapter,
    BudgetEnforcer,
    RunnerAdapter,
    RunSpec,
    SteerAction,
    check_determinism,
    check_finite_gradients,
    check_future_token_causality,
    check_mup_width_invariance,
    check_three_zone_governance,
    detect_deadlocked_runs,
    evaluate_scaling_decision,
    fit_power_law_frontier,
    kill_process_tree,
    run_preflight_gate,
)
from reishi.sdk.steering import FileSteeringChannel, SteerActionKind
from reishi.storage.database import DatabaseManager, DatabaseRole
from reishi.storage.models import BudgetPolicy, DatasetSnapshot, EnvFingerprint, Experiment, Run


def _make_cfg(tmp_path: Path, **overrides: Any) -> ReishiConfig:
    runner = overrides.pop(
        "runner",
        RunnerConfig(
            adapter="bare_metal_torchrun",
            worktree_root=str(tmp_path / "worktrees"),
            zone_c_immutable_paths=[
                "evals/pretrain-eval/",
                "packages/common/src/reishi/common/flops.py",
                "schemas/",
            ],
            zone_b_replay_paths=[
                "packages/corpus/classifiers/",
                "packages/mcp/prompts/",
            ],
            bare_metal_torchrun=BareMetalTorchrunConfig(
                hardware_sku="2xH100-SXM5-80GB",
                cuda_visible_devices="0,1",
                posix_wakeup_signal="SIGUSR1",
            ),
        ),
    )
    artifact_store = overrides.pop(
        "artifact_store",
        ArtifactStoreConfig(
            local_root=str(tmp_path / "artifacts"),
            min_free_disk_gb=0.001,
        ),
    )
    return ReishiConfig(runner=runner, artifact_store=artifact_store, **overrides)


def _make_spec(tmp_path: Path, **overrides: Any) -> RunSpec:
    defaults: dict[str, Any] = {
        "run_id": "run_test_001",
        "experiment_id": "exp_001",
        "command": [sys.executable, "-c", "print('ok')"],
        "working_dir": tmp_path,
        "tier": RunTier.T1_PROXY,
        "execution_lane": ExecutionLane.EXPLORATORY,
        "schedule_phase": SchedulePhase.DECAYED,
        "gpu_count": 0,
        "changed_paths": ["experiments/arch/attn.py"],
    }
    defaults.update(overrides)
    return RunSpec(**defaults)


def _seed_db_with_fk_parents(db: DatabaseManager) -> tuple[str, str, str]:
    db.create_schema()
    snap_id = "snap-001"
    fp_hash = "fp-001"
    with db.session() as sess:
        sess.add(
            DatasetSnapshot(
                snapshot_id=snap_id,
                name="test-snap",
                tokenizer_id="tok-v1",
                tokenizer_hash="tok-sha",
                total_tokens=1_000_000,
                mixture_spec={"code": 1.0},
            )
        )
        sess.add(
            EnvFingerprint(
                fingerprint_hash=fp_hash,
                hardware_sku="2xH100-SXM5-80GB",
                accelerator_family="nvidia_gpu",
                framework_backend="pytorch_cuda",
                gpu_count=2,
                interconnect="nvlink",
                container_digest="sha256:abc",
                framework_version="2.6.0",
                driver_or_runtime_version="560",
                dataset_snapshot_id=snap_id,
                tokenizer_hash="tok-sha",
                eval_harness_sha="deadbeef",
                dataloader_seed=42,
            )
        )
        exp = Experiment(
            short_code="EXP-0001",
            title="Budget test experiment",
            axis="architecture",
            hypothesis="Test hypothesis",
            minimal_diff_summary="no diff",
            base_git_sha="deadbeef",
            config_hash="cfg-hash",
            config_json={"lr": 1e-3},
        )
        sess.add(exp)
        sess.flush()
        exp_id = exp.experiment_id
    return exp_id, fp_hash, snap_id


def _add_run(
    db: DatabaseManager,
    *,
    run_id: str,
    exp_id: str,
    fp_hash: str,
    snap_id: str,
    status: str = RunStatus.COMPLETED.value,
    gpu_hours: float = 0.0,
    started_at: datetime | None = None,
    created_at: datetime | None = None,
    heartbeat_at: datetime | None = None,
    lease_expires_at: datetime | None = None,
) -> None:
    now = datetime.now(UTC)
    with db.session() as sess:
        sess.add(
            Run(
                run_id=run_id,
                experiment_id=exp_id,
                fingerprint_hash=fp_hash,
                dataset_snapshot_id=snap_id,
                runner_adapter="bare_metal_torchrun",
                hardware_sku="2xH100-SXM5-80GB",
                tier=RunTier.T1_PROXY.value,
                status=status,
                n_active_params=100_000_000,
                n_total_params=100_000_000,
                target_tokens=1_000_000,
                wallclock_gpu_hours=gpu_hours,
                started_at=started_at,
                created_at=created_at or now,
                heartbeat_at=heartbeat_at,
                lease_expires_at=lease_expires_at,
            )
        )


def _wait_for_condition(predicate: Any, *, timeout_sec: float = 5.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Pre-Flight Gate & Three-Zone Governance
# ---------------------------------------------------------------------------


def test_three_zone_governance_and_short_circuit(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    # Zone A passes
    zone_a, hits_a = check_three_zone_governance(["experiments/foo.py"], cfg)
    assert zone_a == CodeZone.ZONE_A
    assert hits_a == []

    # Zone B routes to replay without blocking
    zone_b, hits_b = check_three_zone_governance(["packages/corpus/classifiers/q.py"], cfg)
    assert zone_b == CodeZone.ZONE_B
    assert hits_b == ["packages/corpus/classifiers/q.py"]

    report_b = run_preflight_gate(
        _make_spec(tmp_path, changed_paths=["packages/mcp/prompts/sys.md"]),
        cfg,
    )
    assert report_b.passed is True
    assert report_b.code_zone == CodeZone.ZONE_B
    assert report_b.blocked_paths == []
    assert report_b.exit_classification is None

    # Zone C MUST hard-block and short-circuit before running commands or math checks
    sentinel = tmp_path / "should_not_exist.txt"
    called = False

    def _never_called(_x: NDArray[np.int64]) -> NDArray[np.float64]:
        nonlocal called
        called = True
        return np.zeros((16, 32), dtype=np.float64)

    report_c = run_preflight_gate(
        _make_spec(
            tmp_path,
            changed_paths=[
                "experiments/ok.py",
                "packages/common/src/reishi/common/flops.py",
            ],
        ),
        cfg,
        command_checks=[
            (
                "sentinel",
                [
                    sys.executable,
                    "-c",
                    f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')",
                ],
            )
        ],
        forward_fn=_never_called,
    )
    assert report_c.passed is False
    assert report_c.code_zone == CodeZone.ZONE_C_BLOCKED
    assert report_c.blocked_paths == ["packages/common/src/reishi/common/flops.py"]
    assert report_c.exit_classification == ExitClassification.PROTECTED_PATH_BLOCKED
    assert not sentinel.exists()
    assert not called


def test_causality_perturbation_passes_causal_and_catches_leak() -> None:
    vocab_size = 32
    rng = np.random.default_rng(123)
    embed = rng.normal(size=(vocab_size, 8))
    proj = rng.normal(size=(8, vocab_size))

    # Real causal lower-triangular attention/prefix-mean model (T, V)
    def causal_model(tokens: NDArray[np.int64]) -> NDArray[np.float64]:
        h = embed[tokens]  # (T, 8)
        t_len = h.shape[0]
        mask = np.tril(np.ones((t_len, t_len), dtype=np.float64))
        weights = mask / np.sum(mask, axis=1, keepdims=True)
        ctx = weights @ h
        return np.asarray(ctx @ proj, dtype=np.float64)

    # Real causal model emitting (B, T, V) logits
    def causal_batched_model(tokens: NDArray[np.int64]) -> NDArray[np.float64]:
        return causal_model(tokens)[np.newaxis, :, :]

    # Leaky bidirectional model averaging future token t+1 into t
    def leaky_model(tokens: NDArray[np.int64]) -> NDArray[np.float64]:
        h = embed[tokens]
        shifted_future = np.concatenate([h[1:], h[-1:]], axis=0)
        mixed = 0.99 * h + 0.01 * shifted_future
        return np.asarray(mixed @ proj, dtype=np.float64)

    res_causal = check_future_token_causality(causal_model, seq_len=16, vocab_size=vocab_size)
    assert res_causal.passed is True

    res_batched = check_future_token_causality(
        causal_batched_model, seq_len=16, vocab_size=vocab_size
    )
    assert res_batched.passed is True

    res_leaky = check_future_token_causality(leaky_model, seq_len=16, vocab_size=vocab_size)
    assert res_leaky.passed is False
    assert "leakage" in res_leaky.detail.lower()

    # Non-finite logits fail cleanly
    res_nan = check_future_token_causality(
        lambda x: np.full((len(x), vocab_size), np.nan, dtype=np.float64),
        seq_len=8,
        vocab_size=vocab_size,
    )
    assert res_nan.passed is False


def test_finite_grads_determinism_mup_and_command_checks(tmp_path: Path) -> None:
    assert check_finite_gradients({"w": np.array([0.1, -0.2])}).passed is True
    assert check_finite_gradients({"w": np.array([0.0, np.nan])}).passed is False
    assert check_finite_gradients({"w": np.array([np.inf, 1.0])}).passed is False
    assert check_finite_gradients({"w": np.zeros((3, 3))}).passed is False
    assert check_finite_gradients({}).passed is False

    assert check_determinism(lambda: np.array([1.0, 2.0, 3.0])).passed is True
    counter = {"n": 0}

    def _nondet() -> NDArray[np.float64]:
        counter["n"] += 1
        return np.array([float(counter["n"])])

    assert check_determinism(_nondet).passed is False

    assert check_mup_width_invariance({128: 1.0, 256: 1.05, 512: 1.12}).passed is True
    assert check_mup_width_invariance({128: 1.0, 256: 1.6, 512: 2.5}).passed is False
    assert check_mup_width_invariance({128: 1.0}).passed is False

    cfg = _make_cfg(tmp_path)
    ok_report = run_preflight_gate(
        _make_spec(tmp_path),
        cfg,
        command_checks=[("echo", [sys.executable, "-c", "pass"])],
        grads={"w": np.array([0.5])},
        determinism_fn=lambda: np.array([42.0]),
        mup_rms={64: 1.0, 128: 1.02},
    )
    assert ok_report.passed is True
    assert ok_report.exit_classification is None

    fail_report = run_preflight_gate(
        _make_spec(tmp_path),
        cfg,
        command_checks=[("fail", [sys.executable, "-c", "import sys; sys.exit(2)"])],
    )
    assert fail_report.passed is False
    assert fail_report.exit_classification == ExitClassification.PREFLIGHT_REJECTED

    timeout_report = run_preflight_gate(
        _make_spec(tmp_path),
        cfg,
        command_checks=[("slow", [sys.executable, "-c", "import time; time.sleep(5)"])],
        timeout_sec=1,
    )
    assert timeout_report.passed is False
    assert "timed out" in timeout_report.checks[-1].detail.lower()


# ---------------------------------------------------------------------------
# 2. BudgetEnforcer
# ---------------------------------------------------------------------------


def test_budget_enforcer_caps_and_warnings(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        budget=BudgetConfig(
            max_daily_gpu_hours=10.0,
            max_weekly_gpu_hours=20.0,
            max_single_run_gpu_hours=6.0,
            max_sweep_gpu_hours=5.0,
            max_parallel_arms=2,
            warn_threshold_frac=0.80,
        ),
    )
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)
    with DatabaseManager.from_url("sqlite:///:memory:", role=DatabaseRole.ORCHESTRATOR) as db:
        exp_id, fp_hash, snap_id = _seed_db_with_fk_parents(db)
        # 1 running run inside 24h (7 GPU-h)
        _add_run(
            db,
            run_id="r_daily",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING.value,
            gpu_hours=7.0,
            started_at=now - timedelta(hours=2),
        )
        # 1 completed run inside 7d but outside 24h (10 GPU-h)
        _add_run(
            db,
            run_id="r_weekly",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.COMPLETED.value,
            gpu_hours=10.0,
            started_at=now - timedelta(days=3),
        )
        # 1 old run outside 7d (must be ignored)
        _add_run(
            db,
            run_id="r_old",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.COMPLETED.value,
            gpu_hours=999.0,
            started_at=now - timedelta(days=14),
        )

        enforcer = BudgetEnforcer(cfg, db)

        # Within limits, but triggers warning (>= 80% of daily 10h and weekly 20h)
        res_warn = enforcer.check_launch(requested_gpu_hours=2.0, requested_arms=1, now=now)
        assert res_warn.allowed is True
        assert res_warn.daily_gpu_hours_used == pytest.approx(7.0)
        assert res_warn.weekly_gpu_hours_used == pytest.approx(17.0)
        assert res_warn.active_parallel_arms == 1
        assert len(res_warn.warnings) >= 2

        # Exceeds single-run cap
        res_single = enforcer.check_launch(requested_gpu_hours=6.5, requested_arms=1, now=now)
        assert res_single.allowed is False
        assert any("single-run" in r.lower() for r in res_single.reasons)

        # Exceeds daily 24h cap (7 + 4 = 11 > 10)
        res_daily = enforcer.check_launch(requested_gpu_hours=4.0, requested_arms=1, now=now)
        assert res_daily.allowed is False
        assert any("daily" in r.lower() for r in res_daily.reasons)

        # Exceeds max parallel arms (1 + 2 = 3 > 2)
        res_arms = enforcer.check_launch(requested_gpu_hours=1.0, requested_arms=2, now=now)
        assert res_arms.allowed is False
        assert any("parallel arms" in r.lower() for r in res_arms.reasons)

        # Exceeds optional sweep cap (4 + 2 = 6 > 5)
        res_sweep = enforcer.check_launch(
            requested_gpu_hours=2.0, requested_arms=1, sweep_gpu_hours_used=4.0, now=now
        )
        assert res_sweep.allowed is False
        assert any("sweep" in r.lower() for r in res_sweep.reasons)

        # Weekly cap exceeded when DB BudgetPolicy overrides limits
        with db.session() as sess:
            sess.add(
                BudgetPolicy(
                    policy_id="active-policy",
                    max_daily_gpu_hours=50.0,
                    max_weekly_gpu_hours=18.0,
                    max_single_run_gpu_hrs=10.0,
                    max_sweep_gpu_hours=10.0,
                    max_parallel_arms=4,
                    warn_threshold_frac=0.80,
                    is_active=True,
                )
            )
        res_weekly = enforcer.check_launch(requested_gpu_hours=2.0, requested_arms=1, now=now)
        assert res_weekly.allowed is False
        assert any("weekly" in r.lower() for r in res_weekly.reasons)


# ---------------------------------------------------------------------------
# 3. Deadlock Detector & Process-Tree Reaper
# ---------------------------------------------------------------------------


def test_detect_deadlocked_runs_and_kill_process_tree() -> None:
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)
    with DatabaseManager.from_url("sqlite:///:memory:", role=DatabaseRole.ORCHESTRATOR) as db:
        exp_id, fp_hash, snap_id = _seed_db_with_fk_parents(db)
        _add_run(
            db,
            run_id="run_healthy",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING.value,
            heartbeat_at=now - timedelta(seconds=30),
            lease_expires_at=now + timedelta(minutes=5),
        )
        _add_run(
            db,
            run_id="run_stale_hb",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING.value,
            heartbeat_at=now - timedelta(seconds=600),
            lease_expires_at=now + timedelta(minutes=5),
        )
        _add_run(
            db,
            run_id="run_expired_lease",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING.value,
            heartbeat_at=now - timedelta(seconds=10),
            lease_expires_at=now - timedelta(seconds=1),
        )
        _add_run(
            db,
            run_id="run_startup_hang",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.RUNNING.value,
            heartbeat_at=None,
            started_at=now - timedelta(seconds=600),
            lease_expires_at=now + timedelta(minutes=5),
        )
        _add_run(
            db,
            run_id="run_completed_old",
            exp_id=exp_id,
            fp_hash=fp_hash,
            snap_id=snap_id,
            status=RunStatus.COMPLETED.value,
            heartbeat_at=now - timedelta(hours=2),
            lease_expires_at=now - timedelta(hours=1),
        )

        deadlocked = detect_deadlocked_runs(db, hang_timeout_sec=300, now=now)
        assert deadlocked == ["run_expired_lease", "run_stale_hb", "run_startup_hang"]

    # Spawn a real parent + child sleep process tree and reap it
    child_script = (
        "import subprocess, sys, time; "
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(c.pid, flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_script],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None
    child_pid = int(proc.stdout.readline().strip())
    assert psutil.pid_exists(proc.pid)
    assert psutil.pid_exists(child_pid)

    killed = kill_process_tree(proc.pid, grace_sec=1.0)
    proc.wait(timeout=3.0)
    assert proc.pid in killed
    assert child_pid in killed
    assert _wait_for_condition(lambda: not psutil.pid_exists(child_pid))

    # Calling again on an already-dead PID must succeed cleanly
    assert kill_process_tree(proc.pid, grace_sec=0.1) == []


# ---------------------------------------------------------------------------
# 4. BareMetalRunnerAdapter
# ---------------------------------------------------------------------------


def test_bare_metal_adapter_lifecycle_worktree_and_patch(tmp_path: Path) -> None:
    repo = tmp_path / "target_repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@reishi.local"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "ReiShI Test"],
        check=True,
    )
    src_file = repo / "hello.txt"
    src_file.write_text("hello world\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "hello.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "initial"], check=True, capture_output=True)
    base_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    patch_file = tmp_path / "change.patch"
    patch_file.write_text(
        "diff --git a/hello.txt b/hello.txt\n"
        "--- a/hello.txt\n"
        "+++ b/hello.txt\n"
        "@@ -1 +1 @@\n"
        "-hello world\n"
        "+hello reishi\n",
        encoding="utf-8",
    )

    cfg = _make_cfg(tmp_path)
    adapter: RunnerAdapter = BareMetalRunnerAdapter(cfg, target_repo_path=repo)
    assert isinstance(adapter, BareMetalRunnerAdapter)

    cap0 = adapter.cluster_capacity()
    assert cap0.total_gpus == 2
    assert cap0.free_gpus == 2
    assert cap0.health_status == "healthy"

    # Prepare isolated worktree + apply patch
    wt = adapter.prepare_worktree("exp-wt-1", base_sha, patch_uri=patch_file.as_uri())
    assert (wt / "hello.txt").read_text(encoding="utf-8") == "hello reishi\n"
    assert src_file.read_text(encoding="utf-8") == "hello world\n"

    # Pre-flight delegation
    pf = adapter.run_preflight(_make_spec(tmp_path, working_dir=wt))
    assert pf.passed is True

    # Submit a long-running Python job ignoring SIGUSR1 so steering doesn't kill it
    ready_file = tmp_path / "bm_live.ready"
    sleep_cmd = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path; import signal, time; "
            "sig = getattr(signal, 'SIGUSR1', None); "
            "sig is not None and signal.signal(sig, signal.SIG_IGN); "
            f"Path({str(ready_file)!r}).write_text('ready'); "
            "time.sleep(30)"
        ),
    ]
    spec = _make_spec(
        tmp_path,
        run_id="run_bm_live",
        working_dir=wt,
        command=sleep_cmd,
        gpu_count=1,
        idempotency_key="idem-bm-1",
    )
    h1 = adapter.submit(spec)
    h2 = adapter.submit(spec)
    assert h1.pid == h2.pid
    assert h1.allocated_gpu_indices == [0]
    assert _wait_for_condition(ready_file.exists)

    cap_busy = adapter.cluster_capacity()
    assert cap_busy.free_gpus == 1
    assert cap_busy.allocated_gpus == [0]
    assert "run_bm_live" in cap_busy.active_run_ids

    # Steer writes a FileSteeringChannel-compatible SteerCommand consumed by SDK worker
    steer_res = adapter.steer(
        "run_bm_live", SteerAction(action="extend_tokens", payload={"add": 1000})
    )
    assert steer_res.accepted is True
    assert steer_res.command_path is not None
    cmd_json = json.loads(Path(steer_res.command_path).read_text(encoding="utf-8"))
    assert cmd_json["action"] == "extend_tokens"
    assert cmd_json["payload"] == {"add": 1000}
    assert "command_id" in cmd_json
    assert "seq" not in cmd_json

    worker_channel = FileSteeringChannel(adapter.control_root, "run_bm_live")
    polled = worker_channel.poll_commands()
    assert len(polled) == 1
    assert polled[0].command_id == cmd_json["command_id"]
    assert polled[0].run_id == "run_bm_live"
    assert polled[0].action == SteerActionKind.EXTEND_TOKENS
    assert polled[0].payload == {"add": 1000}
    assert worker_channel.poll_commands() == []

    assert adapter.steer("missing-run", SteerAction(action="prune")).accepted is False

    snap_running = adapter.status("run_bm_live")
    assert snap_running.status == RunStatus.RUNNING

    # Force reap terminates process and releases GPU
    reap = adapter.force_reap("run_bm_live", "simulated nccl_deadlock hang")
    assert reap.reaped is True
    assert h1.pid in reap.killed_pids
    assert reap.vram_reclaimed is None

    snap_dead = adapter.status("run_bm_live")
    assert snap_dead.status == RunStatus.CANCELLED
    assert snap_dead.exit_classification == ExitClassification.NCCL_DEADLOCK

    cap_after = adapter.cluster_capacity()
    assert cap_after.free_gpus == 2
    assert cap_after.allocated_gpus == []

    # Clean exit and code-error classification
    ok_spec = _make_spec(tmp_path, run_id="run_bm_ok", command=[sys.executable, "-c", "pass"])
    adapter.submit(ok_spec)
    assert _wait_for_condition(lambda: adapter.status("run_bm_ok").status == RunStatus.COMPLETED)
    assert adapter.status("run_bm_ok").exit_classification == ExitClassification.CLEAN

    err_spec = _make_spec(
        tmp_path, run_id="run_bm_err", command=[sys.executable, "-c", "import sys; sys.exit(3)"]
    )
    adapter.submit(err_spec)
    assert _wait_for_condition(lambda: adapter.status("run_bm_err").status == RunStatus.FAILED)
    assert adapter.status("run_bm_err").exit_classification == ExitClassification.CODE_ERROR

    adapter.cleanup_worktree(wt)
    assert not wt.exists()


# ---------------------------------------------------------------------------
# 5. Archive-as-Baseline Power-Law Fit & Scaling Decision Engine
# ---------------------------------------------------------------------------


def test_fit_power_law_frontier_recovers_known_params() -> None:
    true_e = 0.25
    true_a = 150.0
    true_alpha = 0.18
    true_frontier = PowerLawFrontier(irreducible_e=true_e, scale_a=true_a, alpha=true_alpha)

    computes = [1e16, 3e16, 1e17, 3e17, 1e18, 3e18, 1e19]
    bpbs = [true_frontier.predict_bpb(c) for c in computes]

    fitted = fit_power_law_frontier(computes, bpbs)
    assert fitted.irreducible_e == pytest.approx(true_e, rel=1e-2)
    assert fitted.scale_a == pytest.approx(true_a, rel=1e-2)
    assert fitted.alpha == pytest.approx(true_alpha, rel=1e-2)

    fitted_fixed_e = fit_power_law_frontier(computes[:2], bpbs[:2], irreducible_e=true_e)
    assert fitted_fixed_e.scale_a == pytest.approx(true_a, rel=1e-6)
    assert fitted_fixed_e.alpha == pytest.approx(true_alpha, rel=1e-6)

    # Also verify recovery when min(L) lies within 2% of irreducible_e
    close_frontier = PowerLawFrontier(irreducible_e=0.25, scale_a=12.0, alpha=0.18)
    close_bpbs = [close_frontier.predict_bpb(c) for c in computes]
    fitted_close = fit_power_law_frontier(computes, close_bpbs)
    assert fitted_close.irreducible_e == pytest.approx(0.25, rel=1e-2)
    assert fitted_close.alpha == pytest.approx(0.18, rel=1e-2)


def test_evaluate_scaling_decision_all_branches() -> None:
    frontier = PowerLawFrontier(irreducible_e=0.25, scale_a=150.0, alpha=0.18)
    c = 1e18
    base_bpb = frontier.predict_bpb(c)
    stderr = 0.002
    cfg = _make_cfg(
        tmp_path=Path("."),
        scaling=ScalingConfig(
            bootstrap_min_historical_runs=10,
            default_prune_grace_period_pct=0.15,
            slow_warmup_axes_grace_period_pct=0.25,
        ),
    )

    # 1. Degraded hardware -> rebenchmark_clean_hw
    d_hw = evaluate_scaling_decision(
        frontier,
        base_bpb + 0.02,
        c,
        stderr,
        hardware_validity_flag=HardwareValidityFlag.DEGRADED_THROTTLED,
        cfg=cfg,
    )
    assert d_hw.recommendation == "rebenchmark_clean_hw"

    # 2. Protected inside default grace period (10% < 15%)
    d_grace = evaluate_scaling_decision(
        frontier,
        base_bpb + 0.02,
        c,
        stderr,
        is_complete=False,
        progress_frac=0.10,
        axis=ExperimentAxis.CORPUS,
        frontier_delta_slope=0.01,
        cfg=cfg,
    )
    assert d_grace.recommendation == "continue"
    assert d_grace.within_grace_period is True

    # 3. Slow-warmup axis protected at 20% (< 25%)
    d_slow_grace = evaluate_scaling_decision(
        frontier,
        base_bpb + 0.02,
        c,
        stderr,
        is_complete=False,
        progress_frac=0.20,
        axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
        frontier_delta_slope=0.01,
        cfg=cfg,
    )
    assert d_slow_grace.recommendation == "continue"
    assert d_slow_grace.within_grace_period is True

    # 4. Late-bloomer protected by negative frontier_delta_slope
    d_late = evaluate_scaling_decision(
        frontier,
        base_bpb + 0.02,
        c,
        stderr,
        is_complete=False,
        progress_frac=0.35,
        axis=ExperimentAxis.OPTIMIZER_SCHEDULE,
        frontier_delta_slope=-0.008,
        cfg=cfg,
    )
    assert d_late.recommendation == "continue"
    assert d_late.within_grace_period is False

    # 5. Past grace period, failing both level & slope -> kill
    d_prune = evaluate_scaling_decision(
        frontier,
        base_bpb + 0.02,
        c,
        stderr,
        is_complete=False,
        progress_frac=0.35,
        axis=ExperimentAxis.CORPUS,
        frontier_delta_slope=0.004,
        cfg=cfg,
    )
    assert d_prune.recommendation == "kill"

    # 6. Ambiguity band -> confirm_seed
    d_amb = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.001,
        c,
        stderr,
        is_complete=True,
        cfg=cfg,
    )
    assert d_amb.in_ambiguity_band is True
    assert d_amb.recommendation == "confirm_seed"

    # 7. Verified win at T3 -> promote; at T1 -> scale_next_tier; unfair -> confirm_seed
    d_promote = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        is_complete=True,
        tier=RunTier.T3_VALIDATION,
        baseline_fairness_ok=True,
        candidate_sku="H200",
        baseline_sku="H100",
        cfg=cfg,
    )
    assert d_promote.recommendation == "promote"
    assert d_promote.m_flop.ci_low > 1.0
    assert "hardware-confounded" in d_promote.rationale.lower()

    d_scale = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        is_complete=True,
        tier=RunTier.T1_PROXY,
        baseline_fairness_ok=True,
        cfg=cfg,
    )
    assert d_scale.recommendation == "scale_next_tier"

    d_unfair = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        is_complete=True,
        tier=RunTier.T3_VALIDATION,
        baseline_fairness_ok=False,
        cfg=cfg,
    )
    assert d_unfair.recommendation == "confirm_seed"

    # 8. Decaying mirage -> kill even with positive single-point multiplier
    d_decay = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        is_complete=True,
        tier=RunTier.T3_VALIDATION,
        historical_compute_scales=[1e16, 1e17, 1e18],
        historical_multipliers=[1.6, 1.3, 1.05],
        cfg=cfg,
    )
    assert d_decay.multiplier_trend == MultiplierTrend.DECAYING
    assert d_decay.recommendation == "kill"

    # 9. In-flight strong win -> extend_in_flight / fork_wsd_cooldown
    d_ext = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        is_complete=False,
        progress_frac=0.30,
        frontier_delta_slope=-0.005,
        cfg=cfg,
    )
    assert d_ext.recommendation == "extend_in_flight"

    d_fork = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        is_complete=False,
        progress_frac=0.60,
        frontier_delta_slope=-0.005,
        cfg=cfg,
    )
    assert d_fork.recommendation == "fork_wsd_cooldown"

    # 10. Systems/kernel axis regression on matched SKU -> kill even if M_FLOP > 1.0
    wall_frontier = PowerLawFrontier(irreducible_e=0.25, scale_a=0.50, alpha=0.25)
    # Match wallclock scale so base_bpb lands at w_hours = 100.0
    w_base_hours = wall_frontier.invert_compute(base_bpb)
    # Candidate achieves slightly better BPB (M_FLOP > 1.0) but takes 5.0x longer wallclock!
    d_slow_kernel = evaluate_scaling_decision(
        frontier,
        base_bpb - 0.02,
        c,
        stderr,
        wallclock_frontier=wall_frontier,
        candidate_wallclock_hours=w_base_hours * 5.0,
        candidate_sku="H100",
        baseline_sku="H100",
        is_complete=True,
        axis=ExperimentAxis.KERNELS,
        tier=RunTier.T3_VALIDATION,
        baseline_fairness_ok=True,
        cfg=cfg,
    )
    assert d_slow_kernel.m_flop.ci_low > 1.0
    assert d_slow_kernel.m_wallclock.ci_high < 1.0
    assert d_slow_kernel.recommendation == "kill"
    assert "wallclock" in d_slow_kernel.rationale.lower()


def test_bare_metal_adapter_base_dir_and_env_control_dir(tmp_path: Path) -> None:
    rel_cfg = ReishiConfig(
        runner=RunnerConfig(
            adapter="bare_metal_torchrun",
            worktree_root="wt_rel",
            bare_metal_torchrun=BareMetalTorchrunConfig(cuda_visible_devices=""),
        ),
        artifact_store=ArtifactStoreConfig(local_root="art_rel", min_free_disk_gb=0.001),
    )
    adapter = BareMetalRunnerAdapter(
        rel_cfg,
        control_root=Path("ctrl_rel"),
        base_dir=tmp_path,
    )
    assert adapter.control_root == (tmp_path / "ctrl_rel").resolve()

    out_file = tmp_path / "env_dump.json"
    spec = _make_spec(
        tmp_path,
        run_id="run_env_check",
        command=[
            sys.executable,
            "-c",
            (
                "import json, os; from pathlib import Path; "
                f"Path({str(out_file)!r}).write_text("
                "json.dumps({'REISHI_CONTROL_DIR': os.environ['REISHI_CONTROL_DIR'], "
                "'REISHI_RUN_ID': os.environ['REISHI_RUN_ID']}))"
            ),
        ],
    )
    adapter.submit(spec)
    assert _wait_for_condition(out_file.exists)
    dumped = json.loads(out_file.read_text(encoding="utf-8"))
    assert dumped["REISHI_CONTROL_DIR"] == str((tmp_path / "ctrl_rel").resolve())
    assert dumped["REISHI_RUN_ID"] == "run_env_check"
    assert _wait_for_condition(lambda: adapter.status("run_env_check").status == RunStatus.COMPLETED)
