# ReiShI — Pluggable Runner, Telemetry Sink & Pre-Flight Gate Spec

ReiShI separates autonomous research decisions from cluster execution behind two pluggable interfaces—**`RunnerAdapter`** and **`TelemetrySink`**—designed to run unattended 24/7 with zero deadlocked GPUs, zero writer-lock crashes, zero disk exhaustion, and zero silent harness tampering.

---

## 1. Pluggable `RunnerAdapter` Protocol

Every compute backend implements this contract across two dispatch modes—**Push** (bare-metal JAX/PyTorch, TPU-VM, Tenstorrent, Slurm, Ray, K8s, SkyPilot) and **Ephemeral Pull-Worker** (**Google Colab**, **Kaggle** via outbound HTTPS relay + scoped worker lease tokens):

```python
class RunnerAdapter(Protocol):
    name: str  # "bare_metal_jax_torch" | "colab_pull" | "kaggle_pull" | "tpu_vm" | "tenstorrent" | "slurm" | "ray" | "k8s" | "skypilot"

    def cluster_capacity(self) -> ClusterCapacity:
        """Return live GPU inventory, free GPUs, free disk GB, active runs, and node health."""

    def prepare_worktree(self, experiment_id: str, base_sha: str, patch_uri: str | None) -> Path:
        """Create an isolated git worktree/checkout with immutable provenance."""

    def run_preflight(self, spec: RunSpec, timeout_sec: int = 60) -> PreflightReport:
        """Execute mandatory pre-flight gate, protected-path check, and FLOP/VRAM dry-run."""

    def submit(self, spec: RunSpec) -> RunHandle:
        """Idempotently launch a job (candidate run, WSD branch, composition run, or sweep arm)."""

    def steer(self, run_id: str, action: SteerAction) -> SteerResult:
        """In-flight control: prune, extend_tokens, or fork_wsd_cooldown."""

    def status(self, run_id: str) -> RunStatus:
        """Current lifecycle state, lease heartbeat, exit classification, and resource snapshot."""

    def force_reap(self, run_id: str, reason: str) -> ReapReport:
        """Kill hung process group, dump stack traces, and verify GPU VRAM returns to baseline."""
```

### Decoupled Daemon & Hard Budget Envelopes
* The **Orchestrator Daemon runs independently of the operator LLM**. If the operator LLM API experiences an outage, rate limit, or context crash, active jobs, checkpointing, early-pruning, deadlock reaping, and budget watchdogs continue uninterrupted.
* **Hard Budget Envelopes (`reishi.budget_policies`):** Enforced strictly inside the orchestrator (never trusted to prompt compliance): per-run cap, per-sweep cap, max parallel arms, per-thread saturation cap, and rolling 24h / 7d lab-wide GPU-hour caps. At 100% daily cap, new exploratory jobs pause gracefully while active critical runs finish cleanly to their next checkpoint.

---

## 2. v0 Adapter: Bare-Metal PyTorch / `torchrun`

### Isolated Execution, Heterogeneous GPU Routing & Packing
* Runs each job in an isolated git worktree under `runner.worktree_root/<run_id>` (auto-cleaned after `gc_old_worktrees_after_hours`).
* **Heterogeneous Pool & Ephemeral Pull Routing (`cluster_nodes.allowed_tiers`, `connector_kind`, `hardware_sku`):** routes cheap `T0_kernel_bench` / `T0_probe` / `T1_proxy` / `opt_lr_sweep` / `weight_meta_train` jobs onto local exploratory GPUs or opportunistic **Google Colab / Kaggle pull-workers** (respecting Kaggle's weekly GPU quota and triggering proactive atomic checkpoint handoff `preempt_handoff_margin_sec = 600` before session expiry) while reserving persistent flagship nodes for `T2`/`T3` and WSD trunks. See [docs/CONNECTORS_AND_NOTEBOOKS_SPEC.md](./CONNECTORS_AND_NOTEBOOKS_SPEC.md).
* Packs disjoint `CUDA_VISIBLE_DEVICES` slices across concurrent runs (e.g., 4×2-GPU exploratory probes on an 8-GPU host) with deterministic pinning (`CUBLAS_WORKSPACE_CONFIG`, seeded dataloader state, container/venv digest).

### Silent NCCL Deadlock Detection & Zombie GPU Recovery
A classic 3 AM failure mode is an NCCL collective deadlock where GPUs stay pegged at 100% utilization with zero step progress forever:
1. Every running job renews `runs.heartbeat_at` / `runs.lease_expires_at` every `heartbeat_interval_sec` (default 15s) along with its current `step`.
2. If **step progress stalls** past `deadlock_hang_timeout_sec` (default 300s) outside a known checkpoint/eval phase:
   * Orchestrator captures Python/CUDA/NCCL diagnostics (`faulthandler` / `py-spy` / `TORCH_NCCL_DUMP_ON_TIMEOUT`) to object storage.
   * Sends `SIGTERM` then `SIGKILL` to the entire POSIX process group (`worker_pgid`) so zero orphaned worker processes remain.
   * Queries NVML (`verify_vram_reclaimed_after_kill = true`) to confirm GPU memory returned to baseline before releasing the GPU slice back to the scheduler (marking the node `degraded` and firing a `hardware_fault` alert if a GPU stays wedged).
   * Logs `exit_classification = 'nccl_deadlock'` and a `deadlock_killed` watchdog alert.

### Atomic Checkpointing & Retention Garbage Collection
* **Atomic Writes:** Every checkpoint writes to `<path>.tmp`, `fsync`s, computes `checkpoint_sha256` + verifies tensor header readability, then atomically renames into place. Never overwrites the last verified checkpoint until the new one is valid.
* **Retention Policy (Prevents Disk Full Crashes):**
  * `frontier_permanent`: promoted frontier models & WSD milestone anchors (never auto-deleted).
  * `milestone`: multi-scale / promoted-lineage checkpoints.
  * `ephemeral`: exploratory runs keep only the latest `keep_ephemeral_checkpoints` (default 2) during training; checkpoints of refuted/pruned runs are auto-GC'd after `gc_refuted_run_checkpoints_after_hours` (default 24h).
  * If node free disk drops below `min_free_disk_gb`, orchestrator pauses new launches, triggers immediate ephemeral GC, and raises a `disk_pressure` alert.

### Live Continuous Resource, Precision, Optimizer & Weight-Space Profiler (<1% Overhead)
1. **NVML Sidecar (`pynvml`, 2s cadence):** SM util, HBM bandwidth %, HBM alloc/reserved, temp, power, clock-throttling bitmask, ECC/XID counters, NVLink/PCIe throughput.
2. **PyTorch Step-Phase & Optimizer Hooks (`reishi-sdk`):**
   * CUDA event timers (`fwd_ms`, `bwd_ms`, `opt_ms`, `comm_wait_ms`, `dataloader_stall_ms`, `checkpoint_pause_ms`), HBM fragmentation (`allocated/reserved`), `torch._dynamo` graph breaks, and all-gather per-rank step time for `straggler_skew_ms`.
   * Per-parameter-group `optimizer_metrics`: `rms_update_norm`, `update_effective_rank`, `grad_update_cos_sim`, `momentum_sign_agreement`, microbatch Gradient Noise Scale (`grad_noise_scale_b_simple`), preconditioner condition spread, Newton-Schulz `ortho_residual_err`, `opt_vram_gb`, and `opt_flops_per_step`.
3. **Numeric Precision Shadow Probe (FP8 / MXFP8 / NVFP4):** Periodically runs a lightweight fixed-batch FP32/BF16 shadow probe to log `precision_metrics` (layer-wise `sqnr_db`, `clip_saturation_frac`, `underflow_zero_frac`, `update_swamping_frac`, `outlier_kurtosis`, and `precision_gap_bpb`).
4. **Weight-Space Spectral & Delta-Trajectory Capture (`weight_spectrum_metrics`):** Every `weight_spectrum_probe_every_n_steps`, logs layer-wise spectral norm, effective/stable rank, heavy-tailed ESD $\alpha$, SAM sharpness proxy, slow-vs-fast gradient energy ratio, trajectory persistence $\cos(\Delta W_t, \Delta W_{t-1})$, and optionally emits compressed rank-$r$ SVD / delta snapshots (`weight_delta_uri`) for training weight-space meta-models (grokking detectors & learned nudgers).
5. **Hardware Validity & Automatic Error/Incident Capture:** Automatically sets `hardware_validity_flag` (`clean | degraded_throttled | degraded_straggler | degraded_io_contention`) AND streams every unhandled exception, pre-flight rejection, `T0_kernel_bench` failure, NCCL deadlock, or live perf anomaly (e.g., high CPU + low tok/s) into `reishi.error_events` with its normalized `error_fingerprint` and live resource snapshot, automatically matching against known `reishi.incidents`.

### Custom Compute Kernel Verification Harness (`T0_kernel_bench`)
Before any custom Triton, CUDA, CuTe, or CUTLASS kernel enters a full training run, it passes a fast (<2 min) standalone harness writing to `kernel_benchmarks`:
1. **Memory Safety (`compute-sanitizer` / `CUDA_LAUNCH_BLOCKING`):** Catches illegal memory accesses and out-of-bounds warps on synthetic/non-power-of-2 shapes before risking multi-GPU nodes.
2. **Forward & Backward Numerical Oracle:** Compares forward outputs and backward gradients (`dQ, dK, dV, dW, dX`) against an FP32/BF16 reference across packed varlen masks, odd sequence lengths, and high-kurtosis outlier inputs (`fwd/bwd_max_abs_err`, `rel_l2_err`, `cos_sim`).
3. **Roofline & Resource Microbenchmark:** Measures `fwd_latency_us`, `bwd_latency_us`, `speedup_vs_baseline`, achieved TFLOP/s & HBM GB/s, `% roofline`, occupancy, register spills, and `vram_delta_mb`.
4. **End-to-End Integration Check:** Passing kernels graduate automatically to a short end-to-end training check verifying `torch.compile` compatibility, realized MFU gain, and zero numerical drift (`M_wallclock > 1.0` with `BPB` non-regression).

### In-Flight Steering, Checkpoint Forking & Safe Weight-Space Nudging
* Cross-OS file/HTTP control IPC channel (with optional POSIX `SIGUSR1` fast-path wakeup via `getattr(signal, "SIGUSR1", None)` so Windows stays 100% supported) supports:
  * **`prune`:** cleanly stops the run, flushes Parquet spool buffers, and frees GPUs within seconds.
  * **`extend_tokens`:** in-place horizon expansion without restarting the process.
  * **`fork_wsd_cooldown`:** atomic checkpoint at next step boundary → spawns child cooldown branch while WSD trunk keeps running.
  * **`apply_weight_nudge` (During or Between Training):** executes a manual, algorithmic (spectral clamp, memorization-subspace prune, SWA/EMA/TIES merge), or weight-space meta-model nudge ($\tilde{W} = W + \Delta W_{\text{nudge}}$) with:
    1. **Atomic Pre-Nudge Shadow Checkpoint** saved before mutating weights.
    2. **Coordinated Optimizer-State Policy (`opt_state_policy`):** `preserve | damp_momentum | reset_target_layers | project_orthogonal` so Adam/Muon momentum does not silently wash out the intervention.
    3. **Immediate Auto-Rollback Guard:** runs an immediate validation probe (`post_0step_val_bpb`); if BPB spikes above `weight_nudge_rollback_bpb_spike`, automatically restores the pre-nudge checkpoint and marks `rolled_back = true` in `reishi.weight_interventions`; otherwise tracks `post_kstep_val_bpb` to verify `survived_opt_washout`.

---

## 3. Parquet-First Lock-Free Telemetry Sink (Local Spool + Tailscale Sync)

DuckDB allows only **one writer per database file**. To eliminate writer-lock crashes across parallel runs, sync daemons, MCP, and the Web UI:
1. **Immutable Parquet Emission (Zero Locks):** `reishi-sdk` writes ZSTD Parquet segments to `telemetry_sync.spool_dir/<run_id>/` using Hive partitioning (`<table_name>/run_id=<run_id>/part_<seq>.parquet`). Training processes **never** open a shared `.duckdb` file.
2. **Non-Blocking Tailscale Flush:** A background daemon uploads finalized Parquet segments to local `local_parquet_root` or remote Tailscale S3/MinIO every `flush_interval_sec` (default 10s) with exponential backoff on Tailnet hiccups.
3. **Spool Backpressure Protection:** If Tailscale is offline and `spool_dir` approaches `max_spool_gb` (default 20 GB), the SDK automatically downsamples high-volume `layer_metrics` while preserving 100% of `step_metrics`, `eval_results`, and `loss_anomalies`.
4. **In-Memory Read-Only DuckDB Queries:** MCP and Web UI open DuckDB in-memory (`:memory:`) and query Parquet partitions directly via `read_parquet(..., hive_partitioning=true)` (local disk or Tailscale S3 `httpfs`).

---

## 4. Mandatory Pre-Flight Gate & Three-Zone Governance

| Check | Exploratory Lane (<60s) | Promotion Lane | What It Prevents |
| :--- | :---: | :---: | :--- |
| **1. Three-Zone Governance Guard** | Required | Required | **Zone A** (`experiments/`, `packages/models/`, `packages/kernels/`, `packages/runtime/`, `stages/`, `recipes/`) runs directly; **Zone B** (probes, surrogates, prompts) routes to `zone_b_replay`; **Zone C** (`evals/{pretrain,general,sft}-eval/`, `tools/check_layering.py`, `flops.py`, `preflight.py`, `schemas/`) is **hard-blocked**. |
| **2. Repo DAG & Static Gate (`model1-recipe`)** | Required | Required | Runs `uv run python tools/check_layering.py`, `uv run ruff check .`, `uv run mypy packages stages tools`, and `uv run pytest` (enforcing PyTorch isolation & no upward imports from `experiments/`). |
| **3. Env Fingerprint & Calibration** | Required | Required | Checks `env_fingerprints` (including `hardware_sku` & `framework_backend`); matching hash → zero A/B control needed; drift → triggers one shared calibration canary. |
| **4. Future-Token Causality Test** | Required | Required | Perturbs token $t+k$ and asserts logits at $\le t$ change by `< 1e-6` — catches subtle attention/data leakage. |
| **5. Kernel Parity (`T0_kernel_bench`)** | On `kernels` / `precision` diffs | Required | Runs `model1.kernels.parity.assert_parity` vs. `packages/kernels/src/model1/kernels/reference/` (`cuda`/`triton`/`pallas`/`tt_metal`) + `compute-sanitizer` + roofline microbench. |
| **6. Finite Gradients & Gradcheck** | 1-step finite check | Full layer check | NaNs, disconnected graphs, zero-grad branches. |
| **7. Determinism Sanity** | 2 identical microsteps | Full seed check | Silent non-determinism breaking Archive-as-Baseline accuracy. |
| **8. $\mu\text{P}$ Width-Invariance** | On arch/attn/opt changes | Required | Verifies activation/update norms hold across `w` vs `2w`. |
| **9. 5-Step FLOP/VRAM/MFU Dry-Run** | Required | Required | Exact canonical FLOPs/step (incl. `loop_recurrence_factor`), OOM headroom, MFU, `kv_or_state_bytes_per_token`. |
| **10. Adversarial Skeptic & Concurrent Rebase** | — | Required | Independent Skeptic audit (`agent_reviews`) + auto-rebase & fast `composition` verification run measuring $\eta_{\text{stack}}$ before graduating winning `experiments/<arch>/` into core `packages/`/`recipes/`. |
