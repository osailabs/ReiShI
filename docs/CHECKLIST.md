# ReiShI — Master Infrastructure & Research Pipeline Checklist

> **North Star Objective — Maximize Compounded Compute Multiplier (`BPB ↓ vs. Log FLOPs`):**
> Every research decision is graded by how far it shifts our **BPB vs. Pretraining FLOPs** frontier downward and to the left (with wallclock GPU-hours / `$` tracked alongside). As a compute-constrained lab, stacking real, verified compute multipliers across independent axes (data × architecture × optimizer × objective × systems) is the primary lever for training far stronger models per FLOP.
>
> **Core Doctrine — Velocity, Inertia & Accuracy (Archive-as-Baseline):**
> 99% of experiments run **candidate-only** (no redundant A/B control runs), scored in real time against provenance-locked archived frontier curves and archive-pooled variance. Shared calibration canaries run only when environment/stack/dataset fingerprints drift. Every run feeds an archive-wide prior so momentum compounds forward instead of resetting.
>
> **Completion Integrity Rule (Non-Negotiable):**
> An item may ONLY be marked `[x]` when it is **100% implemented end-to-end and verified by real tests**. No simulated graphs, no fake/hardcoded metrics, and no half-baked stub modules.
>
> **Deployment Model — Local-First + Remote Tailscale Storage:**
> Open-source application runs zero-ops locally (SQLite + DuckDB/Parquet) and connects seamlessly to self-hosted Postgres (`pgvector`) + S3/MinIO over private Tailscale MagicDNS so internal research data stays private and accessible anywhere.

---

## 0. Cross-OS Workspace, Layering & Verified Foundation Modules (Waves 1–4 Complete)
- [x] Agent operating manual ([AGENTS.md](../AGENTS.md)) enforcing strict completion honesty, bottom-up DAG, cross-OS discipline, and Zone A/B/C governance
- [x] Cross-OS `uv` Python 3.12+ workspace ([pyproject.toml](../pyproject.toml) + `uv.lock`) with `ruff`, `mypy --strict`, and `pytest` passing on CPU
- [x] Automated bottom-up DAG, heavy-dependency isolation, and cross-OS signal linter ([tools/check_layering.py](../tools/check_layering.py))
- [x] Layer 0 `packages/common` (`reishi-common`): strict Pydantic config loader, canonical enums, SHA-256 env/config/error fingerprinting, canonical FLOP & compute-multiplier math library (`flops.py`), atomic file writes, and Three-Zone path classifier
- [x] Layer 1 `packages/storage` (`reishi-storage`): dual SQLite/PostgreSQL SQLAlchemy 2.0 ORM covering all 31 tables + runtime 3-tier role isolation & physical `sealed_audit` separation; Research Archive CRUD + `check_idea_prior_art()` + `search_archive` + atomic frontier promotion (`archive_repo.py`); Engineering Incident & Error Event Knowledge Base (`incident_repo.py`) with normalized fingerprinting, semantic/regex search, and live telemetry symptom-rule matching; lock-free ZSTD Hive-partitioned Parquet spool writer/flusher + in-memory DuckDB (local & remote S3/MinIO `httpfs`) mounting all 12 tables & 8 views + `sqlglot` AST Layer 3 SQL sandbox; atomic local/S3 artifact store with retention GC; deterministic offline & OpenAI-compat embedders
- [x] Layer 2 `packages/sdk` (`reishi-sdk`): 20-feature permutation-/orthogonal-invariant Grokking Radar + rank-$r$ SVD delta compressor, vectorized BF16/FP8/MXFP8/NVFP4/FP4/BFP8_B precision probe, decomposed NLL + unbiased tie-handled accuracy/MRR + rolling loss-spike detector, optimizer (GNS $B_{\text{simple}}$, Newton-Schulz orthogonality, preconditioner spread) & layer probes, cross-OS `FileSteeringChannel` + rollback-guarded `WeightNudgeGuard`, cross-OS `psutil`/lazy-NVML resource profiler, `TrainingTelemetrySession` + `AsyncTelemetryFlusher` with safe POSIX wakeup signal lifecycle, and lazy-imported PyTorch/JAX step-hook adapters (`framework_hooks.py`)
- [x] Layer 2 `packages/eval` (`reishi-eval`): tokenizer-invariant BPB & monorepo log-PPL + bootstrap CIs + capability threshold detection, continuous low-variance proxies (Brier, normalized answer prob, overflow-free continuous & unbiased `pass@k`), synthetic capability micro-probes (`induction`, `associative_recall`, `state_tracking`, `arithmetic`, `niah_ruler`), heteroscedastic `ArchiveNoiseModel` with Bayesian shrinkage, cross-OS suite manifest verification + n-gram contamination guard, `inference_benchmarks` + pure-NumPy PTQ sensitivity + `4k–64k` attention parity audit, eval suite rotation back-eval planner, native `pretrain-eval` adapter + external benchmark upsert, and `HUMAN_ADMIN`-only `SealedAuditWorker`
- [x] Layer 2 `packages/corpus` (`reishi-corpus`): exact SHA-256 + 64-bit SimHash fuzzy dedup, tokenizer fertility/byte-fallback diagnostics, intra-doc causal packing attention-mask verifier, `CorpusWindowTracker`, synthetic data flywheel model-collapse defense (`FlywheelGuard`), and SQLite WAL `BadBatchForensicsIndex`
- [x] Layer 2 `packages/connectors` (`reishi-connectors`): `model1-recipe` filesystem/git/kernel/eval scanner, Hugging Face Hub (`OSAILABS`) paginated client + model-card/publish & dataset streaming specs (`hf_publish.py`), GitHub automation connector (`github_connector.py`), external arXiv/GitHub literature ingester & distiller (`literature_feed.py`), ACP/AGY CLI & OpenAI-compat provider router with rate-limit failover, and HMAC-SHA256 ephemeral Colab/Kaggle worker lease & quota manager
- [x] Layer 3 `packages/orchestrator` (`reishi-orchestrator`): pluggable `RunnerAdapter` protocol, Pre-Flight & Three-Zone Gate (future-token causality perturbation test, finite-grad/determinism/$\mu\text{P}$ checks, Zone B replay gate), hard multi-level `BudgetEnforcer`, deadlock/startup-hang detector & cross-OS `kill_process_tree` reaper, v0 `BareMetalRunnerAdapter`, Archive-as-Baseline `fit_power_law_frontier` + `evaluate_scaling_decision`, Frontier Headroom Attribution engine, `T0_kernel_bench` harness, Bayesian Ridge `ArchiveSurrogatePrior` + thread saturation detector, ASHA/BO `OptLrSweepController` (`lr_basin_width_log10`) + `PortfolioCoordinator`, `HeterogeneousPoolRouter` + `CalibrationCanaryManager`, two-lane & midtrain/RLVR lifecycle planner, WSD/Skeptic/$\eta_{\text{stack}}$ `PromotionPipeline` + JSONL RL trajectory export, second-order $O_n \to O_{n+1}$ `OperatorEvaluationEngine` + offline archive replay, `TransferDriftMonitor` + regression matrix + `MetaEfficiencySnapshot`, 5-role `MultiAgentOrchestrator`, and decoupled `ReishiDaemon`
- [x] Layer 3 `packages/mcp` (`reishi-mcp`): official MCP v2 `MCPServer` (`stdio` + `streamable-http`) enforcing `MCP_READONLY`/`MCP_OPERATOR` isolation, all 33 Layer 0–3 & control tools (`get_research_context`, `check_idea_prior_art`, `search_incidents`, `query_metrics_sql`, idempotent writes), and headless Matplotlib PNG + JSON `render_frontier_chart`
- [x] Layer 3 `packages/api` (`reishi-api`): thin FastAPI REST/SSE backend serving Centerpiece Views 1 & 2, 5-axis multi-run comparison, spike/bad-batch anomaly forensics, headroom/meta-efficiency overview, Archive/Idea Inbox/Incident CRUD, `HUMAN_ADMIN`-gated `sealed_audit` endpoints, scoped Colab/Kaggle `EphemeralWorkerRelay`, and persistent nbformat 4.5 `NotebookWorkbenchService`
- [x] Layer 4 `packages/cli` (`reishi-cli`) + `notebooks/` + `infra/` + `web/`: `reishi init`, `doctor`, `check`, idempotent warm-start `ingest`, `serve`, `mcp`, `daemon`; 1-click Colab/Kaggle/Workbench `.ipynb` templates; self-hosted Postgres (`pgvector`) + MinIO + Tailscale Compose stack (`infra/docker-compose.tailnet.yml`); and Vite + React + TypeScript + Tailwind + ECharts Dual Centerpiece SPA (`web/`) with interactive Frontier Experiment Drawer, Multi-Run Comparator, and Spike Forensics Inspector

## 1. Unified Data Backbone, Local-First/Tailscale Sync & MCP Access Layer
- [x] Config separation & example template ([config/reishi.example.toml](../config/reishi.example.toml)) supporting `local` and remote `Tailscale` modes with zero committed secrets
- [x] Research Archive PostgreSQL + `pgvector` schema ([schemas/postgres/001_research_archive.sql](../schemas/postgres/001_research_archive.sql)) with role-level `sealed_audit` isolation & `reishi.hf_assets`
- [x] High-frequency DuckDB/Parquet columnar telemetry schema ([schemas/analytics/001_telemetry_tables.sql](../schemas/analytics/001_telemetry_tables.sql))
- [x] MCP tool contracts & progressive-disclosure spec ([docs/MCP_SPEC.md](./MCP_SPEC.md))
- [x] `osailabs/model1-recipe` & Hugging Face (`OSAILABS`) integration spec ([docs/MODEL1_INTEGRATION_SPEC.md](./MODEL1_INTEGRATION_SPEC.md))
- [x] **Warm-start backfill ingester (`reishi ingest`):** imports existing `model1-recipe/experiments/*`, RFCs, `architecture.png` diagrams, `evals/pretrain-eval/results/`, and `huggingface.co/OSAILABS` models/classifiers/datasets (`OSAILABS/model1-quality-classifier-v1`, `OSAILABS/SIAN`, `OSAILABS/model1-pretrain-*`, `OSAILABS/model1-primer-v1`) so the archive starts warm on Day 1
- [x] Universal provenance keys wired through SDK & storage adapters (`experiment_id`, `run_id`, `step`, `dataset_snapshot_id`, `git_sha`, `container_digest`)
- [x] Dual storage adapter implementation: local SQLite/DuckDB mode + remote Tailscale Postgres (`pgvector`) / S3-backed DuckDB (`httpfs`) mode with 3-tier DB role separation (`reishi_mcp_reader`, `reishi_mcp_operator`, `reishi_human_admin`)
- [x] **Parquet-first lock-free ingestion & local spool:** training nodes write immutable Hive-partitioned Parquet segments to local spool (with backpressure downsampling under `max_spool_gb`) and flush asynchronously over Tailscale; MCP & UI query via read-only in-memory DuckDB (zero writer-lock crashes)
- [x] Progressive-disclosure MCP server implementation (with `idempotency_key` on all writes + duplicate-idea cosine circuit breaker):
  - [x] **Layer 0 (Complete Context Snapshot):** single `get_research_context()` call returning a token-efficient, decision-ready brief (frontier state, headroom attribution, active trajectories, cluster/disk/budget capacity, optional `idea_inbox`, `operator_journal` continuity notes, saturation alerts)
  - [x] **Layer 1 (Digests, Prior-Art, Incidents & Visuals):** `get_frontier_state`, `get_run_digest`, `check_idea_prior_art()` (mandatory exact-match / closest-precedent / novel check), `search_archive`, `search_incidents()` (semantic + fingerprint lookup of past bugs/perf fixes), and `render_frontier_chart()` (high-contrast PNG renders + exact coordinates for multimodal operator models)
  - [x] **Layer 2 (Drill-downs):** `compare_runs`, `inspect_resource_profile`, `inspect_kernel_benchmark`, `inspect_precision_health`, `inspect_weight_space`, `inspect_optimizer_dynamics`, `inspect_anomaly`, `query_corpus`, `evaluate_scaling_decision`
  - [x] **Layer 3 (Escape hatch):** read-only `query_metrics_sql` (AST guard + timeout + row/byte caps)
- [x] Zero-boilerplate auto-logging & `operator_journal`: diffs, provenance, configs, archive drafts, and operator continuity notes preserved across restarts/model swaps

## 2. Research Archive
- [x] Full CRUD API + fast MCP access
- [x] **Mandatory Prior-Art & Closest-Match Engine (`check_idea_prior_art`):** compares any new idea against the archive to detect already-attempted ideas, return the closest historical example + diagnosis to refine the design, or approve truly novel runs (`novel | refines_precedent | retest_on_new_frontier | composition`)
- [x] **Optional Async Idea Inbox (`reishi.idea_inbox`):** lets agents self-generate ideas (from headroom attribution & archive synthesis) while allowing humans to drop optional seed ideas anytime without blocking the loop
- [x] Causal experiment graph (DAG): parent baseline ID + minimal diff (code, arch, hyperparams, mixture, parallelism) + confounded-run flag
- [x] Structured scientific record: hypothesis → quantitative prediction → observed delta → verdict (`confirmed | refuted | inconclusive | invalid | superseded`) → diagnosis
- [x] First-class negative results & failure-mode index (what failed, at what scale, and why)
- [x] Pareto frontier tracker (quality vs. FLOPs vs. wallclock vs. inference memory) & hyperparam coverage map
- [x] **Continuous frontier reference surfaces:** interpolated baseline curves across tokens, FLOPs, wallclock, model size, and domain so any candidate run at any step is scored instantly with zero paired control run
- [x] **Archive-wide meta-model / surrogate prior:** trained continuously over all historical runs to predict loss, MFU, stability, and compute multipliers before spending GPUs (compounding research inertia)
- [x] **Persistent research momentum state:** active threads, open conjectures, partially validated mechanisms, and ranked high-EV backlog carried seamlessly across iterations
- [x] **Engineering Error, Incident & Resolution Knowledge Base (`reishi.incidents` & `reishi.error_events`):**
  - [x] Auto-captures every error, crash, stack trace, pre-flight rejection, and live perf anomaly (e.g., high CPU + low tok/s) with normalized `error_fingerprint` and live resource snapshot
  - [x] Full CRUD + `pgvector` semantic & quantitative-signature lookup (`search_incidents()`) recording symptoms, investigation notes, root cause, resolution patch, verified before/after metric impact, recurrence count, and regression `prevention_guard`
  - [x] Automatic live matching surfacing known past fixes directly inside `get_research_context()` and the human audit UI
- [x] User-facing front end to audit, filter, annotate, and override archive entries & engineering incidents

## 3. Training & Optimization Telemetry (`packages/sdk`)
- [x] **Decomposed NLL & information-theoretic signals:** train vs. per-domain val loss/BPB, token-position buckets, tail percentiles (p50/p90/p99), predictive entropy $H(p)$ & calibration gap ($H(p)-\text{NLL}$), decision-token vs. boilerplate NLL, in-context learning slope ($\partial \text{NLL}/\partial\log\text{pos}$), top-1/top-5 acc & MRR, logit `z-loss`, excess RHO/learnability loss, memorization canary NLL, and auxiliary/MoE/MTP losses
- [x] Loss spike detector: count, magnitude, recovery steps, step/batch ID, and cause attribution (data vs. optimizer/numerics)
- [x] Layer-wise, attention, MoE & looped-depth internals: per-component grad norms, clip rate, update-to-weight ratio ($\|\Delta W\| / \|W\|$), weight norms, residual-to-branch norm ratio, layer-to-layer cosine/CKA, attention sink mass / head entropy / mean attended distance, MoE router flip rate, and looped-depth per-pass residual delta & early-exit NLL (`SeedV0Model` `R=4`)
- [x] Activation & attention stability: activation outliers, `max_attn_logit`, dead neurons/experts, representation collapse indicators
- [x] **Deep optimizer research telemetry (`optimizer_metrics`):** per-param-group (`2d_hidden|attn_qkv|mlp|embed|lm_head|norm_1d|router`) `rms_update_norm`, `update_effective_rank`, `grad_update_cos_sim`, `momentum_sign_agreement`, continuous Gradient Noise Scale ($B_{\text{crit}}$) & `batch_to_gns_ratio`, preconditioner condition spread, Newton-Schulz `ortho_residual_err`, `opt_step_ms`, `opt_vram_gb`, `optimizer_state_bytes_per_param`, and `opt_flops_per_step`
- [x] **Weight-space spectral, trajectory & Grokking Radar telemetry (`weight_spectrum_metrics`):** 1-to-1 superset of `model1-recipe`'s 20 width-/permutation-invariant features (`GROKKING_RADAR_SPEC.md`: norm/velocity/$\Delta^2\|W\|_F$, $\sigma_1$, $\text{srank}$/$\Delta\text{srank}$, spectral gaps/entropy, ESD $\alpha$, kurtosis/sparsity, $g_{\text{slow}}/g_{\text{fast}}$, $\cos(W, g)$, adjacent-layer subspace alignment, specialization entropy) + SAM sharpness & compressed rank-$r$ SVD/delta snapshots (`weight_delta_uri`)
- [x] **Numeric precision & quantization telemetry (`precision_metrics`):** periodic FP32/BF16 shadow probe logging layer-wise `sqnr_db`, `clip_saturation_frac`, `underflow_zero_frac`, `update_swamping_frac`, `outlier_kurtosis` ($\max|x|/\text{RMS}(x)$), block-scale exponents, and `precision_gap_bpb` for BF16/FP8/MXFP8/NVFP4/`BFP8_B`/stochastic-rounding research
- [x] **Custom compute kernel parity & microbench harness (`T0_kernel_bench` / `kernel_benchmarks`):** hooks directly into `model1.kernels.parity.assert_parity` (`cuda`, `triton`, `pallas`, `tt_metal`) vs. `packages/kernels/src/model1/kernels/reference/` + `compute-sanitizer` bounds check + latency/TFLOPs/HBM roofline %, occupancy, register spills, and VRAM delta

## 4. Continuous System Resource Profiling (`packages/sdk` + Runner Sidecar)
- [x] Live step-aligned compute & compilation profile: GPU SM / Tensor Core / TPU MXU / Tenstorrent Tensix util, MFU/HFU, kernel gaps, `jit_compile_sec`, `torch.compile` graph breaks/recompiles
- [x] **Full-stack memory & bus bandwidth profile:** HBM alloc/reserved/frag + achieved `hbm_read_gbps`/`hbm_write_gbps`, L2 cache hit %, PCIe `H2D`/`D2H` GB/s (critical for MoE/optimizer offload), roofline classification (`compute | memory | comm | io`)
- [x] **Distributed & fabric bandwidth profile:** NVLink / IB / TPU ICI / Tenstorrent NoC GB/s, per-op collective `algbw` & `busbw` (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`), compute-comm overlap % (`comm_hidden_overlap_frac`), and straggler rank delta
- [x] **Storage, dataloader pipeline & WAN/Tailscale bandwidth:** NVMe read/write MB/s, page-cache hit %, CPU tokenization/decompression `tok/s/core`, per-stage pipeline latency (`fetch → decompress → classifier → tokenize → pack → h2d`), checkpoint pause latency, and Tailscale/S3/HF Hub streaming MB/s & RTT
- [x] **Hardware health, energy & cluster goodput (`cluster_goodput_windows`):** temps, power/clock throttling, ECC/XID errors, `hardware_validity_flag`, energy efficiency (`joules_per_token`, `tflops_per_watt`, `tok_per_sec_per_watt`), true cluster goodput % (training vs. JIT/checkpoint/eval/idle/failed), free GPUs, and free disk GB

## 5. Scaling, Compute-Multiplier & Decision Engine (North Star Core)
- [x] Canonical FLOP & Compute-Multiplier mathematical specification ([docs/FLOP_AND_MULTIPLIER_SPEC.md](./FLOP_AND_MULTIPLIER_SPEC.md))
- [x] **Day-0 Cold-Start Bootstrap & Bayesian Variance Shrinkage:** initial WSD trunk + baseline seeds establish `frontier-v001`, blending conservative prior $\sigma_0$ with observed variance (Student-$t$ CIs) until $N \ge 10$ historical runs accumulate
- [x] **Canonical FLOP accounting:** exact active FLOPs per token (including quadratic attention, MoE active experts/routing, MTP heads) — tracking both **Direct Training FLOPs** and per-token-amortized **All-In FLOPs** (+ direct run-specific distillation/sweep overhead)
- [x] Three-axis phase-matched alignment against archived frontier surfaces (`stable_trunk` vs. `decayed`): **iso-FLOP** (primary), **iso-wallclock GPU-hours/$**, and **iso-token** — tagged with $(N_{\text{active}}, N_{\text{total}}, D/N_{\text{active}})$ compute-optimality metadata
- [x] **WSD trunk + cooldown-branch protocol:** train one shared Warmup-Stable trunk and fork short decay branches at `0.1x, 0.25x, 0.5x, 1x` to trace the full decayed BPB-vs-FLOPs curve and test mid-training/data/schedule ideas at ~10–15% of full-run cost
- [x] **Slope-aware live in-flight scoring & grace period:** compare active runs against the archived frontier envelope in real time; enforce axis-aware `grace_period_pct` (15–25%) and prune only when both level (`z > z_kill`) AND slope (`delta_slope >= 0`, not catching up) fail so late-bloomers aren't falsely killed
- [x] Triple compute-multiplier calculator: $M_{\text{FLOP}}$, **SKU-matched** $M_{\text{wallclock}}$, and **cross-SKU** $M_{\text{dollar}}$ with confidence intervals derived from baseline fit uncertainty + **shrunk archive-pooled variance** (including explicit kernel/precision throughput-vs-quality rule and hardware-confounded flag)
- [x] **Attention & architecture multi-length parity audit:** mandates `4k/16k/32k/64k` position-bucket + retrieval probes and `kv_or_state_bytes_per_token` logging so sparse/linear/MLA/SSM redesigns cannot hide long-context collapse or serving blowup
- [x] **Fair optimizer benchmarking protocol (`opt_lr_sweep`):** automated $\mu\text{P}$ coordinate check + 1D/2D LR/WD sweep (recording `lr_basin_width_log10`), GNS/$B_{\text{crit}}$ tagging, post-WSD cooldown verification, and full optimizer FLOP/VRAM accounting
- [x] **Weight-space intervention & washout-survival audit (`weight_interventions`):** measures both 0-step and $K$-step post-nudge validation BPB to verify `survived_opt_washout` and true generalization gain (amortizing meta-model training overhead into `all_in_flops`)
- [x] **Shift vs. slope classifier:** fit $L(C)$ across scales to distinguish **constant-factor horizontal shifts** (`constant`), **scaling-exponent gains** (`expanding` — highest-priority crown jewels), and **small-scale mirages** (`decaying` → kill)
- [x] **Compounded Multiplier Waterfall & Interaction Tracker:** decompose cumulative gain from Day-1 baseline across axes (data × architecture × optimizer × objective × systems) and measure stacking efficiency when wins are combined
- [x] Baseline fairness audit (verifies matched LR tuning, token horizon, $(N, D)$ optimality, and cooldown/decay schedule against the archived reference)
- [x] Information-gain scaling policy (explicit signals for *kill* vs. *extend tokens in-flight* vs. *scale params/context* vs. *promote* — triggering a confirmation seed *only* when a candidate lands in the narrow ambiguous band)
- [x] Geometric compute ladder (`T0_probe` → `T1_proxy` → `T2_sweep` → `T3_validation`)

## 6. Pre-Flight Verification, Provenance & Anti-Leakage Harness
- [x] Pre-Flight Verification Gate & Runner protocol specification ([docs/RUNNER_SPEC.md](./RUNNER_SPEC.md))
- [x] **Three-Zone Governance & `model1-recipe` CI Guard:** Zone A freely editable; Zone B routed to `zone_b_replay`; Zone C (`evals/{pretrain,general,sft}-eval/`, `tools/check_layering.py`, `flops.py`, `preflight.py`, `schemas/`) hard-blocked; auto-runs `uv run python tools/check_layering.py`, `ruff`, `mypy`, and `pytest`
- [x] **Environment fingerprint & calibration canary:** pin `hardware_sku`, `container_digest`, CUDA/PyTorch, `dataset_snapshot_id`, `eval_version`, and `dataloader_seed` — matching fingerprint = zero control run needed; drift detected = auto-run one shared calibration canary to verify equivalence or refresh one shared anchor for all future runs
- [x] Mandatory gate before GPU allocation: unit tests, `gradcheck`, determinism/repro check
- [x] Automated **causal / future-token leakage test** (perturbation check)
- [x] $\mu\text{P}$ / width-transfer invariance check for architectural or optimizer changes
- [x] Short FLOP, peak-VRAM, and throughput dry-run profiler (plus inference KV-cache / decode-cost proxy)
- [x] Isolated git worktree/branch execution per experiment with immutable provenance tagging

## 7. Evaluation Engine (Uncheatable, Monorepo & Sealed Audit)
- [x] **Native `evals/` submodule wrapping (`pretrain-eval`, `general-eval`, `sft-eval`):** wraps OSAI Labs' existing `pretrain-eval` (`CustomModelAdapter`, `bpb_domains`, `pretrain_fast`, checkpoint sweeps), `general-eval`, and `sft-eval` directly as Zone C instead of reimplementing eval runners
- [x] **Uncheatable / rolling-fresh eval suite & rotation back-eval:** versioned post-cutoff suites (`reishi.eval_suites`) scored in tokenizer-invariant **BPB** (storing raw `nll_sum`, `byte_count`, `token_count`), with automated back-evaluation of frontier checkpoints whenever a suite rotates
- [x] **External base-model benchmark registry:** run open-weight reference models once per eval suite and cache their BPB + pretraining FLOPs (tagged `published` vs. `estimated`) for honest external frontier positioning
- [x] **Monorepo log-perplexity & BPB evaluator:** deterministic log-PPL + tokenizer-invariant BPB over versioned **pretraining monorepos** and **held-out evaluation monorepos** (file-level + cross-file repo-context scoring, tracking the pretrain-vs-eval generalization gap)
- [x] **Empirical capability-threshold calibration:** map concrete downstream capability milestones to monorepo log-PPL / BPB threshold bands
- [x] Continuous low-variance proxies (log-likelihood, normalized answer probability, Brier score, continuous pass@k)
- [x] Cheap synthetic capability micro-probes (induction, associative recall, state tracking, arithmetic, long-context NIAH/RULER)
- [x] **Archive-pooled empirical noise model** (heteroscedastic variance by scale, domain, and step learned across past runs + bootstrap CIs — avoids routine multi-seed overhead)
- [x] Train/eval contamination & n-gram overlap checker
- [x] **Inference, serving & PTQ sensitivity benchmarks (`inference_benchmarks`):** prefill TTFT, decode TPOT & tok/s, arithmetic intensity (FLOPs/Byte), KV-cache GB across batch sizes & context lengths (`4k–128k`), plus Post-Training Quantization BPB/NLL drop (`FP8`, `INT8`, `NVFP4`, `INT4`)
- [x] **Sealed holdout eval suite** (`sealed_audit` schema, DB-role-isolated from MCP) surfaced only on human dashboard & watchdog

## 8. Corpus Analytics & Data Feedback (`packages/corpus`)
- [x] Realized token mixture & epoch/repetition tracking per training window
- [x] Quality & structural distributions: classifier scores, reference-model perplexity bands, exact/fuzzy dedup rates
- [x] Tokenizer diagnostics: fertility, bytes/token per domain, byte-fallback rate
- [x] Packing & context diagnostics: truncation rate, doc-length distribution, intra-doc attention mask verification
- [x] Data-to-loss attribution: per-domain val-loss slopes & proxy/mixing-law sensitivity gradients
- [x] **Synthetic Data Flywheel & Model-Collapse Defense:** track `generator_model_run_id`, `recursion_depth` ($g=0,1,2\dots$), `verifier_type` (`execution_verified | formal_proof | heuristic | unverified`), `real_token_frac` floor, and lexical/semantic/tail-entropy diversity vs. organic ground truth
- [x] Bad-batch forensics: instant lookup of offending document/shard IDs for spike steps

## 9. Research & Pretraining Data-Analysis Front End (`web/` — Human + Multimodal Operator View)
- [x] **Centerpiece View 1 (Primary North Star) — Compute-Efficiency Frontier Plot (BPB vs. Log Pretraining FLOPs / Wallclock):**
  - [x] Continuous live & historical internal frontier curves (clearly showing progression & WSD cooldown drops) relative to `1x` anchor
  - [x] External base-model scatter overlay (`published` vs. `estimated` FLOP markers) evaluated on identical uncheatable eval files
  - [x] Iso-loss horizontal crosshair projecting instant effective compute multipliers ($M_{\text{FLOP}}$ and $M_{\text{wallclock}}$) against both internal history and external models
  - [x] **Compounded Multiplier Waterfall panel:** cumulative multiplier since Day 1 broken down by axis (data, arch, optimizer, objective, systems) and Direct vs. All-In FLOP toggle
- [x] **Centerpiece View 2 — Monorepo Log-Perplexity Progression Plot (Log-PPL vs. Calendar Date / Generation):**
  - [x] Chronological frontier chain + unmerged internal/active frontier marker showing macro research velocity & compounding inertia
  - [x] Pretraining monorepo vs. held-out evaluation monorepo curves (with generalization-gap delta)
  - [x] Horizontal capability-threshold reference bands + frontier target zone
- [x] **Auto-plotting pipeline:** every live and completed experiment automatically lands on Centerpiece Views 1 & 2 (with Frontier-only / All-runs / Axis filters and clickable points opening the full Archive experiment & prior-art card)
- [x] **Operator visual mirror:** server-side chart renderer exporting both centerpiece views as crisp PNGs + underlying JSON via MCP
- [x] Multi-run comparison drill-downs (switchable X-axis: steps, tokens, FLOPs, wallclock)
- [x] Live & historical continuous resource-profile visualizations (MFU, HBM, comm skew, stragglers, dataloader stalls)
- [x] Anomaly & spike inspector (linked loss spike → layer grads → hardware state → offending batch docs)
- [x] **Meta-modeling & built-in Jupyter/Colab notebook workbench (`web/` + `reishi.notebooks`):** interactive cell notebook embedded right inside the front end (backed by local, Tailscale GPU, or Colab/Kaggle kernels with pre-wired `reishi.duckdb()`, `reishi.archive()`, and `reishi.load_checkpoint()`), supporting corpus meta-models, Grokking Radar / weight-space prototyping, agent-executable notebook probes (`nbclient`), and `.ipynb` attachment to archive entries

## 10. Pluggable Experiment Orchestrator, Scheduler & Human Governance (`packages/orchestrator`)
- [x] Pluggable `RunnerAdapter` protocol + **v0 bare-metal JAX + PyTorch (`torchrun`) GPU adapter** (future adapters: Google TPU-VM/`Pallas`, Tenstorrent `p150a`/`tt_metal`, Slurm, Ray, K8s, SkyPilot), running as a **decoupled daemon** unaffected by operator LLM outages
- [x] Hard multi-level budget envelopes (`reishi.budget_policies`: per-run, per-sweep, max parallel arms, per-thread, rolling 24h/7d GPU-hour caps) enforced strictly inside the orchestrator
- [x] **Deadlock detection & zombie GPU reaper:** heartbeat leases + `deadlock_hang_timeout_sec` capture stack dumps, `SIGKILL` entire `worker_pgid`, and verify NVML VRAM reclamation before releasing GPUs
- [x] **Atomic checkpointing & disk/artifact GC:** `.tmp → fsync → SHA-256 verify → atomic rename`, retention policies (`ephemeral | milestone | frontier_permanent`), auto-GC of refuted checkpoints & old worktrees under `min_free_disk_gb`
- [x] **Two-lane execution rigor:** ultra-fast candidate-only exploratory lane (<60s pre-flight) vs. strict promotion lane (scale-transfer check, full evals, fairness audit; confirmation seed *only* if within ambiguity band)
- [x] **Async non-blocking execution & event stream:** agent reacts to milestones/prunes/completions/idle-GPUs instead of blocking serially on single runs
- [x] **In-flight elastic extension, checkpoint forking & safe weight-space nudging (`steer_run`):** extend winners in place, branch WSD cooldowns mid-run, or apply mid-run/between-run weight nudges (`apply_weight_nudge`) with atomic pre-nudge checkpoints, coordinated `opt_state_policy`, and instant BPB-spike auto-rollback
- [x] Automated early-stopping / pruning against archived frontier envelopes (respecting grace period + slope gate, with logged diagnostic reason)
- [x] **Forward-compounding promotion & concurrent rebase pipeline:** auto-rebases parallel winners onto the latest frontier branch, runs a fast `composition` verification run measuring $\eta_{\text{stack}}$, then atomically updates frontier branch, `frontier_anchors`, and `multiplier_waterfall`
- [x] Watchdog & circuit-breakers: budget anomalies, stragglers, deadlocks, disk pressure, stagnant frontier, duplicate-idea looping, protected-path attempts, and human-only dev-vs-sealed eval divergence (`sealed_audit.divergence_alerts`)
- [x] **100% hands-off autonomous default:** all tiers (`T0`–`T3`) and frontier promotions run end-to-end without blocking human approval gates (human dashboard is passive monitoring + optional async idea drop-in / manual override; opt-in approval gating remains configurable in `reishi.toml` if ever desired)

## 11. Anti-Bottleneck & High-Velocity Research Engine (Defeating Endless A/B Loops)
- [x] **Frontier Headroom Attribution Report:** continuous breakdown of *where* current performance is bottlenecked (systems roofline gap, optimization/LR/layer starvation, saturating vs. high-slope data domains, long-context/representation/eval failure clusters)
- [x] **Delegated Inner-Loop Tuning:** automated Bayesian/surrogate/ASHA sweeps and $\mu\text{P}$ LR transfer handle routine hyperparam & mixture tuning automatically
- [x] **Parallel Portfolio & Multi-Armed Experiment Primitives:** launch diverse candidate batches in parallel with Successive Halving / Hyperband auto-pruning + orthogonal batch-integration runs
- [x] **Zero-Run / 1-Minute Analytical Probes:** static FLOP/VRAM/roofline estimators, single-checkpoint mechanistic diagnostics (layer ablation/CKA, logit lens, eval error clustering, data-influence scoring)
- [x] **Diminishing-Returns & Hill-Climbing Detector:** tracks marginal gain per GPU-hour per research axis and exploration-vs-exploitation ratio, explicitly surfacing when a thread is saturated

## 12. Second-Order RSI, Multi-Agent Roles, Full Lifecycle & Anti-Goodhart (`docs/RSI_HARNESS_SPEC.md`)
- [x] Full RSI harness specification ([docs/RSI_HARNESS_SPEC.md](./RSI_HARNESS_SPEC.md))
- [x] **Second-order operator evaluation & shadow replay (`operator_versions` / `operator_evals`):** track hit rate, prediction calibration MAE, diagnosis-to-fix rate, research ROI, and offline archive replay before promoting $O_n \to O_{n+1}$ (including self-bootstrapped internal models)
- [x] **Verifiable RSI trajectory export:** export `(context_snapshot → prior_art_check → diff → verified M_FLOP/M_wallclock reward → diagnosis)` episodes as RL/SFT training data for future research agents
- [x] **Adversarial multi-agent role separation (`agent_reviews`):** Architect, Implementer/Kernel Engineer, **Adversarial Skeptic** (mandatory pre-promotion audit), Data/Corpus Scientist, and Portfolio Strategist over shared MCP plane
- [x] **Full capability lifecycle (`midtrain_anneal` & `posttrain_rlvr`):** WSD annealing, progressive long-context extension, and execution-verified RLVR feeding the synthetic data flywheel
- [x] **External frontier ingestion (`external_literature_feed`):** automated arXiv/blog/kernel/open-weights watcher distilling candidate ideas into `idea_inbox` (via `check_idea_prior_art()`) and queuing new open base weights into `external_reference_models`
- [x] **Long-horizon Goodhart & transfer-drift monitor (`transfer_drift_checks`):** periodic Spearman correlation between `uncheatable_bpb`/`monorepo_eval_log_ppl` and execution-verified downstream tasks + multi-axis capability regression matrix
- [x] **Meta-efficiency & RSI compounding telemetry (`meta_efficiency_snapshots`):** track $\Delta \log M / \text{week}$, $\Delta \log M / \$1\text{k}$, Research Overhead Ratio, and operator API spend vs. realized compute multiplier
- [x] **Heterogeneous GPU pool routing:** route `T0_kernel_bench` / `T0_probe` / `T1_proxy` onto exploratory SKUs while reserving flagship nodes for `T2`/`T3`/WSD trunks, unified via `M_FLOP` and cross-SKU `M_dollar`

## 13. Compute Connectors, Model Providers & Notebook Integration (`docs/CONNECTORS_AND_NOTEBOOKS_SPEC.md`)
- [x] Connectors, model providers & notebook workbench specification ([docs/CONNECTORS_AND_NOTEBOOKS_SPEC.md](./CONNECTORS_AND_NOTEBOOKS_SPEC.md))
- [x] **Ephemeral pull-worker connectors (Google Colab & Kaggle):** outbound HTTPS relay + short-lived run-scoped worker lease tokens (zero master secrets in notebooks), frequent atomic checkpointing, Kaggle weekly GPU/TPU quota tracking, and proactive checkpoint handoff 10 min before session expiry
- [x] **Bootstrap & analysis notebooks (`notebooks/`):** ready-to-launch `reishi_colab_worker.ipynb`, `reishi_kaggle_worker.ipynb`, and `reishi_research_workbench.ipynb`
- [x] **Pluggable AI provider layer (`reishi.model_providers`):** first-class **ACP / AGY frontier subscription adapters** (Antigravity, Claude Code, Codex, Gemini CLI, OpenCode) + **local OpenAI-compatible model APIs** (vLLM, SGLang, Ollama, `llama.cpp` over localhost/Tailscale) + role-to-provider fallback routing & subscription rate-limit backoff
- [x] **External service connectors:** bidirectional **Hugging Face** (`OSAILABS` backfill, dataset streaming, classifier loading, `hf_publish`) and **GitHub** (`osailabs/model1-recipe` worktrees, frontier graduation branches/PRs, CI status, literature repo watcher)
- [x] **Built-in Jupyter / Colab notebook workbench:** embedded notebook UI + Jupyter Kernel Gateway supporting local/Tailscale/Colab kernels and agent-run analytical probe notebooks saved in `reishi.notebooks`
