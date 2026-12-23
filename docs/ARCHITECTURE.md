# ReiShI — System Architecture

ReiShI is an open-source, hands-off autonomous AI pretraining and research automation platform designed for compute-constrained labs that maximize **research velocity, compounding inertia, and scientific accuracy**.

---

## 1. North Star & Core Operating Doctrine

### North Star: Shift `BPB ↓ vs. Log FLOPs` Down and to the Left
Every decision across **all compute-multiplier arenas**—`corpus`, `kernels` (Triton/CUDA), `precision_stability` (FP8/MXFP8/FP4), `architecture`, `attention`, `optimizer_schedule` (Muon/SOAP/Shampoo/learned optimizers), `weight_space` (grokking/generalization modeling & weight nudging), `objective_midtrain`, `posttrain_rlvr`, `systems_distributed`, and `harness_rsi`—is evaluated by whether it delivers a **real, verified compute multiplier** ($M_{\text{FLOP}}$, SKU-matched $M_{\text{wallclock}}$, and cross-SKU $M_{\text{dollar}}$) on uncontaminated evaluation suites.

See [docs/RSI_HARNESS_SPEC.md](./RSI_HARNESS_SPEC.md) for the full **two-level RSI architecture**, [docs/MODEL1_INTEGRATION_SPEC.md](./MODEL1_INTEGRATION_SPEC.md) for native integration with [`osailabs/model1-recipe`](https://github.com/osailabs/model1-recipe) & [`huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS), and [docs/CONNECTORS_AND_NOTEBOOKS_SPEC.md](./CONNECTORS_AND_NOTEBOOKS_SPEC.md) for **Colab/Kaggle ephemeral pull-workers, local training boxes, ACP/AGY frontier subscriptions, local model APIs, GitHub/HF connectors, and the built-in Jupyter/Colab notebook workbench**.

### Archive-as-Baseline (Eliminating ~99% of A/B Control Runs)
Traditional ML pipelines burn ~50% of compute re-running paired "A" control baselines alongside every "B" candidate. ReiShI replaces paired A/B tests with **provenance-pinned archived frontier reference surfaces**:
1. **99% Candidate-Only Runs:** Every new run computes an immutable `env_fingerprint` (`hardware_sku`, `container_digest`, CUDA/PyTorch, `dataset_snapshot_id`, `eval_harness_sha`, `dataloader_seed`). When the fingerprint matches a calibrated anchor, the run is scored live against the archived frontier curve and archive-pooled noise model—zero control run required.
2. **1% Shared Calibration Canaries:** When an environment fingerprint drifts (new PyTorch/CUDA, new hardware SKU, new dataset snapshot), ReiShI automatically executes **one shared calibration canary** to verify equivalence or establish a single refreshed anchor reused by all subsequent runs.
3. **Compounding Inertia:** Every verified win merges directly into the frontier branch, updates the continuous reference surface, logs its contribution to the **Compounded Multiplier Waterfall**, and retrains the archive-wide surrogate prior so each research iteration starts sharper than the last.

---

## 2. Deployment Topology: Local-First + Private Tailscale Data Plane

ReiShI is open-source software, while a lab's research archive, telemetry, monorepo evals, and checkpoints stay completely private.

```mermaid
flowchart LR
    subgraph OpenSource["Public Repo: osailabs/ReiShI (Zero Secrets)"]
        SDK["reishi-sdk (PyTorch + NVML)"]
        MCP["reishi-mcp Server"]
        ORCH["reishi-orchestrator"]
        UI["Web Dashboard (Dual Centerpiece UI)"]
    end

    subgraph Compute["Heterogeneous Compute Pools"]
        LOCAL["Local Boxes (Blackwell / RTX / TT p150a)"]
        EPHEM["Ephemeral Pull-Workers (Colab / Kaggle)"]
        SPOOL["Local WAL / Parquet Spool"]
        LOCAL --> SPOOL
        EPHEM -->|"Scoped Worker Lease Token (HTTPS Relay)"| SPOOL
    end

    subgraph Tailnet["Private Tailscale Network (Internal Lab Data & Local LLMs)"]
        PG["Postgres + pgvector (Research Archive)"]
        S3["MinIO / S3 (Immutable Parquet & Artifacts)"]
        DUCK["In-Memory DuckDB (:memory: Read-Only)"]
        LOCAL_LLM["Local Model APIs (vLLM / Ollama)"]
        SEALED["sealed_audit Schema (Human-Only Role)"]
        PG -.->|"Revoked from All MCP Roles"| SEALED
    end

    subgraph Clients["Anywhere Access over Tailscale"]
        AGENT["Autonomous Operators (ACP/AGY Subs + Local LLMs)"]
        HUMAN["Human Monitor + Built-In Jupyter/Colab Workbench"]
    end

    SPOOL -->|"Async non-blocking flush"| S3
    SPOOL -->|"Heartbeats & run state"| PG
    DUCK --> S3
    MCP -->|"reishi_mcp_reader (no sealed_audit)"| PG
    MCP --> DUCK
    ORCH --> LOCAL
    ORCH -.->|"Pull Queue"| EPHEM
    ORCH --> PG
    AGENT <-->|"MCP (Layer 0-3 + Chart Renders)"| MCP
    AGENT -.-> LOCAL_LLM
    HUMAN <--> UI
    UI --> PG
    UI --> DUCK
    UI -->|"Human service role"| SEALED
```

### Two Storage Modes (Zero Code Change)
* **`mode = "local"` (Zero-Ops Open Source Default):** Runs out of the box with local SQLite + DuckDB + local Parquet & artifact directories (`./data/`). Anyone can clone ReiShI and experiment immediately.
* **`mode = "remote"` (Private Tailnet Mode):** Points `config/reishi.toml` (gitignored) at self-hosted Postgres (`pgvector`) and S3/MinIO over Tailscale MagicDNS (`*.ts.net`). Any laptop, workstation, or GPU box on your Tailnet accesses the exact same live archive and dashboards securely, while training nodes buffer locally in `spool_dir` so transient network blips **never** stall or crash a training job.

---

## 3. Dual Centerpiece Front End (Shared by Human & Operator Model)

Both the human reviewer and the autonomous operator model look at the same two primary truth surfaces (rendered as interactive web views and served via MCP `render_frontier_chart()` as crisp PNGs + raw coordinates):

1. **Primary Centerpiece — Compute-Efficiency Frontier (`BPB ↓ vs. Log Pretraining FLOPs / Wallclock`):**
   * Continuous live and historical internal frontier curves (highlighting WSD cooldown drops) anchored at `1×` for the current frontier.
   * External open-weight base models evaluated once on identical uncheatable eval files (`published` vs. `estimated` FLOP markers).
   * Iso-loss horizontal crosshair giving instant visual readout of effective compute multipliers ($M_{\text{FLOP}}$ & $M_{\text{wallclock}}$), paired with the **Compounded Multiplier Waterfall** (`data × arch × optimizer × objective × systems`).
2. **Secondary Centerpiece — Monorepo Log-Perplexity Progression Over Time (`Log-PPL vs. Date`):**
   * Chronological frontier chain + unmerged active experimental frontier marker showing macro research velocity and inertia.
   * Parallel curves for **pretraining monorepo** vs. **held-out evaluation monorepo** (exposing generalization gap immediately).
   * Empirically calibrated horizontal capability-threshold reference bands.

---

## 4. Fully Hands-Off Autonomous Research Loop

Human involvement is strictly **passive monitoring + optional async idea drop-ins** (`idea_inbox`). Agents generate ideas autonomously (from Headroom Attribution and Archive Synthesis), vet every idea against the Research Archive before touching a GPU, execute, archive, and auto-plot results continuously:

```mermaid
flowchart TD
    CTX["Layer 0: get_research_context()<br/>Frontier + Headroom Attribution + Idle GPUs + Optional Idea Inbox"] --> IDEATE["Autonomous Ideation<br/>(Headroom Root Causes + Archive Synthesis + Optional Human Seeds)"]
    IDEATE --> PRIOR["check_idea_prior_art() against Research Archive<br/>Already Done? Closest Precedent? Or Novel?"]
    PRIOR -->|"Already Done"| SKIP["Skip Duplicate & Pivot / Recombine"]
    PRIOR -->|"Closest Precedent Found"| REFINE["Sharpen Hypothesis Using Closest Example<br/>(Avoid Prior Failure Mode / Inherit Tuned Params)"]
    PRIOR -->|"Novel"| GATE["Fast Pre-Flight Gate (<60s Exploratory Lane)<br/>Protected Paths + Causality + GradCheck + Env Fingerprint"]
    REFINE --> GATE
    GATE -->|"Pass"| EXEC["Async Pluggable Runner<br/>Candidate-Only vs. Archived Frontier (T0-T3 Autonomous)"]
    GATE -->|"Fail"| DIAG["Auto-Archive Structured Failure"]
    EXEC --> LIVE["Live In-Flight Scoring + Auto-Plot on Centerpiece Views"]
    LIVE -->|"Clearly losing (past grace + not catching up)"| PRUNE["Auto-Prune + Auto-Archive Negative Result"]
    LIVE -->|"Clearly winning"| EXTEND["Elastic In-Flight Extend / WSD Cooldown Fork"]
    EXTEND --> PROMO["Autonomous Promotion Lane<br/>Rebase + Composition Check + Scale Transfer + Fairness Audit"]
    PROMO --> FRONTIER["Auto-Merge Frontier, Update Reference Surfaces, Waterfall & Live Plots"]
    FRONTIER --> CTX
    PRUNE --> CTX
    DIAG --> CTX
    SKIP --> CTX
```

### Zero-Friction Autonomous Idea-to-Plot Cycle
1. **Self-Directed Ideation (Zero Human Prompting Required):** Agents continuously synthesize new hypotheses from three sources: (a) **Headroom Attribution** (e.g., steepest val-loss domains, worst context-length bucket, roofline bottleneck, starved layers), (b) **Archive Synthesis** (combining prior confirmed mechanisms or resolving a documented failure mode of an earlier experiment), and (c) **Optional Human Seed Ideas** dropped asynchronously into `reishi.idea_inbox`.
2. **Mandatory Prior-Art & Closest-Match Check (`check_idea_prior_art()`):** Before any idea runs, the archive answers one of three outcomes:
   * *Already Done* → skip redundant compute and pivot.
   * *Closest Precedent Found* → inspect exactly how the nearest past attempt was configured and why it succeeded/failed, then refine the new experiment to directly address that gap.
   * *Novel (Neither Exists)* → execute directly, add full provenance + results + verdict to the Research Archive, and **automatically plot** the run on both Centerpiece Views (`BPB vs. Log FLOPs` and `Monorepo Log-PPL`).
3. **Zero Blocking Human Gates by Default:** All compute tiers (`T0` through `T3`) and frontier promotions run end-to-end autonomously within hard orchestrator budget envelopes and automated verification checks. Humans monitor dashboards passively and only intervene if they choose to drop an idea, inspect a critical hardware/sealed-eval alert, or manually override a thread.
4. **Delegated Inner-Loop Tuning & WSD Branching:** Routine LR/WD/warmup/mixture optimization is handed to automated Bayesian/ASHA sweeps and $\mu\text{P}$ transfer; short 10–15% WSD cooldown branches measure decayed `BPB vs. FLOPs` at a fraction of full-run cost.
5. **Hard Sealed-Audit Isolation:** Both `sealed_audit.eval_results` and `sealed_audit.divergence_alerts` are revoked from all MCP/orchestrator DB roles. Only the human dashboard and sealed audit worker access them—making silent benchmark gaming structurally detectable without leaking sealed signals to the operator.

---

## 5. Full-Automation Edge-Case & Resilience Matrix

Designed to survive unattended 24/7 operation without corrupting results, wedging GPUs, or exhausting disk/budget:

| Failure Mode / Edge Case | Architectural Safeguard |
| :--- | :--- |
| **Warm-start vs. blank archive** | `reishi-ingest` backfills existing `osailabs/model1-recipe` experiments, `evals/pretrain-eval/results/`, and `huggingface.co/OSAILABS` models/datasets (`reishi.hf_assets`) before iteration 1; Bayesian shrinkage + Student-$t$ CIs guard any brand-new SKU/scale until $N \ge 10$ runs. |
| **Silent NCCL deadlock / zombie GPUs** | Heartbeat leases + `deadlock_hang_timeout_sec` capture stack dumps, `SIGKILL` entire `worker_pgid`, and verify NVML VRAM reclamation before releasing GPUs. |
| **DuckDB multi-writer lock crashes** | **Parquet-first lock-free ingestion:** training nodes emit immutable Hive-partitioned Parquet segments; MCP & UI query via in-memory read-only DuckDB (`:memory:`). |
| **Tailscale blip / disk full at 3 AM** | Local write-ahead spool flushes asynchronously with backoff, downsamples `layer_metrics` under backpressure, uses atomic checkpoints, and auto-GCs ephemeral/refuted artifacts under `min_free_disk_gb`. |
| **Agent tampers with eval / FLOP code** | **Three-Zone Governance:** Zone A freely evolvable; Zone B replay-verified; **Zone C (TCB)** (`eval/`, `flops.py`, `preflight.py`, `schemas/`) hard-blocked from autonomous edits. |
| **Buggy Triton/CUDA kernel or silent FP8/FP4 drift** | **`T0_kernel_bench`** (`compute-sanitizer` + FP32-ref fwd/bwd oracle + roofline microbench) and **`precision_metrics`** shadow probe (SQNR, underflow/update swamping, outlier kurtosis). |
| **Mid-run weight nudge breaks loss or gets washed out** | Atomic pre-nudge shadow checkpoint + coordinated `opt_state_policy` (`damp_momentum` / `reset_target_layers` / `project_orthogonal`) + immediate auto-rollback guard + $K$-step washout survival tracking (`weight_interventions`). |
| **Unfair optimizer comparisons (wrong LR / hidden cost)** | Automated `opt_lr_sweep` ($\mu\text{P}$ + LR/WD basin width), GNS ($B_{\text{crit}}$) ratio tracking, post-WSD cooldown validation, and explicit optimizer FLOP/VRAM accounting (`optimizer_metrics`). |
| **Attention redesign hides long-ctx / serving cost** | Mandatory multi-length context evals (`4k–64k`) + `kv_or_state_bytes_per_token` inference parity check. |
| **Heterogeneous GPUs distort `M_wallclock`** | SKU-scoped wallclock anchors + cross-SKU `$`-normalized `M_dollar` + tier-to-node routing. |
| **Synthetic flywheel collapse / Goodhart drift** | Dataset `recursion_depth` + `verifier_type` + diversity/entropy floors + periodic BPB-to-downstream `transfer_drift_checks` + Adversarial Skeptic pre-promotion audit. |
| **Late-blooming ideas falsely pruned** | Axis-aware `grace_period_pct` (15–25%) + **level-and-slope gate** (never prune if `frontier_delta_slope < 0`, i.e., catching up). |
| **Hardware throttling corrupts `M_wallclock`** | Continuous profiler tags `hardware_validity_flag`; degraded runs never refute valid algorithmic `M_FLOP` wins. |
| **Parallel runs race to promote** | Promotion pipeline auto-rebases onto latest frontier and runs a fast `composition` verification run measuring $\eta_{\text{stack}}$ before merging. |
| **Colab / Kaggle session drops or quota hits** | Scoped ephemeral lease tokens (zero master secrets), frequent atomic checkpoints, per-account Kaggle weekly quota tracking, and proactive checkpoint handoff 10 min before session expiry. |
| **Operator retries, loops, or subscription limits** | `idempotency_key` prevents duplicate launches; cosine `0.92` loop circuit breaker; role-to-provider fallback routing (`acp_agy` ↔ local vLLM/Ollama) + decoupled orchestrator daemon + `operator_journal` continuity. |
| **Repeat debugging of solved bugs / perf issues** | **Error & Incident Knowledge Base** (`reishi.error_events` + `reishi.incidents` w/ `pgvector` symptom matching): auto-captures every dev/runtime error & perf anomaly, matches live symptoms against past resolved root causes (e.g. dataloader + Triton CPU bottleneck), and logs verified before/after fixes & regression guards. |
| **Tokenizer change or eval suite aging** | Raw `nll_sum` + `byte_count` keep BPB exact across tokenizer swaps; `eval_suites` rotation triggers automated back-evaluation of frontier checkpoints. |
