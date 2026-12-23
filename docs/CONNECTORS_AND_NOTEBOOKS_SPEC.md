# ReiShI — Compute Connectors, Model Providers & Built-In Notebook Workbench Spec

To maximize research output on a lean budget, ReiShI treats **compute, AI operator backends, external services, and interactive notebooks** as clean pluggable connectors—allowing a single RSI control plane to harness local bare-metal hardware, ephemeral Colab/Kaggle accelerators, local model APIs, and frontier ACP/AGY agent subscriptions seamlessly.

---

## 1. Pluggable Compute Connectors (Push vs. Ephemeral Pull-Workers)

Ephemeral notebook runtimes (Google Colab, Kaggle) sit behind NAT, lack inbound SSH, carry strict session timeouts (`9–12h`) or weekly GPU/TPU quotas (`30h/wk` on Kaggle), and can be preempted at any time. ReiShI supports **two unified dispatch modes** behind `RunnerAdapter`:

| Connector | Dispatch Mode | Typical Accelerators | Best Workload Tiers | Key Safeguards |
| :--- | :--- | :--- | :--- | :--- |
| **Local Training Systems** (`bare_metal_jax_torch`, `tenstorrent`) | **Push** (local / Tailscale SSH) | RTX 5060/5090, Blackwell, `p150a` | Long WSD trunks, `T0_kernel_bench`, `T2`/`T3`, Grokking Radar sweeps | Disjoint GPU packing, NVML profiling, deadlock `pgid` reaper. |
| **Google Colab** (`colab_pull`) | **Pull-Worker** (outbound HTTPS / scoped Tailscale) | T4, L4, A100, TPU v2/v5e | `T0_probe`, `T1_proxy`, `opt_lr_sweep`, `eval` sweeps, `weight_meta_train`, synthetic data gen | Tracks session start & remaining TTL; triggers **proactive atomic checkpoint + lease handoff** 10 min before disconnect. |
| **Kaggle** (`kaggle_pull`) | **Pull-Worker** (outbound HTTPS relay) | 2×T4, P100, TPU v3-8 | Batch evals, external model benchmarking, corpus scoring, parallel portfolio arms | Enforces **per-account weekly GPU/TPU quota tracking** (`weekly_quota_hours`) + proactive checkpoint handoff before 9h/12h cap. |
| **Burst Cloud / TPU-VM / Slurm** | **Push** | H100/H200/B200, TPU v5p/v6e | `T2_sweep`, `T3_validation`, full pretraining trunks | Hard dollar & GPU-hour caps (`reishi.budget_policies`). |

### Scoped Ephemeral Worker Security (Zero Master Secrets in Notebooks)
Colab and Kaggle notebooks **never** receive master Postgres passwords, root Tailscale auth keys, `sealed_audit` access, or GitHub admin tokens:
1. ReiShI issues a **short-lived, run-scoped Worker Lease Token** (`reishi.compute_connectors`).
2. The token authorizes **only**: polling compatible jobs from the queue, fetching the assigned experiment's git archive/patch, uploading Parquet telemetry segments for its leased `run_id`, and uploading atomic checkpoints for its leased `run_id`.
3. On preemption or approaching session TTL (`preempt_handoff_margin_sec = 600`), the worker flushes its final checkpoint, marks the run `preempted` with exact `resume_step`, and another connector seamlessly resumes from that checkpoint with zero lost progress.

---

## 2. Pluggable AI Model & Subscription Providers (`ModelProviderAdapter`)

ReiShI decouples autonomous agent roles from any single LLM vendor or pay-per-token billing model:

| Provider Kind | Examples | Primary Role Fit | Budget & Rate-Limit Handling |
| :--- | :--- | :--- | :--- |
| **ACP / AGY Frontier Subscriptions** (`acp_agy`) | Antigravity (AGY), Agent Client Protocol (ACP) harnesses wrapping Claude Code, Codex, Gemini CLI, OpenCode | **Architect / Hypothesizer**, **Implementer / Kernel Engineer**, **Adversarial Skeptic** | Uses existing frontier subscriptions cleanly over ACP without forced per-token API spend; tracks subscription quota windows & automatically backs off / rotates backup providers on rate limits. |
| **Local Model APIs** (`local_openai_compat`) | vLLM, SGLang, Ollama, `llama.cpp`, LM Studio (localhost or private Tailscale GPU host) | **Corpus / Literature Distiller**, high-volume log triage, synthetic data generation, or **self-bootstrapped internal `model1` checkpoints** | Zero marginal API cost; monitored for throughput & GPU contention so local inference never starves active training GPUs. |
| **Direct Cloud APIs** (`direct_api`) | Anthropic, OpenAI, Google, OpenRouter (optional fallback) | Fallback / burst capacity for any role | Strictly bounded by `budget.max_daily_api_cost_usd`. |

### Role-to-Provider Routing Matrix
Configured in `config/reishi.example.toml` (`[model_providers.role_routing]`): every multi-agent role (`architect`, `implementer`, `skeptic`, `corpus_scientist`, `strategist`, `literature_distiller`) maps to a primary provider + ordered fallbacks. All providers connect to the **exact same ReiShI MCP server**, guaranteeing uniform tool access and `operator_journal` continuity even if a session swaps providers mid-thread.

---

## 3. External Service Connectors

* **GitHub (`osailabs/model1-recipe`, `evals/*`, `ReiShI`):**
  * Manages isolated branches/worktrees, pushes promoted frontier branches or opens structured graduation PRs (`experiments/<arch>/` → `packages/`/`stages/`/`recipes/`), reads CI check statuses, and watches external ML/kernel repos for `external_literature_feed`.
* **Hugging Face (`https://huggingface.co/OSAILABS`):**
  * Bidirectional sync: warm-start backfill into `reishi.hf_assets` & `reishi.dataset_snapshots`, streaming pretraining datasets (`model1-pretrain-*`, `model1-primer-v1`), loading `OSAILABS/model1-quality-classifier-v1` & `OSAILABS/SIAN`, evaluating external open-weight base models for `BPB vs. FLOPs`, and publishing verified frontier checkpoints via `model1.data.hf_publish`.
* **Tailscale Private Mesh:**
  * Connects local workstations, training boxes, self-hosted Postgres/MinIO, and local model APIs over zero-trust MagicDNS (`*.ts.net`), with an optional scoped HTTPS ingress endpoint solely for ephemeral Colab/Kaggle pull-workers.

---

## 4. Built-In Colab / Jupyter Notebook Workbench

ReiShI provides **both** an embedded interactive notebook experience inside the web front end **and** ready-to-launch external Colab/Kaggle bootstrap notebooks:

### A. Embedded Notebook Workbench (`web/` + Jupyter Kernel Gateway)
Built directly into the ReiShI Data-Analysis Front End right alongside the `BPB vs. FLOPs` and `Monorepo Log-PPL` dashboards:
* **Pluggable Kernel Attachment:** Attach any notebook session to a **local Python/GPU kernel**, a **remote Tailscale GPU kernel**, or a **live Google Colab / Kaggle kernel bridge**.
* **Pre-Wired `reishi` Analysis Context:** Every new notebook starts with instant read-only access to the Parquet/DuckDB telemetry store (`reishi.duckdb()`), Research Archive (`reishi.archive()`), checkpoint loaders (`reishi.load_checkpoint(run_id)`), and plotting helpers (`reishi.plot_bpb_vs_flops(...)`).
* **First-Class Meta-Modeling & Exploratory Use Cases:**
  * Interactive slicing of `step_metrics`, `weight_spectrum_metrics`, `optimizer_metrics`, and `precision_metrics`.
  * Prototyping and training **Grokking Radar / weight-space meta-models** and **corpus mixing-law proxy models**.
  * Live debugging of `loss_anomalies` and offending bad-batch documents.
  * **One-Click Archive Attachment:** Save `.ipynb` snapshots to object storage and link them in `reishi.notebooks` directly to an `experiment_id`, `run_id`, or `research_thread` (so both humans and operator agents can inspect past notebook findings!).
* **Agent-Callable Notebook Execution (`execute_notebook_cell` / `run_notebook_probe`):** Autonomous agents can also execute sandboxed analytical notebooks cleanly via `nbclient` / Jupyter kernel as **Zero-Run / 1-Minute Analytical Probes**, saving executed `.ipynb` outputs directly to the archive for human visual review.

### B. Ready-to-Launch External Notebooks (`notebooks/`)
* `notebooks/reishi_colab_worker.ipynb` — 1-click Google Colab ephemeral pull-worker bootstrap (installs deps, registers GPU/TPU SKU + TTL, leases compatible jobs, streams Parquet & checkpoints, hands off cleanly before disconnect).
* `notebooks/reishi_kaggle_worker.ipynb` — 1-click Kaggle pull-worker bootstrap (enforces weekly quota budget + clean checkpoint handoff).
* `notebooks/reishi_research_workbench.ipynb` — standalone Jupyter/Colab analysis template connecting to local or remote Tailscale ReiShI storage.
