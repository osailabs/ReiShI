# ReiShI

**Autonomous Recursive Self-Improvement (RSI) & Pretraining Research Harness**

ReiShI is an open-source, hands-off RSI pipeline and research automation harness built for compute-constrained AI labs. It discovers, verifies, and compounds **compute multipliers** across *every* lever—**corpus & synthetic data, custom Triton/CUDA kernels, numeric precisions (FP8/MXFP8/FP4) & stability, optimizers (Muon/SOAP/Shampoo/learned), weight-space programming & generalization nudging, transformer tweaks & attention redesigns, mid-training, and RLVR**—while giving both human monitors and autonomous operator models full real-time visibility.

---

## North Star: Shift `BPB ↓ vs. Log FLOPs` Down and to the Left

Without hyperscaler compute, the single highest-leverage metric is your **compounded compute multiplier** ($M_{\text{FLOP}}$, SKU-matched $M_{\text{wallclock}}$, and cross-SKU $M_{\text{dollar}}$): how much more capability you extract from every FLOP, GPU-hour, and dollar.

ReiShI is architected around two centerpiece views shared by **both the human dashboard and the autonomous operator model** (via MCP visual renders + exact coordinates):

1. **Compute-Efficiency Frontier (`BPB ↓ vs. Log Pretraining FLOPs / Wallclock`)** — Continuous internal progression curves (including WSD cooldown drops) overlaid against external open-weight base models evaluated on identical uncheatable files, with an iso-loss crosshair and a **Compounded Multiplier Waterfall** (`data × architecture × optimizer × objective × systems`).
2. **Monorepo Log-Perplexity Progression (`Log-PPL vs. Date`)** — Chronological frontier chain over versioned pretraining and held-out evaluation monorepos, tracking macro research velocity, generalization gap, and calibrated capability-threshold bands.

---

## Core Design Principles

* **100% Hands-Off Autonomous Research Loop:** Zero blocking human approval gates by default. Agents continuously generate new hypotheses from live headroom diagnostics and archive synthesis (plus any optional ideas you drop into `idea_inbox`), run **`check_idea_prior_art()`** against the Research Archive to see if an idea was already tried or find the closest precedent, execute novel/refined experiments automatically, archive every outcome, and **auto-plot** results onto the live dashboards while you passively monitor stats and system health.
* **Archive-as-Baseline (Eliminate ~99% of A/B Runs):** Every run pins an immutable `env_fingerprint` and is scored live against interpolated archived frontier curves and an archive-pooled noise model. Redundant paired "A" control runs are replaced by single shared calibration canaries triggered only on environment/data/stack drift.
* **Velocity, Inertia & Anti-Bottleneck Design:** Single-shot Layer-0 context (`get_research_context()`), Frontier Headroom Attribution, delegated inner-loop hyperparameter sweeps, WSD trunk + short cooldown branching, mid-run checkpoint forking, and live in-flight pruning/extension prevent operator models from stalling in endless manual A/B loops.
* **Local-First + Private Tailscale Data Plane:** ReiShI ships as clean, secret-free open-source software that works locally out of the box (SQLite + lock-free Parquet/DuckDB). In production, point `config/reishi.toml` (gitignored) at self-hosted Postgres (`pgvector`) and S3/MinIO over your private **Tailscale** network so your lab can access live research telemetry anywhere while keeping internal data strictly private.
* **Native `osailabs/model1-recipe` & Hugging Face Integration (Warm-Start Archive):** Integrates directly with [`osailabs/model1-recipe`](https://github.com/osailabs/model1-recipe) (JAX-first + PyTorch across NVIDIA Blackwell, Google TPU, and Tenstorrent; `tools/check_layering.py`; `model1.kernels.parity.assert_parity`), wraps pinned `evals/{pretrain,general,sft}-eval` submodules as Zone C, aligns 1-to-1 with `GROKKING_RADAR_SPEC.md`, and backfills existing experiments and [`huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS) models/datasets so Day 1 starts warm.
* **Pluggable Compute Connectors, Model Providers & Built-In Notebook Workbench:** Connects **local training boxes** (Blackwell/RTX/Tenstorrent `p150a`), **ephemeral Google Colab & Kaggle pull-workers** (scoped lease tokens + proactive checkpoint handoff + Kaggle quota tracking), **ACP/AGY frontier AI subscriptions**, **local model APIs** (vLLM/Ollama/`llama.cpp` over Tailscale), **GitHub**, and **Hugging Face**—plus an **embedded Jupyter/Colab notebook workbench** inside the web UI and 1-click Colab/Kaggle bootstrap notebooks in `notebooks/`.
* **Two-Level RSI Harness & Three-Zone Governance:** Improves both target models ($M_k \to M_{k+1}$, including mid-training, RLVR, and collapse-guarded synthetic data flywheels) and research tooling/operators ($O_n \to O_{n+1}$ via shadow replay and exported verifiable RL trajectories), with an immutable Zone-C measurement/safety core (`eval/`, `flops.py`, `preflight.py`, `sealed_audit`) and Adversarial Skeptic pre-promotion audits.
* **First-Class Kernel, Precision, Optimizer & Weight-Space Harnesses:** Standalone `T0_kernel_bench` (Triton/CUDA memory safety, FP32-ref fwd/bwd equivalence, roofline microbenchmarks), FP8/MXFP8/NVFP4 quantization telemetry (SQNR, update swamping, outlier kurtosis), deep optimizer diagnostics (update rank, GNS/$B_{\text{crit}}$, momentum sign agreement, Newton-Schulz residuals, fair `opt_lr_sweep` parity), and weight-space programming (compressed delta/SVD trajectories, ESD/rank/sharpness grokking telemetry, and rollback-guarded mid-training weight nudges with optimizer-state coordination).
* **Engineering Error, Incident & Resolution Knowledge Base:** Automatically captures every development/runtime error and performance anomaly (`reishi.error_events`) and links them into a semantic, searchable `reishi.incidents` database (`INC-xxxx`) storing symptoms, telemetry signatures, investigation trails, root causes, verified before/after fixes (e.g., dataloader + Triton CPU bottlenecks), and regression guards so agents never debug the same issue twice.
* **Hard Anti-Gaming Isolation:** Sealed holdout evaluations and divergence alerts live in an isolated PostgreSQL schema (`sealed_audit`) explicitly revoked from all MCP and orchestrator database roles—visible only on the human audit dashboard.

---

## Repository Structure

```text
ReiShI/
├── AGENTS.md                            # Agent engineering manual & non-negotiable rules
├── pyproject.toml                       # Cross-OS uv workspace (Python 3.12+, ruff, mypy --strict, pytest)
├── config/
│   └── reishi.example.toml              # Local-first & remote Tailscale config template
├── docs/
│   ├── ARCHITECTURE.md                  # End-to-end architecture, Tailscale topology & resilience matrix
│   ├── RSI_HARNESS_SPEC.md              # Two-level RSI, 3-zone governance, multi-agent roles & flywheel
│   ├── MODEL1_INTEGRATION_SPEC.md       # Native osailabs/model1-recipe, evals/* & HF OSAILABS backfill
│   ├── CONNECTORS_AND_NOTEBOOKS_SPEC.md # Colab/Kaggle workers, ACP/AGY + local LLMs, GitHub/HF & notebooks
│   ├── CHECKLIST.md                     # Living master build checklist (strict 100%-complete rule)
│   ├── MCP_SPEC.md                      # Layer 0-3 MCP tool contracts, prior-art gate & chart rendering
│   ├── RUNNER_SPEC.md                   # Pluggable RunnerAdapter, torchrun v0, T0_kernel_bench & pre-flight
│   └── FLOP_AND_MULTIPLIER_SPEC.md      # Direct/All-In FLOPs, WSD, M_FLOP/M_wallclock/M_dollar math
├── schemas/
│   ├── postgres/
│   │   └── 001_research_archive.sql     # Research Archive, DAG, pgvector, frontier & sealed_audit DDL
│   └── analytics/
│       └── 001_telemetry_tables.sql     # DuckDB/Parquet step, layer, resource & eval schemas + views
├── packages/
│   ├── common/                          # Layer 0 (Implemented): config, enums, provenance, FLOPs, paths
│   ├── storage/                         # Layer 1 (Implemented): 31-table DB + role isolation, Archive/Incident repos, Parquet/DuckDB, artifacts, embeddings
│   ├── sdk/                             # Layer 2: Grokking Radar, precision/NLL/optimizer/layer probes, steering IPC, async session, lazy PyTorch/JAX hooks
│   ├── eval/                            # Layer 2: BPB/monorepo metrics, proxies, micro-probes, inference/PTQ & 4k-64k parity, suite rotation, sealed_audit
│   ├── corpus/                          # Layer 2: dedup/tokenizer/packing analytics, flywheel collapse guard, bad-batch forensics
│   ├── connectors/                      # Layer 2: model1-recipe scanner, HF Hub + publish, GitHub automation, arXiv/release distiller, ACP/local LLM router, leases
│   ├── orchestrator/                    # Layer 3: RunnerAdapter, bare-metal, Pre-Flight, budgets, reaper, scoring, Headroom, T0_kernel_bench, Surrogate/BO-ASHA, Pool Router, Promotion, Multi-Agent RSI, Transfer-Drift, Operator Replay, ReishiDaemon
│   ├── mcp/                             # Layer 3: MCP v2 server (33 Layer 0-3 tools) & headless Matplotlib PNG chart renderer
│   ├── api/                             # Layer 3: FastAPI REST/SSE backend, anomaly forensics, multi-run compare, sealed_audit admin guard, Colab/Kaggle relay & notebooks
│   └── cli/                             # Layer 4: `reishi init`, `doctor`, `check`, `ingest`, `serve`, `mcp`, `daemon`
├── notebooks/                           # 1-click Colab/Kaggle ephemeral pull-worker & standalone research workbench `.ipynb` templates
├── infra/                               # Self-hosted Postgres (`pgvector`) + MinIO + Tailscale Compose stack (`docker-compose.tailnet.yml`)
├── tools/
│   └── check_layering.py                # Enforces bottom-up package DAG, dep isolation & cross-OS hygiene
├── tests/                               # Cross-OS CPU unit & full-stack integration tests
└── web/                                 # Vite + React + TypeScript + Tailwind + ECharts Dual Centerpiece Web SPA
```

---

## Quickstart (Linux, macOS & Windows)

```bash
# 1. Install Python workspace & verify
uv sync --extra dev
uv run reishi init --mode local
uv run reishi doctor
uv run reishi check

# 2. Optional warm-start backfill from local model1-recipe & Hugging Face OSAILABS
uv run reishi ingest

# 3. Build the Web SPA (optional, served automatically by `reishi serve`)
cd web && npm install && npm run build && cd ..

# 4. Run Dashboard + API, MCP Server, or Orchestrator Daemon
uv run reishi serve --port 8080          # http://127.0.0.1:8080 (add --admin for human sealed_audit)
uv run reishi mcp --transport stdio      # or --transport streamable-http --port 8765
uv run reishi daemon --once              # or continuous background watchdog loop
```

---

## Roadmap

1. **Phase 1 — Foundation & Truth:** Storage adapters (local-first + Tailscale remote), `reishi-sdk` telemetry/resource profiler + local spool, Pre-Flight Verification Gate, bare-metal `torchrun` adapter, and Layer 0–3 MCP server.
2. **Phase 2 — Measurement & Memory:** Research Archive CRUD + `pgvector` deduplication, UncheatableEval + Monorepo Evaluator + External Base-Model Registry, Sealed Audit isolation, and Compute-Multiplier / WSD Engine.
3. **Phase 3 — Visibility & Data Loop:** Dual Centerpiece Web UI (`BPB vs. FLOPs` + `Monorepo Log-PPL`), server-side operator chart renderer, and Corpus Analytics + Meta-Modeling workbench.
4. **Phase 4 — High-Velocity Autonomy:** Async parallel portfolios, delegated inner-loop sweeps, live in-flight steering/forking, Frontier Headroom Attribution, auto-promotion, and human governance watchdogs.

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
