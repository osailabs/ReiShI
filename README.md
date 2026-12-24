<p align="center">
  <img src="./docs/assets/reishi-banner.png" alt="ReiShI — Autonomous RSI & Pretraining Research Harness" width="100%" />
</p>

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
│   ├── common/                          # Layer 0: config, zero-export auth/OAuth discovery, enums, provenance, FLOPs, paths
│   ├── storage/                         # Layer 1: 31-table DB + 3-tier role isolation, Archive/Incident repos, Parquet/DuckDB (+ S3 TTL cache), artifacts, embeddings
│   ├── sdk/                             # Layer 2: Grokking Radar, precision/NLL/optimizer/layer probes, steering IPC, async session, lazy PyTorch/JAX hooks
│   ├── eval/                            # Layer 2: BPB/monorepo metrics, proxies, micro-probes, inference/PTQ & 4k-64k parity, suite rotation, sealed_audit
│   ├── corpus/                          # Layer 2: dedup/tokenizer/packing analytics, flywheel collapse guard, bad-batch forensics, RSI dataset exporter (SFT/DPO/ZIP)
│   ├── connectors/                      # Layer 2: universal multi-format auto-ingester (logs/JSON/YAML/TOML/CSV/S3), model1-recipe scanner, HF Hub + publish, GitHub automation, arXiv/release distiller, ACP/local LLM router, leases
│   ├── orchestrator/                    # Layer 3: RunnerAdapter, bare-metal, Pre-Flight, budgets, reaper, scoring, Headroom, T0_kernel_bench, Surrogate/BO-ASHA SweepCoordinator, Pool Router, Promotion, Multi-Agent RSI, Transfer-Drift, Operator Replay, ReishiDaemon (with Autopilot)
│   ├── mcp/                             # Layer 4: MCP v2 server (60 progressive-disclosure read & control tools) & headless Matplotlib PNG chart renderer
│   ├── api/                             # Layer 4: FastAPI REST/SSE backend, anomaly forensics, multi-run compare, auto-ingest/export, sealed_audit admin guard, Colab/Kaggle relay & notebooks
│   └── cli/                             # Layer 5: `reishi up`, `wrap`, `setup-mcp`, `autopilot`, `sweep`, `auto-ingest`, `export-dataset`, `auth`, `init`, `doctor`, `check`, `ingest`, `serve`, `mcp`, `daemon`
├── .github/workflows/ci.yml             # Cross-OS GitHub Actions CI (layering, ruff, mypy --strict, pytest, Web typecheck/test/build)
├── notebooks/                           # 1-click Colab/Kaggle ephemeral pull-worker & standalone research workbench `.ipynb` templates
├── infra/                               # Self-hosted Postgres (`pgvector`) + RustFS S3 + Tailscale Compose stack (`docker-compose.tailnet.yml`)
├── tools/
│   └── check_layering.py                # Enforces bottom-up L0–L5 package DAG, dep isolation & cross-OS hygiene
├── tests/                               # Cross-OS CPU unit & full-stack integration tests
├── CONTRIBUTING.md                      # Contributor guide, DAG rules & scientific-integrity invariants
└── web/                                 # Vite + React + TypeScript + Tailwind + ECharts Dual Centerpiece Web SPA
```

---

## Quickstart (Linux, macOS & Windows)

```bash
# 1. Install the full Python workspace & Web SPA
uv sync --all-packages --all-extras
cd web && npm install && npm run build && cd ..

# 2. One-command local bootstrap + dashboard + background watchdog daemon
uv run reishi up
# Opens http://127.0.0.1:8080 (auto-creates config/reishi.toml, data dirs & 0600 local secrets)
```

### Zero-Code-Change Tracking for Any Training Script (`reishi wrap`)

Wrap any PyTorch, JAX, NanoGPT, Torchtitan, or custom training command with zero SDK edits—ReiShI auto-registers provenance, tees live logs into Parquet telemetry & frontier charts, samples NVML GPU metrics, listens for in-flight `PRUNE` steering commands, and auto-logs OOM/NCCL/NaN incidents:

```bash
uv run reishi wrap --title "Muon + QK-Norm 100M" --axis optimizer_schedule -- \
  python train.py --lr 3e-3 --steps 5000
```

### Connect AI Agents via MCP (60 Progressive-Disclosure Read & Control Tools)

Configure Claude Code, Cursor, Claude Desktop, or Codex in one command (preview first, add `--write` to merge non-destructively):

```bash
uv run reishi setup-mcp --client claude-code --write   # or cursor | claude-desktop | codex | generic
```

ReiShI's MCP server enforces **strict 3-tier DB role isolation** (`MCP_READONLY` + `MCP_OPERATOR` only—`sealed_audit`, `frontier_anchors` writes, `multiplier_waterfall` writes, and `DELETE` on runs/experiments are physically blocked) and mandatory `idempotency_key` deduplication on every mutating tool:

| Control Area | Representative MCP Tools |
| :--- | :--- |
| **Layer 0–3 Observation & Charts** | `get_research_context` (with `store_lifecycle` & `active_sweeps`), `get_frontier_state`, `get_run_digest`, `get_run_evidence`, `render_frontier_chart`, `compare_runs`, `inspect_resource_profile`, `inspect_precision_health`, `inspect_weight_space`, `inspect_optimizer_dynamics`, `inspect_inference_ptq`, `inspect_kernel_benchmark`, `inspect_anomaly`, `query_corpus`, `query_metrics_sql` |
| **Archive, Prior-Art, Ideas & Threads** | `check_idea_prior_art`, `search_archive`, `archive_create_experiment`, `archive_update_experiment`, `archive_record_verdict`, `enqueue_idea`, `list_ideas`, `update_idea_status`, `create_research_thread`, `list_research_threads`, `check_thread_saturation`, `record_journal_entry` |
| **Preflight, Sweeps, Surrogate & Execution** | `run_zero_cost_probe`, `check_code_zone_and_preflight`, `check_calibration_canary`, `predict_with_surrogate`, `plan_sweep`, `list_sweeps`, `advance_sweep`, `submit_experiment`, `list_runs`, `update_run_summary`, `steer_run`, `plan_wsd_cooldown_fork`, `get_headroom_attribution`, `get_budget_and_pool_status`, `register_cluster_node` |
| **Autopilot, Skeptic, Drift & RSI** | `run_daemon_tick`, `run_autopilot_cycle`, `run_skeptic_audit`, `submit_skeptic_review`, `request_promotion`, `sync_literature_feed`, `query_literature_feed`, `search_arxiv_papers`, `fetch_arxiv_paper_details`, `recommend_from_literature`, `synthesize_paper_combo`, `check_transfer_drift`, `evaluate_operator_metrics`, `auto_ingest_artifacts`, `export_rsi_dataset`, `refresh_telemetry_cache` |
| **Incidents & Infrastructure** | `log_error_event`, `upsert_incident`, `resolve_incident`, `search_incidents`, `list_compute_connectors`, `list_model_providers` |

### Checking a result before acting on it

Start with `get_research_context` and look under `integrity_guard.telemetry`. Use
[`get_run_evidence`](docs/MCP_SPEC.md#get_run_evidence) for a run's measurement counts,
reported and recomputed evaluation values, provenance and recorded checks. Set
`issues_only=true` to inspect arithmetic errors, malformed intervals or duplicate scores
that disagree. Missing loss totals appear in the unfiltered results.

To make scores reproducible, supply `nll_sum` in nats and the matching UTF-8 byte or
token count to `TrainingTelemetrySession.log_eval`. Omit `value` to compute BPB or
log-perplexity from those totals. Pass an explicit score to retain it for comparison.
Training loss alone no longer creates a validation point. Old Parquet segments are
readable as written, including any previously inferred values.

The ZIP export includes `run_evidence.jsonl` with current run records and historical
audit snapshots. Each run's coverage uses all available observations before the raw
row limit. Raw telemetry now includes per-layer measurements. Axis-filtered telemetry
excludes node-wide cluster windows because they have no run ID.

### Hands-Off Autopilot, Sweeps, Auto-Ingestion & RSI Dataset Export

```bash
# Run the full autonomous loop (ideation -> prior-art -> dispatch -> sweep ASHA -> Skeptic promotion)
uv run reishi autopilot --once --json        # or continuous loop without --once

# Plan & advance ASHA / surrogate-guided hyperparameter sweeps
uv run reishi sweep plan --experiment-id <EXP_ID> --dim lr:1e-4:3e-3:log --dim wd:0.01:0.2 --arms 6
uv run reishi sweep list
uv run reishi sweep advance <SWEEP_ID>

# Auto-ingest existing logs/JSON/JSONL/YAML/TOML/CSV or remote S3 artifacts
uv run reishi auto-ingest ./logs/ --recursive

# Export trainable positive/negative/DPO/SFT RSI datasets (hard-excludes sealed_audit)
uv run reishi export-dataset --format zip -o reishi_rsi_dataset.zip

# Verify everything locally (layering DAG, ruff, mypy --strict, pytest)
uv run reishi check
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for development guidelines and architectural invariants.

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
