<p align="center">
  <img src="./docs/assets/reishi-banner.png" alt="ReiShI — Autonomous RSI & Pretraining Research Harness" width="100%" />
</p>

# ReiShI

**Autonomous Recursive Self-Improvement (RSI) & Pretraining Research Harness**

ReiShI is an open-source research control plane, scientific integrity engine, and telemetry harness built for compute-constrained AI labs. It helps both human researchers and autonomous AI agents discover, verify, and compound **compute multipliers** ($M_{\text{FLOP}}$, SKU-matched $M_{\text{wallclock}}$, and $M_{\text{dollar}}$) across every lever—**corpus & data curation, Triton/CUDA kernels, FP8/MXFP8/NVFP4 precision & stability, optimizers (Muon/SOAP/Shampoo/WSD), attention/SSM/MoE architectures, weight-space dynamics, mid-training, and RLVR**—while turning every experiment, paper, audit, and agent trace into trainable RSI data.

---

## North Star: Shift `BPB ↓ vs. Log FLOPs` Down and to the Left

Without hyperscaler compute, the highest-leverage metric is your **compounded compute multiplier**: how much more capability you extract from every FLOP, GPU-hour, and dollar.

ReiShI centers both the **human Web UI** and the **autonomous MCP operator** (via exact coordinates + headless PNG chart renders) on two shared views:

1. **Compute-Efficiency Frontier (`BPB ↓ vs. Log Pretraining FLOPs / Wallclock`)** — Continuous internal trajectories (including WSD cooldown drops) overlaid against external open-weight base models on identical uncheatable files, with an interactive iso-loss crosshair, a **Compounded Multiplier Waterfall**, and **Continued-Pretraining (CPT) lineage isolation** (`accounted_only` cumulative FLOPs by default, or `from_scratch_only` cold-start view, blocking unaccounted checkpoints from polluting the Pareto frontier).
2. **Monorepo Log-Perplexity Progression (`Log-PPL vs. Date`)** — Chronological frontier chain over versioned pretraining and held-out evaluation monorepos, tracking macro research velocity, generalization gap, and calibrated capability-threshold bands.

---

## Key Capabilities

* **Autonomous Research Loop & Closed-Loop Governance:** Continuous ideation from live headroom attribution and thread saturation, mandatory **`check_idea_prior_art()`** novelty gating, preflight-verified local dispatch, BO/ASHA hyperparameter sweeps, live in-flight `PRUNE` steering, Adversarial Skeptic audits (`unobserved_checks` transparency + latest-review enforcement), a human-in-the-loop **Approvals Inbox**, automated GitHub **Graduation PRs**, and signed **Discord / Slack / Generic Push Webhooks**.
* **Deterministic Research Integrity Linter & Adaptive Learning Engine:** Catches overstated claims, arithmetic BPB/NLL mismatches (`v_eval_evidence`), cherry-picked minimum steps, CPT upstream-FLOP omissions, failed preflight checks, and hardware confounds. Learns empirical project baselines, calibrates rule precision via TP/FP feedback, supports user- and agent-taught custom rules (`teach_integrity_rule`), gates frontier promotions, and logs every audit event to `integrity_audit.jsonl`.
* **arXiv Compute-Multiplier Discovery & Cross-Paper Idea Synthesis:** Pulls ML papers directly from the public **arXiv API**, **Hugging Face Daily Papers** (with community upvotes), and **ar5iv HTML** (`Method`/`Scaling`/`Experiments` section extraction). Scores value-per-FLOP claims, tags mechanisms (`muon`, `soap`, `mla`, `deltanet`, `fp8`, `nvfp4`, `moe`, `triton_kernel`, etc.), ranks papers against your live headroom bottlenecks and prior art, synthesizes **Cross-Paper Mixes** and **Paper × Confirmed Archive** proposals with explicit interaction-risk warnings, and queues them straight to `idea_inbox`.
* **Tightly Integrated Cloud & Remote Runtimes with Live-Watch Notebooks:**
  * **Google Colab** — 1-click OS-keychain OAuth, auto-SSH, persistent Python kernel, auto-export cell, and Live Follow in the Web UI.
  * **Lightning.ai Studios** — 1-click OAuth (with inline return-code paste flow), spot/GPU launch, hot `switch-machine` (`L4`, `A100`, `H100`, `B200`, `RTXP_6000`), auto-SSH, persistent kernel, and Live Follow.
  * **Tailscale / OpenSSH Remote Accelerator Hosts** — treat your own dev boxes (including **Tenstorrent `p150a`** with `tt-smi` telemetry and Docker/host runtimes) like live Colab notebooks with persistent kernels and automatic log ingestion.
  * **Ephemeral Pull-Worker Relay** — scoped HMAC lease tokens + proactive checkpoint handoff for Colab/Kaggle notebooks in `notebooks/`.
* **Local-First + Private Tailscale Data Plane & Two-Layer Caching:** Works locally out of the box (SQLite + lock-free Hive-partitioned ZSTD Parquet + read-only DuckDB). For multi-machine labs, point gitignored `config/reishi.toml` at self-hosted PostgreSQL (`pgvector`) + S3/MinIO (`RustFS`) over **Tailscale**. Backend HTTP response TTL caching + frontend SWR / `sessionStorage` caching keep view switches instant.
* **Native `osailabs/model1-recipe` & Hugging Face Warm-Start:** Scans [`osailabs/model1-recipe`](https://github.com/osailabs/model1-recipe) checkouts and [`huggingface.co/OSAILABS`](https://huggingface.co/OSAILABS) assets (`reishi ingest`), aligns with `GROKKING_RADAR_SPEC.md`, and wraps pinned eval submodules as immutable Zone C.
* **Hard Anti-Gaming Isolation:** Sealed holdout evaluations and divergence alerts live in an isolated `sealed_audit` database schema physically revoked from all MCP and orchestrator roles, excluded from dataset exports, and unlocked only via human admin / Tailscale identity.

---

## Quickstart (Linux, macOS & Windows)

```bash
# 1. Install the full Python workspace & build the Web SPA
uv sync --all-packages --all-extras
cd web && npm install && npm run build && cd ..

# 2. One-command local bootstrap + dashboard + background watchdog daemon
uv run reishi up
# Serves http://127.0.0.1:8080 (auto-creates gitignored config/reishi.toml, data dirs & 0600 local secrets)
```

### Zero-Code-Change Tracking for Any Training Script (`reishi wrap`)

Wrap any PyTorch, JAX, NanoGPT, Torchtitan, or custom script without touching its source—ReiShI captures provenance, tees logs into Parquet telemetry & frontier charts, samples NVML GPU stats, handles in-flight `PRUNE` steering, and auto-logs OOM/NCCL/NaN incidents:

```bash
uv run reishi wrap --title "Muon + QK-Norm 100M" --axis optimizer_schedule -- \
  python train.py --lr 3e-3 --steps 5000
```

### Credentials, Integrity Audit, Autopilot, Sweeps & Export

```bash
# Zero-export credential discovery (gh/hf OAuth + local 0600 secrets; never prints secret values)
uv run reishi auth status
uv run reishi auth login github              # or huggingface

# Run the deterministic static, dynamic & learned integrity linter (CI-ready exit code 2 on criticals)
uv run reishi audit --fail-on-critical

# Run the autonomous research loop (ideation -> prior-art -> preflight dispatch -> ASHA -> Skeptic)
uv run reishi autopilot --once --json        # or continuous loop without --once

# Plan & advance surrogate-guided BO/ASHA hyperparameter sweeps
uv run reishi sweep plan --experiment-id <EXP_ID> --dim lr:1e-4:3e-3:log --dim wd:0.01:0.2 --arms 6
uv run reishi sweep list
uv run reishi sweep advance <SWEEP_ID>

# Auto-ingest existing logs/JSON/JSONL/YAML/TOML/CSV or remote S3 artifacts
uv run reishi auto-ingest ./logs/ --recursive

# Export trainable SFT / DPO / raw-telemetry RSI datasets (hard-excludes sealed_audit)
uv run reishi export-dataset --format zip -o reishi_rsi_dataset.zip

# Run the full local verification suite (layering DAG, ruff, mypy --strict, pytest)
uv run reishi check
```

---

## Connect AI Agents via MCP (105 Progressive-Disclosure Tools)

Configure Claude Code, Cursor, Claude Desktop, Codex, or T3 Code in one command (preview first; add `--write` to merge non-destructively):

```bash
uv run reishi setup-mcp --client claude-code --write   # or cursor | claude-desktop | codex | generic
```

ReiShI's MCP server enforces **3-tier DB role isolation** (`MCP_READONLY` + `MCP_OPERATOR` only—`sealed_audit`, `frontier_anchors` writes, `multiplier_waterfall` writes, and `DELETE` on runs/experiments are physically blocked), requires an `idempotency_key` on every mutating call, and logs every invocation into append-only `mcp_tool_traces.jsonl`:

| Control Area | Representative MCP Tools (105 Total) |
| :--- | :--- |
| **Layer 0–3 Observation, Evidence & Charts** | `get_research_context`, `get_frontier_state`, `get_run_digest`, `get_run_evidence`, `render_frontier_chart`, `compare_runs`, `inspect_resource_profile`, `inspect_precision_health`, `inspect_weight_space`, `inspect_optimizer_dynamics`, `inspect_inference_ptq`, `inspect_kernel_benchmark`, `inspect_anomaly`, `query_corpus`, `query_metrics_sql` |
| **Archive, Prior-Art, Ideas & Threads** | `check_idea_prior_art`, `search_archive`, `archive_create_experiment`, `archive_update_experiment`, `archive_record_verdict`, `enqueue_idea`, `list_ideas`, `update_idea_status`, `create_research_thread`, `list_research_threads`, `check_thread_saturation`, `record_journal_entry` |
| **arXiv Search & Cross-Paper Synthesis** | `search_arxiv_papers`, `fetch_arxiv_paper_details`, `recommend_from_literature`, `synthesize_paper_combo`, `sync_literature_feed`, `query_literature_feed` |
| **Preflight, Sweeps, Surrogate & Execution** | `run_zero_cost_probe`, `check_code_zone_and_preflight`, `check_calibration_canary`, `predict_with_surrogate`, `plan_sweep`, `list_sweeps`, `advance_sweep`, `submit_experiment`, `list_runs`, `update_run_summary`, `steer_run`, `plan_wsd_cooldown_fork`, `get_headroom_attribution`, `get_budget_and_pool_status`, `register_cluster_node` |
| **Integrity Linter & Adaptive Learning** | `audit_archive_integrity`, `audit_run_integrity`, `audit_experiment_integrity`, `record_integrity_feedback`, `teach_integrity_rule` |
| **Zone-B Self-Improving Harness & Protocols** | `get_harness_state`, `package_harness_evidence`, `propose_harness_edit`, `replay_harness_candidate`, `promote_harness_branch`, `rollback_harness_version`, `graft_harness_branches`, `freeze_campaign_protocol`, `check_lookahead_budget` |
| **Autopilot, Skeptic, Approvals & Webhooks** | `run_daemon_tick`, `run_autopilot_cycle`, `run_skeptic_audit`, `submit_skeptic_review`, `request_promotion`, `list_approval_requests`, `decide_approval_request`, `open_graduation_pr`, `send_notification_webhook`, `check_transfer_drift`, `evaluate_operator_metrics`, `auto_ingest_artifacts`, `export_rsi_dataset`, `refresh_telemetry_cache` |
| **Colab, Lightning.ai & Remote SSH Hosts** | `colab_{auth_status,start_session,list_sessions,run_cell,ssh_exec,sync_files,stop_session}`, `lightning_{auth_status,list_studios,start_studio,switch_machine,run_cell,exec,sync_files,stop_studio}`, `remote_host_{probe,list_sessions,start_session,run_cell,ssh_exec,sync_files,stop_session}` |
| **Incidents & Infrastructure** | `log_error_event`, `upsert_incident`, `resolve_incident`, `search_incidents`, `list_compute_connectors`, `list_model_providers` |

### Checking a Result Before Acting On It

Start with `get_research_context` and inspect `integrity_guard.telemetry`. Use [`get_run_evidence`](docs/MCP_SPEC.md#get_run_evidence) for full-run measurement counts, reported vs. recomputed evaluation values (`v_eval_evidence`), provenance, and recorded preflight checks. Pass `issues_only=true` to isolate arithmetic mismatches, malformed intervals, or conflicting duplicate scores at the same checkpoint and protocol.

To keep scores independently auditable, pass `nll_sum` (in nats) and the matching UTF-8 `byte_count` (BPB) or `token_count` (log-PPL) to `TrainingTelemetrySession.log_eval`—omit `value` to compute exact scores, or pass an explicit score to retain it for arithmetic verification. Training loss alone never synthesizes a validation point.

---

## Web Dashboard (10 Views)

| View | Purpose |
| :--- | :--- |
| **Frontier** | Centerpiece `BPB ↓ vs. Log FLOPs / Wallclock` chart, CPT Origin toggle (`Accounted cumulative` / `From-scratch only`), iso-loss crosshair, Multiplier Waterfall, and Experiment Inspector |
| **Monorepo Log-PPL** | Chronological pretrain vs. eval log-perplexity progression, generalization gap, and capability thresholds |
| **Archive & Ideas** | Searchable experiment DAG, interactive Prior-Art novelty checker, and Idea Inbox |
| **Papers & Mix** | Live arXiv & HF Daily Papers search with compute-multiplier presets, ar5iv section reader, cross-paper / paper-×-archive synthesizer, and 1-click Idea Inbox queueing |
| **Runs & Telemetry** | Multi-run comparator (step / tokens / direct FLOPs / all-in FLOPs / wallclock), step/layer/resource charts, and clickable Anomaly Forensics Inspector |
| **Incidents** | Semantic `INC-xxxx` error & resolution knowledge base with live symptom matching |
| **Integrity** | Deterministic linter findings (`Claimed vs. Observed`), TP/FP feedback calibration, learned project baselines, and custom rule teacher |
| **Self-Improve** | Versioned Zone-B harness tree (`h0 → k1 → k2…`), scoped file editor + `CHANGE.json`, Static Guard (`GUARD.md`), Shuffled-Target Leakage Audit, `> 1 SE` Paired Replay, Graft Composer, Rollback, `protocol.json` freeze, and Lookahead Budget Gate |
| **Notebooks** | Built-in notebook workbench with 1-click **Colab**, **Lightning.ai Studio**, and **Tailscale SSH / Tenstorrent** runtime launchers, hot machine switching, and **Live Follow** |
| **Sealed Audit & Infra** | Admin-locked `sealed_audit` holdouts, OAuth/keychain cards (GitHub, HF, Colab, Lightning.ai), compute connectors, model routing matrix, and Push Webhook / Graduation PR controls |

---

## RSI Dataset Export Bundle

Every ZIP export (`reishi export-dataset --format zip` or **Export Dataset** in the UI) hard-excludes `sealed_audit.*`, strips worker secrets from `preflight_report`, and packages a verified `manifest.json` (SHA-256 per file) alongside:

* `all_signals.jsonl` & `sft_messages.jsonl` — unified positive, negative, and neutral trajectories formatted for SFT
* `dpo_preferences.jsonl` — outcome-grounded chosen-vs-rejected preference pairs (experiment refinements, run rankings, integrity calibration, `paper_recommendation_outcome`, and **`harness_branch_outcome`** pairs)
* `papers.jsonl` & `paper_recommendations.jsonl` — full arXiv / HF papers (abstracts, claims, mechanism tags, ar5iv sections) and cross-paper syntheses
* `harness_evolution.jsonl` — versioned Zone-B harness candidate diffs, `CHANGE.json` credit calibration outcomes, and safety/replay verdicts
* `run_evidence.jsonl` & `raw_telemetry.jsonl` — full-run telemetry coverage snapshots and bounded raw Parquet rows (including `layer_metrics`)
* `integrity_audit.jsonl`, `mcp_tool_traces.jsonl`, & `incidents_and_negatives.jsonl` — audit findings/feedback/custom rules, full MCP agent tool trajectories, and incident/failure forensics

---

## Repository Structure

```text
ReiShI/
├── AGENTS.md                            # Agent engineering manual & non-negotiable rules
├── CONTRIBUTING.md                      # Contributor guide, DAG rules & scientific-integrity invariants
├── pyproject.toml                       # Cross-OS uv workspace (Python 3.12+, ruff, mypy --strict, pytest)
├── config/
│   └── reishi.example.toml              # Local-first & remote Tailscale config template
├── docs/
│   ├── assets/                          # Brand banner & logo assets
│   ├── ARCHITECTURE.md                  # End-to-end architecture, Tailscale topology & resilience matrix
│   ├── RSI_HARNESS_SPEC.md              # Two-level RSI, 3-zone governance, multi-agent roles & flywheel
│   ├── MODEL1_INTEGRATION_SPEC.md       # Native osailabs/model1-recipe, evals/* & HF OSAILABS backfill
│   ├── CONNECTORS_AND_NOTEBOOKS_SPEC.md # Colab/Kaggle/Lightning/SSH runtimes, LLMs, GitHub/HF & notebooks
│   ├── MCP_SPEC.md                      # Layer 0–3 MCP tool contracts, get_run_evidence & chart rendering
│   ├── RUNNER_SPEC.md                   # Pluggable RunnerAdapter, torchrun, T0_kernel_bench & pre-flight
│   ├── FLOP_AND_MULTIPLIER_SPEC.md      # Direct/All-In FLOPs, WSD, M_FLOP/M_wallclock/M_dollar math
│   └── CHECKLIST.md                     # Living master build checklist
├── schemas/
│   ├── postgres/001_research_archive.sql  # 29 archive tables + 2 isolated sealed_audit tables (pgvector)
│   └── analytics/001_telemetry_tables.sql # 12 Parquet/DuckDB telemetry tables + 9 analytical views (incl. v_eval_evidence)
├── packages/
│   ├── common/                          # L0: config, zero-export OAuth/secret discovery, enums, provenance, FLOPs, paths
│   ├── storage/                         # L1: 31-table DB + 3-tier role isolation, Archive/Incident repos, Parquet/DuckDB, CPT lineage, run_evidence, verification, literature_store, harness_store, integrity_logs, mcp_traces, artifacts, embeddings
│   ├── sdk/                             # L2: Grokking Radar, precision/NLL/optimizer/layer probes, steering IPC, async session, lazy PyTorch/JAX hooks
│   ├── eval/                            # L2: BPB/monorepo metrics, proxies, micro-probes, inference/PTQ & 4k–64k parity, suite rotation, sealed_audit
│   ├── corpus/                          # L2: dedup/tokenizer/packing analytics, flywheel collapse guard, bad-batch forensics, RSI dataset exporter
│   ├── connectors/                      # L2: universal auto-ingester, Colab/Lightning/SSH-Tenstorrent managers, arXiv/HF/ar5iv literature ingester, GitHub/HF connectors, webhooks, LLM router, worker leases
│   ├── orchestrator/                    # L3: RunnerAdapter, bare-metal, preflight, budgets + lookahead, reaper, scoring, headroom, T0_kernel_bench, surrogate/BO-ASHA sweeps, pool router, promotion, multi-agent RSI, Zone-B harness guard/shuffled-audit/evolution, integrity linter + learner, approvals, literature recommender, ReishiDaemon
│   ├── mcp/                             # L4: MCP v2 server (105 progressive-disclosure tools) & headless Matplotlib PNG chart renderer
│   ├── api/                             # L4: FastAPI REST/SSE backend, HTTP TTL cache, Colab/Lightning/SSH/Relay/Literature/Harness/Integrity/Approvals routes
│   └── cli/                             # L5: `reishi up`, `wrap`, `setup-mcp`, `audit`, `auth`, `autopilot`, `sweep`, `auto-ingest`, `export-dataset`, `init`, `doctor`, `check`, `ingest`, `serve`, `mcp`, `daemon`
├── notebooks/                           # 1-click Colab/Kaggle pull-worker & standalone research workbench `.ipynb` templates
├── infra/                               # Self-hosted Postgres (`pgvector`) + RustFS S3 + Tailscale Compose stack
├── tools/check_layering.py              # Enforces bottom-up L0–L5 DAG, heavy-dep isolation & cross-OS hygiene
├── tests/                               # Cross-OS CPU unit & full-stack integration test suites
├── web/                                 # Vite + React + TypeScript + Tailwind + ECharts 10-view Web SPA
└── .github/workflows/ci.yml             # Cross-OS GitHub Actions CI (layering, ruff, mypy --strict, pytest, Web)
```

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
