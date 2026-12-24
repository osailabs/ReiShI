# ReiShI — MCP Server Specification

The ReiShI MCP server is the unified control and observability plane for any autonomous research model operating the pipeline. It delivers **maximum information density with minimal tool-call tax** via a 4-layer progressive-disclosure surface, backed by strict database isolation and idempotent orchestration controls.

---

## 1. Security, Isolation & Resilience Guardrails

* **Transport:** `stdio` (local operator) or `streamable-http` (bound to loopback or private Tailscale interface).
* **Three-Tier DB Role Isolation (Enforced in PostgreSQL):**
  * `reishi_mcp_reader` — Read-only `SELECT` on `reishi.*`. Used by Layer 0–3 read queries.
  * `reishi_mcp_operator` — Scoped `INSERT/UPDATE` on `experiments`, `research_threads`, `operator_journal`, and `approval_requests`. **Cannot `DELETE` completed runs/experiments** (immutable scientific audit log) and **cannot directly mutate `frontier_anchors` or `multiplier_waterfall`** (only the verified Promotion Pipeline service role updates frontier tables).
  * **Hard Sealed-Audit Isolation:** Both `sealed_audit.eval_results` and `sealed_audit.divergence_alerts` are `REVOKE`d from all MCP roles so the operator can neither read sealed scores nor hill-climb on sealed divergence signals.
* **Parquet-First Read-Only SQL Sandbox (`Layer 3`):**
  * Executes against an in-memory DuckDB (`:memory:`) connection mounted over Hive-partitioned Parquet views (zero writer-lock contention with live runs).
  * AST/command whitelist blocks `COPY`, `ATTACH`, `INSTALL`, `LOAD`, and arbitrary file paths.
  * Hard caps: `timeout = 10s`, `max_rows = 500`, `max_payload_bytes = 65536`.
* **Idempotency & Anti-Loop Circuit Breakers:**
  * All mutating tools require an `idempotency_key` so MCP timeouts or operator retries never launch duplicate GPU runs.
  * Submitting an experiment whose `idea_embedding` exceeds `max_duplicate_idea_cosine` (`0.92`) against recently refuted attempts returns a structured `duplicate_warning` (and auto-trips a thread saturation circuit breaker after repeated zero-gain loops).
* **Auto-Provenance:** Write tools auto-populate `base_git_sha`, `git_patch_uri`, `config_hash`, and `env_fingerprint` so the operator never wastes turns on boilerplate bookkeeping.

---

## 2. Read & Observability Tools (Progressive Disclosure)

### Layer 0 — Complete Decision-Ready Snapshot (Zero Tool-Call Tax)

#### `get_research_context`
Returns *all necessary current-state information* in a single token-budgeted JSON packet—allowing a fresh or restarted operator session to pick up immediately with full situational awareness.

* **Inputs:**
  ```json
  {
    "eval_suite_id": "uncheatable_code_v1",
    "include_frontier_chart": true,
    "max_tokens": 4000
  }
  ```
* **Outputs:**
  ```json
  {
    "as_of": "2026-12-23T09:00:00Z",
    "bootstrap_mode": false,
    "north_star_frontier": {
      "version_tag": "frontier-v014",
      "run_id": "run_20261222_0031",
      "bpb": 0.3485,
      "direct_flops": 4.2e20,
      "all_in_flops": 4.5e20,
      "wallclock_gpu_hours": 182.4,
      "cumulative_m_flop_vs_day1": 4.75,
      "cumulative_m_wallclock_vs_day1": 3.92,
      "external_equivalents": [
        {"model": "DeepSeek-V4 Pro", "relative_flops": 72.0, "bpb": 0.3490}
      ]
    },
    "monorepo_frontier": {
      "pretrain_log_ppl": 0.742,
      "eval_log_ppl": 0.781,
      "eval_bpb": 0.362,
      "generalization_gap_log_ppl": 0.039,
      "next_capability_threshold": {"label": "Repo-wide refactor", "target_log_ppl": 0.760}
    },
    "headroom_attribution": {
      "systems_kernels": {"avg_mfu": 0.51, "roofline_regime": "memory", "top_drag": "fused_ce missing (11% VRAM), comm_wait 14.2%"},
      "precision_stability": {"current_format": "bf16", "fp8_headroom_est": "1.45x wallclock", "outlier_layers": ["layer_21_mlp"]},
      "optimization": {"cooldown_headroom_bpb": -0.014, "batch_to_gns": 0.42, "starved_layers": ["layers 20-24 mlp"]},
      "weight_space": {"mean_esd_alpha": 2.8, "train_val_gap_velocity": -0.002, "grokking_candidates": ["attn_o layers 12-18"]},
      "data": {"steepest_domains": ["rust_repos", "formal_math"], "saturating_domains": ["web_general (epoch 2.4)"]},
      "architecture_attention": {"worst_pos_bucket": "8k-32k (+0.09 loss)", "weakest_probe": "multi_hop_recall"},
      "ranked_opportunities": ["kernels: Triton fused linear CE", "precision: MXFP8 with outlier clamping", "data: upweight formal_math"]
    },
    "rsi_velocity": {
      "rsi_log_m_flop_per_week": 0.34,
      "research_overhead_ratio": 0.28,
      "operator_hit_rate": 0.31,
      "transfer_drift_ok": true
    },
    "active_runs": [
      {
        "run_id": "run_20261223_0042",
        "experiment": "EXP-0142",
        "tier": "T1_proxy",
        "schedule_phase": "stable_trunk",
        "progress_pct": 38.0,
        "frontier_delta_bpb": -0.0042,
        "frontier_delta_slope": -0.006,
        "frontier_z_score": -2.8,
        "live_m_flop_est": 1.24,
        "hardware_validity_flag": "clean",
        "resource_summary": "53% MFU, compute-bound, 0 stragglers",
        "suggested_action": "continue_or_extend"
      }
    ],
    "cluster_and_budget": {
      "total_gpus": 16,
      "free_gpus": 8,
      "min_node_free_disk_gb": 640.0,
      "daily_gpu_hours_remaining": 114.5,
      "weekly_gpu_hours_remaining": 612.0,
      "env_fingerprint_calibrated": true,
      "autonomous_mode": true
    },
    "idea_inbox": [
      {"idea_id": "...", "source": "human", "title": "Test sliding-window + global sink tokens at 16k", "priority": 90}
    ],
    "momentum_and_continuity": {
      "active_threads": [{"thread_id": "...", "axis": "architecture", "marginal_gain_per_gpu_hr": 0.012, "saturation_score": 0.25}],
      "saturation_warnings": ["optimizer thread: 4 recent runs with <1.02x gain — consider pivoting"],
      "recent_journal_notes": [
        {"at": "2026-12-23T08:15:00Z", "action": "run_submitted", "summary": "Launched EXP-0142; pending follow-up: fork WSD cooldown at 50% if z < -2.0"}
      ]
    },
    "recent_verdicts": [
      {"short_code": "EXP-0141", "verdict": "refuted", "m_flop": 0.96, "m_wallclock": 0.89, "diagnosis": "router collapse past 4B tokens"}
    ],
    "active_incidents_and_matches": [
      {"short_code": "INC-0019", "status": "resolved", "matched_on": "run_20261223_0042 high CPU + low tok/s", "resolution_hint": "Disable Triton JIT cache contention under forked dataloader workers"}
    ]
  }
  ```
  *(When `include_frontier_chart: true`, also attaches the rendered PNG image block of Centerpiece View 1: BPB vs. Log FLOPs.)*

---

### Layer 1 — Digests, Archive Search & Visual Mirrors

#### `get_frontier_state`
Returns active frontier anchors across `(eval_suite_id, axis_type, schedule_phase)`, Pareto frontier runs, bootstrap status, and the full **Compounded Multiplier Waterfall**.

#### `get_run_digest`
Compact diagnostic report for a single run scored against its phase-matched archived reference anchor (no paired A/B required).
* **Inputs:** `{ "run_id": "...", "reference_anchor_id"?: "..." }`
* **Outputs:** Provenance + `env_fingerprint` match status, pre-flight flags (`causality_check_passed`, `gradcheck_passed`, `mup_check_passed`, `touches_protected_paths`), `hardware_validity_flag`, iso-FLOP / iso-wallclock / iso-token deltas, $M_{\text{FLOP}}$ and $M_{\text{wallclock}}$ with CIs (flagged if wallclock is hardware-confounded), shift-vs-slope tag, resource bottleneck summary, top-3 anomalies, and monorepo pretrain/eval log-PPL + BPB.

#### `get_run_evidence`

Retrieve a bounded page of measurements for an archived run or a run logged directly
by the SDK. This read-only tool works without an idempotency key.

| Argument | Behavior |
| --- | --- |
| `run_id` | Required. An SDK-only run has null archive provenance. |
| `table` | Defaults to `eval_results`. Accepts all eleven table names from `coverage.rows_by_table`. |
| `start_step`, `end_step` | Inclusive bounds on steps. Corpus windows must overlap this range. Kernel benchmarks have no step and reject these filters. |
| `eval_suite_id`, `domain`, `issues_only` | Evaluation filters. Issue rows have invalid arithmetic or metadata, a mismatched score, or conflicting values at the same checkpoint and protocol. |
| `limit`, `offset` | Defaults to 20 and 0. Limit is 1–100, subject to configured SQL row and byte caps. |

`coverage` counts all eleven run-scoped tables and reports sample counts alongside
throughput, gradient and step-time statistics. This covers the whole run regardless
of page filters. Resource samples can include multiple ranks per step. A missing
sample has no percentile. `refreshed_at` reports the reader's last refresh time.
Use `refresh_telemetry_cache` when a remote cache may predate the latest flush.

Rows are newest step first. Corpus windows use their end step and kernel benchmarks use their timestamp. Pass `next_offset` back with the same filters to continue.
Offsets apply to unchanged data. For a live run, pin `end_step` while paging.
If a single row exceeds the byte cap, `page_byte_limit_exceeded` is true. Request
fewer columns through `query_metrics_sql` on the indicated `source`.

`v_eval_evidence` recomputes BPB as `nll_sum / (byte_count * ln(2))` and
log-perplexity as `nll_sum / token_count`. A difference exceeding
`0.000001 + 0.00001 * abs(recomputed_value)` is a mismatch. The five arithmetic
states are `consistent`, `mismatch`, `invalid`, `missing_totals` and `unsupported`.
`invalid_metadata` and `conflicting_values` are independent flags and may overlap
any arithmetic state. Identical arithmetic cannot establish holdout independence,
dataset identity or reproducibility. Check the suite manifest, harness revision,
tokenizer, seed and checkpoint separately. Importer-generated identifiers leave
unavailable source hashes and seeds null in the evidence report.

The integrity auditor logs content-deduplicated snapshots for completed, failed or
pruned runs with telemetry. It marks incomplete detail scans and avoids evaluating a
partial curve as a final result. The skeptic lists checks without observations in
`unobserved_checks`. Missing optional checks alone do not change promotion policy.
Before launching a local bare-metal command, the daemon calls the runner preflight
gate on declared paths. The standard adapter checks zone governance. Mathematical
checks require their corresponding inputs and are only reported when recorded.

#### `check_idea_prior_art` *(Mandatory Pre-Execution Novelty & Precedent Gate)*
Compares any newly proposed idea (agent-generated or dropped into `idea_inbox`) against the entire Research Archive to determine whether it has already been tried, surface the closest prior example of how it was attempted, or confirm it is genuinely novel.
* **Inputs:**
  ```json
  {
    "title": "QK-norm with Muon optimizer and cosine-free WSD",
    "hypothesis": "...",
    "axis": "optimizer",
    "diff_categories": ["opt.muon", "arch.qk_norm"],
    "config_diff": {"optimizer": "muon", "qk_norm": true},
    "top_k": 5
  }
  ```
* **Outputs:**
  ```json
  {
    "classification": "already_done | closest_precedent_found | novel",
    "exact_or_near_duplicate": null,
    "closest_precedents": [
      {
        "experiment_id": "...",
        "short_code": "EXP-0089",
        "similarity": 0.81,
        "verdict": "refuted",
        "scale_tested": "150M / 3B tok",
        "m_flop": 0.98,
        "m_wallclock": 0.94,
        "minimal_diff": "Muon without QK-norm",
        "diagnosis": "Attention logit spike at step 4.2k; QK-norm was not tested."
      }
    ],
    "recommended_novelty_status": "refines_precedent",
    "suggested_action": "Proceed — addresses exact failure mode of EXP-0089; inherit LR=1.5e-3."
  }
  ```

#### `search_archive`
Hybrid semantic (`pgvector` cosine) + structured search across all prior experiments, negative results, and hyperparam coverage.
* **Inputs:** `{ "query": "...", "axis"?, "verdicts"?, "failure_mode_tags"?, "include_negative_results": true, "limit": 15 }`
* **Outputs:** Ranked prior experiments with cosine similarity, minimal diff, scale tested, $M_{\text{FLOP}}$ / $M_{\text{wallclock}}$, verdict, diagnosis, and whether the idea failed inherently vs. lacked tuning.

#### `search_incidents`
Hybrid semantic (`pgvector` symptom/stack-trace similarity) + exact `error_fingerprint` + structured search across every historical development error, performance anomaly, root cause, and resolution (`reishi.incidents` & `reishi.error_events`).
* **Inputs:**
  ```json
  {
    "query": "high CPU usage and low tok/s during data loading with triton",
    "error_fingerprint"?: "...",
    "category"?: "perf_degradation",
    "affected_components"?: ["packages/data", "packages/kernels/triton"],
    "status"?: ["open", "resolved"],
    "limit": 10
  }
  ```
* **Outputs:** Matching past incidents with symptoms, quantitative telemetry signature, investigation notes, exact root cause, verified before/after resolution metrics, `fixed_in_git_sha`, recurrence count, and regression guard.

#### `render_frontier_chart`
Server-side visual renderer giving multimodal operator models **exact visual parity** with the human dashboard.
* **Inputs:**
  ```json
  {
    "view": "bpb_vs_flops | monorepo_log_ppl | multiplier_waterfall | resource_timeline",
    "run_ids"?: ["run_20261223_0042"],
    "x_axis"?: "direct_flops | all_in_flops | wallclock",
    "eval_suite_id"?: "uncheatable_code_v1",
    "include_external_models"?: true
  }
  ```
* **Outputs:** MCP image content block (high-contrast PNG) **plus** structured JSON containing plotted points, crosshair multipliers, and curve-fit metadata.

---

### Layer 2 — Targeted Analytical Drill-Downs

#### `compare_runs`
Multi-run alignment against the archived frontier surface (or explicit run IDs) on switchable X-axes (`direct_flops`, `all_in_flops`, `wallclock`, `tokens`, `step`), enforcing `schedule_phase` fairness and returning aligned delta tables, curve fits, and cross-scale multiplier trends.

#### `inspect_resource_profile`
Time-series hardware, full-stack bandwidth & cluster goodput breakdown (`run_id`, `window: "full" | "last_15m" | "step_range"`, `step_start?`, `step_end?`, `group_by?: "step" | "node" | "rank"`). Surfaces SM/Tensor Core/MXU/Tensix util, HBM read/write GB/s, L2 hit %, PCIe H2D/D2H GB/s (offload), collective `algbw`/`busbw` & compute-comm overlap %, NVMe/page-cache/dataloader stage breakdown, Tailscale/WAN MB/s, p95 straggler skew, `tflops_per_watt`/`joules_per_token`, `hardware_validity_flag`, and cluster goodput %.

#### `inspect_inference_ptq`
Returns serving throughput & Post-Training Quantization sensitivity (`run_id`, `serving_engine?`, `context_len?`): prefill TTFT, decode TPOT & tok/s, arithmetic intensity (FLOPs/Byte), KV-cache GB, and `ptq_bpb_delta` / `ptq_nll_delta` across `FP8`, `INT8`, `NVFP4`, and `INT4`.

#### `inspect_kernel_benchmark`
Returns `T0_kernel_bench` microbenchmark & numerical equivalence results for custom Triton/CUDA/CuTe kernels (`run_id`, `kernel_name?`): fwd/bwd latency $\mu\text{s}$, speedup vs. baseline, achieved TFLOP/s & HBM GB/s, `% roofline`, occupancy, register spills, VRAM saved, FP32-ref fwd/bwd errors, and `compute-sanitizer` status.

#### `inspect_precision_health`
Returns FP8 / MXFP8 / NVFP4 quantization telemetry (`run_id`, `step_range?`, `tensor_role?`): per-layer `sqnr_db`, `clip_saturation_frac`, `underflow_zero_frac`, `update_swamping_frac`, `outlier_kurtosis`, and `precision_gap_bpb` vs. shadow higher-precision reference.

#### `inspect_weight_space`
Returns weight-space spectral geometry, grokking/generalization phase-transition indicators, and intervention outcomes (`run_id`, `step_range?`, `layers?`): effective/stable rank, ESD power-law $\alpha$, SAM sharpness proxy, slow-vs-fast gradient energy ratio, trajectory persistence $\cos(\Delta W_t, \Delta W_{t-1})$, compressed `weight_delta_uri` handles for training weight-space meta-models, and `reishi.weight_interventions` washout-survival outcomes.

#### `inspect_optimizer_dynamics`
Returns per-parameter-group optimizer diagnostics (`run_id`, `step_range?`, `param_group?`): `rms_update_norm`, `update_effective_rank`, `grad_update_cos_sim`, `momentum_sign_agreement`, `grad_noise_scale_b_simple` ($B_{\text{crit}}$) & `batch_to_gns_ratio`, preconditioner spread, Newton-Schulz `ortho_residual_err`, `opt_step_ms`, `opt_vram_gb`, `opt_flops_per_step`, and `lr_basin_width_log10`.

#### `inspect_anomaly`
Forensic drill-down for a specific spike/deadlock/divergence (`run_id`, `step`): returns surrounding step metrics, per-layer gradient/activation spikes, simultaneous hardware state, offending `batch_hash`, document/shard IDs, and artifact URI.

#### `query_corpus`
Corpus analytics & data attribution (`dataset_snapshot_id`, `run_id?`, `breakdown: "mixture" | "quality" | "tokenizer" | "loss_attribution" | "packing"`). Shows realized vs. nominal domain shares, repetition epochs, quality/perplexity bands, tokenizer fertility, and per-domain val-loss slopes.

#### `evaluate_scaling_decision`
Archive-as-Baseline decision engine for a running or completed run.
* **Inputs:** `{ "run_id": "..." }`
* **Outputs:**
  ```json
  {
    "recommendation": "kill | continue | extend_in_flight | fork_wsd_cooldown | scale_next_tier | confirm_seed | rebenchmark_clean_hw | promote | review_evaluation | review_preflight | review_status",
    "failed_checks": [],
    "confidence": 0.91,
    "within_grace_period": false,
    "frontier_delta_slope": -0.006,
    "hardware_validity_flag": "clean",
    "m_flop": {"point": 1.28, "ci_low": 1.19, "ci_high": 1.38},
    "m_wallclock": {"point": 1.21, "ci_low": 1.12, "ci_high": 1.31},
    "m_dollar": {"point": 1.21, "ci_low": 1.12, "ci_high": 1.31},
    "multiplier_trend": "expanding",
    "in_ambiguity_band": false,
    "baseline_fairness_ok": true,
    "rationale": "z=-3.4 vs archived frontier at 40% tokens; delta slope widening; MFU steady at 54%."
  }
  ```

---

### Layer 3 — Unlimited Analytical Escape Hatch

#### `query_metrics_sql`
Executes read-only in-memory DuckDB SQL over Parquet-backed `step_metrics`, `layer_metrics`, `weight_spectrum_metrics`, `optimizer_metrics`, `precision_metrics`, `kernel_benchmarks`, `resource_profiles`, `loss_anomalies`, `eval_results`, `corpus_windows`, `inference_benchmarks`, `cluster_goodput_windows`, and views (`v_eval_evidence`, `v_frontier_bpb_vs_flops`, `v_monorepo_progression`, `v_run_resource_summary`, `v_precision_health_summary`, `v_weight_grokking_signals`, `v_optimizer_efficiency_summary`, `v_nll_information_profile`, `v_inference_ptq_summary`).
* **Inputs:** `{ "sql": "SELECT ...", "limit"?: 200 }`
* **Outputs:** `{ "columns": [...], "rows": [...], "truncated": false, "elapsed_ms": 42 }`

---

## 3. Write, Archive CRUD, Continuity & Orchestration Tools

All mutating tools accept an `idempotency_key` and operate under `reishi_mcp_operator` guardrails:

* **`archive_create_experiment` / `archive_update_experiment` / `archive_record_verdict`** — Full experiment lifecycle over `reishi.experiments`, `reishi.idea_inbox`, and `reishi.research_threads`. Records `novelty_status`, `closest_precedent_ids`, and `prior_art_delta_summary` from `check_idea_prior_art`, auto-computes `idea_embedding`, and warns on duplicate cosine > `0.92`. Deleting completed runs is forbidden—use `verdict = 'superseded'` or `'invalid'`.
* **`log_error_event` / `upsert_incident` / `resolve_incident`** — Full lifecycle CRUD over `reishi.error_events` and `reishi.incidents`: logs raw dev/runtime errors & perf anomalies (auto-deduplicated by `error_fingerprint`), records investigation trails, and persists resolved root causes, verified before/after impact metrics, `fixed_in_git_sha`, and regression `prevention_guard`s.
* **`record_journal_entry`** — Appends a structured decision & `pending_followups` entry to `reishi.operator_journal` so restarted or swapped operator models inherit exact continuity.
* **`run_zero_cost_probe` / `run_notebook_probe`** — Runs static FLOP/VRAM/roofline estimation, single-checkpoint mechanistic diagnostics (layer ablation/CKA, logit lens, eval error clustering), or sandboxed analytical Jupyter notebooks (`nbclient`, saved to `reishi.notebooks`) without launching a full training job.
* **`submit_experiment`** — Idempotently launches a candidate-only run (or delegated parallel portfolio / BO-ASHA sweep / WSD cooldown branch) through `RunnerAdapter`. Automatically enforces hard budget envelopes, Protected-Paths Guard, Pre-Flight Gate, and `env_fingerprint` calibration—running **100% autonomously across all tiers by default** (no blocking human approval gates unless explicitly enabled in config). Completed and live runs are **automatically archived and plotted** on Centerpiece Views 1 & 2.
* **`steer_run`** — Live mid-run or between-run control: `prune`, `extend_tokens`, `fork_wsd_cooldown`, or **`apply_weight_nudge`** (executes a learned/spectral/soup weight intervention with explicit `opt_state_policy`, pre-nudge atomic checkpoint, immediate rollback guard, and $K$-step washout-survival tracking).
* **`submit_skeptic_review`** — Records an independent **Adversarial Skeptic** audit (`reishi.agent_reviews`) verifying no hidden FLOPs, leakage, precision collapse, domain cherry-picking, or hardware-confounded wallclock before promotion.
* **`query_literature_feed`** — Reads distilled external papers/kernels/open-weight releases (`reishi.external_literature_feed`) for autonomous ideation through `check_idea_prior_art()`.
* **`list_compute_connectors` / `list_model_providers`** — Inspects live connected compute pools (local GPUs, Colab/Kaggle pull-workers with remaining session TTL & Kaggle weekly quota, TPU/Tenstorrent) and active AI operator backends (`acp_agy` subscriptions, local vLLM/Ollama APIs, rate-limit status).
* **`request_promotion`** — Submits a verified candidate (after passing Skeptic audit) to the **Autonomous Promotion Pipeline** (auto-rebases + runs fast `composition` verification if frontier advanced, enforces strict scale-transfer/fairness/multi-length audits, then atomically merges into frontier branch, updates `frontier_anchors`, appends to `multiplier_waterfall`, exports the verified RSI RL trajectory, and updates the live charts with zero human intervention required).
