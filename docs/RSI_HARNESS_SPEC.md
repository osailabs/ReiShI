# ReiShI — Recursive Self-Improvement (RSI) Harness Specification

ReiShI is not merely a static experiment runner; it is a **two-level RSI harness** where:
1. **First-Order Loop ($M_k \to M_{k+1}$):** Autonomous agents continuously discover and stack compute multipliers across *every* axis (`corpus`, `kernels`, `precision_stability`, `architecture`, `attention`, `optimizer_schedule`, `weight_space`, `objective_midtrain`, `posttrain_rlvr`, `systems_distributed`).
2. **Second-Order Loop ($O_n \to O_{n+1}$ & Weight-Space Meta-Models):** The archive, diagnostic tooling, surrogate priors, **weight-space generalization/grokking models** (trained over compressed weight-delta & spectral trajectories to recognize generalization onset and nudge weights during or between runs), synthetic data flywheel, and eventually the **operating research model itself** improve recursively—governed by a strict immutable measurement core so the loop can never wirehead.

---

## 1. Three-Zone Self-Modification Governance (Safe RSI vs. Anti-Wireheading)

To enable genuine self-improvement without corrupting ground truth (Goodhart's Law / metric tampering), every file in the codebase belongs to one of three strictly enforced zones:

| Zone | Scope | Self-Modification Rule | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Zone A — Model, Kernels, Optimizers & Weight-Space Ops** | Model architectures, attention modules, custom Triton/CUDA kernels, FP8/FP4 quantization ops, optimizers (Muon/SOAP/Shampoo/learned optimizers), weight-space interventions/nudgers, dataloaders, corpus mixtures, synthetic generators, RLVR recipes. | **Freely self-modifiable per experiment** in isolated worktrees. | Fast Pre-Flight Gate (`<60s`) + `T0_kernel_bench` / `opt_lr_sweep` / rollback-guarded `weight_interventions` + Archive-as-Baseline scoring. |
| **Zone B — Evolvable Research & Weight-Space Meta-Tooling** | Diagnostic probes, **weight-space meta-models** (`weight_meta_train`: grokking/generalization detectors & learned weight nudgers), corpus quality classifiers, archive surrogate meta-models, BO/ASHA search policies, headroom attribution heuristics, operator prompts & multi-agent workflows. | **Versioned self-improvement allowed (`axis = 'harness_rsi'` or `'weight_space'`).** | **Historical Archive / Trajectory Replay Gate:** must improve prediction calibration, generalization-nudge survival, hit rate, or discovery ROI on held-out archive trajectories before promotion. |
| **Zone C — Immutable Trusted Computing Base (TCB)** | Canonical FLOP counter (`packages/sdk/flops.py`), causality/anti-leakage test, `T0_kernel_bench` numerical oracle, UncheatableEval & Monorepo evaluators (`packages/eval/`), `sealed_audit` schema, budget & deadlock enforcers. | **Strictly immutable to autonomous runs.** Blocked automatically by Pre-Flight Protected-Paths Guard. | Human-only merge + mandatory fresh Calibration Canary to preserve Archive-as-Baseline validity. |

---

## 2. Second-Order RSI Loop: Evaluating & Upgrading the Operator ($O_n \to O_{n+1}$)

The research agent itself is versioned and benchmarked in `reishi.operator_versions` and `reishi.operator_evals`:

### Operator Quality Metrics
* **Frontier Hit Rate:** fraction of executed experiments achieving verified $M_{\text{FLOP}} > 1.0$ or $M_{\text{wallclock}} > 1.0$.
* **Scientific Prediction Calibration:** MAE / Brier score between the operator's `quantitative_prediction` and actual observed $M_{\text{FLOP}}$ / $M_{\text{wallclock}}$.
* **Research ROI (Second-Order Compute Multiplier):** realized $\Delta \log(M_{\text{cum}})$ per GPU-hour burned (including failed probes, sweeps, and evals).
* **Diagnosis-to-Fix Conversion Rate:** fraction of refuted experiments whose agent diagnosis directly produces a confirmed follow-up win.
* **Exploration Diversity:** entropy across experiment axes and `idea_embedding` dispersion (catches mode collapse into local micro-tweaking).

### Shadow / Replay Promotion Gate (`O_n → O_{n+1}`)
Before promoting a new operator model, prompt strategy, or internal newly trained model into live control:
1. Run `O_{n+1}` in **offline archive replay** across historical decision points (given frozen `get_research_context()` snapshots from past generations).
2. Score whether `O_{n+1}` selects better headroom opportunities, predicts winners/losers more accurately, and avoids known dead ends better than `O_n`.
3. Optionally run `O_{n+1}` in **live shadow mode** (proposing actions scored against `O_n`'s outcomes) before shifting cluster allocation.

### Verifiable RSI Trajectory Export (Self-Generating RL Data)
Every completed experiment produces a clean, execution-verified episode:
`(context_snapshot → check_idea_prior_art → hypothesis + code_diff → preflight + kernel/precision diagnostics → verified M_FLOP / M_wallclock / M_dollar reward → diagnosis)`
Exporting these trajectories creates a continuously growing, **objectively verifiable RL/SFT dataset** for training stronger future research agents (`M_k` → RLVR on archive trajectories → `O_{n+1}`).

---

## 3. Adversarial Multi-Agent Role Separation (Defeating Confirmation Bias)

Rather than one monolithic prompt rationalizing its own hypotheses, the operator layer splits into five specialized roles communicating over the shared Research Archive & MCP plane:

1. **Architect / Hypothesizer:** Synthesizes high-EV bets across corpus, kernels, precision, attention, and architecture using Headroom Attribution, Archive Synthesis, External Literature Feed, and optional human `idea_inbox` seeds.
2. **Implementer / Kernel Engineer:** Translates approved hypotheses into clean PyTorch / Triton / CUDA / FP8-FP4 patches passing Pre-Flight and `T0_kernel_bench`.
3. **Adversarial Skeptic / Auditor (`reishi.agent_reviews`):** Independent agent invoked automatically before every Frontier Promotion (and on suspiciously large gains). Explicitly incentivized to **break** the candidate: hunts for hidden/uncounted FLOPs, causal leakage, tokenizer artifacts, domain cherry-picking, hardware-confounded `M_wallclock`, precision drift, or scaling decay.
4. **Data / Corpus Scientist:** Owns corpus analytics, mixing laws, synthetic data generation flywheel, and model-collapse / diversity defense.
5. **Portfolio Strategist:** Allocates heterogeneous GPU pools across tiers (`T0`–`T3`), schedules WSD cooldown branches, enforces exploration-vs-exploitation balance, and pivots saturated threads.

---

## 4. Full Capability Lifecycle & Synthetic Data Flywheel

To close recursive self-improvement beyond base compression:
1. **Base Pretraining (`BPB ↓ vs. Log FLOPs`):** Core engine via WSD trunks, architecture/attention/kernel/precision/corpus multipliers.
2. **Mid-Training / Annealing & Context Extension (`midtrain_anneal`):** High-signal repo/math/reasoning annealing during WSD cooldown + progressive long-context scaling (`4k → 32k → 128k`).
3. **Post-Training / Verifiable-Reward RL (`posttrain_rlvr`):** Execution-verified coding, repo bug-fixing, math, and formal reasoning RL—unlocking agentic capability and generating verified reasoning traces.
4. **Synthetic Data Flywheel + Model-Collapse Guards:**
   $$M_k \xrightarrow{\text{RLVR}} M_k^{\text{reason}} \xrightarrow{\text{generate + execution-verify}} D_{k+1} \xrightarrow{\text{pretrain / anneal}} M_{k+1}$$
   * Every `dataset_snapshot` records `generator_model_run_id`, **`recursion_depth`** ($g = 0, 1, 2, \dots$), **`verifier_type`** (`execution_verified | formal_proof | heuristic | unverified`), `real_token_frac`, and **`diversity_metrics`** (lexical/semantic entropy, n-gram novelty, tail-distribution retention vs. human ground truth).
   * Synthetic generation compute is strictly tracked in `upstream_prep_flops` and amortized into `all_in_flops`.

---

## 5. External Frontier Knowledge Ingestion (Avoiding Closed-Bubble Stagnation)

An automated ingestion worker monitors external research sources (arXiv papers, lab blogs, Triton/CUDA kernel releases, optimizer discoveries, newly published open-weight base models):
* Distills actionable methods into structured hypotheses → pushes them into `reishi.external_literature_feed` → automatically runs `check_idea_prior_art()` → queues genuinely novel, high-relevance ideas into `reishi.idea_inbox`.
* Queues newly released open-weight base models for one-time evaluation into `reishi.external_reference_models` so the `BPB vs. FLOPs` chart always reflects the live external frontier.

---

## 6. Long-Horizon Anti-Goodhart & Transfer-Drift Monitoring

Over hundreds or thousands of autonomous iterations, any directly optimized proxy metric can drift from real intelligence:
* **BPB-to-Downstream Transfer Correlation (`reishi.transfer_drift_checks`):** Periodically measures Pearson/Spearman correlation between `uncheatable_bpb` / `monorepo_eval_log_ppl` drops and **execution-verified downstream benchmarks** (repo bug-fixes, executable code/math, long-context retrieval) + human-only `sealed_audit` evals. Alerts immediately if proxy-to-capability transfer weakens.
* **Multi-Axis Capability Regression Matrix:** Enforces non-regression floors across code, math, general knowledge, long-context (`4k–64k+`), and calibration so gains on one domain never silently cannibalize others.

---

## 7. Meta-Efficiency & RSI Compounding-Rate Telemetry

Tracked continuously in `reishi.meta_efficiency_snapshots` and surfaced on the human monitoring dashboard:
* **RSI Compounding Rate:** $\Delta \log(M_{\text{cum,FLOP}}) / \text{week}$, $\Delta \log(M_{\text{cum,wallclock}}) / \text{week}$, and $\Delta \log(M_{\text{cum,\$}}) / \$1\text{k}$ total spend.
* **Research Overhead Ratio:** fraction of total GPU-hours spent on exploration, failed probes, kernel benches, evals, and calibration vs. frontier training.
* **Operator Inference ROI:** operator LLM token/API cost per unit of realized compute multiplier—ensuring research compute and inference spend stay balanced.
