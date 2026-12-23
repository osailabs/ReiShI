# ReiShI — Canonical FLOP Accounting & Compute-Multiplier Specification

Because `BPB ↓ vs. Log FLOPs` is ReiShI's North Star metric, every run and external reference model must be scored under **one strict, ungameable mathematical protocol**—including Day-0 bootstrap, tokenizer changes, late-blooming runs, and hardware anomalies.

---

## 1. Canonical FLOP Accounting (Direct vs. All-In)

Naive $6 N D$ approximations break down for long context, Mixture-of-Experts (MoE), Multi-Token Prediction (MTP), and heavy synthetic-data pipelines. ReiShI records two explicit compute totals per step:

### A. Direct Pretraining FLOPs ($C_{\text{direct}}$)
Algorithmic $C_{\text{direct}}$ always uses the canonical $3\times$ forward FLOPs (1× forward + 2× backward). Activation recomputation affects **HFU and wallclock ($M_{\text{wallclock}}$)**—never algorithmic $C_{\text{direct}}$:

$$C_{\text{direct}}(\text{tok}) = 6 \cdot N_{\text{active,non-embed}} + C_{\text{attn}}(\text{tok}) + C_{\text{router}}(\text{tok}) + C_{\text{mtp}}(\text{tok}) + C_{\text{opt}}(\text{tok})$$

Where:
* **$N_{\text{active,non-embed}}$**: exact active non-embedding parameters per token (counting only top-$k$ routed experts + shared experts for MoE, plus active LM head).
* **Attention quadratic term ($C_{\text{attn}}$)**: $12 \cdot n_{\text{layers}} \cdot d_{\text{attn}} \cdot L_{\text{eff}}$ per token (using effective attended context length $L_{\text{eff}}$, accounting for causal masking, sliding-window size $W$, or GQA/MLA projections accurately).
* **Router & auxiliary heads**: exact FLOPs for MoE gating projections and any auxiliary MTP prediction heads.
* **Non-trivial optimizer matrix FLOPs ($C_{\text{opt}}$)**: amortized per-token FLOPs for second-order / orthogonalized / learned optimizers (Newton-Schulz iterations in Muon, Kronecker eigendecompositions in SOAP/Shampoo, learned optimizer forward passes); negligible for AdamW/Lion, explicit for heavy matrix optimizers so wallclock and FLOP accounting stay honest.
* **Parameter optimality tags**: every point on the frontier records $(N_{\text{active}}, N_{\text{total}}, D, D / N_{\text{active}})$ plus `optimizer_state_bytes_per_param`.

### B. All-In Total FLOPs ($C_{\text{all-in}}$ — Per-Token Amortization)
Prevents gaming the training-FLOP axis by hiding heavy compute in offline synthetic data generation, teacher distillation, or LLM filtering—without unfairly charging an entire corpus's prep cost to a tiny probe run:

$$c_{\text{prep}}(\text{tok}) = \frac{C_{\text{upstream\_data\_prep}}}{D_{\text{corpus\_total}}}, \qquad C_{\text{all-in}} = C_{\text{direct}} + \sum_{\text{tok}} c_{\text{prep}}(\text{tok}) + C_{\text{run\_specific\_overhead}}$$

* Corpus-wide filtering/synthetic FLOPs amortize linearly per token consumed.
* Run-specific overhead (e.g., per-run online distillation teacher FLOPs or delegated inner-loop sweep FLOPs) is charged directly to `run_specific_overhead_flops`.
* Both `direct_flops` and `all_in_flops` are stored on every row and toggleable on Centerpiece View 1.

---

## 2. Day-0 Cold-Start Bootstrap & Archive-as-Baseline Frontier Surfaces

### Day-0 Bootstrap Protocol (Empty Archive)
Archive-as-Baseline requires an initial anchor before 99% candidate-only execution starts:
1. Run 1 initial WSD trunk + short cooldown branches across 2–3 compute scales (`T1`, `T2`) plus 2–3 baseline seed repeats at `T1`.
2. This seeds `frontier-v001` (both `stable_trunk` and `decayed` reference surfaces), calibrates the initial `env_fingerprint`, and initializes the noise model.
3. **Bayesian Variance Shrinkage (Cold-Start Safety):** Until $N \ge 10$ historical runs accumulate at a given compute scale, the pooled variance blends a conservative prior $\sigma_0$ with observed sample variance $s^2$:
   $$\hat{\sigma}^2_{\text{shrunk}} = \frac{\nu_0 \sigma_0^2 + (N - 1) s^2}{\nu_0 + N - 1}$$
   combined with Student-$t$ critical values so early Week-1 runs never falsely promote noise.

### Continuous Frontier Reference Surface
For each `(eval_suite_id, axis_type, schedule_phase)`, ReiShI fits:

$$L_{\text{base}}(C) = E + A \cdot C^{-\alpha}$$

* Fitted via weighted nonlinear least squares over verified checkpoints (recording `contributing_run_ids` and covariance matrix $\Sigma_\theta$ in `frontier_anchors.curve_fit_params`).
* Precomputed into a dense monotone lookup table (`interpolated_surface`) for sub-millisecond in-flight scoring.

---

## 3. Triple Compute Multipliers ($M_{\text{FLOP}}$, SKU-Matched $M_{\text{wallclock}}$, and Cross-SKU $M_{\text{dollar}}$)

Given a candidate achieving BPB $L_{\text{cand}}$ at compute $C_{\text{cand}}$, wallclock $T_{\text{cand}}$ on `hardware_sku`, and dollar cost $S_{\text{cand}} = T_{\text{cand}} \cdot \text{rate}_{\text{SKU}}$ (in the **same `schedule_phase`** as the reference anchor):

1. **Invert the archived frontier curves:**
   * FLOP anchor (`hardware_sku = 'any'`): $C_{\text{equiv}} = L_{\text{base,FLOP}}^{-1}(L_{\text{cand}})$
   * Wallclock anchor (**strictly SKU-matched** so faster GPUs never create fake wallclock multipliers!): $T_{\text{equiv}} = L_{\text{base,wall,SKU}}^{-1}(L_{\text{cand}})$
   * Dollar anchor (cross-SKU normalized): $S_{\text{equiv}} = L_{\text{base,\$}}^{-1}(L_{\text{cand}})$
2. **Compute all three multipliers:**
   $$M_{\text{FLOP}} = \frac{C_{\text{equiv}}}{C_{\text{cand}}}, \qquad M_{\text{wallclock}} = \frac{T_{\text{equiv}}}{T_{\text{cand}}} \approx M_{\text{FLOP}} \cdot \frac{\text{MFU}_{\text{cand}}}{\text{MFU}_{\text{base,SKU}}}, \qquad M_{\text{dollar}} = \frac{S_{\text{equiv}}}{S_{\text{cand}}}$$
3. **Confidence Intervals:** Propagate $\Sigma_\theta$ and $\hat{\sigma}_{\text{shrunk}}$ via Monte Carlo / delta method into `[ci_low, ci_high]`:
   * **Verified win:** `ci_low > 1.0` on primary multiplier (passing fairness + causality + skeptic audit).
   * **Ambiguity band:** `ci_low <= 1.0 < ci_high` with promising point estimate → *only* here may the engine extend tokens in-flight or run 1 confirmation seed.
   * **Clear loss:** `ci_high < 1.0` → prune/refute.
4. **Kernel & Precision Multiplier Rule (`kernels` / `precision_stability`):**
   * Custom Triton/CUDA kernels and FP8/MXFP8/FP4 precisions win via **$M_{\text{wallclock}}$ / $M_{\text{dollar}} > 1.0$** even when algorithmic $M_{\text{FLOP}} \approx 1.0$ (or slightly $< 1.0$, e.g. `0.98×` FLOP with `1.65×` throughput → `1.62×` net $M_{\text{wallclock}}$), **subject to a strict stability & quality-floor check** (no silent precision collapse in `precision_metrics` and BPB degradation bounded strictly below the throughput gain).
5. **Attention & Architecture Redesign Context/State Parity:**
   * Any `attention` or `architecture` redesign must pass **multi-length context evals** (`4k, 16k, 32k, 64k`) and log `kv_or_state_bytes_per_token` so linear/SSM/sparse attention designs cannot win at short 2k context while collapsing at long context or blowing up serving memory.
6. **Fair Optimizer Benchmarking Protocol (`optimizer_schedule`):**
   * **LR & WD Basin Parity (`opt_lr_sweep`):** Never judge Optimizer B at Optimizer A's learning rate. Every new optimizer runs a fast automated $\mu\text{P}$ coordinate check + 1D/2D LR/WD sweep first, recording optimal LR and **basin width** (`lr_basin_width_log10` — wide flat basins are preferred over fragile spikes).
   * **Batch / GNS & Post-Cooldown Parity:** Always log `batch_to_gns_ratio` ($B / B_{\text{crit}}$) and verify gains survive **WSD cooldown** (not just early-step curvature advantages), accounting honestly for `opt_step_ms`, `opt_flops_per_step`, and `optimizer_state_bytes_per_param` in `M_wallclock` & `M_dollar`.
7. **Weight-Space Intervention & Washout-Survival Audit (`weight_space`):**
   * Every mid-training or between-run weight nudge (`reishi.weight_interventions`) is evaluated at **both 0 steps** (`post_0step_val_bpb`) **and $K$ steps later** (`post_kstep_val_bpb`) to verify `survived_opt_washout`—proving the optimizer's momentum didn't erase the nudge and that real generalization (`val_bpb` / `monorepo_eval_log_ppl`, not just `train_bpb`) improved! Any offline weight-space meta-model training cost is accounted in `run_specific_overhead_flops`.
8. **Hardware-Confounded Wallclock Rule:** If `resource_profiles` flags `hardware_validity_flag != 'clean'` (thermal throttling, straggler rank, or I/O contention), `M_wallclock` and `M_dollar` are explicitly marked **hardware-confounded**—never refute a valid algorithmic `M_FLOP` gain due to a noisy node; re-benchmark throughput on a clean slice.

---

## 4. Slope-Aware Early Pruning (Protecting Late-Blooming Ideas)

Naive threshold pruning falsely kills ideas that start slower before overtaking the baseline (e.g., Muon/second-order optimizers, MoE router warm-in, larger batch sizes, auxiliary MTP heads). ReiShI enforces **two simultaneous safeguards**:

1. **Axis-Aware Grace Period (`grace_period_pct`):** Auto-pruning is disabled for the first `15%` of target tokens by default (`25%` for `optimizer`, `MoE`, and `schedule` axes). Catastrophic failure (`NaN`/`Inf`, OOM, dead-router collapse) still terminates immediately at `0%`.
2. **Level + Slope Gate:** After the grace period, auto-prune **only if both** conditions hold:
   * **Level:** `frontier_z_score > +z_kill` (statistically worse than archived frontier envelope), **AND**
   * **Slope:** `frontier_delta_slope >= 0` ($d(\Delta \text{BPB})/d\log C \ge 0$ — the gap is *not* narrowing).
   If a candidate trails at 18% tokens but is converging sharply toward the frontier, **do not prune it**.

---

## 5. Shift vs. Slope Classification (Finding Expanding Multipliers)

When a candidate is measured at $\ge 2$ compute scales $C_1 < C_2$, compute the log-multiplier slope:

$$\gamma = \frac{\log M(C_2) - \log M(C_1)}{\log(C_2 / C_1)}$$

| Classification | Condition | Interpretation & Action |
| :--- | :--- | :--- |
| **`expanding`** | $\gamma > +\epsilon$ (statistically > 0) | Improves the **scaling exponent** $\alpha$ — multiplier *grows* at larger scale. Highest-priority promotion target. |
| **`constant`** | $|\gamma| \le \epsilon$ and $M > 1.0$ | True **horizontal shift** (fixed multiplier across scale). High-value win; promote and stack. |
| **`decaying`** | $\gamma < -\epsilon$ (trending toward $1.0\times$) | Small-scale artifact / warmup trick that washes out at scale. Do **not** spend Tier-3 compute on it. |

---

## 6. WSD Trunk Protocol, Tokenizer Swaps & Eval Suite Rotation

* **WSD Fair Comparison Rule:** Maintain a shared Warmup–Stable trunk and fork short **10–15% cooldown branches** at `0.1×, 0.25×, 0.5×, 1×` FLOPs. **Never** compare a `stable_trunk` checkpoint against a `decayed` anchor; schema constraints (`schedule_phase`) enforce phase-matched comparisons automatically.
* **Tokenizer Changes & Monorepo Scoring:** Every eval checkpoint stores raw `nll_sum`, `byte_count`, and `token_count`. Per-token `log_ppl` is strictly valid only within a fixed tokenizer; whenever a tokenizer changes, `bpb = nll_sum / (byte_count * ln(2))` provides the exact continuous bridge on both UncheatableEval and Monorepo charts.
* **Eval Suite Rotation:** When an UncheatableEval suite ages and rotates (`uncheatable_v1 → v2` in `reishi.eval_suites`), the orchestrator automatically back-evaluates archived frontier checkpoints and external models onto `v2` so the `BPB vs. FLOPs` curve remains unbroken.

---

## 7. Compounded Multiplier Waterfall & Stacking Audit

Every promoted frontier generation $g$ records:
* Incremental multiplier vs. generation $g-1$: $M_g^{\text{inc}}$
* Cumulative multiplier vs. Day-1 anchor: $M_g^{\text{cum}} = \prod_{k=1}^{g} M_k^{\text{inc}}$ (cross-checked directly against the Day-1 archived curve)
* **Stacking Efficiency** (when composing independent wins $A$ and $B$):
  $$\eta_{\text{stack}} = \frac{M_{A+B}}{M_A \cdot M_B}$$
  Values near `1.0` confirm orthogonal compounding; values well below `1.0` alert the operator that those two axes share overlapping headroom.
