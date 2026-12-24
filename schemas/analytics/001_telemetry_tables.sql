-- ReiShI High-Frequency Telemetry, Kernel, Precision & Corpus Analytics Schema (Parquet-First + DuckDB)
--
-- Lock-Free Multi-Writer Architecture:
--   1. Writers (training SDK, kernel benchmarker, Tailscale flush daemon) emit immutable
--      Hive-partitioned ZSTD Parquet segments:
--        <parquet_root>/<table_name>/run_id=<run_id>/part_<seq>.parquet
--   2. Readers (MCP server, Web UI, analysis scripts) open DuckDB in-memory (`:memory:`)
--      over local disk (`mode = "local"`) or Tailscale S3/MinIO `httpfs` (`mode = "remote"`).
--
-- Universal Join Keys: (run_id, step, ts) + dataset_snapshot_id

-- ---------------------------------------------------------------------------
-- 1. Step-Level Training & Optimization Telemetry
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS step_metrics (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,

    -- Compute & progression axes
    tokens_seen             BIGINT NOT NULL,
    direct_flops            DOUBLE NOT NULL,
    all_in_flops            DOUBLE NOT NULL,
    wallclock_gpu_hours     DOUBLE,
    schedule_phase          VARCHAR NOT NULL DEFAULT 'stable_trunk', -- 'stable_trunk'|'decayed'|'cosine_mid'|'anneal'|'rlvr'
    is_wsd_cooldown         BOOLEAN NOT NULL DEFAULT FALSE,

    -- Decomposed loss, NLL & information-theoretic signals
    train_loss              DOUBLE,
    train_bpb               DOUBLE,
    loss_p50                DOUBLE,
    loss_p90                DOUBLE,
    loss_p99                DOUBLE,
    pred_entropy            DOUBLE,      -- predictive entropy H(p)
    calibration_gap         DOUBLE,      -- H(p) - NLL (separates confident-wrong vs uncertain-underfit)
    decision_tok_nll        DOUBLE,      -- NLL on high-entropy "forking" reasoning/identifier tokens
    boilerplate_tok_nll     DOUBLE,      -- NLL on low-entropy deterministic continuation tokens
    icl_context_slope       DOUBLE,      -- d(NLL) / d(log(pos)) within context (in-context learning rate)
    top1_acc                DOUBLE,
    top5_acc                DOUBLE,
    true_tok_mrr            DOUBLE,      -- mean reciprocal rank of ground-truth token
    logit_z_loss            DOUBLE,      -- LogSumExp^2 logit drift indicator
    excess_rho_loss         DOUBLE,      -- current NLL - small reference model irreducible NLL (learnability)
    memorization_canary_nll DOUBLE,      -- NLL on controlled repeated canary strings vs fresh text
    val_bpb_overall         DOUBLE,
    val_bpb_by_domain       JSON,        -- {"code": 0.351, "math": 0.412, "web": 0.618}
    loss_by_pos_bucket      JSON,        -- {"0-128": 2.1, "128-1k": 1.8, "1k-8k": 1.65, "8k-32k": 1.61}
    aux_losses              JSON,        -- {"moe_load_balance": ..., "router_entropy": ..., "dropped_tok_rate": ..., "mtp_h2": ...}

    -- Optimization & numerical health
    lr                      DOUBLE,
    grad_norm_global        DOUBLE,
    grad_clip_rate          DOUBLE,
    loss_scale              DOUBLE,
    fp8_overflow_count      INTEGER DEFAULT 0,
    nan_inf_count           INTEGER DEFAULT 0,

    -- Efficiency, compilation tax & energy at step
    tokens_per_sec_per_gpu  DOUBLE,
    mfu                     DOUBLE,
    hfu                     DOUBLE,
    jit_compile_sec         DOUBLE DEFAULT 0.0, -- XLA / Triton compilation time incurred on this step
    joules_per_token        DOUBLE,      -- gpu_power_w / tokens_per_sec_per_gpu

    -- Live Archive-as-Baseline comparison (phase-matched in-flight!)
    frontier_ref_bpb        DOUBLE,
    frontier_delta_bpb      DOUBLE,
    frontier_delta_slope    DOUBLE,
    frontier_z_score        DOUBLE,
    live_m_flop_est         DOUBLE
);

-- ---------------------------------------------------------------------------
-- 2. Layer- & Component-Wise Optimization / Stability Telemetry
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS layer_metrics (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    layer_idx               INTEGER NOT NULL, -- -1 for embeddings, -2 for lm_head
    component               VARCHAR NOT NULL, -- 'embed'|'attn_q'|'attn_k'|'attn_v'|'attn_o'|'mlp'|'router'|'norm'|'lm_head'
    grad_norm               DOUBLE,
    param_norm              DOUBLE,
    update_to_weight_ratio  DOUBLE,           -- ||Delta W|| / ||W||
    act_max                 DOUBLE,
    outlier_kurtosis        DOUBLE,           -- max(|x|) / RMS(x) — early warning of FP8/FP4 collapse
    max_attn_logit          DOUBLE,           -- attention entropy-collapse indicator
    dead_unit_frac          DOUBLE,           -- dead neurons or unrouted experts
    repr_rank_proxy         DOUBLE,           -- effective representation rank / collapse check
    residual_branch_ratio   DOUBLE,           -- ||branch(x)|| / ||x|| (exposes dead/bypassed blocks)
    layer_delta_cos_sim     DOUBLE,           -- cos(h_l, h_{l-1}) across depth
    attn_sink_mass          DOUBLE,           -- fraction of attention mass on BOS/sink tokens
    attn_head_entropy       DOUBLE,           -- mean attention entropy across heads
    mean_attended_dist      DOUBLE,           -- mean attended token distance (attention redesign audit)
    router_flip_rate        DOUBLE,           -- % of tokens switching MoE expert since last checkpoint
    loop_pass_idx           INTEGER,          -- loop iteration r=0..R-1 for looped-depth trunks (SeedV0Model)
    loop_residual_delta     DOUBLE,           -- ||h^(r+1) - h^(r)|| / ||h^(r)||
    loop_exit_nll           DOUBLE,           -- early-exit NLL at loop pass r
    adam_v_mean             DOUBLE,
    grad_cos_sim            DOUBLE
);

-- ---------------------------------------------------------------------------
-- 3. Weight-Space Spectral, Trajectory & Grokking Radar Telemetry
--    1-to-1 superset of model1-recipe's 20 width- & permutation-invariant features
--    (`experiments/seed_v0_cpt/GROKKING_RADAR_SPEC.md`) for Analytical Grokking Radar,
--    surgical CPT steering, and weight-space meta-models.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS weight_spectrum_metrics (
    run_id                      VARCHAR NOT NULL,
    step                        BIGINT NOT NULL,
    layer_idx                   INTEGER NOT NULL,
    component                   VARCHAR NOT NULL, -- 'qkv'|'w_o'|'shared_hub'|'mlp_up'|'mlp_down'|'moe_expert'|'loop_adapter'|'embed'|'lm_head'
    -- Spectral weight geometry (W = U Sigma V^T, width & gauge invariant)
    frobenius_norm              DOUBLE,           -- ||W||_F
    delta_frob_norm_rel         DOUBLE,           -- Delta ||W||_F / ||W||_F
    delta2_frob_norm            DOUBLE,           -- Delta^2 ||W||_F (pre-grokking peak & pruning knee)
    spectral_norm               DOUBLE,           -- sigma_1(W)
    sigma1_to_frob              DOUBLE,           -- sigma_1 / ||W||_F
    stable_rank                 DOUBLE,           -- ||W||_F^2 / sigma_1^2
    delta_stable_rank           DOUBLE,           -- Delta srank(W)
    effective_rank              DOUBLE,           -- exp(spectral_entropy)
    sigma1_to_sigma2            DOUBLE,           -- leading spectral gap
    sigma4_to_sigma16           DOUBLE,           -- tail decay ratio
    spectral_entropy            DOUBLE,           -- H(sigma_i^2 / sum sigma_j^2)
    esd_powerlaw_alpha          DOUBLE,           -- heavy-tailed ESD exponent (HTSR)
    weight_kurtosis             DOUBLE,           -- kurtosis(W)
    weight_near_zero_frac       DOUBLE,           -- pruning / crystallization sparsity
    top_singular_values         JSON,             -- compact top-k singular values array
    -- Temporal gradient dynamics (Grokfast & Slingshot observables)
    grad_low_freq_energy_ratio  DOUBLE,           -- ||g_slow||_F / (||g_fast||_F + eps)
    cos_g_fast_g_slow           DOUBLE,           -- cos(g_fast, g_slow)
    grad_temporal_persistence   DOUBLE,           -- cos(g_t, g_{t-K})
    cos_w_g_slow                DOUBLE,           -- cos(W, g_slow) (radial growth vs tangential rotation)
    cos_w_g_fast                DOUBLE,           -- cos(W, g_fast)
    -- Weight trajectory & landscape sharpness
    delta_w_norm                DOUBLE,           -- ||W_t - W_{t-K}||_F
    delta_w_cos_sim             DOUBLE,           -- cos(Delta W_t, Delta W_{t-K})
    dist_from_init_ratio        DOUBLE,           -- ||W_t - W_0||_F / ||W_0||_F
    sam_sharpness_proxy         DOUBLE,           -- L(W + eps * g_hat) - L(W)
    hessian_top_eig_proxy       DOUBLE,           -- top Hessian eigenvalue proxy
    -- Cross-module & specialization invariants
    adjacent_subspace_alignment DOUBLE,           -- ||U_{l+1,1:4}^T V_{l,1:4}||_F / 2 (multi-hop circuit lock-in)
    specialization_entropy      DOUBLE,           -- attention head entropy or MoE routing entropy / Gini
    -- Compressed weight-delta / low-rank SVD snapshot pointer for weight-space meta-models
    weight_delta_uri            VARCHAR
);

-- ---------------------------------------------------------------------------
-- 4. Optimizer Preconditioner, Conditioning & Gradient-Noise-Scale Telemetry
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS optimizer_metrics (
    run_id                      VARCHAR NOT NULL,
    step                        BIGINT NOT NULL,
    param_group                 VARCHAR NOT NULL, -- '2d_hidden'|'attn_qkv'|'mlp'|'embed'|'lm_head'|'norm_1d'|'router'
    optimizer_name              VARCHAR NOT NULL, -- e.g. 'muon'|'adamw'|'soap'|'shampoo'|'ademamix'|'schedule_free'|'learned_opt'
    effective_lr                DOUBLE NOT NULL,
    rms_update_norm             DOUBLE,           -- RMS(||Delta W||) for muP / spectral scaling audit
    update_to_weight_ratio      DOUBLE,           -- ||Delta W|| / ||W||
    update_effective_rank       DOUBLE,           -- effective rank of update matrix (critical for Muon/SOAP/Shampoo)
    grad_update_cos_sim         DOUBLE,           -- cos(grad, actual_update)
    momentum_sign_agreement     DOUBLE,           -- frac of coords where sign(grad) == sign(momentum)
    grad_noise_scale_b_simple   DOUBLE,           -- McCandlish critical batch size B_crit estimate
    batch_to_gns_ratio          DOUBLE,           -- realized_batch_tokens / B_crit
    precond_cond_p99_p50        DOUBLE,           -- second-moment / preconditioner spread ratio
    ortho_residual_err          DOUBLE,           -- ||G^T G - I||_F for Newton-Schulz / orthogonalized optimizers
    opt_step_ms                 DOUBLE,           -- wallclock time spent inside optimizer.step()
    opt_vram_gb                 DOUBLE,           -- HBM consumed by optimizer state tensors
    opt_flops_per_step          DOUBLE            -- non-trivial FLOPs for SOAP/Shampoo/Newton-Schulz/learned opts
);

-- ---------------------------------------------------------------------------
-- 5. Numeric Precision & Quantization Telemetry (FP8 / MXFP8 / NVFP4 / Stochastic Rounding)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS precision_metrics (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    layer_idx               INTEGER NOT NULL,
    tensor_role             VARCHAR NOT NULL, -- 'weights'|'activations'|'grad_output'|'grad_weight'|'optimizer_m'|'optimizer_v'
    numeric_format          VARCHAR NOT NULL, -- 'fp32'|'bf16'|'fp8_e4m3'|'fp8_e5m2'|'mxfp8'|'nvfp4'|'fp4_e2m1'|'bfp8_b'
    sqnr_db                 DOUBLE,           -- Signal-to-Quantization-Noise Ratio vs FP32/BF16 probe ref
    rel_l2_quant_error      DOUBLE,
    clip_saturation_frac    DOUBLE,           -- fraction clipped at format max
    underflow_zero_frac     DOUBLE,           -- fraction rounded to exact zero
    update_swamping_frac    DOUBLE,           -- % of parameter updates lost to low-precision rounding
    block_scale_exp_p50     DOUBLE,
    block_scale_exp_p99     DOUBLE,
    precision_gap_bpb       DOUBLE            -- BPB delta vs shadow higher-precision probe pass
);

-- ---------------------------------------------------------------------------
-- 4. Custom Compute Kernel Microbenchmarks & Numerical Equivalence (T0_kernel_bench)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS kernel_benchmarks (
    run_id                  VARCHAR NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,
    kernel_name             VARCHAR NOT NULL, -- e.g. 'fp8_linear', 'muon', 'cut_cross_entropy', 'spin4', 'grouped_gemm'
    backend                 VARCHAR NOT NULL, -- 'triton'|'cuda'|'cute'|'cutlass'|'pallas'|'tt_metal'|'torch_compile'
    hardware_sku            VARCHAR NOT NULL,
    shape_signature         VARCHAR NOT NULL, -- e.g. 'B=4,L=8192,H=32,D=128,dtype=mxfp8'
    -- Performance & roofline
    fwd_latency_us          DOUBLE,
    bwd_latency_us          DOUBLE,
    baseline_latency_us     DOUBLE,
    speedup_vs_baseline     DOUBLE,
    achieved_tflops         DOUBLE,
    achieved_hbm_gbps       DOUBLE,
    roofline_pct            DOUBLE,           -- % of hardware compute or memory ceiling
    occupancy_pct           DOUBLE,
    register_spills         INTEGER DEFAULT 0,
    vram_delta_mb           DOUBLE,           -- negative = VRAM saved (e.g. fused cross-entropy)
    -- Numerical equivalence vs FP32/BF16 reference oracle
    fwd_max_abs_err         DOUBLE,
    fwd_rel_l2_err          DOUBLE,
    fwd_cos_sim             DOUBLE,
    bwd_max_abs_err         DOUBLE,
    bwd_rel_l2_err          DOUBLE,
    bwd_cos_sim             DOUBLE,
    sanitizer_passed        BOOLEAN NOT NULL DEFAULT FALSE, -- compute-sanitizer / bounds check
    equiv_passed            BOOLEAN NOT NULL DEFAULT FALSE
);

-- ---------------------------------------------------------------------------
-- 5. Continuous System Resource Profile (Time-Series Aligned to Step)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS resource_profiles (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,
    node_id                 VARCHAR NOT NULL,
    hardware_sku            VARCHAR NOT NULL,
    rank                    INTEGER NOT NULL,

    -- Compute & accelerator matrix saturation
    gpu_sm_util_pct         DOUBLE,
    tensor_core_util_pct    DOUBLE,
    accel_matrix_util_pct   DOUBLE,           -- unified Tensor Core / TPU MXU / Tenstorrent Tensix %
    mfu                     DOUBLE,
    compile_graph_breaks    INTEGER DEFAULT 0,

    -- Memory hierarchy & bus bandwidth (GB/s)
    hbm_alloc_gb            DOUBLE,
    hbm_reserved_gb         DOUBLE,
    hbm_frag_ratio          DOUBLE,
    hbm_bw_util_pct         DOUBLE,
    hbm_read_gbps           DOUBLE,           -- achieved HBM read GB/s
    hbm_write_gbps          DOUBLE,           -- achieved HBM write GB/s
    l2_hit_rate_pct         DOUBLE,           -- L2 cache hit rate (kernel optimization signal)
    pcie_h2d_gbps           DOUBLE,           -- Host->Device PCIe GB/s (critical for MoE/opt offload)
    pcie_d2h_gbps           DOUBLE,           -- Device->Host PCIe GB/s
    roofline_regime         VARCHAR,          -- 'compute' | 'memory' | 'comm' | 'io'

    -- Step-time decomposition (ms)
    step_time_ms            DOUBLE,
    fwd_ms                  DOUBLE,
    bwd_ms                  DOUBLE,
    opt_ms                  DOUBLE,
    comm_wait_ms            DOUBLE,
    dataloader_stall_ms     DOUBLE,
    checkpoint_pause_ms     DOUBLE,

    -- Interconnect, collective busbw & straggler skew
    nvlink_gbps             DOUBLE,
    ib_gbps                 DOUBLE,
    accel_fabric_gbps       DOUBLE,           -- TPU ICI or Tenstorrent NoC/Ethernet achieved GB/s
    comm_algbw_gbps         DOUBLE,           -- collective algorithmic bandwidth
    comm_busbw_gbps         DOUBLE,           -- collective effective bus bandwidth
    comm_op_breakdown_json  JSON,             -- {"AllReduce": {"busbw": ...}, "AllToAll": {"busbw": ...}}
    comm_hidden_overlap_frac DOUBLE,          -- fraction of collective time hidden behind compute
    straggler_skew_ms       DOUBLE,

    -- Storage, dataloader pipeline & WAN/Tailscale bandwidth
    nvme_read_mbps          DOUBLE,
    nvme_write_mbps         DOUBLE,
    page_cache_hit_pct      DOUBLE,
    dataloader_tok_per_s_per_core DOUBLE,     -- CPU tokenization/decompression throughput per core
    pipeline_stage_ms_json  JSON,             -- {"fetch_ms": ..., "decompress_ms": ..., "clf_ms": ..., "tok_ms": ..., "pack_ms": ..., "h2d_ms": ...}
    wan_tailscale_mbps      DOUBLE,           -- S3/HF/Tailscale streaming & checkpoint upload MB/s
    wan_rtt_ms              DOUBLE,

    -- Host, thermals & energy efficiency
    cpu_util_pct            DOUBLE,
    host_ram_gb             DOUBLE,
    gpu_temp_c              DOUBLE,
    gpu_power_w             DOUBLE,
    tflops_per_watt         DOUBLE,
    tok_per_sec_per_watt    DOUBLE,
    clock_throttled         BOOLEAN DEFAULT FALSE,
    ecc_xid_count           INTEGER DEFAULT 0,
    hardware_validity_flag  VARCHAR NOT NULL DEFAULT 'clean' -- 'clean'|'degraded_throttled'|'degraded_straggler'|'degraded_io_contention'
);

-- ---------------------------------------------------------------------------
-- 6. Auto-Detected Loss Spikes & Bad-Batch Forensics
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS loss_anomalies (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,
    anomaly_type            VARCHAR NOT NULL, -- 'loss_spike'|'grad_explosion'|'nan_inf'|'precision_collapse'|'router_collapse'|'throughput_drop'|'nccl_hang'
    delta_loss              DOUBLE,
    recovery_steps          INTEGER,
    suspected_cause         VARCHAR,          -- 'data'|'optimizer'|'precision'|'kernel'|'hardware'|'unknown'
    first_bad_tensor        VARCHAR,
    batch_hash              VARCHAR,
    offending_doc_ids       JSON,
    forensics_uri           VARCHAR
);

-- ---------------------------------------------------------------------------
-- 7. Agent-Visible Evaluation Checkpoints (Uncheatable, Monorepo, Multi-Length, Probes, RLVR)
--    NOTE: Sealed holdout evals NEVER enter Parquet telemetry or this table.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS eval_results (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,
    tokens_seen             BIGINT NOT NULL,
    direct_flops            DOUBLE NOT NULL,
    all_in_flops            DOUBLE NOT NULL,
    wallclock_gpu_hours     DOUBLE NOT NULL,
    schedule_phase          VARCHAR NOT NULL DEFAULT 'decayed',
    is_wsd_cooldown         BOOLEAN NOT NULL DEFAULT FALSE,

    eval_suite_id           VARCHAR NOT NULL,
    domain                  VARCHAR NOT NULL,
    metric_name             VARCHAR NOT NULL, -- 'bpb'|'log_ppl'|'brier'|'logprob_acc'|'pass_at_k_logprob'|'probe_score'|'exec_pass_rate'
    context_mode            VARCHAR NOT NULL DEFAULT 'file', -- 'file'|'repo_cross_file'|'long_ctx_16k'|'long_ctx_64k'
    eval_context_len        INTEGER,          -- explicit seq length for attention redesign audits
    value                   DOUBLE NOT NULL,
    ci_low                  DOUBLE,
    ci_high                 DOUBLE,
    n_samples               INTEGER,
    nll_sum                 DOUBLE,
    byte_count              BIGINT,
    token_count             BIGINT
);

-- ---------------------------------------------------------------------------
-- 8. Realized Corpus Windows & Data-to-Loss Attribution
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS corpus_windows (
    run_id                  VARCHAR NOT NULL,
    dataset_snapshot_id     VARCHAR NOT NULL,
    step_start              BIGINT NOT NULL,
    step_end                BIGINT NOT NULL,
    domain                  VARCHAR NOT NULL,
    realized_token_share    DOUBLE NOT NULL,
    nominal_token_share     DOUBLE NOT NULL,
    epoch_num               DOUBLE NOT NULL,
    quality_score_p50       DOUBLE,
    ref_ppl_p50             DOUBLE,
    dedup_rate              DOUBLE,
    tokenizer_fertility     DOUBLE,
    truncation_rate         DOUBLE,
    cross_doc_leakage_flag  BOOLEAN DEFAULT FALSE,
    val_loss_slope          DOUBLE
);

-- ---------------------------------------------------------------------------
-- 9. Inference, Serving & Post-Training Quantization (PTQ) Sensitivity Benchmarks
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS inference_benchmarks (
    run_id                  VARCHAR NOT NULL,
    step                    BIGINT NOT NULL,
    ts                      TIMESTAMPTZ NOT NULL,
    hardware_sku            VARCHAR NOT NULL,
    serving_engine          VARCHAR NOT NULL, -- 'vllm'|'sglang'|'llama_cpp'|'jax_native'|'tt_metal'
    batch_size              INTEGER NOT NULL,
    context_len             INTEGER NOT NULL,
    prefill_ttft_ms         DOUBLE,           -- time to first token
    decode_tpot_ms          DOUBLE,           -- time per output token
    decode_tok_per_s        DOUBLE,
    prefill_arith_intensity DOUBLE,           -- FLOPs / Byte
    decode_arith_intensity  DOUBLE,           -- FLOPs / Byte
    kv_cache_gb             DOUBLE,
    -- Post-Training Quantization (PTQ) sensitivity relative to native checkpoint
    ptq_format              VARCHAR NOT NULL DEFAULT 'native', -- 'native'|'fp8'|'int8'|'nvfp4'|'int4_awq'
    ptq_eval_suite_id       VARCHAR,
    ptq_bpb_delta           DOUBLE,           -- +delta BPB degradation from quantizing weights/KV
    ptq_nll_delta           DOUBLE
);

-- ---------------------------------------------------------------------------
-- 10. Cluster Goodput & Stranded-Time Accounting
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS cluster_goodput_windows (
    window_start            TIMESTAMPTZ NOT NULL,
    window_end              TIMESTAMPTZ NOT NULL,
    node_id                 VARCHAR NOT NULL,
    hardware_sku            VARCHAR NOT NULL,
    useful_train_frac       DOUBLE NOT NULL,  -- fraction of wall-clock in useful training steps
    jit_compile_frac        DOUBLE NOT NULL DEFAULT 0.0,
    checkpoint_frac         DOUBLE NOT NULL DEFAULT 0.0,
    eval_frac               DOUBLE NOT NULL DEFAULT 0.0,
    idle_queue_frac         DOUBLE NOT NULL DEFAULT 0.0,
    pruned_failed_frac      DOUBLE NOT NULL DEFAULT 0.0,
    effective_goodput_pct   DOUBLE NOT NULL
);

-- ---------------------------------------------------------------------------
-- 11. Analytical Views (Powering Centerpiece Charts & MCP Layer 1/2 Queries)
-- ---------------------------------------------------------------------------

CREATE OR REPLACE VIEW v_eval_evidence AS
WITH metrics AS (
    SELECT *,
        CASE
            WHEN metric_name = 'bpb' AND byte_count > 0
                THEN nll_sum / (byte_count * LN(2.0))
            WHEN metric_name = 'log_ppl' AND token_count > 0
                THEN nll_sum / token_count
        END AS recomputed_value
    FROM eval_results
)
SELECT *,
    CASE
        WHEN NOT isfinite(value) THEN 'invalid'
        WHEN metric_name NOT IN ('bpb', 'log_ppl') THEN 'unsupported'
        WHEN value < 0 OR nll_sum < 0 OR NOT isfinite(nll_sum)
            OR (metric_name = 'bpb' AND byte_count <= 0)
            OR (metric_name = 'log_ppl' AND token_count <= 0) THEN 'invalid'
        WHEN recomputed_value IS NULL THEN 'missing_totals'
        WHEN ABS(value - recomputed_value) > 0.000001 + 0.00001 * ABS(recomputed_value)
            THEN 'mismatch'
        ELSE 'consistent'
    END AS arithmetic_status,
    CASE
        WHEN n_samples <= 0 OR eval_context_len <= 0
            OR (ci_low IS NULL) <> (ci_high IS NULL)
            OR NOT isfinite(ci_low) OR NOT isfinite(ci_high)
            OR ci_low > ci_high THEN TRUE
        ELSE FALSE
    END AS invalid_metadata,
    min(value) OVER same_eval IS DISTINCT FROM max(value) OVER same_eval AS conflicting_values
FROM metrics
WINDOW same_eval AS (
    PARTITION BY run_id, step, eval_suite_id, domain, metric_name, context_mode,
                 eval_context_len, schedule_phase, is_wsd_cooldown
);

CREATE OR REPLACE VIEW v_frontier_bpb_vs_flops AS
SELECT
    run_id,
    step,
    ts,
    eval_suite_id,
    domain,
    schedule_phase,
    is_wsd_cooldown,
    direct_flops,
    all_in_flops,
    wallclock_gpu_hours,
    tokens_seen,
    CASE
        WHEN metric_name = 'bpb' THEN value
        WHEN nll_sum IS NOT NULL AND byte_count > 0 THEN nll_sum / (byte_count * LN(2.0))
        ELSE NULL
    END AS bpb,
    CASE WHEN metric_name = 'bpb' THEN ci_low END AS ci_low,
    CASE WHEN metric_name = 'bpb' THEN ci_high END AS ci_high
FROM eval_results
WHERE metric_name = 'bpb' OR (nll_sum IS NOT NULL AND byte_count > 0)
QUALIFY metric_name = 'bpb' OR NOT bool_or(metric_name = 'bpb') OVER (
    PARTITION BY run_id, step, eval_suite_id, domain, context_mode, eval_context_len, schedule_phase, is_wsd_cooldown
);

CREATE OR REPLACE VIEW v_monorepo_progression AS
SELECT
    p.run_id,
    p.step,
    p.ts,
    p.direct_flops,
    p.all_in_flops,
    p.wallclock_gpu_hours,
    p.domain,
    p.context_mode,
    p.value AS pretrain_log_ppl,
    e.value AS eval_log_ppl,
    (e.value - p.value) AS generalization_gap_log_ppl,
    CASE WHEN p.nll_sum IS NOT NULL AND p.byte_count > 0
         THEN p.nll_sum / (p.byte_count * LN(2.0)) END AS pretrain_bpb,
    CASE WHEN e.nll_sum IS NOT NULL AND e.byte_count > 0
         THEN e.nll_sum / (e.byte_count * LN(2.0)) END AS eval_bpb
FROM eval_results p
JOIN eval_results e
  ON p.run_id = e.run_id
 AND p.step = e.step
 AND p.domain = e.domain
 AND p.context_mode = e.context_mode
 AND p.eval_context_len IS NOT DISTINCT FROM e.eval_context_len
WHERE p.eval_suite_id LIKE 'monorepo_pretrain%'
  AND e.eval_suite_id LIKE 'monorepo_eval%'
  AND p.metric_name = 'log_ppl'
  AND e.metric_name = 'log_ppl';

CREATE OR REPLACE VIEW v_run_resource_summary AS
SELECT
    run_id,
    ANY_VALUE(hardware_sku) AS hardware_sku,
    COUNT(*) AS profile_samples,
    AVG(gpu_sm_util_pct) AS avg_sm_util_pct,
    AVG(tensor_core_util_pct) AS avg_tensor_core_pct,
    AVG(mfu) AS avg_mfu,
    MAX(hbm_alloc_gb) AS peak_hbm_alloc_gb,
    AVG(hbm_frag_ratio) AS avg_hbm_frag_ratio,
    AVG(hbm_read_gbps + hbm_write_gbps) AS avg_hbm_total_gbps,
    AVG(l2_hit_rate_pct) AS avg_l2_hit_rate_pct,
    AVG(pcie_h2d_gbps) AS avg_pcie_h2d_gbps,
    AVG(comm_busbw_gbps) AS avg_comm_busbw_gbps,
    AVG(comm_hidden_overlap_frac) AS avg_comm_overlap_frac,
    AVG(nvme_read_mbps) AS avg_nvme_read_mbps,
    AVG(wan_tailscale_mbps) AS avg_wan_mbps,
    AVG(dataloader_tok_per_s_per_core) AS avg_dl_tok_s_per_core,
    AVG(tflops_per_watt) AS avg_tflops_per_watt,
    AVG(tok_per_sec_per_watt) AS avg_tok_s_per_watt,
    AVG(step_time_ms) AS avg_step_time_ms,
    AVG(comm_wait_ms / NULLIF(step_time_ms, 0)) AS comm_wait_frac,
    AVG(dataloader_stall_ms / NULLIF(step_time_ms, 0)) AS dataloader_stall_frac,
    AVG(checkpoint_pause_ms / NULLIF(step_time_ms, 0)) AS checkpoint_pause_frac,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY straggler_skew_ms) AS p95_straggler_skew_ms,
    SUM(CASE WHEN clock_throttled THEN 1 ELSE 0 END) AS throttled_samples,
    SUM(CASE WHEN hardware_validity_flag <> 'clean' THEN 1 ELSE 0 END) AS degraded_samples,
    SUM(ecc_xid_count) AS total_ecc_xid_errors,
    SUM(compile_graph_breaks) AS total_compile_breaks
FROM resource_profiles
GROUP BY run_id;

CREATE OR REPLACE VIEW v_nll_information_profile AS
SELECT
    run_id,
    step,
    direct_flops,
    train_bpb,
    val_bpb_overall,
    pred_entropy,
    calibration_gap,
    decision_tok_nll,
    boilerplate_tok_nll,
    icl_context_slope,
    top1_acc,
    true_tok_mrr,
    logit_z_loss,
    excess_rho_loss,
    memorization_canary_nll,
    joules_per_token
FROM step_metrics;

CREATE OR REPLACE VIEW v_inference_ptq_summary AS
SELECT
    run_id,
    hardware_sku,
    serving_engine,
    context_len,
    ptq_format,
    AVG(prefill_ttft_ms) AS avg_ttft_ms,
    AVG(decode_tpot_ms) AS avg_tpot_ms,
    AVG(decode_tok_per_s) AS avg_decode_tok_s,
    AVG(decode_arith_intensity) AS avg_decode_arith_intensity,
    MAX(kv_cache_gb) AS max_kv_cache_gb,
    AVG(ptq_bpb_delta) AS avg_ptq_bpb_delta
FROM inference_benchmarks
GROUP BY run_id, hardware_sku, serving_engine, context_len, ptq_format;

CREATE OR REPLACE VIEW v_precision_health_summary AS
SELECT
    run_id,
    numeric_format,
    tensor_role,
    MIN(sqnr_db) AS min_sqnr_db,
    AVG(sqnr_db) AS avg_sqnr_db,
    MAX(clip_saturation_frac) AS max_clip_frac,
    MAX(underflow_zero_frac) AS max_underflow_frac,
    AVG(update_swamping_frac) AS avg_update_swamping_frac,
    MAX(precision_gap_bpb) AS max_precision_gap_bpb
FROM precision_metrics
GROUP BY run_id, numeric_format, tensor_role;

CREATE OR REPLACE VIEW v_weight_grokking_signals AS
SELECT
    w.run_id,
    w.step,
    AVG(w.effective_rank) AS mean_effective_rank,
    AVG(w.stable_rank) AS mean_stable_rank,
    AVG(w.delta_stable_rank) AS mean_delta_stable_rank,
    AVG(w.delta2_frob_norm) AS mean_delta2_frob_norm,
    AVG(w.spectral_entropy) AS mean_spectral_entropy,
    AVG(w.esd_powerlaw_alpha) AS mean_esd_alpha,
    AVG(w.cos_w_g_slow) AS mean_cos_w_g_slow,
    AVG(w.adjacent_subspace_alignment) AS mean_adjacent_subspace_align,
    AVG(w.delta_w_cos_sim) AS mean_trajectory_persistence,
    AVG(w.sam_sharpness_proxy) AS mean_sharpness,
    AVG(w.grad_low_freq_energy_ratio) AS mean_low_freq_grad_ratio,
    s.train_bpb,
    s.val_bpb_overall,
    (s.val_bpb_overall - s.train_bpb) AS train_val_gap_bpb
FROM weight_spectrum_metrics w
LEFT JOIN step_metrics s
  ON w.run_id = s.run_id AND w.step = s.step
GROUP BY w.run_id, w.step, s.train_bpb, s.val_bpb_overall;

CREATE OR REPLACE VIEW v_optimizer_efficiency_summary AS
SELECT
    run_id,
    optimizer_name,
    param_group,
    AVG(rms_update_norm) AS avg_rms_update_norm,
    AVG(update_effective_rank) AS avg_update_eff_rank,
    AVG(grad_update_cos_sim) AS avg_grad_update_cos,
    AVG(momentum_sign_agreement) AS avg_momentum_sign_agree,
    AVG(grad_noise_scale_b_simple) AS avg_gns_b_crit,
    AVG(batch_to_gns_ratio) AS avg_batch_to_gns,
    MAX(ortho_residual_err) AS max_ortho_residual_err,
    AVG(opt_step_ms) AS avg_opt_step_ms,
    MAX(opt_vram_gb) AS peak_opt_vram_gb,
    SUM(opt_flops_per_step) AS total_opt_flops
FROM optimizer_metrics
GROUP BY run_id, optimizer_name, param_group;
