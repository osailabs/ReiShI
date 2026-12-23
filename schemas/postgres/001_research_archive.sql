-- ReiShI Research Archive & RSI Control Plane Schema (PostgreSQL 16+ with pgvector)
--
-- Design Principles:
--   1. North Star Alignment: canonical Direct vs. All-In FLOPs, SKU-normalized
--      M_FLOP / M_wallclock / M_dollar with CIs, shift-vs-slope classification, and
--      Compounded Multiplier Waterfall across every experiment axis (corpus, kernels,
--      precision/stability, architecture, attention, optimizer, weight_space, midtrain,
--      RLVR, systems, RSI).
--   2. Archive-as-Baseline: provenance-pinned environment fingerprints, phase- and
--      SKU-matched frontier reference surfaces, and Bayesian-shrunk pooled noise models
--      eliminate ~99% of redundant paired A/B control runs.
--   3. 100% Hands-Off RSI Automation: autonomous ideation + mandatory prior-art check +
--      auto-archive + auto-plot, adversarial skeptic reviews, second-order operator
--      benchmarking, synthetic data flywheel collapse guards, external literature feed,
--      engineering incident/error resolution memory, and transfer-drift tracking.
--   4. Hard Anti-Gaming Isolation: three-tier DB role separation where `sealed_audit`
--      is revoked from all MCP/orchestrator roles, and completed runs/frontiers are
--      immutable to the operator role.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS reishi;
CREATE SCHEMA IF NOT EXISTS sealed_audit;

-- ---------------------------------------------------------------------------
-- 1. Eval Suite Registry, Dataset Snapshots (w/ Synthetic Flywheel Provenance) & Env Fingerprints
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.eval_suites (
    eval_suite_id           TEXT PRIMARY KEY,          -- e.g. 'uncheatable_code_v1', 'monorepo_eval_v1'
    suite_kind              TEXT NOT NULL CHECK (suite_kind IN (
                                'uncheatable', 'monorepo_pretrain', 'monorepo_eval',
                                'micro_probes', 'continuous_downstream', 'execution_verified'
                            )),
    manifest_sha256         TEXT NOT NULL,
    cutoff_date             DATE,
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    superseded_by_suite_id  TEXT REFERENCES reishi.eval_suites(eval_suite_id),
    notes                   TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.dataset_snapshots (
    snapshot_id             TEXT PRIMARY KEY,          -- e.g. 'ds_2026_12_v4_a91f'
    name                    TEXT NOT NULL,
    hf_repo_id              TEXT,                      -- e.g. 'OSAILABS/model1-pretrain-code'
    hf_revision_sha         TEXT,                      -- pinned HuggingFace commit hash
    quality_classifier_id   TEXT,                      -- e.g. 'OSAILABS/model1-quality-classifier-v1'
    tokenizer_id            TEXT NOT NULL,
    tokenizer_hash          TEXT NOT NULL,
    total_tokens            BIGINT NOT NULL CHECK (total_tokens > 0),
    mixture_spec            JSONB NOT NULL,
    quality_summary         JSONB NOT NULL DEFAULT '{}'::jsonb,
    contamination_report    JSONB NOT NULL DEFAULT '{}'::jsonb,
    monorepo_pretrain_sha   TEXT,
    monorepo_eval_sha       TEXT,
    -- Synthetic Data Flywheel & Model-Collapse Defense
    generator_model_run_id  TEXT,                      -- FK added after reishi.runs (null if purely organic)
    recursion_depth         INTEGER NOT NULL DEFAULT 0 CHECK (recursion_depth >= 0),
    verifier_type           TEXT NOT NULL DEFAULT 'organic' CHECK (verifier_type IN (
                                'organic', 'execution_verified', 'formal_proof', 'heuristic', 'unverified', 'mixed'
                            )),
    real_token_frac         DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (real_token_frac BETWEEN 0.0 AND 1.0),
    diversity_metrics       JSONB NOT NULL DEFAULT '{}'::jsonb, -- lexical/semantic entropy, tail retention vs human baseline
    -- Total offline synthetic/filtering FLOPs across the corpus; amortized per token consumed
    upstream_prep_flops     DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (upstream_prep_flops >= 0.0),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Registry of OSAI Labs Hugging Face Hub models, classifiers, vision encoders & datasets (warm-start backfill + live sync)
CREATE TABLE reishi.hf_assets (
    hf_repo_id              TEXT NOT NULL,             -- e.g. 'OSAILABS/model1-quality-classifier-v1', 'OSAILABS/SIAN'
    hf_revision_sha         TEXT NOT NULL,
    asset_kind              TEXT NOT NULL CHECK (asset_kind IN (
                                'base_model', 'posttrained_model', 'quality_classifier',
                                'vision_jepa', 'tokenizer', 'pretrain_dataset', 'primer_dataset', 'eval_dataset'
                            )),
    modality                TEXT NOT NULL DEFAULT 'text' CHECK (modality IN ('text', 'code', 'vision', 'omni', 'tabular')),
    tags                    TEXT[] NOT NULL DEFAULT '{}',
    linked_run_id           TEXT,                      -- FK added after reishi.runs
    linked_snapshot_id      TEXT REFERENCES reishi.dataset_snapshots(snapshot_id),
    card_summary            TEXT,
    metadata_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
    synced_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (hf_repo_id, hf_revision_sha)
);

CREATE TABLE reishi.env_fingerprints (
    fingerprint_hash            TEXT PRIMARY KEY,      -- SHA-256 of canonical environment tuple
    hardware_sku                TEXT NOT NULL,         -- e.g. '8xB200', '1xRTX5060-8GB', 'p150a-tt', 'v5e-8-tpu'
    accelerator_family          TEXT NOT NULL DEFAULT 'nvidia_gpu' CHECK (accelerator_family IN (
                                    'nvidia_gpu', 'google_tpu', 'tenstorrent', 'cpu'
                                )),
    framework_backend           TEXT NOT NULL DEFAULT 'jax_gpu' CHECK (framework_backend IN (
                                    'jax_gpu', 'jax_tpu', 'jax_tt', 'pytorch_cuda', 'pytorch_cpu'
                                )),
    gpu_count                   INTEGER NOT NULL CHECK (gpu_count > 0),
    gpu_cost_per_hour_usd       DOUBLE PRECISION,      -- enables cross-SKU M_dollar comparison
    interconnect                TEXT NOT NULL,         -- e.g. 'NVLink5+IB-NDR', 'ICI-TPU', 'TT-Ethernet', 'PCIe5'
    container_digest            TEXT NOT NULL,
    framework_version           TEXT NOT NULL,         -- e.g. 'jax-0.6+torch-2.7'
    driver_or_runtime_version   TEXT NOT NULL,         -- e.g. 'cuda-12.8', 'tt-metal-0.58', 'libtpu-0.1'
    dataset_snapshot_id         TEXT NOT NULL REFERENCES reishi.dataset_snapshots(snapshot_id),
    tokenizer_hash              TEXT NOT NULL,
    eval_harness_sha            TEXT NOT NULL,         -- pinned evals/{pretrain,general,sft}-eval submodule SHAs
    dataloader_seed             BIGINT NOT NULL,
    calibration_canary_run_id   TEXT,                  -- FK added after reishi.runs creation
    is_calibrated               BOOLEAN NOT NULL DEFAULT FALSE,
    drift_offset_bpb            DOUBLE PRECISION,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    verified_at                 TIMESTAMPTZ
);

-- ---------------------------------------------------------------------------
-- 2. Second-Order RSI: Operator Versioning, Replay Evals & External Literature Feed
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.operator_versions (
    operator_version_id     TEXT PRIMARY KEY,          -- e.g. 'op_v004_internal_r1'
    base_model_name         TEXT NOT NULL,             -- external model name OR internal promoted run_id
    internal_model_run_id   TEXT,                      -- FK added after reishi.runs when self-bootstrapped
    role_config_json        JSONB NOT NULL,            -- multi-agent role prompts, strategies & Zone-B tooling SHAs
    status                  TEXT NOT NULL DEFAULT 'shadow' CHECK (status IN ('shadow', 'active', 'retired')),
    shadow_replay_score     DOUBLE PRECISION,          -- offline replay score vs predecessor before live promotion
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    promoted_at             TIMESTAMPTZ
);

CREATE TABLE reishi.operator_evals (
    eval_id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    operator_version_id     TEXT NOT NULL REFERENCES reishi.operator_versions(operator_version_id),
    window_start            TIMESTAMPTZ NOT NULL,
    window_end              TIMESTAMPTZ NOT NULL,
    experiments_proposed    INTEGER NOT NULL DEFAULT 0,
    frontier_hit_rate       DOUBLE PRECISION,          -- % of runs achieving verified M > 1.0
    prediction_mae_m_flop   DOUBLE PRECISION,          -- scientific calibration error
    diagnosis_fix_rate      DOUBLE PRECISION,          -- % of refuted diagnoses leading to confirmed fix
    idea_diversity_entropy  DOUBLE PRECISION,
    research_roi_log_m_per_gpu_hr DOUBLE PRECISION,    -- second-order compute multiplier of researcher
    api_cost_usd            DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    evaluated_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.external_literature_feed (
    source_id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_kind             TEXT NOT NULL CHECK (source_kind IN ('arxiv', 'blog', 'repo_kernel', 'open_weights')),
    external_url            TEXT NOT NULL UNIQUE,
    title                   TEXT NOT NULL,
    published_at            DATE,
    distilled_hypotheses    JSONB NOT NULL DEFAULT '[]'::jsonb,
    axis_tags               TEXT[] NOT NULL DEFAULT '{}',
    processed               BOOLEAN NOT NULL DEFAULT FALSE,
    ingested_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- 3. Persistent Research Momentum (Threads, Idea Inbox & Operator Continuity Journal)
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.research_threads (
    thread_id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title                       TEXT NOT NULL,
    source_origin               TEXT NOT NULL DEFAULT 'autonomous' CHECK (source_origin IN (
                                    'autonomous', 'human', 'recipe_backfill', 'hf_backfill'
                                )),
    recipe_path                 TEXT,                  -- e.g. 'experiments/seed_v0_cpt', 'experiments/arch_v2'
    architecture_diagram_uri    TEXT,                  -- e.g. 'experiments/arch_v2/architecture.png'
    axis                        TEXT NOT NULL CHECK (axis IN (
                                    'corpus', 'kernels', 'precision_stability', 'architecture',
                                    'attention', 'optimizer_schedule', 'weight_space', 'objective_midtrain',
                                    'posttrain_rlvr', 'systems_distributed', 'harness_rsi', 'composite'
                                )),
    status                      TEXT NOT NULL DEFAULT 'active' CHECK (status IN (
                                    'active', 'saturated', 'paused', 'completed', 'abandoned'
                                )),
    conjecture                  TEXT NOT NULL,
    open_questions              JSONB NOT NULL DEFAULT '[]'::jsonb,
    ranked_backlog              JSONB NOT NULL DEFAULT '[]'::jsonb,
    gpu_hours_spent             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    max_gpu_hours_before_review DOUBLE PRECISION,
    marginal_gain_per_gpu_hr    DOUBLE PRECISION,
    saturation_score            DOUBLE PRECISION CHECK (saturation_score BETWEEN 0.0 AND 1.0),
    priority_rank               INTEGER NOT NULL DEFAULT 100,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.operator_journal (
    decision_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id              TEXT NOT NULL,
    operator_version_id     TEXT REFERENCES reishi.operator_versions(operator_version_id),
    agent_role              TEXT NOT NULL DEFAULT 'orchestrator' CHECK (agent_role IN (
                                'orchestrator', 'architect', 'implementer', 'skeptic', 'corpus_scientist', 'strategist'
                            )),
    action_type             TEXT NOT NULL CHECK (action_type IN (
                                'hypothesis_created', 'prior_art_checked', 'run_submitted', 'run_steered',
                                'verdict_recorded', 'skeptic_audit', 'thread_pivoted',
                                'promotion_completed', 'probe_analyzed', 'handoff_note'
                            )),
    summary                 TEXT NOT NULL,
    rationale               TEXT NOT NULL,
    pending_followups       JSONB NOT NULL DEFAULT '[]'::jsonb,
    context_snapshot_hash   TEXT,
    related_experiment_ids  UUID[] NOT NULL DEFAULT '{}',
    related_run_ids         TEXT[] NOT NULL DEFAULT '{}',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_operator_journal_recent ON reishi.operator_journal (created_at DESC);

-- Autonomous & optional human idea queue (every idea passes check_idea_prior_art before execution)
CREATE TABLE reishi.idea_inbox (
    idea_id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source                  TEXT NOT NULL DEFAULT 'operator' CHECK (source IN (
                                'operator', 'human', 'headroom_engine', 'archive_synthesis', 'external_literature'
                            )),
    literature_source_id    UUID REFERENCES reishi.external_literature_feed(source_id),
    axis                    TEXT CHECK (axis IN (
                                'corpus', 'kernels', 'precision_stability', 'architecture',
                                'attention', 'optimizer_schedule', 'weight_space', 'objective_midtrain',
                                'posttrain_rlvr', 'systems_distributed', 'harness_rsi', 'composite'
                            )),
    title                   TEXT NOT NULL,
    description             TEXT NOT NULL,
    priority                INTEGER NOT NULL DEFAULT 50,
    status                  TEXT NOT NULL DEFAULT 'queued' CHECK (status IN (
                                'queued', 'vetting', 'accepted', 'skipped_duplicate', 'deferred'
                            )),
    prior_art_report        JSONB NOT NULL DEFAULT '{}'::jsonb,
    spawned_experiment_id   UUID,                      -- FK added after reishi.experiments creation
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at            TIMESTAMPTZ
);

CREATE INDEX idx_idea_inbox_queue ON reishi.idea_inbox (status, priority DESC, created_at ASC);

-- ---------------------------------------------------------------------------
-- 4. Causal Experiment DAG & Scientific Memory (CRUD + Prior-Art Deduplication)
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.experiments (
    experiment_id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    short_code                  TEXT NOT NULL UNIQUE,  -- e.g. 'EXP-0142'
    idempotency_key             TEXT UNIQUE,
    thread_id                   UUID REFERENCES reishi.research_threads(thread_id),
    parent_experiment_id        UUID REFERENCES reishi.experiments(experiment_id),
    baseline_anchor_id          UUID,                  -- FK added after frontier_anchors creation
    operator_version_id         TEXT REFERENCES reishi.operator_versions(operator_version_id),
    title                       TEXT NOT NULL,
    source_origin               TEXT NOT NULL DEFAULT 'autonomous' CHECK (source_origin IN (
                                    'autonomous', 'human', 'recipe_backfill', 'hf_backfill'
                                )),
    recipe_path                 TEXT,                  -- e.g. 'experiments/seed_v0_cpt', 'experiments/arch_v2'
    architecture_diagram_uri    TEXT,                  -- e.g. 'experiments/arch_v2/architecture.png'
    axis                        TEXT NOT NULL CHECK (axis IN (
                                    'corpus', 'kernels', 'precision_stability', 'architecture',
                                    'attention', 'optimizer_schedule', 'weight_space', 'objective_midtrain',
                                    'posttrain_rlvr', 'systems_distributed', 'harness_rsi', 'composite'
                                )),
    code_zone                   TEXT NOT NULL DEFAULT 'zone_a' CHECK (code_zone IN ('zone_a', 'zone_b', 'zone_c_blocked')),
    hypothesis                  TEXT NOT NULL,
    quantitative_prediction     JSONB NOT NULL DEFAULT '{}'::jsonb,
    -- Archive prior-art & novelty vetting (mandatory before execution)
    novelty_status              TEXT NOT NULL DEFAULT 'novel' CHECK (novelty_status IN (
                                    'novel', 'refines_precedent', 'retest_on_new_frontier', 'composition'
                                )),
    closest_precedent_ids       UUID[] NOT NULL DEFAULT '{}',
    prior_art_delta_summary     TEXT,
    minimal_diff_summary        TEXT NOT NULL,
    diff_categories             TEXT[] NOT NULL DEFAULT '{}',
    is_confounded               BOOLEAN NOT NULL DEFAULT FALSE,
    base_git_sha                TEXT NOT NULL,
    candidate_git_sha           TEXT,
    git_patch_uri               TEXT,
    touches_protected_paths     BOOLEAN NOT NULL DEFAULT FALSE,
    config_hash                 TEXT NOT NULL,
    config_json                 JSONB NOT NULL,
    verdict                     TEXT NOT NULL DEFAULT 'pending' CHECK (verdict IN (
                                    'pending', 'running', 'confirmed', 'refuted',
                                    'inconclusive', 'invalid', 'superseded'
                                )),
    diagnosis                   TEXT,
    failure_mode_tags           TEXT[] NOT NULL DEFAULT '{}',
    failed_scale_regime         TEXT,
    human_notes                 TEXT,
    idea_embedding              vector(1536),
    -- Verifiable RL trajectory export URI for second-order RSI training
    rl_trajectory_uri           TEXT,
    created_by                  TEXT NOT NULL DEFAULT 'operator',
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at                  TIMESTAMPTZ
);

CREATE INDEX idx_experiments_axis_verdict ON reishi.experiments (axis, verdict);
CREATE INDEX idx_experiments_parent ON reishi.experiments (parent_experiment_id);
CREATE INDEX idx_experiments_thread ON reishi.experiments (thread_id);
CREATE INDEX idx_experiments_failure_tags ON reishi.experiments USING GIN (failure_mode_tags);
CREATE INDEX idx_experiments_diff_cats ON reishi.experiments USING GIN (diff_categories);
CREATE INDEX idx_experiments_embedding_hnsw
    ON reishi.experiments USING hnsw (idea_embedding vector_cosine_ops);

ALTER TABLE reishi.idea_inbox
    ADD CONSTRAINT fk_idea_spawned_experiment
    FOREIGN KEY (spawned_experiment_id) REFERENCES reishi.experiments(experiment_id);

-- ---------------------------------------------------------------------------
-- 5. Runs (Candidate-Only Default, Kernel Benches, Precision/Attention Audits, WSD, RLVR)
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.runs (
    run_id                          TEXT PRIMARY KEY,  -- e.g. 'run_20261223_0042'
    idempotency_key                 TEXT UNIQUE,
    experiment_id                   UUID NOT NULL REFERENCES reishi.experiments(experiment_id),
    fingerprint_hash                TEXT NOT NULL REFERENCES reishi.env_fingerprints(fingerprint_hash),
    dataset_snapshot_id             TEXT NOT NULL REFERENCES reishi.dataset_snapshots(snapshot_id),
    compared_anchor_id              UUID,              -- FK added below
    runner_adapter                  TEXT NOT NULL,     -- e.g. 'bare_metal_torchrun'
    hardware_sku                    TEXT NOT NULL,     -- enables heterogeneous GPU pool routing & SKU-scoped wallclock
    tier                            TEXT NOT NULL CHECK (tier IN (
                                        'T0_kernel_bench', 'T0_probe', 'opt_lr_sweep', 'T1_proxy', 'T2_sweep',
                                        'T3_validation', 'canary', 'wsd_cooldown', 'composition',
                                        'midtrain_anneal', 'posttrain_rlvr', 'weight_meta_train', 'zone_b_replay'
                                    )),
    execution_lane                  TEXT NOT NULL DEFAULT 'exploratory' CHECK (execution_lane IN (
                                        'exploratory', 'promotion'
                                    )),
    schedule_phase                  TEXT NOT NULL DEFAULT 'decayed' CHECK (schedule_phase IN (
                                        'stable_trunk', 'decayed', 'cosine_mid', 'anneal', 'rlvr', 'microbench'
                                    )),
    grace_period_pct                DOUBLE PRECISION NOT NULL DEFAULT 0.15 CHECK (grace_period_pct BETWEEN 0.0 AND 1.0),

    -- WSD & mid-run checkpoint forking lineage
    is_wsd_trunk                    BOOLEAN NOT NULL DEFAULT FALSE,
    parent_checkpoint_run_id        TEXT REFERENCES reishi.runs(run_id),
    fork_step                       BIGINT,

    -- Live process lease & deadlock detection
    node_id                         TEXT,
    allocated_gpu_indices           INTEGER[] NOT NULL DEFAULT '{}',
    worker_pgid                     INTEGER,
    heartbeat_at                    TIMESTAMPTZ,
    lease_expires_at                TIMESTAMPTZ,
    max_gpu_hours_cap               DOUBLE PRECISION,

    -- Lifecycle & failure taxonomy
    status                          TEXT NOT NULL DEFAULT 'queued' CHECK (status IN (
                                        'queued', 'awaiting_approval', 'preflight', 'running',
                                        'pruned', 'completed', 'failed', 'preempted', 'cancelled'
                                    )),
    exit_classification             TEXT CHECK (exit_classification IN (
                                        'clean', 'pruned_below_frontier', 'oom',
                                        'nan_divergence', 'precision_collapse', 'kernel_numerical_mismatch',
                                        'nccl_deadlock', 'hardware_fault', 'code_error',
                                        'preflight_rejected', 'protected_path_blocked',
                                        'budget_exceeded', 'preempted', 'user_cancelled'
                                    )),
    exit_reason                     TEXT,
    hardware_validity_flag          TEXT NOT NULL DEFAULT 'clean' CHECK (hardware_validity_flag IN (
                                        'clean', 'degraded_throttled', 'degraded_straggler', 'degraded_io_contention'
                                    )),

    -- Pre-flight, kernel & precision verification flags
    preflight_report                JSONB NOT NULL DEFAULT '{}'::jsonb,
    layering_dag_passed             BOOLEAN,           -- model1-recipe `tools/check_layering.py`
    causality_check_passed          BOOLEAN,
    gradcheck_passed                BOOLEAN,
    mup_check_passed                BOOLEAN,
    kernel_equiv_passed             BOOLEAN,           -- `model1.kernels.parity.assert_parity` + sanitizer
    numeric_precision_spec          JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"weights": "bf16", "gemm": "nvfp4|mxfp8|bfp8_b", "master": "fp32"}
    optimizer_spec                  JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"2d_hidden": "muon", "embed_norm": "adamw", "ns_steps": 5}
    optimizer_state_bytes_per_param DOUBLE PRECISION,
    lr_basin_width_log10            DOUBLE PRECISION,
    loop_recurrence_factor          DOUBLE PRECISION NOT NULL DEFAULT 1.0, -- e.g. 4.0 for looped-depth trunks (SeedV0Model)

    -- Model, state & canonical compute accounting
    n_active_params                 BIGINT NOT NULL CHECK (n_active_params > 0),
    n_total_params                  BIGINT NOT NULL CHECK (n_total_params >= n_active_params),
    target_tokens                   BIGINT NOT NULL CHECK (target_tokens >= 0),
    realized_tokens                 BIGINT NOT NULL DEFAULT 0,
    direct_flops                    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    all_in_flops                    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    run_specific_overhead_flops     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    wallclock_gpu_hours             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    estimated_cost_usd              DOUBLE PRECISION,
    mean_mfu                        DOUBLE PRECISION,
    kv_or_state_bytes_per_token     BIGINT,
    max_verified_context_len        INTEGER,
    hf_published_repo_id            TEXT,              -- populated if synced to huggingface.co/OSAILABS
    hf_published_revision_sha       TEXT,

    -- Key summary outcomes (detailed curves live in Parquet/DuckDB telemetry)
    final_uncheatable_bpb           DOUBLE PRECISION,
    final_monorepo_pretrain_log_ppl DOUBLE PRECISION,
    final_monorepo_pretrain_bpb     DOUBLE PRECISION,
    final_monorepo_eval_log_ppl     DOUBLE PRECISION,
    final_monorepo_eval_bpb         DOUBLE PRECISION,
    rlvr_verified_pass_rate         DOUBLE PRECISION,  -- for posttrain_rlvr runs

    -- North Star compute multipliers vs. compared archived frontier anchor
    m_flop                          DOUBLE PRECISION,
    m_flop_ci_low                   DOUBLE PRECISION,
    m_flop_ci_high                  DOUBLE PRECISION,
    m_wallclock                     DOUBLE PRECISION,  -- SKU-matched wallclock multiplier
    m_wallclock_ci_low              DOUBLE PRECISION,
    m_wallclock_ci_high             DOUBLE PRECISION,
    m_dollar                        DOUBLE PRECISION,  -- cross-SKU cost-normalized multiplier
    m_dollar_ci_low                 DOUBLE PRECISION,
    m_dollar_ci_high                DOUBLE PRECISION,
    multiplier_trend                TEXT CHECK (multiplier_trend IN (
                                        'expanding', 'constant', 'decaying', 'single_point'
                                    )),
    is_pareto_frontier              BOOLEAN NOT NULL DEFAULT FALSE,

    -- Artifact URIs & lifecycle retention
    checkpoint_uri                  TEXT,
    checkpoint_sha256               TEXT,
    artifact_retention_policy       TEXT NOT NULL DEFAULT 'ephemeral' CHECK (artifact_retention_policy IN (
                                        'ephemeral', 'milestone', 'frontier_permanent'
                                    )),
    profiler_trace_uri              TEXT,
    parquet_prefix_uri              TEXT,

    created_at                      TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at                      TIMESTAMPTZ,
    ended_at                        TIMESTAMPTZ
);

CREATE INDEX idx_runs_experiment ON reishi.runs (experiment_id);
CREATE INDEX idx_runs_status_tier ON reishi.runs (status, tier);
CREATE INDEX idx_runs_fingerprint ON reishi.runs (fingerprint_hash);
CREATE INDEX idx_runs_sku ON reishi.runs (hardware_sku);
CREATE INDEX idx_runs_active_lease ON reishi.runs (lease_expires_at) WHERE status = 'running';
CREATE INDEX idx_runs_pareto ON reishi.runs (is_pareto_frontier) WHERE is_pareto_frontier = TRUE;

ALTER TABLE reishi.env_fingerprints
    ADD CONSTRAINT fk_env_canary_run
    FOREIGN KEY (calibration_canary_run_id) REFERENCES reishi.runs(run_id);

ALTER TABLE reishi.dataset_snapshots
    ADD CONSTRAINT fk_dataset_generator_run
    FOREIGN KEY (generator_model_run_id) REFERENCES reishi.runs(run_id);

ALTER TABLE reishi.operator_versions
    ADD CONSTRAINT fk_operator_internal_run
    FOREIGN KEY (internal_model_run_id) REFERENCES reishi.runs(run_id);

ALTER TABLE reishi.hf_assets
    ADD CONSTRAINT fk_hf_asset_run
    FOREIGN KEY (linked_run_id) REFERENCES reishi.runs(run_id);

-- ---------------------------------------------------------------------------
-- 6. Weight-Space Interventions, Adversarial Skeptic Audits & Frontier Anchors
-- ---------------------------------------------------------------------------

-- Tracks manual, algorithmic, or meta-model weight nudges during or between training runs
CREATE TABLE reishi.weight_interventions (
    intervention_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id                  TEXT NOT NULL REFERENCES reishi.runs(run_id),
    step                    BIGINT NOT NULL,
    intervention_kind       TEXT NOT NULL CHECK (intervention_kind IN (
                                'surgical_cpt_steering', 'learned_weight_nudge', 'spectral_clamp_edit',
                                'memorization_subspace_prune', 'grokking_kick', 'swa_ema_merge',
                                'model_soup_ties_dare', 'weight_extrapolation', 'progressive_growth'
                            )),
    meta_model_run_id       TEXT REFERENCES reishi.runs(run_id), -- weight-space model that proposed/computed the nudge
    target_layers           TEXT[] NOT NULL DEFAULT '{}',
    opt_state_policy        TEXT NOT NULL CHECK (opt_state_policy IN (
                                'preserve', 'damp_momentum', 'reset_target_layers', 'project_orthogonal', 'offline_between_runs'
                            )),
    nudge_rel_norm          DOUBLE PRECISION NOT NULL, -- ||Delta W_nudge|| / ||W||
    pre_train_bpb           DOUBLE PRECISION,
    pre_val_bpb             DOUBLE PRECISION,
    post_0step_val_bpb      DOUBLE PRECISION,          -- immediate post-nudge eval delta
    post_kstep_val_bpb      DOUBLE PRECISION,          -- eval after K steps (checks if optimizer washed out nudge!)
    eval_horizon_k_steps    INTEGER,
    survived_opt_washout    BOOLEAN,
    rolled_back             BOOLEAN NOT NULL DEFAULT FALSE,
    rollback_checkpoint_uri TEXT,
    notes                   TEXT,
    applied_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_weight_interventions_run ON reishi.weight_interventions (run_id, step);

CREATE TABLE reishi.agent_reviews (
    review_id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id                  TEXT NOT NULL REFERENCES reishi.runs(run_id),
    experiment_id           UUID NOT NULL REFERENCES reishi.experiments(experiment_id),
    reviewer_role           TEXT NOT NULL DEFAULT 'skeptic',
    operator_version_id     TEXT REFERENCES reishi.operator_versions(operator_version_id),
    verdict                 TEXT NOT NULL CHECK (verdict IN ('approve_promotion', 'request_follow_up', 'reject_confounded')),
    checks_json             JSONB NOT NULL,            -- hidden FLOPs, leakage, domain cherry-pick, precision drift, MFU check
    objections              TEXT[] NOT NULL DEFAULT '{}',
    summary                 TEXT NOT NULL,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.frontier_anchors (
    anchor_id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    version_tag             TEXT NOT NULL,             -- e.g. 'frontier-v014'
    fingerprint_hash        TEXT NOT NULL REFERENCES reishi.env_fingerprints(fingerprint_hash),
    hardware_sku            TEXT NOT NULL,             -- 'any' for FLOP/token axes; exact SKU for wallclock axis
    eval_suite_id           TEXT NOT NULL REFERENCES reishi.eval_suites(eval_suite_id),
    axis_type               TEXT NOT NULL CHECK (axis_type IN ('direct_flops', 'all_in_flops', 'wallclock', 'dollar', 'tokens')),
    schedule_phase          TEXT NOT NULL DEFAULT 'decayed' CHECK (schedule_phase IN ('decayed', 'stable_trunk', 'anneal')),
    promoted_from_run_id    TEXT NOT NULL REFERENCES reishi.runs(run_id),
    contributing_run_ids    TEXT[] NOT NULL DEFAULT '{}',
    curve_fit_params        JSONB NOT NULL,
    interpolated_surface    JSONB NOT NULL,
    noise_model_params      JSONB NOT NULL,
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    promoted_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (version_tag, eval_suite_id, axis_type, schedule_phase, hardware_sku)
);

CREATE UNIQUE INDEX idx_frontier_one_active
    ON reishi.frontier_anchors (eval_suite_id, axis_type, schedule_phase, hardware_sku)
    WHERE is_active = TRUE;

ALTER TABLE reishi.experiments
    ADD CONSTRAINT fk_experiments_baseline_anchor
    FOREIGN KEY (baseline_anchor_id) REFERENCES reishi.frontier_anchors(anchor_id);

ALTER TABLE reishi.runs
    ADD CONSTRAINT fk_runs_compared_anchor
    FOREIGN KEY (compared_anchor_id) REFERENCES reishi.frontier_anchors(anchor_id);

CREATE TABLE reishi.multiplier_waterfall (
    waterfall_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    generation_seq              SERIAL UNIQUE,
    promoted_run_id             TEXT NOT NULL REFERENCES reishi.runs(run_id),
    experiment_id               UUID NOT NULL REFERENCES reishi.experiments(experiment_id),
    axis                        TEXT NOT NULL,
    label                       TEXT NOT NULL,
    incremental_m_flop          DOUBLE PRECISION NOT NULL,
    incremental_m_wallclock     DOUBLE PRECISION NOT NULL,
    incremental_m_dollar        DOUBLE PRECISION,
    cumulative_m_flop           DOUBLE PRECISION NOT NULL,
    cumulative_m_wallclock      DOUBLE PRECISION NOT NULL,
    cumulative_m_dollar         DOUBLE PRECISION,
    stacking_efficiency         DOUBLE PRECISION,
    promoted_at                 TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- 7. External Reference Models, Capability Thresholds & Anti-Goodhart Transfer Checks
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.external_reference_models (
    model_id                    TEXT NOT NULL,
    eval_suite_id               TEXT NOT NULL REFERENCES reishi.eval_suites(eval_suite_id),
    display_name                TEXT NOT NULL,
    organization                TEXT NOT NULL,
    n_active_params             BIGINT,
    n_total_params              BIGINT,
    training_tokens             BIGINT,
    tokens_provenance           TEXT NOT NULL CHECK (tokens_provenance IN ('published', 'estimated')),
    estimated_pretraining_flops DOUBLE PRECISION NOT NULL CHECK (estimated_pretraining_flops > 0),
    bpb                         DOUBLE PRECISION NOT NULL,
    monorepo_eval_log_ppl       DOUBLE PRECISION,
    monorepo_eval_bpb           DOUBLE PRECISION,
    evaluated_at                TIMESTAMPTZ NOT NULL DEFAULT now(),
    notes                       TEXT,
    PRIMARY KEY (model_id, eval_suite_id)
);

CREATE TABLE reishi.capability_thresholds (
    threshold_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    eval_suite_id           TEXT NOT NULL REFERENCES reishi.eval_suites(eval_suite_id),
    label                   TEXT NOT NULL,
    metric_name             TEXT NOT NULL CHECK (metric_name IN ('log_ppl', 'bpb')),
    threshold_value         DOUBLE PRECISION NOT NULL,
    calibrated_from_evals   JSONB NOT NULL DEFAULT '{}'::jsonb,
    display_order           INTEGER NOT NULL DEFAULT 0
);

-- Long-horizon Goodhart defense: verifies BPB/log-PPL still predicts real downstream capability
CREATE TABLE reishi.transfer_drift_checks (
    check_id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    frontier_run_id             TEXT NOT NULL REFERENCES reishi.runs(run_id),
    proxy_suite_id              TEXT NOT NULL REFERENCES reishi.eval_suites(eval_suite_id),
    downstream_suite_id         TEXT NOT NULL REFERENCES reishi.eval_suites(eval_suite_id),
    spearman_corr_window        DOUBLE PRECISION NOT NULL,
    regression_matrix_json      JSONB NOT NULL,        -- per-domain pass/regression floors (code, math, long-ctx, cal)
    drift_detected              BOOLEAN NOT NULL DEFAULT FALSE,
    checked_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- 8. Headroom Attribution, Meta-Efficiency (RSI Velocity), Cluster, Budgets & Watchdogs
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.headroom_snapshots (
    snapshot_id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    frontier_run_id             TEXT NOT NULL REFERENCES reishi.runs(run_id),
    systems_kernel_headroom     JSONB NOT NULL,        -- MFU gap, roofline bottleneck, slow kernels, comm/IO
    precision_stability_headroom JSONB NOT NULL,       -- FP8/FP4 headroom, SQNR/outlier bottlenecks
    optimization_headroom       JSONB NOT NULL,        -- layer grad starvation, cooldown gain, instability
    data_headroom               JSONB NOT NULL,        -- per-domain marginal slopes, epoch saturation, flywheel diversity
    architecture_attn_headroom  JSONB NOT NULL,        -- context-length dropoff, KV/state cost, probe gaps
    top_opportunities           JSONB NOT NULL,
    generated_at                TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.meta_efficiency_snapshots (
    snapshot_id                     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    window_start                    TIMESTAMPTZ NOT NULL,
    window_end                      TIMESTAMPTZ NOT NULL,
    rsi_log_m_flop_per_week         DOUBLE PRECISION,  -- compounding velocity on BPB vs FLOPs
    rsi_log_m_wallclock_per_week    DOUBLE PRECISION,
    rsi_log_m_per_1k_usd            DOUBLE PRECISION,
    research_overhead_ratio         DOUBLE PRECISION,  -- exploration+eval+failed GPU-hrs / total GPU-hrs
    total_gpu_cost_usd              DOUBLE PRECISION,
    operator_api_cost_usd           DOUBLE PRECISION,
    generated_at                    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.cluster_nodes (
    node_id                 TEXT PRIMARY KEY,
    connector_kind          TEXT NOT NULL DEFAULT 'bare_metal' CHECK (connector_kind IN (
                                'bare_metal', 'colab_pull', 'kaggle_pull', 'tpu_vm',
                                'tenstorrent', 'slurm', 'ray', 'k8s', 'skypilot'
                            )),
    dispatch_mode           TEXT NOT NULL DEFAULT 'push' CHECK (dispatch_mode IN ('push', 'pull_ephemeral')),
    hardware_sku            TEXT NOT NULL,
    gpu_cost_per_hour_usd   DOUBLE PRECISION,
    allowed_tiers           TEXT[] NOT NULL DEFAULT '{"T0_kernel_bench","T0_probe","opt_lr_sweep","T1_proxy","T2_sweep","T3_validation"}',
    total_gpus              INTEGER NOT NULL CHECK (total_gpus > 0),
    free_gpus               INTEGER NOT NULL CHECK (free_gpus >= 0),
    -- Ephemeral notebook worker lifecycle & quota tracking (Colab / Kaggle)
    session_started_at      TIMESTAMPTZ,
    session_expires_at      TIMESTAMPTZ,               -- triggers proactive checkpoint handoff before disconnect
    weekly_quota_hours      DOUBLE PRECISION,          -- e.g. 30.0 for Kaggle GPU quota
    weekly_quota_used_hours DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    free_disk_gb            DOUBLE PRECISION,
    spool_disk_gb           DOUBLE PRECISION,
    active_run_ids          TEXT[] NOT NULL DEFAULT '{}',
    health_status           TEXT NOT NULL DEFAULT 'healthy' CHECK (health_status IN ('healthy', 'degraded', 'draining', 'offline')),
    last_heartbeat_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    live_telemetry          JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- Pluggable AI Model & Frontier Subscription Providers (ACP/AGY, Local vLLM/Ollama, Direct APIs)
CREATE TABLE reishi.model_providers (
    provider_id             TEXT PRIMARY KEY,          -- e.g. 'acp_agy_primary', 'local_vllm_tailnet', 'ollama_local'
    provider_kind           TEXT NOT NULL CHECK (provider_kind IN ('acp_agy', 'local_openai_compat', 'direct_api')),
    endpoint_or_command     TEXT NOT NULL,             -- non-secret URL/command (secrets live strictly in env vars)
    default_model           TEXT NOT NULL,
    assigned_roles          TEXT[] NOT NULL DEFAULT '{}', -- ['architect', 'implementer', 'skeptic', 'corpus_scientist']
    billing_mode            TEXT NOT NULL DEFAULT 'subscription' CHECK (billing_mode IN ('subscription', 'local_free', 'per_token_api')),
    status                  TEXT NOT NULL DEFAULT 'healthy' CHECK (status IN ('healthy', 'rate_limited', 'offline')),
    quota_window_reset_at   TIMESTAMPTZ,
    priority                INTEGER NOT NULL DEFAULT 100,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Built-in Jupyter / Colab Workbench Notebooks linked to Experiments, Runs & Threads
CREATE TABLE reishi.notebooks (
    notebook_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title                   TEXT NOT NULL,
    notebook_kind           TEXT NOT NULL CHECK (notebook_kind IN (
                                'workbench_analysis', 'meta_model_probe', 'colab_worker', 'kaggle_worker', 'human_audit'
                            )),
    kernel_target           TEXT NOT NULL DEFAULT 'local_jupyter', -- 'local_jupyter' | 'tailnet_gpu' | 'colab_bridge' | 'kaggle_bridge'
    notebook_uri            TEXT NOT NULL,             -- .ipynb artifact URI in local/S3 object store
    linked_experiment_id    UUID REFERENCES reishi.experiments(experiment_id),
    linked_run_id           TEXT REFERENCES reishi.runs(run_id),
    linked_thread_id        UUID REFERENCES reishi.research_threads(thread_id),
    created_by              TEXT NOT NULL DEFAULT 'human', -- 'human' | 'operator'
    summary                 TEXT,
    last_executed_at        TIMESTAMPTZ,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE reishi.budget_policies (
    policy_id               TEXT PRIMARY KEY,
    max_daily_gpu_hours     DOUBLE PRECISION NOT NULL CHECK (max_daily_gpu_hours > 0),
    max_weekly_gpu_hours    DOUBLE PRECISION NOT NULL CHECK (max_weekly_gpu_hours > 0),
    max_single_run_gpu_hrs  DOUBLE PRECISION NOT NULL CHECK (max_single_run_gpu_hrs > 0),
    max_sweep_gpu_hours     DOUBLE PRECISION NOT NULL CHECK (max_sweep_gpu_hours > 0),
    max_parallel_arms       INTEGER NOT NULL CHECK (max_parallel_arms > 0),
    max_daily_api_cost_usd  DOUBLE PRECISION,          -- cap on operator LLM inference spend
    warn_threshold_frac     DOUBLE PRECISION NOT NULL DEFAULT 0.80,
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Optional opt-in approval queue (disabled by default for 100% hands-off autonomy)
CREATE TABLE reishi.approval_requests (
    approval_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_kind            TEXT NOT NULL CHECK (request_kind IN (
                                'tier3_run', 'frontier_promotion', 'zone_c_override', 'budget_increase'
                            )),
    experiment_id           UUID REFERENCES reishi.experiments(experiment_id),
    run_id                  TEXT REFERENCES reishi.runs(run_id),
    estimated_gpu_hours     DOUBLE PRECISION,
    summary                 TEXT NOT NULL,
    evidence_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
    status                  TEXT NOT NULL DEFAULT 'pending' CHECK (status IN (
                                'pending', 'approved', 'rejected', 'expired'
                            )),
    decided_by              TEXT,
    decision_note           TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at              TIMESTAMPTZ,
    decided_at              TIMESTAMPTZ
);

CREATE TABLE reishi.watchdog_alerts (
    alert_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    severity                TEXT NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
    category                TEXT NOT NULL CHECK (category IN (
                                'budget', 'api_spend', 'straggler', 'deadlock_killed', 'disk_pressure',
                                'stagnation', 'idea_looping', 'env_drift', 'hardware_fault',
                                'protected_path_attempt', 'transfer_drift', 'model_collapse_risk'
                            )),
    run_id                  TEXT REFERENCES reishi.runs(run_id),
    summary                 TEXT NOT NULL,
    details                 JSONB NOT NULL DEFAULT '{}'::jsonb,
    acknowledged            BOOLEAN NOT NULL DEFAULT FALSE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- 9. Engineering Error, Incident & Resolution Knowledge Base (Troubleshooting Memory)
--    Logs every dev/runtime error and performance anomaly, its investigation trail,
--    root cause, verified before/after fix, and regression prevention guard.
-- ---------------------------------------------------------------------------

CREATE TABLE reishi.incidents (
    incident_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    short_code              TEXT NOT NULL UNIQUE,      -- e.g. 'INC-0042'
    title                   TEXT NOT NULL,             -- e.g. 'High CPU & low tok/s from dataloader + Triton cache lock'
    category                TEXT NOT NULL CHECK (category IN (
                                'runtime_crash', 'perf_degradation', 'numerical_instability',
                                'kernel_bug', 'data_pipeline', 'distributed_nccl', 'oom_memory',
                                'hardware_driver', 'eval_harness', 'tooling_infra', 'other'
                            )),
    severity                TEXT NOT NULL DEFAULT 'medium' CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    status                  TEXT NOT NULL DEFAULT 'open' CHECK (status IN (
                                'open', 'investigating', 'mitigated', 'resolved', 'wontfix', 'regressed'
                            )),
    -- Observable symptoms & quantitative signature for automated live matching
    symptoms_summary        TEXT NOT NULL,
    symptom_metrics_json    JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"cpu_util_pct": ">90", "tok_s_drop_pct": ">30"}
    exception_type          TEXT,
    error_signature_regex   TEXT,
    -- Scope & provenance
    hardware_skus           TEXT[] NOT NULL DEFAULT '{}',
    framework_backends      TEXT[] NOT NULL DEFAULT '{}',
    affected_components     TEXT[] NOT NULL DEFAULT '{}', -- e.g. ['packages/data/sluice.py', 'packages/kernels/triton']
    first_seen_git_sha      TEXT,
    fixed_in_git_sha        TEXT,
    fix_patch_uri           TEXT,
    -- Investigation, root cause, resolution & verification
    investigation_notes     TEXT,
    root_cause              TEXT,
    resolution_summary      TEXT,
    verified_impact_json    JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"tok_s_before": 14200, "tok_s_after": 24800}
    prevention_guard        TEXT,                      -- regression test, pre-flight check, or watchdog rule added
    -- Semantic memory & recurrence tracking
    symptom_embedding       vector(1536),              -- HNSW semantic lookup of symptoms, stack traces & root causes
    occurrence_count        INTEGER NOT NULL DEFAULT 1,
    discovered_by           TEXT NOT NULL DEFAULT 'operator', -- 'operator' | 'human' | 'watchdog'
    resolved_by             TEXT,
    first_seen_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at             TIMESTAMPTZ
);

CREATE INDEX idx_incidents_status_cat ON reishi.incidents (status, category);
CREATE INDEX idx_incidents_components ON reishi.incidents USING GIN (affected_components);
CREATE INDEX idx_incidents_symptom_hnsw
    ON reishi.incidents USING hnsw (symptom_embedding vector_cosine_ops);

-- Raw append-only stream of every error/crash/perf anomaly encountered across dev, pre-flight, training & evals
CREATE TABLE reishi.error_events (
    event_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    incident_id             UUID REFERENCES reishi.incidents(incident_id), -- linked once triaged/clustered
    run_id                  TEXT REFERENCES reishi.runs(run_id),
    experiment_id           UUID REFERENCES reishi.experiments(experiment_id),
    phase                   TEXT NOT NULL CHECK (phase IN (
                                'dev_local', 'preflight', 'kernel_bench', 'training',
                                'eval', 'data_pipeline', 'sync_infra', 'notebook'
                            )),
    error_type              TEXT NOT NULL,             -- e.g. 'PerfAnomaly', 'TritonCompileError', 'CUDAOutOfMemoryError'
    error_fingerprint       TEXT NOT NULL,             -- SHA-256 of normalized stack/message for instant grouping
    error_message           TEXT NOT NULL,
    stack_trace             TEXT,
    hardware_sku            TEXT,
    git_sha                 TEXT,
    context_metrics_json    JSONB NOT NULL DEFAULT '{}'::jsonb, -- live CPU/GPU/HBM/tok/s/step snapshot at occurrence
    raw_log_uri             TEXT,
    occurred_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_error_events_fingerprint ON reishi.error_events (error_fingerprint, occurred_at DESC);
CREATE INDEX idx_error_events_incident ON reishi.error_events (incident_id);
CREATE INDEX idx_error_events_run ON reishi.error_events (run_id);

-- ---------------------------------------------------------------------------
-- 10. Sealed Holdout Audit Schema (HUMAN-ONLY — Strictly Hidden from All MCP Roles)
-- ---------------------------------------------------------------------------

CREATE TABLE sealed_audit.eval_results (
    audit_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id                  TEXT NOT NULL REFERENCES reishi.runs(run_id),
    step                    BIGINT NOT NULL,
    sealed_suite_id         TEXT NOT NULL,
    eval_harness_sha        TEXT NOT NULL,
    trigger_reason          TEXT NOT NULL CHECK (trigger_reason IN (
                                'scheduled_periodic', 'promotion_candidate', 'tier3_milestone', 'manual'
                            )),
    bpb                     DOUBLE PRECISION NOT NULL,
    log_ppl                 DOUBLE PRECISION,
    dev_vs_sealed_gap_bpb   DOUBLE PRECISION,
    evaluated_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE sealed_audit.divergence_alerts (
    alert_id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id                  TEXT NOT NULL REFERENCES reishi.runs(run_id),
    sealed_suite_id         TEXT NOT NULL,
    dev_bpb                 DOUBLE PRECISION NOT NULL,
    sealed_bpb              DOUBLE PRECISION NOT NULL,
    gap_delta_bpb           DOUBLE PRECISION NOT NULL,
    severity                TEXT NOT NULL CHECK (severity IN ('warning', 'critical')),
    acknowledged            BOOLEAN NOT NULL DEFAULT FALSE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- 11. Three-Tier Role Isolation Template (Apply During Remote Tailscale Postgres Bootstrap)
-- ---------------------------------------------------------------------------
-- 1) reishi_mcp_reader (Layer 0-3 read queries):
--      GRANT USAGE ON SCHEMA reishi TO reishi_mcp_reader;
--      GRANT SELECT ON ALL TABLES IN SCHEMA reishi TO reishi_mcp_reader;
--      REVOKE ALL ON SCHEMA sealed_audit FROM PUBLIC, reishi_mcp_reader;
--
-- 2) reishi_mcp_operator (MCP write/archive/review/incident tools — NO deletes on finished runs,
--    NO direct writes to frontier_anchors/multiplier_waterfall/operator_versions, NO sealed_audit):
--      GRANT reishi_mcp_reader TO reishi_mcp_operator;
--      GRANT INSERT, UPDATE ON reishi.experiments, reishi.research_threads, reishi.idea_inbox,
--            reishi.operator_journal, reishi.agent_reviews, reishi.weight_interventions,
--            reishi.notebooks, reishi.incidents, reishi.error_events,
--            reishi.approval_requests TO reishi_mcp_operator;
--      REVOKE ALL ON SCHEMA sealed_audit FROM reishi_mcp_operator;
--
-- 3) reishi_orchestrator_svc (internal orchestrator, Zone-B replay & promotion pipeline only):
--      GRANT USAGE, SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA reishi TO reishi_orchestrator_svc;
--      REVOKE ALL ON SCHEMA sealed_audit FROM reishi_orchestrator_svc;
--
-- 4) reishi_human_admin (human dashboard & sealed audit worker ONLY):
--      GRANT ALL ON SCHEMA reishi, sealed_audit TO reishi_human_admin;
