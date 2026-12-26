import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { reishiApi } from '../api/client';
import type {
  HarnessStateResponse,
  RecursionCycleItem,
  RecursionStatusResponse,
} from '../api/types';
import { HarnessView } from '../views/HarnessView';

const MOCK_RECURSION_STATUS: RecursionStatusResponse = {
  as_of: '2026-12-24T22:00:00Z',
  input_snapshot_digest: '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
  active_harness: {
    version_id: 'k1',
    digest: 'abcdef1234567890abcdef1234567890',
    scope: 'planning',
    system_prompt_excerpt: 'Operate ReiShI.',
    distilled_memory: ['[CPT Win] exp55 beat exp54 by 1.24x'],
    guardrails: ['Never leak sealed_audit.'],
    has_idea_ranker: true,
  },
  bottleneck: {
    recommended_scope: 'planning',
    binding_signal: 'exploration_and_planning',
    summary: 'Refine planning discipline.',
    metrics: {},
    suggested_evidence_refs: ['EXP-0014'],
  },
  scheduler: {
    running: false,
    interval_sec: 300,
    cycles_completed: 1,
    last_started_at: '2026-12-24T21:55:00Z',
    last_completed_at: '2026-12-24T21:55:05Z',
    last_cycle_id: 'rc_prev',
    last_error: null,
    options: {},
  },
  pending_signals: {
    unaudited_completed_runs: 5,
    queued_ideas: 3,
    open_incidents: 2,
    decided_experiments: 14,
    ranker_training_samples: 12,
    cpt_lineage_pairs: 1,
    distilled_memory_bullets: 4,
    guardrail_bullets: 2,
    harness_versions_count: 2,
    harness_branches_count: 3,
    integrity_feedback_count: 4,
    custom_integrity_rules: 1,
  },
  governance: {
    default_promotion_mode: 'auto_quorum',
    promotions_last_24h: 1,
    max_promotions_per_24h: 6,
    max_ranker_overfit_gap: 0.2,
    max_ranker_permutation_p: 0.15,
    rollback_cooldown_hours: 6,
    rollback_cooldown_active: false,
    harness_digests_verified: true,
    frozen_protocol_count: 0,
    frozen_campaigns: [],
    ledger_integrity: {
      total_records: 2,
      chained_records: 2,
      legacy_unchained_records: 0,
      chain_valid: true,
      broken_links: [],
      tampered_record_ids: [],
      external_transitions: 1,
      latest_record_hash: 'deadbeef1234567890',
    },
  },
  prediction_calibration: {
    n_scored: 8,
    mae_m_flop: 0.214,
    mean_bias_m_flop: 0.125,
    bias_by_axis: { optimizer_schedule: 0.14 },
  },
  idea_source_hit_rates: [
    {
      source: 'headroom_engine',
      total_decided: 3,
      confirmed: 2,
      refuted: 1,
      hit_rate: 0.5714,
      priority_adjustment: 1.43,
    },
  ],
  cpt_lineage_gains: [
    {
      base_checkpoint_id: 'inkling2-3.6b-osai-graft-v1',
      eval_suite_id: 'osai_wave2_4dom_holdout_v1',
      baseline_run_id: 'exp54-inkling2-3.76b-fast-wave2-10m',
      winning_run_id: 'exp55-inkling2-3.76b-normuon-cwd-swa-10m',
      stage_m_flop: 1.24,
      best_bpb: 0.5105,
      baseline_best_bpb: 0.5131,
      step0_bpb: 0.5496,
      delta_from_step0_bpb: -0.0391,
      winning_stage_flops_at_target: 1.475e17,
      baseline_stage_flops_at_target: 1.835e17,
      run_count: 2,
    },
  ],
  dynamic_literature_queries: ['cat:cs.LG AND (normuon OR swa OR cwd) AND pretraining'],
  recent_cycles: [],
};

const MOCK_CYCLE_RESULT: RecursionCycleItem = {
  schema_version: 'reishi.recursion_cycle.v1',
  cycle_id: 'rc_20261224_abc123',
  started_at: '2026-12-24T22:01:00Z',
  completed_at: '2026-12-24T22:01:04Z',
  trigger: 'manual_api',
  dry_run: false,
  promotion_mode: 'stage_only',
  input_snapshot_digest: '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
  harness_version_before: 'k1',
  harness_version_after: 'k2',
  auto_ingested_files: 0,
  runs_skeptic_audited: 5,
  cpt_gains_detected: MOCK_RECURSION_STATUS.cpt_lineage_gains,
  ideas_outcome_closed: 2,
  ideas_synthesized: 3,
  ideas_skipped_duplicate: 0,
  ideas_reranked: 6,
  memory_distilled: true,
  memory_branch_id: 'br_mem',
  memory_promoted: true,
  guardrails_distilled: true,
  guardrails_branch_id: 'br_guard',
  guardrails_promoted: true,
  ranker_evolved: true,
  ranker_branch_id: 'br_rank',
  ranker_promoted: true,
  prediction_calibration: MOCK_RECURSION_STATUS.prediction_calibration,
  idea_source_hit_rates: MOCK_RECURSION_STATUS.idea_source_hit_rates,
  oos_ranker_audit: {
    k_folds: 5,
    n_samples: 12,
    incumbent_oos: 0.55,
    candidate_oos: 0.85,
    oos_delta: 0.3,
    oos_se: 0.08,
    oos_z: 3.75,
    in_sample_delta: 0.32,
    overfit_gap: 0.02,
    temporal_oos_delta: 0.25,
    permutation_p_value: 0.005,
    n_permutations: 200,
    deterministic_verified: true,
    id_invariance_max_diff: 0,
    order_invariance_max_diff: 0,
    adversarial_inputs_passed: true,
    shadow_rank_spearman: 0.82,
    shadow_top1_changed: false,
  },
  checks_and_balances: [
    {
      check_id: 'protocol_freeze_integrity',
      scope: 'modeling',
      passed: true,
      blocking: true,
      summary: 'No frozen campaign protocol drifts.',
      metrics: {},
    },
    {
      check_id: 'oos_generalization_and_shadow',
      scope: 'modeling',
      passed: true,
      blocking: true,
      summary: '5-fold OOS gain +0.3000 (z=3.75 > 1 SE), overfit_gap=0.0200 <= 0.20.',
      metrics: {},
    },
  ],
  approval_requests_created: [],
  integrity_calibrations: 2,
  custom_rules_mined: 1,
  harness_rolled_back: false,
  rollback_target_version: null,
  literature_items_ingested: 0,
  dynamic_literature_queries: MOCK_RECURSION_STATUS.dynamic_literature_queries,
  stages: [
    {
      stage: 'evolve_ranker',
      status: 'ok',
      count: 1,
      summary: 'Evolved scripts/idea_ranker.py -> promoted k2.',
      details: {},
    },
  ],
  warnings: [],
  errors: [],
};

const MOCK_HARNESS_STATE: HarnessStateResponse = {
  active_version: {
    schema_version: 'reishi.harness.v1',
    version_id: 'k1',
    parent_version_id: 'h0',
    digest: 'abcdef1234567890abcdef1234567890',
    scope: 'planning',
    status: 'active',
    source_branch_id: 'br_1111111111',
    operator_version_id: 'op-1',
    files: {
      'memory.md': '# Distilled Memory\n- Prioritize high-headroom axes.\n',
      'guardrails.md': '# Guardrails\n- Never leak sealed_audit.\n',
    },
    created_by: 'human',
    created_at: '2026-12-24T12:00:00Z',
  },
  versions: [
    {
      version_id: 'k1',
      parent_version_id: 'h0',
      digest: 'abcdef1234567890abcdef1234567890',
      scope: 'planning',
      status: 'active',
      source_branch_id: 'br_1111111111',
      operator_version_id: 'op-1',
      file_count: 2,
      created_by: 'human',
      created_at: '2026-12-24T12:00:00Z',
    },
    {
      version_id: 'h0',
      parent_version_id: null,
      digest: '0000001234567890abcdef1234567890',
      scope: 'all',
      status: 'superseded',
      source_branch_id: null,
      operator_version_id: null,
      file_count: 2,
      created_by: 'system',
      created_at: '2026-12-24T10:00:00Z',
    },
  ],
  branches: [
    {
      schema_version: 'reishi.harness.v1',
      branch_id: 'br_2222222222',
      parent_version_id: 'k1',
      parent_digest: 'abcdef1234567890abcdef1234567890',
      candidate_digest: '9999991234567890abcdef1234567890',
      scope: 'planning',
      changed_files: ['memory.md'],
      reverted_out_of_scope_files: [],
      unified_diff: '--- a/memory.md\n+++ b/memory.md\n@@ -1,2 +1,3 @@\n+- Cite parent runs.',
      change_manifest: {
        mechanism: 'EXP-0014 missed parent experiment linkage.',
        change: 'Add parent linkage reminder to memory.md',
        components: ['memory.md'],
        expected: {
          ranking_concordance: {
            direction: 'raise',
            size: '+0.05',
            why: 'Avoid repeating refuted axes.',
          },
        },
      },
      guard_report: {
        passed: true,
        violations: [],
        guard_markdown: '',
        scanned_files: 2,
        total_bytes: 120,
        max_float_constants_found: 0,
      },
      shuffled_audit: null,
      replay_report: {
        passed: true,
        primary_gate: 'ranking_concordance',
        primary_delta: 0.08,
        primary_se: 0.01,
        primary_z: 8.0,
        min_se_multiple: 1.0,
        clears_one_se: true,
        regressed_reliable_gates: [],
        gate_summaries: [],
        credit_outcomes: [
          {
            gate: 'ranking_concordance',
            expected_direction: 'raise',
            expected_size: '+0.05',
            baseline_value: 0.6,
            candidate_value: 0.68,
            observed_delta: 0.08,
            pooled_se: 0.01,
            matched: true,
            note: 'matched',
          },
        ],
        credit_accuracy: 1.0,
        is_duplicate_digest: false,
        reason: 'ACCEPT candidate: ranking_concordance delta=+0.0800 (z=8.00 > 1.00 SE).',
      },
      credit_assignment: [
        {
          gate: 'ranking_concordance',
          expected_direction: 'raise',
          expected_size: '+0.05',
          baseline_value: 0.6,
          candidate_value: 0.68,
          observed_delta: 0.08,
          pooled_se: 0.01,
          matched: true,
          note: 'matched',
        },
      ],
      credit_accuracy: 1.0,
      decision: 'pending',
      decision_reason: 'ACCEPT candidate: ranking_concordance delta=+0.0800',
      is_duplicate_digest: false,
      duplicate_of_branch_id: null,
      grafted_from_branches: [],
      promoted_version_id: null,
      created_by: 'agent',
      created_at: '2026-12-24T12:30:00Z',
      decided_at: null,
    },
  ],
  branch_counts: { accepted: 1, rejected: 0, pending: 1, grafted: 0, rolled_back: 0 },
  scopes: {
    planning: ['prompts/*.md', 'memory.md'],
    integrity: ['guardrails.md'],
    modeling: ['modeling.md', 'scripts/*.py'],
    literature: ['memory.md', 'scripts/*.py'],
    all: ['*'],
  },
  bottleneck: {
    recommended_scope: 'planning',
    binding_signal: 'exploration_and_planning',
    summary: 'Refine planning discipline.',
    metrics: {},
    suggested_evidence_refs: ['EXP-0014'],
  },
  credit_calibration_accuracy: 1.0,
  credit_outcomes_scored: 1,
  protocols: [
    {
      schema_version: 'reishi.harness.v1',
      campaign_id: 'camp-01',
      protocol_digest: 'feedface1234567890',
      harness_version_id: 'k1',
      harness_digest: 'abcdef1234567890abcdef1234567890',
      config_digest: '1122334455667788',
      component_digests: {},
      notes: 'Baseline freeze',
      created_by: 'human',
      created_at: '2026-12-24T12:15:00Z',
    },
  ],
};

describe('HarnessView', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('renders active Zone-B harness, branches, diff inspection, promote and lookahead check', async () => {
    vi.spyOn(reishiApi, 'getHarnessState').mockResolvedValue(MOCK_HARNESS_STATE);
    vi.spyOn(reishiApi, 'getRecursionStatus').mockResolvedValue(MOCK_RECURSION_STATUS);
    const promoteSpy = vi
      .spyOn(reishiApi, 'promoteHarnessBranch')
      .mockResolvedValue({ version: { version_id: 'k2' }, branch: { branch_id: 'br_2222222222' } });
    const lookaheadSpy = vi.spyOn(reishiApi, 'checkLookaheadBudget').mockResolvedValue({
      affordable: true,
      worst_case_gpu_hours: 6.0,
      worst_case_api_cost_usd: 5.0,
      daily_api_cost_used_usd: 0.0,
      max_daily_api_cost_usd: 100.0,
      reasons: [],
      warnings: [],
    });

    render(<HarnessView refreshToken={0} />);

    await waitFor(() => {
      expect(screen.getByTestId('harness-active-version').textContent).toBe('k1');
    });
    expect(screen.getByText('br_2222222222')).toBeTruthy();
    expect(screen.getByText('camp-01')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Inspect Diff' }));
    expect(screen.getByText(/Cite parent runs\./)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Promote' }));
    await waitFor(() => {
      expect(promoteSpy).toHaveBeenCalledWith('br_2222222222', 'human', false);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Check Worst-Case Affordability' }));
    await waitFor(() => {
      expect(lookaheadSpy).toHaveBeenCalled();
      expect(screen.getByText(/AFFORDABLE/)).toBeTruthy();
    });
  });

  it('builds /api/harness/state query string via reishiApi.getHarnessState', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify(MOCK_HARNESS_STATE), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    const res = await reishiApi.getHarnessState({ branchLimit: 40, fresh: true });
    expect(res.active_version.version_id).toBe('k1');
    expect(fetchSpy).toHaveBeenCalledWith(
      '/api/harness/state?branch_limit=40',
      expect.anything(),
    );
  });

  it('runs closed-loop recursion cycle, toggles auto-loop, and renders live CPT gains', async () => {
    vi.spyOn(reishiApi, 'getHarnessState').mockResolvedValue(MOCK_HARNESS_STATE);
    vi.spyOn(reishiApi, 'getRecursionStatus').mockResolvedValue(MOCK_RECURSION_STATUS);
    const runSpy = vi
      .spyOn(reishiApi, 'runRecursionCycle')
      .mockResolvedValue(MOCK_CYCLE_RESULT);
    const verifySpy = vi.spyOn(reishiApi, 'verifyRecursionDeterminism').mockResolvedValue({
      verified_at: '2026-12-25T19:00:00Z',
      all_passed: true,
      snapshot_digest: '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
      ledger: {
        total_records: 2,
        chained_records: 2,
        legacy_unchained_records: 0,
        chain_valid: true,
        broken_links: [],
        tampered_record_ids: [],
        external_transitions: 1,
        latest_record_hash: 'deadbeef1234567890',
      },
      harness_versions_checked: 2,
      harness_digests_verified: true,
      corrupted_harness_versions: [],
      active_script_verified: true,
      two_pass_replay_identical: true,
      checks: [
        {
          check_id: 'ledger_hash_chain',
          scope: 'ledger',
          passed: true,
          blocking: true,
          summary: 'Hash chain intact.',
          metrics: {},
        },
        {
          check_id: 'two_pass_dry_run_determinism',
          scope: 'replay',
          passed: true,
          blocking: true,
          summary: '2-pass dry-run identical.',
          metrics: {},
        },
      ],
      summary: 'Determinism & Ledger Audit PASSED (2/2 proofs verified).',
    });
    const schedSpy = vi
      .spyOn(reishiApi, 'configureRecursionScheduler')
      .mockResolvedValue({ ...MOCK_RECURSION_STATUS.scheduler, running: true });

    render(<HarnessView refreshToken={0} />);

    expect(await screen.findByTestId('recursion-control-panel')).toBeTruthy();
    expect(screen.getByTestId('recursion-snapshot-digest').textContent).toContain('0123456789ab');
    expect(screen.getByTestId('recursion-ledger-badge').textContent).toContain('valid (2 chained)');
    expect(screen.getByTestId('recursion-prediction-calibration').textContent).toContain('0.214');
    expect(screen.getByTestId('cpt-gain-inkling2-3.6b-osai-graft-v1')).toBeTruthy();
    expect(screen.getByText('1.24×')).toBeTruthy();

    fireEvent.click(screen.getByTestId('verify-determinism-btn'));
    await waitFor(() => {
      expect(verifySpy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId('recursion-determinism-audit')).toBeTruthy();
    });
    expect(screen.getByTestId('recursion-determinism-audit').textContent).toContain(
      'Determinism & Ledger Audit PASSED',
    );

    fireEvent.click(screen.getByTestId('promotion-mode-stage'));
    fireEvent.click(screen.getByTestId('run-recursion-cycle-btn'));
    await waitFor(() => {
      expect(runSpy).toHaveBeenCalledWith(
        expect.objectContaining({ dry_run: false, promotion_mode: 'stage_only' }),
      );
      expect(screen.getByTestId('recursion-last-run')).toBeTruthy();
    });
    expect(screen.getByTestId('recursion-oos-audit').textContent).toContain('overfit_gap=0.0200');
    expect(screen.getByTestId('recursion-oos-audit').textContent).toContain('perm_p=0.0050');
    expect(screen.getByTestId('recursion-checks-and-balances').textContent).toContain('2/2 passed');
    expect(screen.getByText(/Evolved scripts\/idea_ranker\.py -> promoted k2\./)).toBeTruthy();

    fireEvent.click(screen.getByTestId('toggle-auto-loop-btn'));
    await waitFor(() => {
      expect(schedSpy).toHaveBeenCalledWith(
        expect.objectContaining({ enabled: true, interval_sec: 300, promotion_mode: 'stage_only' }),
      );
    });
  });
});
