import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { reishiApi } from '../api/client';
import type { HarnessStateResponse } from '../api/types';
import { HarnessView } from '../views/HarnessView';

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
});
