import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { AuditInfraView } from '../views/AuditInfraView';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function makeIntegrityBlockedApproval() {
  return {
    approval_id: 'appr_frontier_01',
    request_kind: 'frontier_promotion',
    experiment_id: 'exp_101',
    experiment_short_code: 'EXP-0101',
    run_id: 'run_muon_v3',
    estimated_gpu_hours: 14.5,
    summary: 'Promote run_muon_v3 to frontier anchor v4 (val_bpb=0.8120).',
    evidence_json: {
      reason: 'Automatic promotion blocked by integrity linter: 1 critical finding on run_muon_v3.',
      critical_findings: [
        {
          rule_id: 'PHYS_FLOPS_MISMATCH',
          title: 'Reported FLOPs diverge 4.2x from token budget',
          summary: 'Direct FLOPs do not match 6ND expectation for 1.3B params.',
        },
      ],
      val_bpb: 0.812,
    },
    integrity_blocked: true,
    status: 'pending' as const,
    decided_by: null,
    decision_note: null,
    created_at: '2026-12-24T18:10:00Z',
    expires_at: '2026-12-25T18:10:00Z',
  };
}

function makeBudgetGateApproval() {
  return {
    approval_id: 'appr_budget_02',
    request_kind: 'compute_budget_gate',
    experiment_id: 'exp_102',
    experiment_short_code: 'EXP-0102',
    run_id: 'run_scale_7b',
    estimated_gpu_hours: 64.0,
    summary: 'Approve 64 GPU-h scale-up run on H100 cluster.',
    evidence_json: {
      cluster: 'h100-prod',
      estimated_cost_usd: 192.0,
    },
    integrity_blocked: false,
    status: 'pending' as const,
    decided_by: null,
    decision_note: null,
    created_at: '2026-12-24T18:15:00Z',
    expires_at: null,
  };
}

describe('Human-in-the-Loop Approvals Inbox & Notifications Automation', () => {
  it('shows pending approvals badge in TopStatusBar, opens ApprovalsDrawer with integrity block callout, approves with Graduation PR, displays promoted anchor & PR link, and refreshes pending count', async () => {
    let pendingList = [makeIntegrityBlockedApproval(), makeBudgetGateApproval()];
    const decideBodies: Array<{ url: string; body: Record<string, unknown> }> = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'remote',
          lab_name: 'OSAI Labs',
          autonomous_mode: true,
          human_admin_enabled: true,
          table_row_counts: {},
          experiment_count: 14,
          run_count: 29,
          incident_count: 1,
          notebook_count: 2,
          pending_approvals_count: pendingList.length,
          as_of: '2026-12-24T18:20:00Z',
        });
      }

      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: 'uncheatable_v1',
          x_axis: 'direct_flops',
          bootstrap_mode: true,
          active_anchor: null,
          internal_series: [],
          external_models: [],
          waterfall: [],
        });
      }

      if (url.startsWith('/api/integrity/report')) {
        return jsonResponse({ detail: 'Not mocked' }, 404);
      }

      if (url.startsWith('/api/approvals') && method === 'GET') {
        return jsonResponse({
          pending_count: pendingList.length,
          approvals: pendingList,
        });
      }

      if (url === '/api/approvals/appr_frontier_01/decide' && method === 'POST') {
        const parsed = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        decideBodies.push({ url, body: parsed });
        const decided = {
          ...pendingList[0],
          status: 'approved',
          decided_by: 'human',
          decision_note: String(parsed.note ?? ''),
        };
        pendingList = pendingList.filter((item) => item.approval_id !== 'appr_frontier_01');
        return jsonResponse({
          approval: decided,
          action_executed: true,
          promoted_anchor_id: 'anchor_v4_muon',
          promotion_reason: 'Human override verified FLOPs accounting for MoE routing.',
          graduation_pr: {
            opened: true,
            repo: 'osai-labs/reishi-recipes',
            pr_number: 42,
            pr_url: 'https://github.com/osai-labs/reishi-recipes/pull/42',
            head_branch: 'grad/exp-0101-muon-v3',
            base_branch: 'main',
            integrity_trust_status: 'flagged',
            integrity_trust_score: 78.5,
            error: null,
          },
          webhook_delivered: true,
        });
      }

      return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    // TopStatusBar shows pending approvals badge with count 2
    const approvalsBtn = await screen.findByTestId('open-approvals-btn');
    await waitFor(() => {
      expect(screen.getByTestId('pending-approvals-count')).toHaveTextContent('2');
    });
    expect(approvalsBtn.className).toContain('amber');

    // Clicking opens ApprovalsDrawer
    await user.click(approvalsBtn);
    const drawer = await screen.findByTestId('approvals-drawer');
    expect(drawer).toBeInTheDocument();

    // Displays integrity-blocked warning card and critical finding details
    const frontierCard = await screen.findByTestId('approval-card-appr_frontier_01');
    const blockCallout = within(frontierCard).getByTestId('integrity-block-callout-appr_frontier_01');
    expect(blockCallout).toHaveTextContent(/Integrity Gate Block/i);
    expect(blockCallout).toHaveTextContent(/Automatic promotion blocked by integrity linter/i);
    expect(blockCallout).toHaveTextContent(/PHYS_FLOPS_MISMATCH/i);

    // Enter note, check "Also open GitHub Graduation PR", and click Approve
    await user.type(
      within(frontierCard).getByLabelText('Decision note'),
      'Verified MoE active params FLOP accounting manually.',
    );
    await user.click(within(frontierCard).getByLabelText(/Also open GitHub Graduation PR/i));
    await user.click(within(frontierCard).getByTestId('approve-btn-appr_frontier_01'));

    // Verify POST payload matches backend contract 1-to-1
    await waitFor(() => {
      expect(decideBodies).toHaveLength(1);
    });
    expect(decideBodies[0]).toEqual({
      url: '/api/approvals/appr_frontier_01/decide',
      body: {
        decision: 'approved',
        note: 'Verified MoE active params FLOP accounting manually.',
        execute_action: true,
        open_graduation_pr: true,
      },
    });

    // Inline result banner shows promoted anchor and clickable GitHub Graduation PR link
    const resultBanner = await screen.findByTestId('approval-decision-result');
    expect(resultBanner).toHaveTextContent('anchor_v4_muon');
    const prLink = within(resultBanner).getByRole('link', {
      name: /osai-labs\/reishi-recipes#42/i,
    });
    expect(prLink).toHaveAttribute('href', 'https://github.com/osai-labs/reishi-recipes/pull/42');

    // TopStatusBar pending count refreshes from 2 -> 1
    await waitFor(() => {
      expect(screen.getByTestId('pending-approvals-count')).toHaveTextContent('1');
    });
  });

  it('sends rejected decision payload when clicking Reject inside ApprovalsDrawer', async () => {
    let pendingList = [makeBudgetGateApproval()];
    const decideBodies: Array<{ url: string; body: Record<string, unknown> }> = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'local',
          lab_name: 'OSAI Labs',
          autonomous_mode: false,
          human_admin_enabled: true,
          table_row_counts: {},
          experiment_count: 4,
          run_count: 8,
          incident_count: 0,
          notebook_count: 0,
          pending_approvals_count: pendingList.length,
          as_of: '2026-12-24T18:25:00Z',
        });
      }

      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: 'uncheatable_v1',
          x_axis: 'direct_flops',
          bootstrap_mode: true,
          active_anchor: null,
          internal_series: [],
          external_models: [],
          waterfall: [],
        });
      }

      if (url.startsWith('/api/approvals') && method === 'GET') {
        return jsonResponse({
          pending_count: pendingList.length,
          approvals: pendingList,
        });
      }

      if (url === '/api/approvals/appr_budget_02/decide' && method === 'POST') {
        const parsed = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        decideBodies.push({ url, body: parsed });
        const decided = {
          ...pendingList[0],
          status: 'rejected',
          decided_by: 'human',
          decision_note: String(parsed.note ?? ''),
        };
        pendingList = [];
        return jsonResponse({
          approval: decided,
          action_executed: false,
          promoted_anchor_id: null,
          promotion_reason: null,
          graduation_pr: null,
          webhook_delivered: false,
        });
      }

      return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId('pending-approvals-count')).toHaveTextContent('1');
    });

    await user.click(screen.getByTestId('open-approvals-btn'));
    const card = await screen.findByTestId('approval-card-appr_budget_02');

    await user.type(within(card).getByLabelText('Decision note'), 'Defer until proxy sweep finishes.');
    await user.click(within(card).getByTestId('reject-btn-appr_budget_02'));

    await waitFor(() => {
      expect(decideBodies).toHaveLength(1);
    });
    expect(decideBodies[0]).toEqual({
      url: '/api/approvals/appr_budget_02/decide',
      body: {
        decision: 'rejected',
        note: 'Defer until proxy sweep finishes.',
        execute_action: false,
        open_graduation_pr: false,
      },
    });

    await waitFor(() => {
      expect(screen.getByTestId('approval-decision-result')).toHaveTextContent(
        /appr_budget_02.*rejected/i,
      );
      expect(screen.getByTestId('pending-approvals-count')).toHaveTextContent('0');
      expect(screen.getByText('No Pending Approvals')).toBeInTheDocument();
    });
  });

  it('displays Push Notifications & Graduation PR Automation card in AuditInfraView and renders HTTP 204 test webhook receipt', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url.startsWith('/api/sealed-audit')) {
        return jsonResponse({ detail: 'Forbidden' }, 403);
      }
      if (url.startsWith('/api/connectors')) {
        return jsonResponse({
          connectors: [],
          local_host: { cpu_count: 16, ram_gb: 64, free_disk_gb: 320 },
        });
      }
      if (url.startsWith('/api/providers')) {
        return jsonResponse({ providers: [], role_routing: {} });
      }
      if (url === '/api/notifications/status' && method === 'GET') {
        return jsonResponse({
          enabled: true,
          configured: true,
          endpoint_masked: 'https://discord.com/api/webhooks/123456/****abcd',
          webhook_format: 'auto',
          resolved_format: 'discord',
          signing_configured: true,
          webhook_url_env: 'REISHI_WEBHOOK_URL',
          events: {
            frontier_promotion: true,
            critical_integrity: true,
            approval_requested: true,
            run_failure: false,
            graduation_pr: true,
          },
          github_auto_open_graduation_prs: true,
          github_target_recipe_repo: 'osai-labs/reishi-recipes',
        });
      }
      if (url === '/api/notifications/test' && method === 'POST') {
        return jsonResponse({
          event_kind: 'test',
          delivered: true,
          skipped_reason: null,
          status_code: 204,
          format_used: 'discord',
          endpoint_masked: 'https://discord.com/api/webhooks/123456/****abcd',
          error: null,
          sent_at: '2026-12-24T18:30:00Z',
        });
      }

      return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<AuditInfraView refreshToken={0} />);

    const card = await screen.findByTestId('notifications-automation-card');
    expect(within(card).getByText('Push Notifications & Graduation PR Automation')).toBeInTheDocument();
    expect(within(card).getByText('Enabled')).toBeInTheDocument();
    expect(within(card).getByText('Configured')).toBeInTheDocument();
    expect(within(card).getByText('Format: Discord')).toBeInTheDocument();
    expect(within(card).getByText('HMAC Signed')).toBeInTheDocument();
    expect(within(card).getByText('env: REISHI_WEBHOOK_URL')).toBeInTheDocument();
    expect(
      within(card).getByText('https://discord.com/api/webhooks/123456/****abcd'),
    ).toBeInTheDocument();
    expect(within(card).getByText('frontier_promotion')).toBeInTheDocument();
    expect(within(card).getByText('critical_integrity')).toBeInTheDocument();
    expect(within(card).getByText('approval_requested')).toBeInTheDocument();
    expect(within(card).getByText('run_failure')).toBeInTheDocument();
    expect(within(card).getByText('graduation_pr')).toBeInTheDocument();
    expect(within(card).getByText('osai-labs/reishi-recipes')).toBeInTheDocument();
    expect(within(card).getByText('Auto-open ON')).toBeInTheDocument();

    // Click Send Test Notification and assert POST /api/notifications/test + HTTP 204 receipt
    await user.click(within(card).getByTestId('send-test-webhook-btn'));

    const receipt = await within(card).findByTestId('webhook-test-result');
    expect(receipt).toHaveTextContent('Delivered (HTTP 204)');
    expect(receipt).toHaveTextContent('Discord');

    expect(fetchSpy).toHaveBeenCalledWith(
      '/api/notifications/test',
      expect.objectContaining({ method: 'POST' }),
    );
  });
});
