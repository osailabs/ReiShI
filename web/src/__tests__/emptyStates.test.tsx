import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function mockEmptyBackend() {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    if (url.startsWith('/api/health')) {
      return jsonResponse({
        status: 'ok',
        storage_mode: 'local',
        lab_name: 'Test Lab',
        autonomous_mode: true,
        human_admin_enabled: false,
        table_row_counts: {},
        experiment_count: 0,
        run_count: 0,
        incident_count: 0,
        notebook_count: 0,
        as_of: '2026-12-23T12:00:00Z',
      });
    }
    if (url.startsWith('/api/views/frontier')) {
      return jsonResponse({
        eval_suite_id: 'uncheatable_code_v1',
        x_axis: 'direct_flops',
        bootstrap_mode: true,
        active_anchor: null,
        internal_series: [],
        external_models: [],
        waterfall: [],
      });
    }
    if (url.startsWith('/api/views/monorepo')) {
      return jsonResponse({ points: [], capability_thresholds: [] });
    }
    if (url.startsWith('/api/experiments')) {
      return jsonResponse({ items: [], total: 0 });
    }
    if (url.startsWith('/api/idea-inbox')) {
      return jsonResponse({ items: [] });
    }
    if (url.startsWith('/api/runs')) {
      return jsonResponse({ items: [], total: 0 });
    }
    if (url.startsWith('/api/incidents')) {
      return jsonResponse({ items: [] });
    }
    if (url.startsWith('/api/notebooks/gateway-status')) {
      return jsonResponse({
        enabled: false,
        gateway_url: '',
        reachable: false,
        detail: 'disabled',
      });
    }
    if (url.startsWith('/api/notebooks')) {
      return jsonResponse({ items: [] });
    }
    if (url.startsWith('/api/connectors')) {
      return jsonResponse({
        connectors: [],
        local_host: { cpu_count: 8, ram_gb: 32, free_disk_gb: 120 },
      });
    }
    if (url.startsWith('/api/providers')) {
      return jsonResponse({ providers: [], role_routing: {} });
    }
    if (url.startsWith('/api/sealed-audit')) {
      return jsonResponse({ detail: 'Admin access disabled' }, 403);
    }
    return jsonResponse({ detail: `Unexpected route: ${url}` }, 404);
  });
}

describe('Honest empty states across all primary views', () => {
  it('renders crisp empty states with zero fake charts when backend returns empty data', async () => {
    mockEmptyBackend();
    const user = userEvent.setup();
    render(<App />);

    // Top bar reflects real health counts
    await waitFor(() => {
      expect(screen.getByText('Test Lab')).toBeInTheDocument();
    });
    const status = screen.getByRole('button', { name: 'Lab status' });
    await user.click(status);
    expect(screen.getByText('local')).toBeVisible();
    expect(screen.getByText('autonomous')).toBeVisible();
    await user.keyboard('{Escape}');
    expect(status).toHaveFocus();

    // 1. Frontier empty state (no chart plotted!)
    await waitFor(() => {
      expect(
        screen.getByText('No Frontier Runs or External Reference Models Yet'),
      ).toBeInTheDocument();
    });
    expect(screen.queryByTestId('frontier-chart')).not.toBeInTheDocument();
    expect(screen.queryByTestId('waterfall-chart')).not.toBeInTheDocument();
    expect(screen.getByText(/reishi ingest/i)).toBeInTheDocument();

    // 2. Monorepo empty state (no chart plotted!)
    screen.getByRole('tab', { name: 'Frontier' }).focus();
    await user.keyboard('{ArrowRight}');
    const monorepo = screen.getByRole('tab', { name: /Monorepo Log-PPL/i });
    expect(monorepo).toHaveFocus();
    expect(monorepo).toHaveAttribute('aria-selected', 'true');
    await waitFor(() => {
      expect(
        screen.getByText('No Monorepo Log-PPL Evaluations Recorded'),
      ).toBeInTheDocument();
    });
    expect(screen.queryByTestId('monorepo-chart')).not.toBeInTheDocument();

    // 3. Archive & Idea Inbox empty states
    await user.click(screen.getByRole('tab', { name: /Archive & Ideas/i }));
    await waitFor(() => {
      expect(screen.getByText('No Experiments Archived Yet')).toBeInTheDocument();
      expect(screen.getByText('Idea Inbox Is Empty')).toBeInTheDocument();
    });

    // 4. Incidents empty state
    await user.click(screen.getByRole('tab', { name: /Incidents/i }));
    await waitFor(() => {
      expect(screen.getByText('No Incidents Recorded')).toBeInTheDocument();
    });

    // 5. Notebooks empty state
    await user.click(screen.getByRole('tab', { name: /Notebooks/i }));
    await waitFor(() => {
      expect(screen.getByText('No Workbench Notebooks Yet')).toBeInTheDocument();
      expect(screen.getByText('gateway disabled')).toBeInTheDocument();
    });
  });
});
