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

describe('Incidents, Notebooks, Sealed Audit, and Runs workflows', () => {
  it('supports logging & resolving incidents, creating & executing notebook cells, and sealed audit 403 -> unlocked flow', async () => {
    const incidents: Record<string, unknown>[] = [];
    const notebooks: Record<string, unknown>[] = [];

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();
      const headers = new Headers(init?.headers);

      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'local',
          lab_name: 'ReiShI Lab',
          autonomous_mode: true,
          human_admin_enabled: true,
          table_row_counts: {},
          experiment_count: 0,
          run_count: 1,
          incident_count: incidents.length,
          notebook_count: notebooks.length,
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

      // Runs & Telemetry
      if (url.startsWith('/api/runs/run_0001/telemetry')) {
        return jsonResponse({
          run_id: 'run_0001',
          step_metrics: [
            { step: 100, train_bpb: 1.05, train_loss: 2.1 },
            { step: 200, train_bpb: 0.92, train_loss: 1.84 },
          ],
          resource_profiles: [
            { step: 100, gpu_sm_util_pct: 91, mfu_pct: 52, hbm_alloc_gb: 64.2, step_time_ms: 420 },
          ],
          optimizer_metrics: [
            { step: 100, param_group: '2d_hidden', optimizer_name: 'muon', effective_lr: 0.02 },
          ],
          weight_spectrum_metrics: [],
          precision_metrics: [],
          loss_anomalies: [],
        });
      }
      if (url.startsWith('/api/runs')) {
        return jsonResponse({
          items: [
            {
              run_id: 'run_0001',
              status: 'running',
              tier: 'T1_proxy',
              hardware_sku: '8xB200',
              final_uncheatable_bpb: 0.92,
              direct_flops: 2e18,
              m_flop: 1.25,
            },
          ],
          total: 1,
        });
      }

      // Incidents
      if (url === '/api/incidents' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          title: string;
          category: string;
          symptoms_summary: string;
        };
        const created = {
          incident_id: 'inc-1',
          short_code: 'INC-0001',
          title: body.title,
          category: body.category,
          severity: 'high',
          status: 'open',
          symptoms_summary: body.symptoms_summary,
          affected_components: ['dataloader'],
          root_cause: null,
          resolution_summary: null,
        };
        incidents.push(created);
        return jsonResponse(created, 201);
      }
      if (url === '/api/incidents/INC-0001/resolve' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          root_cause: string;
          resolution_summary: string;
          prevention_guard?: string;
        };
        Object.assign(incidents[0], {
          status: 'resolved',
          root_cause: body.root_cause,
          resolution_summary: body.resolution_summary,
          prevention_guard: body.prevention_guard,
        });
        return jsonResponse(incidents[0]);
      }
      if (url.startsWith('/api/incidents')) {
        return jsonResponse({ items: incidents });
      }

      // Notebooks
      if (url.startsWith('/api/notebooks/gateway-status')) {
        return jsonResponse({
          enabled: true,
          gateway_url: 'http://127.0.0.1:8888',
          reachable: true,
          detail: 'kernel ready',
        });
      }
      if (url === '/api/notebooks' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          title: string;
          kernel_target?: string;
          cells?: { cell_type: 'code' | 'markdown'; source: string }[];
        };
        const created = {
          notebook_id: 'nb-1',
          title: body.title,
          kernel_target: body.kernel_target ?? 'local_jupyter',
          cells: body.cells ?? [{ cell_type: 'code', source: '' }],
        };
        notebooks.push(created);
        return jsonResponse(created, 201);
      }
      if (url === '/api/notebooks/nb-1/execute' && method === 'POST') {
        return jsonResponse({
          notebook_id: 'nb-1',
          cell_index: 0,
          stdout: 'mean_bpb=0.9200\n',
          stderr: '',
          returncode: 0,
          elapsed_ms: 14.2,
          outputs: [],
        });
      }
      if (url === '/api/notebooks/nb-1') {
        return jsonResponse(notebooks[0]);
      }
      if (url.startsWith('/api/notebooks')) {
        return jsonResponse({ items: notebooks });
      }

      // Sealed Audit
      if (url.startsWith('/api/sealed-audit/results')) {
        if (headers.get('X-Reishi-Admin-Token') === 'secret-admin-key') {
          return jsonResponse({
            items: [
              {
                audit_id: 'aud-1',
                run_id: 'run_0001',
                step: 200,
                sealed_suite_id: 'sealed_holdout_v1',
                bpb: 0.9412,
                dev_vs_sealed_gap_bpb: 0.0212,
              },
            ],
          });
        }
        return jsonResponse({ detail: 'Forbidden: invalid admin token' }, 403);
      }
      if (url.startsWith('/api/sealed-audit/alerts')) {
        if (headers.get('X-Reishi-Admin-Token') === 'secret-admin-key') {
          return jsonResponse({
            items: [
              {
                alert_id: 'alt-1',
                run_id: 'run_0001',
                sealed_suite_id: 'sealed_holdout_v1',
                dev_bpb: 0.92,
                sealed_bpb: 0.9412,
                gap_delta_bpb: 0.0212,
                severity: 'warning',
              },
            ],
          });
        }
        return jsonResponse({ detail: 'Forbidden: invalid admin token' }, 403);
      }

      if (url.startsWith('/api/auth/status')) {
        return jsonResponse({
          credentials: [
            {
              name: 'GITHUB_TOKEN',
              configured: true,
              source: 'gh_cli_oauth',
              detail: 'GitHub CLI OAuth (`gh auth token`)',
            },
            {
              name: 'HF_TOKEN',
              configured: true,
              source: 'hf_token_file',
              detail: 'Hugging Face CLI token (~/.cache/huggingface/token)',
            },
            {
              name: 'REISHI_ADMIN_TOKEN',
              configured: true,
              source: 'local_secret_store',
              detail: 'local 0600 store',
            },
            {
              name: 'REISHI_RELAY_SECRET',
              configured: true,
              source: 'local_secret_store',
              detail: 'local 0600 store',
            },
          ],
          human_admin_enabled: true,
          tailscale_admin_enabled: false,
          tailscale_admin_logins: [],
          tailscale_login: 'alice@example.com',
          tailscale_dns_name: 'devbox.tailnet.ts.net',
        });
      }
      if (url.startsWith('/api/relay/bootstrap-token') && method === 'POST') {
        if (headers.get('X-Reishi-Admin-Token') === 'secret-admin-key') {
          return jsonResponse({
            worker_id: 'colab-worker-1',
            connector_kind: 'colab_pull',
            token: 'scoped.hmac.lease.token',
            expires_at: '2026-12-24T00:00:00Z',
            scopes: ['poll_job', 'upload_telemetry', 'upload_checkpoint'],
          });
        }
        return jsonResponse({ detail: 'Forbidden: invalid admin token' }, 403);
      }

      // Infra
      if (url.startsWith('/api/connectors')) {
        return jsonResponse({
          connectors: [
            {
              node_id: 'colab-worker-1',
              connector_kind: 'colab_pull',
              hardware_sku: '1xA100',
              dispatch_mode: 'pull_ephemeral',
              total_gpus: 1,
              free_gpus: 1,
              health_status: 'healthy',
            },
          ],
          local_host: { cpu_count: 16, ram_gb: 64, free_disk_gb: 500 },
        });
      }
      if (url.startsWith('/api/providers')) {
        return jsonResponse({
          providers: [
            {
              provider_id: 'acp_primary',
              provider_kind: 'acp_agy',
              default_model: 'gemini-pro',
              billing_mode: 'subscription',
              status: 'healthy',
            },
          ],
          role_routing: { architect: ['acp_primary'] },
        });
      }

      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    // 1. Runs & Telemetry
    await user.click(screen.getByRole('tab', { name: /Runs & Telemetry/i }));
    await waitFor(() => {
      expect(screen.getByTestId('run-step-chart')).toBeInTheDocument();
      expect(screen.getByTestId('run-resource-chart')).toBeInTheDocument();
    });
    expect(screen.getByText('muon')).toBeInTheDocument();

    // 2. Incidents create + resolve
    await user.click(screen.getByRole('tab', { name: /Incidents/i }));
    await user.click(screen.getByRole('button', { name: /Log Incident/i }));
    await user.type(screen.getByLabelText('Title'), 'Dataloader CPU spike');
    await user.type(screen.getByLabelText('Symptoms Summary'), 'tok/s dropped by 40%');
    await user.click(screen.getByRole('button', { name: 'Create Incident' }));
    await waitFor(() => {
      expect(screen.getByText('INC-0001')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Resolve' }));
    await user.type(screen.getByLabelText('Root Cause'), 'Unbounded prefetch workers');
    await user.type(screen.getByLabelText('Resolution Summary'), 'Capped worker count to 4');
    await user.type(screen.getByLabelText(/Prevention Guard/i), 'test_prefetch_cap');
    await user.click(screen.getByRole('button', { name: /Confirm Resolution/i }));
    await waitFor(() => {
      expect(screen.getByText('Unbounded prefetch workers')).toBeInTheDocument();
      expect(screen.getByText('guard: test_prefetch_cap')).toBeInTheDocument();
    });

    // 3. Notebook create + execute
    await user.click(screen.getByRole('tab', { name: /Notebooks/i }));
    await waitFor(() => {
      expect(screen.getByText('gateway reachable')).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: /New Notebook/i }));
    await user.type(screen.getByLabelText('Notebook Title'), 'Probe BPB');
    await user.click(screen.getByRole('button', { name: 'Create' }));
    await waitFor(() => {
      expect(screen.getByLabelText('Code cell 0')).toBeInTheDocument();
    });
    await user.type(screen.getByLabelText('Code cell 0'), 'print("mean_bpb=0.9200")');
    await user.click(screen.getByRole('button', { name: /Run Cell/i }));
    await waitFor(() => {
      expect(screen.getByTestId('cell-output-0')).toBeInTheDocument();
      expect(screen.getByText('mean_bpb=0.9200')).toBeInTheDocument();
      expect(screen.getByText('14.2 ms')).toBeInTheDocument();
    });

    // 4. Sealed Audit 403 locked -> authorized admin token display + auth status + worker lease
    await user.click(screen.getByRole('tab', { name: /Sealed Audit & Infra/i }));
    await waitFor(() => {
      expect(screen.getByTestId('sealed-audit-locked')).toBeInTheDocument();
      expect(screen.getByText('colab-worker-1')).toBeInTheDocument();
      expect(screen.getByText('architect')).toBeInTheDocument();
      expect(screen.getByText('gh_cli_oauth')).toBeInTheDocument();
      expect(screen.getByText('hf_token_file')).toBeInTheDocument();
    });

    await user.type(screen.getByLabelText('X-Reishi-Admin-Token'), 'secret-admin-key');
    await user.click(screen.getByRole('button', { name: 'Unlock Audit' }));
    await waitFor(() => {
      expect(screen.getAllByText('sealed_holdout_v1').length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText('0.9412')).toBeInTheDocument();
      expect(screen.queryByTestId('sealed-audit-locked')).not.toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Mint Worker Lease/i }));
    await waitFor(() => {
      expect(screen.getByTestId('minted-worker-token')).toHaveTextContent(
        'scoped.hmac.lease.token',
      );
    });
  });
});
