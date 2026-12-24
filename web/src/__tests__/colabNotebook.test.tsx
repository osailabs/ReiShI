import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { AuditInfraView } from '../views/AuditInfraView';
import { NotebooksView } from '../views/NotebooksView';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const TINY_PNG_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

describe('Google Colab OAuth, Launch Runtime, Live Follow, and Persisted Outputs', () => {
  it(
    'completes one-click OAuth, launches colab:trainer-1 runtime with persisted outputs & Live Follow, runs a cell, and stops runtime',
    async () => {
      let authPollCount = 0;
      let oauthStarted = false;
      let notebookPollCount = 0;
      let appendAgentCell = false;

      const notebooks: Array<Record<string, unknown>> = [];
      const notebookDetails = new Map<string, Record<string, unknown>>();
      let colabSessions: Array<Record<string, unknown>> = [];

      const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
        const url =
          typeof input === 'string'
            ? input
            : input instanceof URL
              ? input.toString()
              : input.url;
        const method = (init?.method ?? 'GET').toUpperCase();

        if (url === '/api/notebooks/gateway-status') {
          return jsonResponse({
            enabled: true,
            gateway_url: 'http://127.0.0.1:8888',
            reachable: true,
            detail: 'kernel ready',
          });
        }

        if (url === '/api/colab/auth/status' && method === 'GET') {
          if (!oauthStarted) {
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/colab',
              cli_version: '0.8.4',
              authenticated: false,
              auth_strategy: 'oauth2',
              email: null,
              scopes: [],
              keychain_backed: false,
              usage_summary: null,
              oauth_flow_state: 'idle',
              oauth_auth_url: null,
              detail: 'Not authenticated with Google Colab CLI.',
            });
          }
          authPollCount += 1;
          if (authPollCount === 1) {
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/colab',
              cli_version: '0.8.4',
              authenticated: true,
              auth_strategy: 'oauth2',
              email: 'alice@gmail.com',
              scopes: ['https://www.googleapis.com/auth/colaboratory'],
              keychain_backed: true,
              usage_summary: '48.2 compute units left',
              oauth_flow_state: 'authenticated',
              oauth_auth_url: null,
              detail: 'Authenticated as alice@gmail.com via oauth2.',
            });
          }
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/colab',
            cli_version: '0.8.4',
            authenticated: true,
            auth_strategy: 'oauth2',
            email: 'alice@gmail.com',
            scopes: ['https://www.googleapis.com/auth/colaboratory'],
            keychain_backed: true,
            usage_summary: '48.2 compute units left',
            oauth_flow_state: 'authenticated',
            oauth_auth_url: null,
            detail: 'Authenticated as alice@gmail.com via oauth2.',
          });
        }

        if (url === '/api/colab/auth/oauth/start' && method === 'POST') {
          oauthStarted = true;
          return jsonResponse({
            started: true,
            already_authenticated: false,
            auth_url: 'https://accounts.google.com/o/oauth2/v2/auth?client_id=reishi-colab',
            email: null,
            state: 'pending_consent',
            detail: 'Open the Google OAuth URL to authorize Colab CLI.',
          });
        }

        if (url === '/api/colab/sessions' && method === 'GET') {
          return jsonResponse({
            cli_installed: true,
            authenticated: oauthStarted,
            usage_summary: oauthStarted ? '48.2 compute units left' : null,
            sessions: colabSessions,
          });
        }

        if (url === '/api/colab/sessions' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            session_name: string;
            gpu?: string | null;
            tpu?: string | null;
            high_mem?: boolean;
            configure_ssh?: boolean;
          };
          const hardware = body.gpu ?? body.tpu ?? 'CPU';
          const sessionName = body.session_name;
          const nbId = 'nb-colab-1';
          const sessionItem = {
            session_name: sessionName,
            hardware,
            gpu: body.gpu ?? null,
            tpu: body.tpu ?? null,
            high_mem: Boolean(body.high_mem),
            status: 'running',
            ssh_host_alias: `reishi-colab-${sessionName}`,
            ssh_command: `ssh reishi-colab-${sessionName}`,
            ssh_key_available: true,
            colab_url: `https://colab.research.google.com/drive/${sessionName}`,
            notebook_id: nbId,
            linked_experiment_id: null,
            linked_run_id: null,
            bootstrap_ok: true,
            raw_status: 'running',
          };
          colabSessions = [sessionItem];

          const nbSummary = {
            notebook_id: nbId,
            title: `Colab Session: ${sessionName} (${hardware})`,
            notebook_kind: 'colab_worker',
            kernel_target: `colab:${sessionName}`,
            cell_count: 2,
          };
          notebooks.push(nbSummary);
          notebookDetails.set(nbId, {
            ...nbSummary,
            cells: [
              {
                cell_type: 'markdown',
                source: `# ReiShI Colab Session: \`${sessionName}\``,
                outputs: [],
                execution_count: null,
              },
              {
                cell_type: 'code',
                source:
                  '# ReiShI Auto-Export Bridge\ndef reishi_log_step(step, loss):\n    print(f"step={step} | loss={loss}")\n',
                execution_count: 1,
                outputs: [
                  {
                    output_type: 'stream',
                    name: 'stdout',
                    text: [
                      'Device: NVIDIA A100-SXM4-40GB (40.0GB)\n',
                      'REISHI_COLAB_BRIDGE_READY session=trainer-1\n',
                    ],
                  },
                  {
                    output_type: 'stream',
                    name: 'stderr',
                    text: '[reishi-bridge] relay optional\n',
                  },
                  {
                    output_type: 'display_data',
                    data: { 'image/png': TINY_PNG_B64 },
                    metadata: {},
                  },
                ],
              },
            ],
          });

          return jsonResponse(sessionItem, 201);
        }

        if (url === '/api/colab/sessions/trainer-1/stop' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            restart_only?: boolean;
            remove_ssh_config?: boolean;
          };
          if (!body.restart_only) {
            colabSessions = [];
          }
          return jsonResponse({
            session_name: 'trainer-1',
            action: body.restart_only ? 'restart_kernel' : 'stop',
            ok: true,
            detail: body.restart_only
              ? 'Kernel restarted for trainer-1.'
              : 'Session trainer-1 stopped and SSH alias removed.',
          });
        }

        if (url === '/api/notebooks/nb-colab-1/execute' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            cell_index: number;
            source: string;
          };
          return jsonResponse({
            notebook_id: 'nb-colab-1',
            cell_index: body.cell_index,
            stdout: 'step=10 | loss=1.9500 | val_bpb=0.8812\n',
            stderr: '',
            returncode: 0,
            elapsed_ms: 42.5,
            outputs: [
              {
                output_type: 'stream',
                name: 'stdout',
                text: 'step=10 | loss=1.9500 | val_bpb=0.8812\n',
              },
            ],
          });
        }

        if (url === '/api/notebooks/nb-colab-1' && method === 'GET') {
          notebookPollCount += 1;
          const base = notebookDetails.get('nb-colab-1')!;
          const baseCells = base.cells as Array<Record<string, unknown>>;
          if (appendAgentCell) {
            return jsonResponse({
              ...base,
              cell_count: 3,
              cells: [
                ...baseCells,
                {
                  cell_type: 'code',
                  source: 'reishi_log_step(50, 1.42)',
                  execution_count: 2,
                  outputs: [
                    {
                      output_type: 'stream',
                      name: 'stdout',
                      text: ['step=50 | loss=1.420000\n'],
                    },
                  ],
                },
              ],
            });
          }
          return jsonResponse(base);
        }

        if (url === '/api/notebooks' && method === 'GET') {
          return jsonResponse({ items: notebooks });
        }

        return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
      });

      const user = userEvent.setup();
      render(<NotebooksView refreshToken={0} />);

      // 1. Initial unauthenticated state
      await waitFor(() => {
        expect(screen.getByText('Not connected')).toBeInTheDocument();
      });

      // Click one-click Connect Colab (OAuth)
      await user.click(screen.getByRole('button', { name: /Connect Colab \(OAuth\)/i }));

      // Displays clickable consent URL
      await waitFor(() => {
        const consentLink = screen.getByRole('link', {
          name: /https:\/\/accounts\.google\.com\/o\/oauth2\/v2\/auth/i,
        });
        expect(consentLink).toHaveAttribute(
          'href',
          'https://accounts.google.com/o/oauth2/v2/auth?client_id=reishi-colab',
        );
      });

      // Polling transitions UI to authenticated alice@gmail.com (OS keychain)
      await waitFor(
        () => {
          expect(
            screen.getByText(/✓ Connected: alice@gmail\.com \(OS keychain\)/i),
          ).toBeInTheDocument();
          expect(screen.getByText('48.2 compute units left')).toBeInTheDocument();
        },
        { timeout: 4000 },
      );
      expect(screen.queryByTestId('colab-oauth-consent-banner')).not.toBeInTheDocument();

      // 2. Open Launch Colab Runtime form and launch trainer-1 on A100 High-RAM
      await user.click(screen.getByRole('button', { name: /Launch Colab Runtime/i }));
      expect(screen.getByTestId('launch-colab-panel')).toBeInTheDocument();

      const sessionInput = screen.getByLabelText('Session Name');
      expect(sessionInput).toHaveValue('reishi-colab-1');
      await user.clear(sessionInput);
      await user.type(sessionInput, 'trainer-1');

      const accelSelect = screen.getByLabelText('Accelerator');
      await user.selectOptions(accelSelect, 'A100');

      const highRamCheckbox = screen.getByLabelText('High-RAM');
      expect(highRamCheckbox).not.toBeChecked();
      await user.click(highRamCheckbox);
      expect(highRamCheckbox).toBeChecked();

      const autoSshCheckbox = screen.getByLabelText(/Auto-SSH/i);
      expect(autoSshCheckbox).toBeChecked();

      await user.click(
        screen.getByRole('button', { name: /Start Runtime & Auto-Attach Notebook/i }),
      );

      // Verify POST /api/colab/sessions payload
      await waitFor(() => {
        const startCall = fetchSpy.mock.calls.find(
          ([reqUrl, reqInit]) =>
            reqUrl === '/api/colab/sessions' &&
            (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
        );
        expect(startCall).toBeDefined();
        const body = JSON.parse(String(startCall?.[1]?.body ?? '{}')) as Record<string, unknown>;
        expect(body).toEqual({
          session_name: 'trainer-1',
          gpu: 'A100',
          tpu: null,
          high_mem: true,
          configure_ssh: true,
          bootstrap_export_cell: true,
          create_notebook: true,
        });
      });

      // Verify newly created live colab:trainer-1 notebook is selected with Active Colab Session Strip
      await waitFor(() => {
        expect(screen.getByTestId('active-colab-strip')).toBeInTheDocument();
        expect(screen.getByTestId('colab-ssh-command')).toHaveTextContent(
          'ssh reishi-colab-trainer-1',
        );
      });

      const openInColab = screen.getByRole('link', { name: /Open in Colab/i });
      expect(openInColab).toHaveAttribute(
        'href',
        'https://colab.research.google.com/drive/trainer-1',
      );
      expect(screen.getByText(/A100 · High-RAM/i)).toBeInTheDocument();

      const liveFollowBtn = screen.getByRole('button', { name: /Live Follow/i });
      expect(liveFollowBtn).toHaveAttribute('aria-pressed', 'true');

      // Verify pre-populated ReiShI export cell AND persisted stdout/stderr/PNG rendered BEFORE clicking Run
      const codeCell1 = screen.getByLabelText('Code cell 1');
      expect(codeCell1).toHaveValue(
        '# ReiShI Auto-Export Bridge\ndef reishi_log_step(step, loss):\n    print(f"step={step} | loss={loss}")\n',
      );
      const cell1Output = screen.getByTestId('cell-output-1');
      expect(cell1Output).toHaveTextContent('REISHI_COLAB_BRIDGE_READY session=trainer-1');
      expect(cell1Output).toHaveTextContent('[reishi-bridge] relay optional');
      const plotImg = cell1Output.querySelector('img');
      expect(plotImg).not.toBeNull();
      expect(plotImg?.getAttribute('src')).toBe(`data:image/png;base64,${TINY_PNG_B64}`);

      // 3. Test Live Follow appending a new agent-executed cell while preserving user's unsaved typing
      await user.type(codeCell1, '# unsaved human draft');
      expect(codeCell1).toHaveValue(
        '# ReiShI Auto-Export Bridge\ndef reishi_log_step(step, loss):\n    print(f"step={step} | loss={loss}")\n# unsaved human draft',
      );
      appendAgentCell = true;

      await waitFor(
        () => {
          expect(notebookPollCount).toBeGreaterThanOrEqual(2);
          expect(screen.getByLabelText('Code cell 2')).toHaveValue('reishi_log_step(50, 1.42)');
          expect(screen.getByTestId('cell-output-2')).toHaveTextContent('step=50 | loss=1.420000');
        },
        { timeout: 5000 },
      );
      // Unsaved edits on Cell 1 must still be intact!
      expect(screen.getByLabelText('Code cell 1')).toHaveValue(
        '# ReiShI Auto-Export Bridge\ndef reishi_log_step(step, loss):\n    print(f"step={step} | loss={loss}")\n# unsaved human draft',
      );

      // 4. Click Run Cell on Cell 1
      const runButtons = screen.getAllByRole('button', { name: /Run Cell/i });
      await user.click(runButtons[0]);
      await waitFor(() => {
        expect(screen.getByTestId('cell-output-1')).toHaveTextContent(
          'step=10 | loss=1.9500 | val_bpb=0.8812',
        );
        expect(screen.getByText('42.5 ms')).toBeInTheDocument();
      });

      // 5. Click Stop Runtime -> POST /api/colab/sessions/trainer-1/stop
      await user.click(screen.getByRole('button', { name: /Stop Runtime/i }));
      await waitFor(() => {
        const stopCall = fetchSpy.mock.calls.find(
          ([reqUrl, reqInit]) =>
            reqUrl === '/api/colab/sessions/trainer-1/stop' &&
            (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
        );
        expect(stopCall).toBeDefined();
        expect(JSON.parse(String(stopCall?.[1]?.body ?? '{}'))).toEqual({
          restart_only: false,
          remove_ssh_config: true,
        });
        expect(screen.getByTestId('colab-action-notice')).toHaveTextContent(
          'Session trainer-1 stopped and SSH alias removed.',
        );
      });
      expect(screen.getByRole('button', { name: /Live Follow/i })).toHaveAttribute(
        'aria-pressed',
        'false',
      );
    },
    15000,
  );

  it(
    'supports one-click Google Colab OAuth (OS Keychain) inside AuditInfraView',
    async () => {
      let oauthStarted = false;

      vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
        const url =
          typeof input === 'string'
            ? input
            : input instanceof URL
              ? input.toString()
              : input.url;
        const method = (init?.method ?? 'GET').toUpperCase();

        if (url.startsWith('/api/sealed-audit')) {
          return jsonResponse({ detail: 'Forbidden' }, 403);
        }
        if (url.startsWith('/api/connectors')) {
          return jsonResponse({
            connectors: [],
            local_host: { cpu_count: 8, ram_gb: 32, free_disk_gb: 200 },
          });
        }
        if (url.startsWith('/api/providers')) {
          return jsonResponse({ providers: [], role_routing: {} });
        }
        if (url.startsWith('/api/auth/status')) {
          return jsonResponse({
            credentials: [
              {
                name: 'GITHUB_TOKEN',
                configured: true,
                source: 'gh_cli_oauth',
                detail: 'GitHub CLI OAuth',
              },
            ],
            human_admin_enabled: true,
            tailscale_admin_enabled: false,
            tailscale_admin_logins: [],
            tailscale_login: null,
            tailscale_dns_name: null,
          });
        }
        if (url === '/api/colab/auth/status' && method === 'GET') {
          if (!oauthStarted) {
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/colab',
              cli_version: '0.8.4',
              authenticated: false,
              auth_strategy: 'oauth2',
              email: null,
              scopes: [],
              keychain_backed: false,
              usage_summary: null,
              oauth_flow_state: 'idle',
              oauth_auth_url: null,
              detail: 'Not authenticated.',
            });
          }
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/colab',
            cli_version: '0.8.4',
            authenticated: true,
            auth_strategy: 'oauth2',
            email: 'alice@gmail.com',
            scopes: [],
            keychain_backed: true,
            usage_summary: '48.2 compute units left',
            oauth_flow_state: 'authenticated',
            oauth_auth_url: null,
            detail: 'Authenticated as alice@gmail.com via oauth2.',
          });
        }
        if (url === '/api/colab/auth/oauth/start' && method === 'POST') {
          oauthStarted = true;
          return jsonResponse({
            started: true,
            already_authenticated: false,
            auth_url: 'https://accounts.google.com/o/oauth2/v2/auth?client_id=audit-test',
            email: null,
            state: 'pending_consent',
            detail: 'Authorize in browser.',
          });
        }
        return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
      });

      const user = userEvent.setup();
      render(<AuditInfraView refreshToken={0} />);

      await waitFor(() => {
        expect(screen.getByTestId('audit-colab-oauth-row')).toBeInTheDocument();
        expect(screen.getByText('Google Colab OAuth (OS Keychain)')).toBeInTheDocument();
        expect(screen.getByText('Not connected')).toBeInTheDocument();
      });

      await user.click(screen.getByRole('button', { name: /Connect Colab \(OAuth\)/i }));

      await waitFor(() => {
        expect(screen.getByTestId('audit-colab-oauth-consent')).toBeInTheDocument();
        expect(
          screen.getByRole('link', {
            name: /https:\/\/accounts\.google\.com\/o\/oauth2\/v2\/auth\?client_id=audit-test/i,
          }),
        ).toBeInTheDocument();
      });

      await waitFor(
        () => {
          expect(
            screen.getByText(/✓ Connected: alice@gmail\.com \(OS keychain\)/i),
          ).toBeInTheDocument();
          expect(screen.getByText('48.2 compute units left')).toBeInTheDocument();
        },
        { timeout: 4000 },
      );
    },
    10000,
  );
});
