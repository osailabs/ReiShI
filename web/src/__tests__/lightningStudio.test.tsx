import { render, screen, waitFor, within } from '@testing-library/react';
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

describe('Lightning.ai Studios OAuth, Launcher, Hot Switch-Machine, Live Follow, and AuditInfra Card', () => {
  it(
    'completes one-click OAuth, launches lightning:exp-l4 (L4, Spot) with Live Follow, switches machine L4 -> H100, runs a cell, and stops studio',
    async () => {
      let oauthStarted = false;
      let notebookPollCount = 0;
      let appendAgentCell = false;

      const notebooks: Array<Record<string, unknown>> = [];
      const notebookDetails = new Map<string, Record<string, unknown>>();
      let lightningStudios: Array<Record<string, unknown>> = [];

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

        if (url === '/api/colab/auth/status') {
          return jsonResponse({
            cli_installed: false,
            cli_path: null,
            cli_version: null,
            authenticated: false,
            auth_strategy: 'oauth2',
            email: null,
            scopes: [],
            keychain_backed: false,
            usage_summary: null,
            oauth_flow_state: 'idle',
            oauth_auth_url: null,
            detail: 'Colab CLI not installed.',
          });
        }

        if (url === '/api/colab/sessions') {
          return jsonResponse({
            cli_installed: false,
            authenticated: false,
            usage_summary: null,
            sessions: [],
          });
        }

        if (url === '/api/remote-hosts') {
          return jsonResponse({
            configured_hosts: [],
            sessions: [],
          });
        }

        if (url === '/api/lightning/auth/status' && method === 'GET') {
          if (!oauthStarted) {
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/lightning',
              cli_version: '0.4.2',
              authenticated: false,
              auth_source: 'none',
              username: null,
              email: null,
              user_id: null,
              teamspace: null,
              keychain_backed: false,
              expires_at: null,
              oauth_flow_state: 'idle',
              oauth_auth_url: null,
              detail: 'Not authenticated with Lightning.ai CLI.',
            });
          }
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/lightning',
            cli_version: '0.4.2',
            authenticated: true,
            auth_source: 'keychain',
            username: 'alice',
            email: 'alice@lightning.ai',
            user_id: 'usr-123',
            teamspace: 'osai-labs/frontier',
            keychain_backed: true,
            expires_at: '2026-12-31T00:00:00Z',
            oauth_flow_state: 'authenticated',
            oauth_auth_url: null,
            detail: 'Authenticated as alice@lightning.ai via OS keychain.',
          });
        }

        if (url === '/api/lightning/auth/oauth/start' && method === 'POST') {
          oauthStarted = true;
          return jsonResponse({
            started: true,
            already_authenticated: false,
            auth_url: 'https://lightning.ai/sign-in?cli_token=reishi-123',
            username: null,
            email: null,
            state: 'pending_consent',
            detail: 'Open the Lightning.ai OAuth URL to authorize CLI access.',
          });
        }

        if (url.startsWith('/api/lightning/studios') && method === 'GET') {
          return jsonResponse({
            cli_installed: true,
            authenticated: oauthStarted,
            username: oauthStarted ? 'alice' : null,
            email: oauthStarted ? 'alice@lightning.ai' : null,
            teamspace: oauthStarted ? 'osai-labs/frontier' : null,
            studios: lightningStudios,
          });
        }

        if (url === '/api/lightning/studios' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            studio_name: string;
            machine?: string;
            teamspace?: string | null;
            interruptible?: boolean;
            configure_ssh?: boolean;
          };
          const studioName = body.studio_name;
          const machine = body.machine ?? 'L4';
          const nbId = 'nb-lightning-1';
          const studioItem = {
            studio_name: studioName,
            studio_id: 'st-001',
            teamspace: body.teamspace ?? 'osai-labs/frontier',
            machine,
            interruptible: Boolean(body.interruptible),
            status: 'running',
            public_ip: '34.120.11.42',
            ssh_host_alias: `reishi-lightning-${studioName}`,
            ssh_command: `ssh reishi-lightning-${studioName}`,
            studio_url: `https://lightning.ai/osai-labs/frontier/studios/${studioName}`,
            notebook_id: nbId,
            linked_experiment_id: null,
            linked_run_id: null,
            bootstrap_ok: true,
            raw_status: 'running',
          };
          lightningStudios = [studioItem];

          const nbSummary = {
            notebook_id: nbId,
            title: `Lightning Studio: ${studioName} (${machine})`,
            notebook_kind: 'lightning_studio',
            kernel_target: `lightning:${studioName}`,
            cell_count: 2,
          };
          notebooks.push(nbSummary);
          notebookDetails.set(nbId, {
            ...nbSummary,
            cells: [
              {
                cell_type: 'markdown',
                source: `# ReiShI Lightning Studio: \`${studioName}\``,
                outputs: [],
                execution_count: null,
              },
              {
                cell_type: 'code',
                source:
                  '# ReiShI Lightning Auto-Export Bridge\ndef reishi_log_step(step, loss):\n    print(f"step={step} | loss={loss}")\n',
                execution_count: 1,
                outputs: [
                  {
                    output_type: 'stream',
                    name: 'stdout',
                    text: [
                      'Device: NVIDIA L4 (24.0GB)\n',
                      'REISHI_LIGHTNING_BRIDGE_READY studio=exp-l4\n',
                    ],
                  },
                ],
              },
            ],
          });

          return jsonResponse(studioItem, 201);
        }

        if (url === '/api/lightning/studios/exp-l4/switch-machine' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            machine: string;
            interruptible?: boolean;
          };
          const updated = {
            ...lightningStudios[0],
            machine: body.machine,
            status: 'running',
          };
          lightningStudios = [updated];
          return jsonResponse(updated);
        }

        if (url === '/api/lightning/studios/exp-l4/stop' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            restart_only?: boolean;
            remove_ssh_config?: boolean;
          };
          if (!body.restart_only) {
            lightningStudios = [];
          }
          return jsonResponse({
            studio_name: 'exp-l4',
            action: body.restart_only ? 'restart_kernel' : 'stop',
            ok: true,
            detail: body.restart_only
              ? 'Kernel restarted for exp-l4.'
              : 'Studio exp-l4 stopped and SSH alias removed.',
          });
        }

        if (url === '/api/notebooks/nb-lightning-1/execute' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as {
            cell_index: number;
            source: string;
          };
          return jsonResponse({
            notebook_id: 'nb-lightning-1',
            cell_index: body.cell_index,
            stdout: 'step=25 | loss=1.6120 | val_bpb=0.8124\n',
            stderr: '',
            returncode: 0,
            elapsed_ms: 31.4,
            outputs: [
              {
                output_type: 'stream',
                name: 'stdout',
                text: 'step=25 | loss=1.6120 | val_bpb=0.8124\n',
              },
            ],
          });
        }

        if (url === '/api/notebooks/nb-lightning-1' && method === 'GET') {
          notebookPollCount += 1;
          const base = notebookDetails.get('nb-lightning-1')!;
          const baseCells = base.cells as Array<Record<string, unknown>>;
          if (appendAgentCell) {
            return jsonResponse({
              ...base,
              cell_count: 3,
              cells: [
                ...baseCells,
                {
                  cell_type: 'code',
                  source: 'reishi_log_step(100, 1.28)',
                  execution_count: 2,
                  outputs: [
                    {
                      output_type: 'stream',
                      name: 'stdout',
                      text: ['step=100 | loss=1.280000\n'],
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

      // 1. Open Launch Lightning Studio panel
      await waitFor(() => {
        expect(screen.getByRole('button', { name: /Launch Lightning Studio/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole('button', { name: /Launch Lightning Studio/i }));

      const launchPanel = screen.getByTestId('launch-lightning-panel');
      expect(launchPanel).toBeInTheDocument();
      expect(within(launchPanel).getByTestId('launch-lightning-auth-banner')).toBeInTheDocument();

      // 2. Complete one-click Lightning.ai OAuth inline
      await user.click(
        within(launchPanel).getByRole('button', { name: /Connect Lightning\.ai \(OAuth\)/i }),
      );

      await waitFor(() => {
        const consentLink = within(launchPanel).getByRole('link', {
          name: /https:\/\/lightning\.ai\/sign-in\?cli_token=reishi-123/i,
        });
        expect(consentLink).toHaveAttribute(
          'href',
          'https://lightning.ai/sign-in?cli_token=reishi-123',
        );
      });

      await waitFor(
        () => {
          expect(
            within(launchPanel).getByText(/✓ Connected: alice@lightning\.ai \(OS keychain\)/i),
          ).toBeInTheDocument();
        },
        { timeout: 4000 },
      );
      expect(
        within(launchPanel).queryByTestId('launch-lightning-auth-banner'),
      ).not.toBeInTheDocument();

      // 3. Configure and launch lightning:exp-l4 (L4, Spot)
      const studioInput = within(launchPanel).getByLabelText('Studio Name');
      expect(studioInput).toHaveValue('reishi-lightning-1');
      await user.clear(studioInput);
      await user.type(studioInput, 'exp-l4');

      const machineSelect = within(launchPanel).getByLabelText('Machine');
      await user.selectOptions(machineSelect, 'L4');

      const teamspaceInput = within(launchPanel).getByLabelText(/Teamspace/i);
      expect(teamspaceInput).toHaveAttribute('placeholder', 'default teamspace or owner/name');
      await user.type(teamspaceInput, 'osai-labs/frontier');

      const spotCheckbox = within(launchPanel).getByLabelText(/Interruptible \(Spot\)/i);
      expect(spotCheckbox).not.toBeChecked();
      await user.click(spotCheckbox);
      expect(spotCheckbox).toBeChecked();

      const autoSshCheckbox = within(launchPanel).getByLabelText(/Auto-configure SSH/i);
      expect(autoSshCheckbox).toBeChecked();

      await user.click(
        within(launchPanel).getByRole('button', {
          name: /Start Studio & Auto-Attach Notebook/i,
        }),
      );

      // Verify POST /api/lightning/studios payload
      await waitFor(() => {
        const startCall = fetchSpy.mock.calls.find(
          ([reqUrl, reqInit]) =>
            reqUrl === '/api/lightning/studios' &&
            (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
        );
        expect(startCall).toBeDefined();
        expect(JSON.parse(String(startCall?.[1]?.body ?? '{}'))).toEqual({
          studio_name: 'exp-l4',
          machine: 'L4',
          teamspace: 'osai-labs/frontier',
          interruptible: true,
          configure_ssh: true,
          bootstrap_export_cell: true,
          create_notebook: true,
        });
      });

      // 4. Verify sidebar Lightning badge, Active Lightning Strip, and Live Follow auto-enabled
      const strip = await screen.findByTestId('active-lightning-strip');
      expect(within(strip).getByText('lightning:exp-l4')).toBeInTheDocument();
      expect(within(strip).getByTestId('lightning-machine-badge')).toHaveTextContent('L4');
      expect(within(strip).getByText('Spot')).toBeInTheDocument();
      expect(within(strip).getByText('running')).toBeInTheDocument();
      expect(within(strip).getByTestId('lightning-ssh-command')).toHaveTextContent(
        'ssh reishi-lightning-exp-l4',
      );
      expect(within(strip).getByRole('link', { name: /Open Studio/i })).toHaveAttribute(
        'href',
        'https://lightning.ai/osai-labs/frontier/studios/exp-l4',
      );
      expect(within(strip).getByRole('button', { name: /Live Follow/i })).toHaveAttribute(
        'aria-pressed',
        'true',
      );

      // Sidebar Lightning pill + persisted bootstrap cell output
      expect(screen.getByText('Lightning')).toBeInTheDocument();
      expect(screen.getByTestId('cell-output-1')).toHaveTextContent(
        'REISHI_LIGHTNING_BRIDGE_READY studio=exp-l4',
      );

      // Verify Live Follow appends agent cell while preserving dirty human typing
      const codeCell1 = screen.getByLabelText('Code cell 1');
      await user.type(codeCell1, '# local human note');
      appendAgentCell = true;

      await waitFor(
        () => {
          expect(notebookPollCount).toBeGreaterThanOrEqual(2);
          expect(screen.getByLabelText('Code cell 2')).toHaveValue('reishi_log_step(100, 1.28)');
          expect(screen.getByTestId('cell-output-2')).toHaveTextContent('step=100 | loss=1.280000');
        },
        { timeout: 5000 },
      );
      expect(screen.getByLabelText('Code cell 1')).toHaveValue(
        '# ReiShI Lightning Auto-Export Bridge\ndef reishi_log_step(step, loss):\n    print(f"step={step} | loss={loss}")\n# local human note',
      );

      // 5. Hot Switch Machine: L4 -> H100
      const switchSelect = within(strip).getByLabelText('Switch Machine');
      expect(switchSelect).toHaveValue('L4');
      await user.selectOptions(switchSelect, 'H100');
      await user.click(within(strip).getByRole('button', { name: /^Switch$/i }));

      await waitFor(() => {
        const switchCall = fetchSpy.mock.calls.find(
          ([reqUrl, reqInit]) =>
            reqUrl === '/api/lightning/studios/exp-l4/switch-machine' &&
            (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
        );
        expect(switchCall).toBeDefined();
        expect(JSON.parse(String(switchCall?.[1]?.body ?? '{}'))).toEqual({
          machine: 'H100',
        });
        expect(within(strip).getByTestId('lightning-machine-badge')).toHaveTextContent('H100');
        expect(within(strip).getByTestId('lightning-action-notice')).toHaveTextContent(
          'Switched exp-l4 to H100 (Spot).',
        );
      });

      // 6. Run a cell
      const runButtons = screen.getAllByRole('button', { name: /Run Cell/i });
      await user.click(runButtons[0]);
      await waitFor(() => {
        expect(screen.getByTestId('cell-output-1')).toHaveTextContent(
          'step=25 | loss=1.6120 | val_bpb=0.8124',
        );
        expect(screen.getByText('31.4 ms')).toBeInTheDocument();
      });

      // 7. Stop Studio -> POST /api/lightning/studios/exp-l4/stop
      await user.click(within(strip).getByRole('button', { name: /Stop Studio/i }));
      await waitFor(() => {
        const stopCall = fetchSpy.mock.calls.find(
          ([reqUrl, reqInit]) =>
            reqUrl === '/api/lightning/studios/exp-l4/stop' &&
            (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
        );
        expect(stopCall).toBeDefined();
        expect(JSON.parse(String(stopCall?.[1]?.body ?? '{}'))).toEqual({
          restart_only: false,
          remove_ssh_config: true,
        });
        expect(within(strip).getByTestId('lightning-action-notice')).toHaveTextContent(
          'Studio exp-l4 stopped and SSH alias removed.',
        );
      });
      expect(within(strip).getByRole('button', { name: /Live Follow/i })).toHaveAttribute(
        'aria-pressed',
        'false',
      );
    },
    15000,
  );

  it(
    'renders the Lightning.ai OAuth (OS Keychain) card in AuditInfraView and completes one-click OAuth',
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
            credentials: [],
            human_admin_enabled: true,
            tailscale_admin_enabled: false,
            tailscale_admin_logins: [],
            tailscale_login: null,
            tailscale_dns_name: null,
          });
        }
        if (url === '/api/colab/auth/status') {
          return jsonResponse({
            cli_installed: false,
            cli_path: null,
            cli_version: null,
            authenticated: false,
            auth_strategy: 'oauth2',
            email: null,
            scopes: [],
            keychain_backed: false,
            usage_summary: null,
            oauth_flow_state: 'idle',
            oauth_auth_url: null,
            detail: 'Colab CLI not installed.',
          });
        }
        if (url === '/api/remote-hosts') {
          return jsonResponse({ configured_hosts: [], sessions: [] });
        }
        if (url === '/api/lightning/auth/status' && method === 'GET') {
          if (!oauthStarted) {
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/lightning',
              cli_version: '0.4.2',
              authenticated: false,
              auth_source: 'none',
              username: null,
              email: null,
              user_id: null,
              teamspace: null,
              keychain_backed: false,
              expires_at: null,
              oauth_flow_state: 'idle',
              oauth_auth_url: null,
              detail: 'Not authenticated with Lightning.ai CLI.',
            });
          }
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/lightning',
            cli_version: '0.4.2',
            authenticated: true,
            auth_source: 'keychain',
            username: 'alice',
            email: 'alice@lightning.ai',
            user_id: 'usr-123',
            teamspace: 'osai-labs/frontier',
            keychain_backed: true,
            expires_at: '2026-12-31T00:00:00Z',
            oauth_flow_state: 'authenticated',
            oauth_auth_url: null,
            detail: 'Authenticated as alice@lightning.ai via OS keychain.',
          });
        }
        if (url === '/api/lightning/auth/oauth/start' && method === 'POST') {
          oauthStarted = true;
          return jsonResponse({
            started: true,
            already_authenticated: false,
            auth_url: 'https://lightning.ai/sign-in?cli_token=audit-oauth',
            username: null,
            email: null,
            state: 'pending_consent',
            detail: 'Authorize Lightning.ai in your browser.',
          });
        }

        return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
      });

      const user = userEvent.setup();
      render(<AuditInfraView refreshToken={0} />);

      const card = await screen.findByTestId('lightning-oauth-card');
      expect(within(card).getByText('Lightning.ai OAuth (OS Keychain)')).toBeInTheDocument();
      expect(within(card).getByText('Not connected')).toBeInTheDocument();

      await user.click(
        within(card).getByRole('button', { name: /Connect Lightning\.ai \(OAuth\)/i }),
      );

      await waitFor(() => {
        expect(within(card).getByTestId('audit-lightning-oauth-consent')).toBeInTheDocument();
        expect(
          within(card).getByRole('link', {
            name: /https:\/\/lightning\.ai\/sign-in\?cli_token=audit-oauth/i,
          }),
        ).toBeInTheDocument();
      });

      await waitFor(
        () => {
          expect(
            within(card).getByText(/✓ Connected: alice@lightning\.ai \(OS keychain\)/i),
          ).toBeInTheDocument();
          expect(within(card).getByText('teamspace: osai-labs/frontier')).toBeInTheDocument();
          expect(
            within(card).getByRole('button', { name: /Reconnect Lightning\.ai \(OAuth\)/i }),
          ).toBeInTheDocument();
        },
        { timeout: 4000 },
      );
    },
    10000,
  );

  it('shows CLI missing badge and install command in AuditInfraView when lightning CLI is not installed', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;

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
          credentials: [],
          human_admin_enabled: true,
          tailscale_admin_enabled: false,
          tailscale_admin_logins: [],
          tailscale_login: null,
          tailscale_dns_name: null,
        });
      }
      if (url === '/api/lightning/auth/status') {
        return jsonResponse({
          cli_installed: false,
          cli_path: null,
          cli_version: null,
          authenticated: false,
          auth_source: 'none',
          username: null,
          email: null,
          user_id: null,
          teamspace: null,
          keychain_backed: false,
          expires_at: null,
          oauth_flow_state: 'idle',
          oauth_auth_url: null,
          detail: 'Lightning CLI binary not found on PATH.',
        });
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });

    render(<AuditInfraView refreshToken={0} />);

    const card = await screen.findByTestId('lightning-oauth-card');
    expect(within(card).getByText('CLI missing')).toBeInTheDocument();
    expect(within(card).getByTestId('audit-lightning-install-hint')).toHaveTextContent(
      'curl -LsSf https://lightning.ai/cli/install.sh | sh',
    );
    expect(
      within(card).getByRole('button', { name: /Connect Lightning\.ai \(OAuth\)/i }),
    ).toBeDisabled();
  });

  it(
    'accepts a pasted Lightning.ai OAuth return code in AuditInfraView and supports New Link restart',
    async () => {
      let authenticated = false;
      let startCalls = 0;

      const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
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
            credentials: [],
            human_admin_enabled: true,
            tailscale_admin_enabled: false,
            tailscale_admin_logins: [],
            tailscale_login: null,
            tailscale_dns_name: null,
          });
        }
        if (url === '/api/colab/auth/status') {
          return jsonResponse({
            cli_installed: false,
            cli_path: null,
            cli_version: null,
            authenticated: false,
            auth_strategy: 'oauth2',
            email: null,
            scopes: [],
            keychain_backed: false,
            usage_summary: null,
            oauth_flow_state: 'idle',
            oauth_auth_url: null,
            detail: 'Colab CLI not installed.',
          });
        }
        if (url === '/api/remote-hosts') {
          return jsonResponse({ configured_hosts: [], sessions: [] });
        }
        if (url === '/api/lightning/auth/status' && method === 'GET') {
          if (authenticated) {
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/lightning',
              cli_version: 'lightning 2026.12.23',
              authenticated: true,
              auth_source: 'keychain',
              username: 'alice',
              email: 'alice@lightning.ai',
              user_id: 'usr-123',
              teamspace: 'osai-labs/frontier',
              keychain_backed: true,
              expires_at: null,
              oauth_flow_state: 'authenticated',
              oauth_auth_url: null,
              needs_return_code: false,
              detail: 'Authenticated as alice@lightning.ai (keychain).',
            });
          }
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/lightning',
            cli_version: 'lightning 2026.12.23',
            authenticated: false,
            auth_source: 'none',
            username: null,
            email: null,
            user_id: null,
            teamspace: null,
            keychain_backed: false,
            expires_at: null,
            oauth_flow_state: startCalls > 0 ? 'pending_consent' : 'idle',
            oauth_auth_url:
              startCalls > 0
                ? `https://platform.lightning.ai/oidc/authorize?n=${startCalls}`
                : null,
            needs_return_code: startCalls > 0,
            detail:
              startCalls > 0
                ? 'Paste the return code below.'
                : 'Not authenticated with Lightning.ai CLI.',
          });
        }
        if (url.startsWith('/api/lightning/auth/oauth/start') && method === 'POST') {
          startCalls += 1;
          return jsonResponse({
            started: true,
            already_authenticated: false,
            auth_url: `https://platform.lightning.ai/oidc/authorize?n=${startCalls}`,
            username: null,
            email: null,
            state: 'pending_consent',
            needs_return_code: true,
            detail: 'Open link and paste return code.',
          });
        }
        if (url === '/api/lightning/auth/oauth/complete' && method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}')) as { code?: string };
          if (body.code === 'ret-key-xyz') {
            authenticated = true;
            return jsonResponse({
              cli_installed: true,
              cli_path: '/usr/local/bin/lightning',
              cli_version: 'lightning 2026.12.23',
              authenticated: true,
              auth_source: 'keychain',
              username: 'alice',
              email: 'alice@lightning.ai',
              user_id: 'usr-123',
              teamspace: 'osai-labs/frontier',
              keychain_backed: true,
              expires_at: null,
              oauth_flow_state: 'authenticated',
              oauth_auth_url: null,
              needs_return_code: false,
              detail: 'Authenticated as alice@lightning.ai (keychain).',
            });
          }
          return jsonResponse({
            cli_installed: true,
            cli_path: '/usr/local/bin/lightning',
            cli_version: 'lightning 2026.12.23',
            authenticated: false,
            auth_source: 'none',
            username: null,
            email: null,
            user_id: null,
            teamspace: null,
            keychain_backed: false,
            expires_at: null,
            oauth_flow_state: 'pending_consent',
            oauth_auth_url: `https://platform.lightning.ai/oidc/authorize?n=${startCalls}`,
            needs_return_code: true,
            detail: 'That code was not accepted. Try again.',
          });
        }

        return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
      });

      const user = userEvent.setup();
      render(<AuditInfraView refreshToken={0} />);

      const card = await screen.findByTestId('lightning-oauth-card');
      expect(within(card).getByText('v2026.12.23')).toBeInTheDocument();

      await user.click(
        within(card).getByRole('button', { name: /Connect Lightning\.ai \(OAuth\)/i }),
      );

      const codeInput = await within(card).findByTestId('lightning-oauth-code-input');
      const submitBtn = within(card).getByTestId('lightning-oauth-code-submit');
      expect(submitBtn).toBeDisabled();

      // Restart link passes force_restart=true
      await user.click(within(card).getByRole('button', { name: /New Link/i }));
      await waitFor(() => {
        expect(
          fetchSpy.mock.calls.some(([reqUrl]) =>
            String(reqUrl).includes('/api/lightning/auth/oauth/start?force_restart=true'),
          ),
        ).toBe(true);
      });

      // Paste return code and submit
      await user.type(codeInput, 'ret-key-xyz');
      expect(submitBtn).toBeEnabled();
      await user.click(submitBtn);

      await waitFor(() => {
        const completeCall = fetchSpy.mock.calls.find(
          ([reqUrl, reqInit]) =>
            reqUrl === '/api/lightning/auth/oauth/complete' &&
            (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
        );
        expect(completeCall).toBeDefined();
        expect(JSON.parse(String(completeCall?.[1]?.body ?? '{}'))).toEqual({
          code: 'ret-key-xyz',
        });
        expect(
          within(card).getByText(/✓ Connected: alice@lightning\.ai \(OS keychain\)/i),
        ).toBeInTheDocument();
      });
      expect(within(card).queryByTestId('audit-lightning-oauth-consent')).not.toBeInTheDocument();
    },
    10000,
  );
});
