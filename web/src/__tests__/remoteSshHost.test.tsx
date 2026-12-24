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

const DEVBOX_HOST_CONFIG = {
  host_id: 'devbox',
  label: 'Tenstorrent Devbox',
  ssh_target: 'devbox@devbox',
  port: 22,
  hardware_sku: '1xTT-Blackhole-p150a',
  accelerator_family: 'tenstorrent',
  connector_kind: 'ssh_tenstorrent',
  default_runtime_mode: 'docker',
  docker_image: 'ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest',
  gpu_count: 1,
  work_dir: '/home/devbox/reishi-work',
  allowed_tiers: ['T0_smoke', 'T1_proxy'],
};

const GPU_BOX_HOST_CONFIG = {
  host_id: 'gpu-box',
  label: 'Tailscale H100 Node',
  ssh_target: 'ubuntu@gpu-box.ts.net',
  port: 2222,
  hardware_sku: '2xH100',
  accelerator_family: 'nvidia',
  connector_kind: 'ssh_gpu',
  default_runtime_mode: 'host',
  docker_image: null,
  gpu_count: 2,
  work_dir: '/workspace',
  allowed_tiers: ['T1_proxy', 'T2_sweep'],
};

describe('Tailscale SSH / Tenstorrent Remote Notebook & Accelerator Hosts', () => {
  it('launches a docker session on devbox, auto-attaches live ssh:devbox notebook with Live Follow, and triggers Restart & Stop cleanly', async () => {
    const notebooks: Array<Record<string, unknown>> = [];
    const notebookDetails = new Map<string, Record<string, unknown>>();
    let remoteSessions: Array<Record<string, unknown>> = [];

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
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

      if (url === '/api/remote-hosts' && method === 'GET') {
        return jsonResponse({
          configured_hosts: [DEVBOX_HOST_CONFIG],
          sessions: remoteSessions,
        });
      }

      if (url === '/api/remote-hosts/sessions' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          host_id: string;
          session_name: string;
          runtime_mode?: string;
        };
        const sessionName = body.session_name;
        const nbId = 'nb-ssh-tt-1';
        const createdSession = {
          host_id: body.host_id,
          session_name: sessionName,
          ssh_target: DEVBOX_HOST_CONFIG.ssh_target,
          ssh_command: 'ssh devbox@devbox',
          kernel_target: `ssh:${body.host_id}:${sessionName}`,
          runtime_mode: body.runtime_mode === 'host' ? 'host' : 'docker',
          docker_container: `reishi-${sessionName}`,
          docker_image: DEVBOX_HOST_CONFIG.docker_image,
          hardware_sku: DEVBOX_HOST_CONFIG.hardware_sku,
          accelerator_family: DEVBOX_HOST_CONFIG.accelerator_family,
          status: 'running',
          work_dir: DEVBOX_HOST_CONFIG.work_dir,
          notebook_id: nbId,
          linked_experiment_id: null,
          linked_run_id: null,
          bootstrap_ok: true,
          pid: 42110,
          created_at: '2026-12-24T16:15:00Z',
        };
        remoteSessions = [createdSession];

        const nbSummary = {
          notebook_id: nbId,
          title: `SSH Session: ${body.host_id}:${sessionName} (1xTT-Blackhole-p150a)`,
          notebook_kind: 'remote_ssh',
          kernel_target: `ssh:${body.host_id}:${sessionName}`,
          cell_count: 1,
        };
        notebooks.push(nbSummary);
        notebookDetails.set(nbId, {
          ...nbSummary,
          cells: [
            {
              cell_type: 'code',
              source: 'import ttnn\nprint("Blackhole p150a ready")\n',
              execution_count: 1,
              outputs: [
                {
                  output_type: 'stream',
                  name: 'stdout',
                  text: ['Blackhole p150a ready\nREISHI_SSH_BRIDGE_READY host=devbox\n'],
                },
              ],
            },
          ],
        });

        return jsonResponse(createdSession, 201);
      }

      if (url === '/api/remote-hosts/devbox/sessions/tt-research-1/stop' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as { restart_only?: boolean };
        if (!body.restart_only) {
          remoteSessions = [];
        }
        return jsonResponse({
          host_id: 'devbox',
          session_name: 'tt-research-1',
          action: body.restart_only ? 'restart_kernel' : 'stop',
          ok: true,
          detail: body.restart_only
            ? 'Kernel restarted on devbox:tt-research-1.'
            : 'Remote SSH runtime devbox:tt-research-1 stopped.',
        });
      }

      if (url === '/api/notebooks/nb-ssh-tt-1' && method === 'GET') {
        return jsonResponse(notebookDetails.get('nb-ssh-tt-1'));
      }

      if (url === '/api/notebooks' && method === 'GET') {
        return jsonResponse({ items: notebooks });
      }

      return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<NotebooksView refreshToken={0} />);

    // Open Launch Tailscale SSH panel
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Launch Tailscale SSH/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: /Launch Tailscale SSH/i }));

    const launchPanel = screen.getByTestId('launch-ssh-panel');
    expect(launchPanel).toBeInTheDocument();

    // Verify configured devbox host option & default session name
    const hostSelect = within(launchPanel).getByLabelText('Remote Host') as HTMLSelectElement;
    expect(hostSelect.value).toBe('devbox');
    expect(
      within(hostSelect).getByRole('option', {
        name: 'devbox — 1xTT-Blackhole-p150a (devbox@devbox)',
      }),
    ).toBeInTheDocument();

    const sessionInput = within(launchPanel).getByLabelText('Session Name');
    expect(sessionInput).toHaveValue('tt-research-1');

    // Select Docker runtime mode and launch
    const runtimeSelect = within(launchPanel).getByLabelText('Runtime Mode');
    await user.selectOptions(runtimeSelect, 'docker');

    await user.click(
      within(launchPanel).getByRole('button', {
        name: /Start SSH Runtime & Auto-Attach Notebook/i,
      }),
    );

    // Assert POST /api/remote-hosts/sessions payload
    await waitFor(() => {
      const startCall = fetchSpy.mock.calls.find(
        ([reqUrl, reqInit]) =>
          reqUrl === '/api/remote-hosts/sessions' &&
          (reqInit?.method ?? 'GET').toUpperCase() === 'POST',
      );
      expect(startCall).toBeDefined();
      expect(JSON.parse(String(startCall?.[1]?.body ?? '{}'))).toEqual({
        host_id: 'devbox',
        session_name: 'tt-research-1',
        runtime_mode: 'docker',
        bootstrap_export_cell: true,
        create_notebook: true,
      });
    });

    // Verify Active Tailscale SSH Session Strip and Live Follow auto-enabled
    const strip = await screen.findByTestId('active-ssh-strip');
    expect(within(strip).getByText('devbox : tt-research-1')).toBeInTheDocument();
    expect(within(strip).getByText('1xTT-Blackhole-p150a')).toBeInTheDocument();
    expect(within(strip).getByText('Docker: tt-metalium')).toBeInTheDocument();
    expect(within(strip).getByText('running')).toBeInTheDocument();
    expect(within(strip).getByTestId('ssh-host-command')).toHaveTextContent('ssh devbox@devbox');
    expect(within(strip).getByRole('button', { name: /Live Follow/i })).toHaveAttribute(
      'aria-pressed',
      'true',
    );

    // Verify sidebar SSH badge + persisted bootstrap cell output
    expect(screen.getByText('SSH')).toBeInTheDocument();
    expect(screen.getByTestId('cell-output-0')).toHaveTextContent(
      'REISHI_SSH_BRIDGE_READY host=devbox',
    );

    // Restart Kernel -> POST /api/remote-hosts/devbox/sessions/tt-research-1/stop { restart_only: true }
    await user.click(within(strip).getByRole('button', { name: /Restart Kernel/i }));
    await waitFor(() => {
      const restartCall = fetchSpy.mock.calls.find(
        ([reqUrl, reqInit]) =>
          reqUrl === '/api/remote-hosts/devbox/sessions/tt-research-1/stop' &&
          (reqInit?.method ?? 'GET').toUpperCase() === 'POST' &&
          JSON.parse(String(reqInit?.body ?? '{}')).restart_only === true,
      );
      expect(restartCall).toBeDefined();
      expect(screen.getByTestId('ssh-action-notice')).toHaveTextContent(
        'Kernel restarted on devbox:tt-research-1.',
      );
    });

    // Stop Runtime -> POST /api/remote-hosts/devbox/sessions/tt-research-1/stop { restart_only: false }
    await user.click(within(strip).getByRole('button', { name: /Stop Runtime/i }));
    await waitFor(() => {
      const stopCall = fetchSpy.mock.calls.find(
        ([reqUrl, reqInit]) =>
          reqUrl === '/api/remote-hosts/devbox/sessions/tt-research-1/stop' &&
          (reqInit?.method ?? 'GET').toUpperCase() === 'POST' &&
          JSON.parse(String(reqInit?.body ?? '{}')).restart_only === false,
      );
      expect(stopCall).toBeDefined();
      expect(screen.getByTestId('ssh-action-notice')).toHaveTextContent(
        'Remote SSH runtime devbox:tt-research-1 stopped.',
      );
    });

    expect(within(strip).getByRole('button', { name: /Live Follow/i })).toHaveAttribute(
      'aria-pressed',
      'false',
    );
  });

  it('shows a clear config/reishi.toml hint in Launch Tailscale SSH panel when no hosts are configured', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url =
        typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;

      if (url === '/api/notebooks/gateway-status') {
        return jsonResponse({
          enabled: false,
          gateway_url: '',
          reachable: false,
          detail: 'disabled',
        });
      }
      if (url === '/api/notebooks') {
        return jsonResponse({ items: [] });
      }
      if (url === '/api/remote-hosts') {
        return jsonResponse({ configured_hosts: [], sessions: [] });
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });

    const user = userEvent.setup();
    render(<NotebooksView refreshToken={0} />);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Launch Tailscale SSH/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: /Launch Tailscale SSH/i }));

    const hint = screen.getByTestId('launch-ssh-empty-hint');
    expect(hint).toHaveTextContent('[connectors.ssh_hosts.<id>]');
    expect(hint).toHaveTextContent('config/reishi.toml');
  });

  it('renders Tailscale SSH hosts in AuditInfraView, probes devbox, and displays live Tenstorrent p150a & NVIDIA telemetry', async () => {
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
          local_host: { cpu_count: 12, ram_gb: 64, free_disk_gb: 400 },
        });
      }
      if (url.startsWith('/api/providers')) {
        return jsonResponse({ providers: [], role_routing: {} });
      }
      if (url.startsWith('/api/auth/status')) {
        return jsonResponse({
          credentials: [],
          human_admin_enabled: true,
          tailscale_admin_enabled: true,
          tailscale_admin_logins: ['alice@example.com'],
          tailscale_login: 'alice@example.com',
          tailscale_dns_name: 'devbox.tailnet.ts.net',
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
          detail: 'Not installed.',
        });
      }
      if (url === '/api/remote-hosts' && method === 'GET') {
        return jsonResponse({
          configured_hosts: [DEVBOX_HOST_CONFIG, GPU_BOX_HOST_CONFIG],
          sessions: [
            {
              host_id: 'devbox',
              session_name: 'tt-research-1',
              ssh_target: 'devbox@devbox',
              ssh_command: 'ssh devbox@devbox',
              kernel_target: 'ssh:devbox:tt-research-1',
              runtime_mode: 'docker',
              docker_container: 'reishi-tt-research-1',
              docker_image: DEVBOX_HOST_CONFIG.docker_image,
              hardware_sku: '1xTT-Blackhole-p150a',
              accelerator_family: 'tenstorrent',
              status: 'running',
              work_dir: '/home/devbox/reishi-work',
              notebook_id: 'nb-ssh-tt-1',
              linked_experiment_id: null,
              linked_run_id: null,
              bootstrap_ok: true,
              pid: 12345,
              created_at: '2026-12-24T16:00:00Z',
            },
          ],
        });
      }
      if (url === '/api/remote-hosts/devbox/probe' && method === 'POST') {
        return jsonResponse({
          host_id: 'devbox',
          label: 'Tenstorrent Devbox',
          ssh_target: 'devbox@devbox',
          port: 22,
          reachable: true,
          hostname: 'devbox',
          tailscale_ip: '100.84.216.73',
          os_pretty: 'Ubuntu 22.04.5 LTS',
          kernel: '6.8.0-49-generic',
          cpu_model: 'Intel Core Ultra 9 285K',
          cpu_cores: 22,
          ram_total_gb: 91.5,
          ram_available_gb: 85.1,
          disk_total_gb: 1800,
          disk_free_gb: 1620,
          hardware_sku: '1xTT-Blackhole-p150a',
          accelerator_family: 'tenstorrent',
          connector_kind: 'ssh_tenstorrent',
          default_runtime_mode: 'docker',
          docker_image: DEVBOX_HOST_CONFIG.docker_image,
          docker_available: true,
          docker_image_present: true,
          tenstorrent_devices: ['/dev/tenstorrent/0'],
          tenstorrent_driver: '2.13.0',
          tenstorrent_telemetry: [
            {
              device_index: 0,
              board_id: '0x100043',
              aiclk_mhz: 800,
              tdp_watts: 23,
              tdc_amps: 18,
              asic_temp_c: 48.4,
              fan_rpm: 1548,
              ddr_status: 'trained',
              enabled_tensix_cols: 14,
            },
          ],
          nvidia_gpus: [],
          active_sessions: ['tt-research-1'],
          latency_ms: 12.4,
          detail: 'Probed devbox via Tailscale SSH.',
        });
      }
      if (url === '/api/remote-hosts/gpu-box/probe' && method === 'POST') {
        return jsonResponse({
          host_id: 'gpu-box',
          label: 'Tailscale H100 Node',
          ssh_target: 'ubuntu@gpu-box.ts.net',
          port: 2222,
          reachable: true,
          hostname: 'gpu-box',
          tailscale_ip: '100.90.12.5',
          os_pretty: 'Ubuntu 24.04 LTS',
          kernel: '6.8.0-generic',
          cpu_model: 'AMD EPYC 9354',
          cpu_cores: 64,
          ram_total_gb: 512.0,
          ram_available_gb: 480.2,
          disk_total_gb: 3800,
          disk_free_gb: 3100,
          hardware_sku: '2xH100',
          accelerator_family: 'nvidia',
          connector_kind: 'ssh_gpu',
          default_runtime_mode: 'host',
          docker_image: null,
          docker_available: false,
          docker_image_present: false,
          tenstorrent_devices: [],
          tenstorrent_driver: null,
          tenstorrent_telemetry: [],
          nvidia_gpus: ['NVIDIA H100 80GB HBM3'],
          active_sessions: [],
          latency_ms: 19.1,
          detail: 'Probed gpu-box via Tailscale SSH.',
        });
      }

      return jsonResponse({ detail: `Unexpected route: ${method} ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<AuditInfraView refreshToken={0} />);

    // Panel renders configured hosts
    const panel = await screen.findByTestId('remote-ssh-hosts-panel');
    expect(within(panel).getByText('Tailscale SSH & Accelerator Hosts')).toBeInTheDocument();

    const devboxCard = await screen.findByTestId('remote-host-card-devbox');
    expect(within(devboxCard).getByText('devbox')).toBeInTheDocument();
    expect(within(devboxCard).getByText('Tenstorrent Devbox')).toBeInTheDocument();
    expect(within(devboxCard).getByText('1xTT-Blackhole-p150a')).toBeInTheDocument();
    expect(within(devboxCard).getByText('devbox@devbox')).toBeInTheDocument();
    expect(within(devboxCard).getByText('1 active session')).toBeInTheDocument();

    // Probe devbox -> POST /api/remote-hosts/devbox/probe
    await user.click(within(devboxCard).getByRole('button', { name: /Probe Host/i }));

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        '/api/remote-hosts/devbox/probe',
        expect.objectContaining({ method: 'POST' }),
      );
    });

    const devboxProbe = await screen.findByTestId('remote-host-probe-devbox');
    expect(within(devboxProbe).getByText('100.84.216.73')).toBeInTheDocument();
    expect(within(devboxProbe).getByText(/devbox · Ubuntu 22\.04\.5 LTS/i)).toBeInTheDocument();
    expect(within(devboxProbe).getByText('22 cores · 85.1 / 91.5 GB free')).toBeInTheDocument();
    expect(within(devboxProbe).getByText('1620 / 1800 GB free')).toBeInTheDocument();
    expect(
      within(devboxProbe).getByText('TT-KMD 2.13.0 · 800 MHz · 48.4°C · 23W · 1548 RPM'),
    ).toBeInTheDocument();
    expect(within(devboxProbe).getByText('tt-metalium Docker Ready')).toBeInTheDocument();

    // Probe NVIDIA host -> renders NVIDIA GPU badge cleanly
    const gpuCard = screen.getByTestId('remote-host-card-gpu-box');
    await user.click(within(gpuCard).getByRole('button', { name: /Probe Host/i }));

    const gpuProbe = await screen.findByTestId('remote-host-probe-gpu-box');
    expect(within(gpuProbe).getByText('100.90.12.5')).toBeInTheDocument();
    expect(within(gpuProbe).getByText('NVIDIA H100 80GB HBM3')).toBeInTheDocument();
  });
});
