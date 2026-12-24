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

describe('Interactive drill-downs (Frontier inspector, Multi-Run Compare, Spike Forensics)', () => {
  it('supports Frontier run explorer + Frontier-only filter toggle', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;

      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'local',
          lab_name: 'Drill Lab',
          autonomous_mode: true,
          human_admin_enabled: false,
          table_row_counts: {},
          experiment_count: 2,
          run_count: 2,
          incident_count: 0,
          notebook_count: 0,
          as_of: '2026-12-23T12:00:00Z',
        });
      }

      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: 'uncheatable_v1',
          x_axis: 'direct_flops',
          bootstrap_mode: false,
          active_anchor: null,
          internal_series: [
            {
              run_id: 'run_pareto',
              experiment_short_code: 'EXP-0101',
              experiment_title: 'Muon Pareto Run',
              axis: 'optimizer_schedule',
              tier: 'T2_sweep',
              status: 'completed',
              schedule_phase: 'decayed',
              hardware_sku: '8xB200',
              is_pareto_frontier: true,
              m_flop: 1.55,
              m_wallclock: 1.41,
              points: [
                {
                  step: 100,
                  x: 1e18,
                  bpb: 0.85,
                  direct_flops: 1e18,
                  all_in_flops: 1.1e18,
                  wallclock_gpu_hours: 1.0,
                  tokens_seen: 1e9,
                  ts: '2026-12-23T08:00:00Z',
                },
              ],
            },
            {
              run_id: 'run_nonpareto',
              experiment_short_code: 'EXP-0102',
              experiment_title: 'Kernel Ablation',
              axis: 'kernels',
              tier: 'T1_proxy',
              status: 'completed',
              schedule_phase: 'decayed',
              hardware_sku: '8xB200',
              is_pareto_frontier: false,
              m_flop: 0.92,
              m_wallclock: 0.98,
              points: [
                {
                  step: 100,
                  x: 1e18,
                  bpb: 0.95,
                  direct_flops: 1e18,
                  all_in_flops: 1.1e18,
                  wallclock_gpu_hours: 1.1,
                  tokens_seen: 1e9,
                  ts: '2026-12-23T09:00:00Z',
                },
              ],
            },
          ],
          external_models: [],
          waterfall: [],
        });
      }

      if (url === '/api/experiments/EXP-0101') {
        return jsonResponse({
          experiment_id: 'exp-101',
          short_code: 'EXP-0101',
          title: 'Muon Pareto Run',
          axis: 'optimizer_schedule',
          hypothesis: 'Muon orthogonalization boosts compute efficiency across scales.',
          verdict: 'confirmed',
          novelty_status: 'novel',
          best_m_flop: 1.55,
          best_m_wallclock: 1.41,
          diagnosis: 'Beat anchor by 1.55x FLOPs with zero instability.',
          created_at: '2026-12-23T08:00:00Z',
        });
      }

      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByTestId('frontier-chart')).toHaveAttribute('data-chart-series-count', '2');
    });

    // Toggle Frontier Only -> hides non-Pareto series
    await user.click(screen.getByRole('button', { name: 'All Runs' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Frontier Only' })).toBeInTheDocument();
      expect(screen.getByTestId('frontier-chart')).toHaveAttribute('data-chart-series-count', '1');
    });

    // Click a run row -> fetches GET /api/experiments/EXP-0101 and renders detail card
    await user.click(screen.getByRole('button', { name: /EXP-0101/i }));
    await waitFor(() => {
      expect(screen.getByTestId('experiment-inspector')).toBeInTheDocument();
      expect(screen.getByText('Muon Pareto Run')).toBeInTheDocument();
      expect(
        screen.getByText('Muon orthogonalization boosts compute efficiency across scales.'),
      ).toBeInTheDocument();
      expect(
        screen.getByText('Beat anchor by 1.55x FLOPs with zero instability.'),
      ).toBeInTheDocument();
    });
    expect(fetchSpy).toHaveBeenCalledWith('/api/experiments/EXP-0101', expect.anything());

    // Close inspector
    await user.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByTestId('experiment-inspector')).not.toBeInTheDocument();
  });

  it('supports Multi-Run Comparison X-axis switching and clickable Anomaly Forensics Inspector', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;

      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'local',
          lab_name: 'Drill Lab',
          autonomous_mode: true,
          human_admin_enabled: false,
          table_row_counts: {},
          experiment_count: 2,
          run_count: 2,
          incident_count: 0,
          notebook_count: 0,
          as_of: '2026-12-23T12:00:00Z',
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

      if (url.startsWith('/api/views/compare')) {
        const parsed = new URL(url, 'http://localhost');
        const axis = parsed.searchParams.get('x_axis') ?? 'step';
        return jsonResponse({
          x_axis: axis,
          series: [
            {
              run_id: 'run_a',
              experiment_short_code: 'EXP-1',
              hardware_sku: '8xB200',
              schedule_phase: 'stable_trunk',
              points: [
                {
                  step: 100,
                  x: axis === 'tokens' ? 100000 : 100,
                  train_loss: 2.4,
                  train_bpb: 1.2,
                  val_bpb_overall: 1.25,
                  lr: 0.001,
                },
              ],
            },
            {
              run_id: 'run_b',
              experiment_short_code: 'EXP-2',
              hardware_sku: '8xB200',
              schedule_phase: 'stable_trunk',
              points: [
                {
                  step: 100,
                  x: axis === 'tokens' ? 200000 : 100,
                  train_loss: 2.1,
                  train_bpb: null,
                  val_bpb_overall: 1.1,
                  lr: 0.002,
                },
              ],
            },
          ],
        });
      }

      if (url.startsWith('/api/runs/run_a/anomalies/42')) {
        return jsonResponse({
          run_id: 'run_a',
          step: 42,
          anomalies: [
            {
              step: 42,
              anomaly_type: 'loss_spike',
              delta_loss: 3.7,
              z_score: 6.4,
              suspected_cause: 'corrupt_batch',
            },
          ],
          step_window: [
            { step: 41, train_loss: 2.2, train_bpb: 1.1 },
            { step: 42, train_loss: 5.9, train_bpb: 2.8 },
          ],
          layer_metrics: [
            { layer_idx: 7, component: 'mlp.down_proj', grad_norm: 91.5, act_max: 44.0 },
          ],
          resource_profiles: [
            { rank: 0, gpu_sm_util_pct: 95.0, hbm_alloc_gb: 61.2, step_time_ms: 410.0 },
          ],
          bad_batch_hash: 'deadbeef1234',
          suspect_documents: [
            {
              doc_id: 'doc-bad-007',
              shard_uri: 's3://shards/007.jsonl',
              domain: 'code',
              byte_offset: 0,
              byte_length: 4096,
              token_count: 1024,
              quality_score: 0.12,
              mean_nll: 13.4,
              has_nonfinite_nll: false,
            },
          ],
        });
      }

      if (url.startsWith('/api/runs/run_a/telemetry')) {
        return jsonResponse({
          run_id: 'run_a',
          step_metrics: [{ step: 42, train_bpb: 2.8, train_loss: 5.9 }],
          resource_profiles: [],
          optimizer_metrics: [],
          weight_spectrum_metrics: [],
          precision_metrics: [],
          loss_anomalies: [
            {
              step: 42,
              anomaly_type: 'loss_spike',
              delta_loss: 3.7,
              suspected_cause: 'corrupt_batch',
            },
          ],
        });
      }

      if (url.startsWith('/api/runs')) {
        return jsonResponse({
          items: [
            {
              run_id: 'run_a',
              experiment_short_code: 'EXP-1',
              status: 'running',
              tier: 'T1_proxy',
              hardware_sku: '8xB200',
            },
            {
              run_id: 'run_b',
              experiment_short_code: 'EXP-2',
              status: 'completed',
              tier: 'T1_proxy',
              hardware_sku: '8xB200',
            },
          ],
          total: 2,
        });
      }

      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('tab', { name: /Runs & Telemetry/i }));
    await waitFor(() => {
      expect(screen.getByLabelText('Compare run_a')).toBeInTheDocument();
      expect(screen.getByLabelText('Compare run_b')).toBeInTheDocument();
    });

    const search = screen.getByRole('searchbox', { name: 'Search loaded runs' });
    await user.type(search, 'run_b');
    expect(screen.queryByLabelText('Compare run_a')).not.toBeInTheDocument();
    await user.clear(search);

    // Select 2 runs for comparison
    await user.click(screen.getByLabelText('Compare run_a'));
    await user.click(screen.getByLabelText('Compare run_b'));

    await waitFor(() => {
      // Validation data alone must not produce a second, mislabeled training curve.
      expect(screen.getByTestId('compare-chart')).toHaveAttribute('data-chart-series-count', '3');
      expect(fetchSpy).toHaveBeenCalledWith(
        '/api/views/compare?run_ids=run_a%2Crun_b&x_axis=step',
        expect.anything(),
      );
    });

    // Switch X-axis from step -> tokens
    await user.click(screen.getByRole('button', { name: 'Tokens' }));
    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        '/api/views/compare?run_ids=run_a%2Crun_b&x_axis=tokens',
        expect.anything(),
      );
    });

    // Click anomaly row "Inspect Step" button
    await user.click(screen.getByRole('button', { name: 'Inspect Step' }));
    await waitFor(() => {
      expect(screen.getByTestId('spike-forensics-inspector')).toBeInTheDocument();
      expect(screen.getByText('doc-bad-007')).toBeInTheDocument();
      expect(screen.getByText('deadbeef1234')).toBeInTheDocument();
      expect(screen.getByText('91.5000')).toBeInTheDocument();
    });
    expect(fetchSpy).toHaveBeenCalledWith('/api/runs/run_a/anomalies/42', expect.anything());
  });
});
