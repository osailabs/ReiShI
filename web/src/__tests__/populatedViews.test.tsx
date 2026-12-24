import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { evaluateAnchorCurve, invertAnchorCurve } from '../utils/format';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('Anchor curve parameter compatibility', () => {
  it('supports both {irreducible_e, scale_a, alpha} and {e, a, alpha} in evaluate and invert', () => {
    const x = 1e18;
    const expectedBpb = 0.25 + 15.0 * Math.pow(x, -0.08);

    const backendCanonical = { irreducible_e: 0.25, scale_a: 15.0, alpha: 0.08 };
    const shorthand = { e: 0.25, a: 15.0, alpha: 0.08 };

    const yCanonical = evaluateAnchorCurve(backendCanonical, x);
    const yShorthand = evaluateAnchorCurve(shorthand, x);
    expect(yCanonical).toBeCloseTo(expectedBpb, 10);
    expect(yShorthand).toBeCloseTo(expectedBpb, 10);

    const xInvCanonical = invertAnchorCurve(backendCanonical, expectedBpb);
    const xInvShorthand = invertAnchorCurve(shorthand, expectedBpb);
    expect(xInvCanonical).not.toBeNull();
    expect(xInvShorthand).not.toBeNull();
    expect(Math.log10(xInvCanonical!)).toBeCloseTo(Math.log10(x), 8);
    expect(Math.log10(xInvShorthand!)).toBeCloseTo(Math.log10(x), 8);
  });
});

describe('Populated Centerpiece Views & Archive workflows', () => {
  it('renders populated Frontier, iso-loss crosshair multiplier, waterfall, Monorepo, Archive, Prior-Art, and Idea Inbox', async () => {
    const ideas: {
      idea_id: string;
      title: string;
      description: string;
      axis: string | null;
      source: string;
      priority: number;
      status: string;
      created_at: string;
    }[] = [
      {
        idea_id: 'idea-1',
        title: 'Warmup-stable-decay with shorter cooldown',
        description: 'Test 5% cooldown fraction vs 15%',
        axis: 'optimizer_schedule',
        source: 'operator',
        priority: 80,
        status: 'queued',
        created_at: '2026-12-23T10:00:00Z',
      },
    ];

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (url.startsWith('/api/health')) {
        return jsonResponse({
          status: 'ok',
          storage_mode: 'remote',
          lab_name: 'OSAI Labs',
          autonomous_mode: true,
          human_admin_enabled: true,
          table_row_counts: { experiments: 1, runs: 2 },
          experiment_count: 1,
          run_count: 2,
          incident_count: 0,
          notebook_count: 0,
          as_of: '2026-12-23T12:00:00Z',
        });
      }

      if (url.startsWith('/api/views/frontier')) {
        return jsonResponse({
          eval_suite_id: 'uncheatable_code_v1',
          x_axis: url.includes('wallclock') ? 'wallclock' : 'direct_flops',
          bootstrap_mode: false,
          active_anchor: {
            anchor_id: 'anc-1',
            version_tag: 'frontier-v003',
            promoted_from_run_id: 'run_0001',
            curve_fit_params: { slope: -0.2, intercept: 4.6 },
            created_at: '2026-12-22T00:00:00Z',
          },
          internal_series: [
            {
              run_id: 'run_0002',
              experiment_short_code: 'EXP-0002',
              experiment_title: 'Muon + QK-norm',
              axis: 'optimizer_schedule',
              tier: 'T2_sweep',
              status: 'completed',
              schedule_phase: 'decayed',
              hardware_sku: '8xB200',
              is_pareto_frontier: true,
              m_flop: 1.42,
              m_wallclock: 1.31,
              points: [
                {
                  step: 1000,
                  x: 1e18,
                  bpb: 0.9,
                  direct_flops: 1e18,
                  all_in_flops: 1.1e18,
                  wallclock_gpu_hours: 1.2,
                  tokens_seen: 1e9,
                  ts: '2026-12-23T08:00:00Z',
                },
                {
                  step: 2000,
                  x: 1e19,
                  bpb: 0.7,
                  direct_flops: 1e19,
                  all_in_flops: 1.1e19,
                  wallclock_gpu_hours: 11.4,
                  tokens_seen: 1e10,
                  ts: '2026-12-23T10:00:00Z',
                },
              ],
            },
          ],
          external_models: [
            {
              model_id: 'ext-1',
              model_name: 'RefLM-7B',
              organization: 'OpenLab',
              flops_source_type: 'published',
              pretrain_flops: 5e19,
              bpb: 0.75,
              log_ppl: null,
              relative_flops: 5.0,
            },
          ],
          waterfall: [
            {
              generation_seq: 1,
              label: 'EXP-0001 baseline',
              axis: 'architecture',
              promoted_run_id: 'run_0001',
              incremental_m_flop: 1.15,
              incremental_m_wallclock: 1.1,
              cumulative_m_flop: 1.15,
              cumulative_m_wallclock: 1.1,
              created_at: '2026-12-21T00:00:00Z',
            },
            {
              generation_seq: 2,
              label: 'EXP-0002 Muon',
              axis: 'optimizer_schedule',
              promoted_run_id: 'run_0002',
              incremental_m_flop: 1.42,
              incremental_m_wallclock: 1.31,
              cumulative_m_flop: 1.63,
              cumulative_m_wallclock: 1.44,
              created_at: '2026-12-23T10:00:00Z',
            },
          ],
        });
      }

      if (url.startsWith('/api/views/monorepo')) {
        return jsonResponse({
          points: [
            {
              run_id: 'run_0002',
              experiment_short_code: 'EXP-0002',
              ts: '2026-12-23T10:00:00Z',
              is_pareto_frontier: true,
              pretrain_log_ppl: 1.82,
              eval_log_ppl: 1.95,
              eval_bpb: 0.7,
              generalization_gap_log_ppl: 0.13,
            },
          ],
          capability_thresholds: [
            {
              threshold_id: 'th-1',
              label: 'Code Completion Floor',
              metric_name: 'log_ppl',
              target_value: 1.9,
              suite_id: 'monorepo_eval_v1',
            },
          ],
        });
      }

      if (url === '/api/experiments/prior-art' && method === 'POST') {
        return jsonResponse({
          classification: 'closest_precedent_found',
          recommended_novelty_status: 'refines_precedent',
          suggested_action: 'Differentiate delta vs EXP-0002 before queuing.',
          exact_or_near_duplicate: null,
          closest_precedents: [
            {
              experiment_id: 'exp-2',
              short_code: 'EXP-0002',
              title: 'Muon + QK-norm',
              verdict: 'confirmed',
              similarity: 0.87,
            },
          ],
        });
      }

      if (url.startsWith('/api/experiments')) {
        return jsonResponse({
          items: [
            {
              experiment_id: 'exp-2',
              short_code: 'EXP-0002',
              title: 'Muon + QK-norm',
              axis: 'optimizer_schedule',
              hypothesis: 'Orthogonalized updates improve FLOP efficiency',
              verdict: 'confirmed',
              novelty_status: 'novel',
              best_m_flop: 1.42,
              best_m_wallclock: 1.31,
              diagnosis: 'Confirmed across 1e18-1e19 FLOPs',
              created_at: '2026-12-23T08:00:00Z',
            },
          ],
          total: 1,
        });
      }

      if (url.startsWith('/api/idea-inbox') && method === 'GET') {
        return jsonResponse({ items: ideas });
      }

      if (url === '/api/idea-inbox' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          title: string;
          description: string;
          axis?: string;
          source?: string;
          priority?: number;
        };
        const created = {
          idea_id: 'idea-2',
          title: body.title,
          description: body.description,
          axis: body.axis ?? null,
          source: body.source ?? 'human',
          priority: body.priority ?? 50,
          status: 'queued',
          created_at: '2026-12-23T12:05:00Z',
        };
        ideas.push(created);
        return jsonResponse(created, 201);
      }

      return jsonResponse({ detail: `Unexpected: ${url}` }, 404);
    });

    const user = userEvent.setup();
    render(<App />);

    // Frontier View 1 populated
    await waitFor(() => {
      expect(screen.getByTestId('frontier-chart')).toBeInTheDocument();
      expect(screen.getByTestId('waterfall-chart')).toBeInTheDocument();
    });
    expect(screen.getByText('anchor: frontier-v003')).toBeInTheDocument();
    expect(screen.getByTestId('frontier-chart')).toHaveAttribute(
      'data-chart-series-count',
      '3', // 1 internal + 1 external published + 1 anchor curve
    );
    expect(screen.getByTestId('waterfall-chart')).toHaveAttribute(
      'data-chart-series-count',
      '4', // incremental/cumulative FLOP + wallclock
    );
    await waitFor(() => {
      expect(screen.getByText('RefLM-7B')).toBeInTheDocument();
    });

    // Adjusting iso-loss crosshair recomputes live readout
    const slider = screen.getByLabelText('Target BPB');
    fireEvent.change(slider, { target: { value: '0.8' } });
    expect(screen.getByText('0.8000')).toBeInTheDocument();
    expect(screen.getByText(/EXP-0002 \(run_0002\)/)).toBeInTheDocument();

    // Monorepo View 2 populated
    await user.click(screen.getByRole('tab', { name: /Monorepo Log-PPL/i }));
    await waitFor(() => {
      expect(screen.getByTestId('monorepo-chart')).toBeInTheDocument();
    });
    expect(screen.getAllByText('+0.1300').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('1.9500').length).toBeGreaterThanOrEqual(1);

    // Archive + Prior-Art Check + Idea Inbox submission
    await user.click(screen.getByRole('tab', { name: /Archive & Ideas/i }));
    await waitFor(() => {
      expect(screen.getByText('Muon + QK-norm')).toBeInTheDocument();
      expect(screen.getByText('1.42×')).toBeInTheDocument();
      expect(screen.getByText('Warmup-stable-decay with shorter cooldown')).toBeInTheDocument();
    });

    // Clicking an experiment row expands and collapses the full-width hypothesis/diagnosis drawer
    expect(screen.queryByTestId('exp-detail-EXP-0002')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Expand details for EXP-0002' }));
    expect(screen.getByTestId('exp-detail-EXP-0002')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Collapse details for EXP-0002' }));
    expect(screen.queryByTestId('exp-detail-EXP-0002')).not.toBeInTheDocument();

    // Run Prior-Art check with title only -> must still send non-empty hypothesis
    await user.type(screen.getByLabelText('Proposed Experiment Title'), 'Muon on MLP layers');
    await user.click(screen.getByRole('button', { name: 'Check Prior Art' }));
    await waitFor(() => {
      expect(screen.getByTestId('prior-art-result')).toBeInTheDocument();
      expect(screen.getByText('closest_precedent_found')).toBeInTheDocument();
      expect(screen.getByText('refines_precedent')).toBeInTheDocument();
    });
    const priorArtCall = fetchSpy.mock.calls.find(
      ([reqUrl]) => reqUrl === '/api/experiments/prior-art',
    );
    expect(priorArtCall).toBeDefined();
    const priorArtBody = JSON.parse(String(priorArtCall?.[1]?.body ?? '{}')) as Record<
      string,
      unknown
    >;
    expect(priorArtBody.title).toBe('Muon on MLP layers');
    expect(priorArtBody.hypothesis).toBe('Muon on MLP layers');
    expect(priorArtBody).not.toHaveProperty('minimal_diff_summary');

    // Submit new Idea Inbox item
    await user.type(screen.getByLabelText('Idea title'), 'Test fused RMSNorm kernel');
    await user.type(
      screen.getByLabelText('Idea description'),
      'Measure wallclock speedup on 8xB200',
    );
    await user.click(screen.getByRole('button', { name: /Queue Idea/i }));
    await waitFor(() => {
      expect(screen.getByText('Test fused RMSNorm kernel')).toBeInTheDocument();
    });

    expect(fetchSpy).toHaveBeenCalledWith(
      '/api/idea-inbox',
      expect.objectContaining({ method: 'POST' }),
    );
  });
});
