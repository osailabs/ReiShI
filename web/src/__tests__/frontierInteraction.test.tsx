import { fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { FrontierInternalSeries, FrontierViewResponse } from '../api/types';
import { interpolateCrossX } from '../utils/format';
import { tooltipText } from '../utils/primeChartTheme';
import { FrontierView } from '../views/FrontierView';
import { lossBounds, prepareFrontier } from '../views/frontier/data';

function point(x: number, bpb: number) {
  return {
    x,
    bpb,
    step: 1,
    tokens_seen: 100,
    ts: '2026-01-01T00:00:00Z',
    direct_flops: x,
    all_in_flops: 2 * x,
    wallclock_gpu_hours: 1,
  };
}

function trajectory(id: string, loss: number, pareto = true): FrontierInternalSeries {
  return {
    run_id: id,
    domain: 'overall',
    eval_suite_id: 'suite',
    experiment_short_code: null,
    experiment_title: null,
    axis: pareto ? 'architecture' : 'corpus',
    is_pareto_frontier: pareto,
    tier: 'T1',
    status: 'completed',
    schedule_phase: 'stable',
    hardware_sku: 'CPU',
    m_flop: null,
    m_wallclock: null,
    points: [point(100, loss)],
  };
}

function response(runs: FrontierInternalSeries[]): FrontierViewResponse {
  return {
    x_axis: 'direct_flops',
    eval_suite_id: 'suite',
    available_eval_suites: ['suite'],
    available_domains: ['overall', 'code', 'math'],
    bootstrap_mode: false,
    internal_series: runs,
    external_models: [],
    active_anchor: null,
    waterfall: [],
  };
}

describe('Frontier data and chart controls', () => {
  it('matches a measured endpoint exactly and uses the first crossing for a plateau', () => {
    const points = [point(200, 0.81736), point(100, 0.81736)];
    expect(interpolateCrossX(points.slice(0, 1), 0.81736, 'direct_flops')).toBe(200);
    expect(interpolateCrossX(points, 0.81736, 'direct_flops')).toBe(100);
    expect(interpolateCrossX(points, 0.8174, 'direct_flops')).toBeNull();
    expect(interpolateCrossX([point(10, 1), point(1000, 0.5)], 0.75, 'direct_flops')).toBeCloseTo(
      100,
    );
  });

  it('keeps separate domains, filters unusable observations, and preserves full precision', () => {
    const runs = [
      trajectory('shared', 0.81736),
      { ...trajectory('shared', 0.9), domain: 'code' },
      { ...trajectory('bad', 1), points: [point(0, 1), point(100, Number.NaN)] },
    ];
    const result = prepareFrontier(response(runs), 'direct_flops', false, '');
    expect(result.runs).toHaveLength(2);
    expect(result.runs[0].key).not.toBe(result.runs[1].key);
    expect(result.losses).toEqual([0.81736, 0.9]);
    expect(result.target).toBe(0.81736);
    expect(tooltipText('run <a> & "b"')).toBe('run &lt;a&gt; &amp; "b"');
  });

  it('counts only points clipped by the focused scale and never clips the leader', () => {
    const losses = [0.8, 0.81, 0.82, 0.83, 0.85, 0.86, 0.87, 0.89, 4, 4.5];
    expect(lossBounds(losses, 'focused').hidden).toBe(2);
    expect(lossBounds(losses, 'focused', 4.5).hidden).toBe(0);
    expect(lossBounds(losses, 'full').hidden).toBe(0);
    expect(lossBounds(losses, 'log').min).toBeGreaterThan(0);
  });

  it('supports searching and sorting, clearing incompatible filters and escaping settings', async () => {
    const data = response([trajectory('alpha', 0.81736), trajectory('beta', 0.91, false)]);
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json(data));
    const user = userEvent.setup();
    render(<FrontierView refreshToken={0} />);
    const table = within(await screen.findByRole('table'));
    expect(screen.getByText('alpha', { selector: 'p' })).toBeVisible();
    expect(table.getAllByRole('row')[1]).toHaveTextContent('alpha');
    await user.click(table.getByRole('button', { name: 'Best BPB' }));
    expect(table.getAllByRole('row')[1]).toHaveTextContent('beta');
    await user.type(screen.getByRole('searchbox'), 'alpha');
    expect(table.queryByText('beta')).toBeNull();
    expect(screen.getByTestId('frontier-chart')).toHaveAttribute('data-chart-series-count', '2');

    const settings = screen.getByRole('button', { name: 'Chart settings' });
    await user.click(settings);
    await user.click(screen.getByLabelText('Axis zoom sliders'));
    await user.keyboard('{Escape}');
    expect(settings).toHaveFocus();
    expect(settings).toHaveAttribute('aria-expanded', 'false');

    await user.selectOptions(screen.getByLabelText('Filter frontier by axis'), 'corpus');
    await user.click(screen.getByRole('button', { name: 'All Runs' }));
    expect(screen.queryByTestId('frontier-chart')).toBeNull();
    await user.click(within(screen.getByTestId('empty-state')).getByText('Reset filters'));
    expect(screen.getByTestId('frontier-chart')).toHaveAttribute('data-chart-series-count', '2');
  });

  it('reveals high-loss points on demand and restores the measured target', async () => {
    const data = response(
      [0.8, 0.81, 0.82, 0.83, 0.85, 0.86, 0.87, 0.89, 4, 4.5].map((loss, i) =>
        trajectory(`run-${i}`, loss),
      ),
    );
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json(data));
    const user = userEvent.setup();
    render(<FrontierView refreshToken={0} />);
    await user.click(await screen.findByRole('button', { name: /2 points above range/ }));
    expect(screen.getByText('Return to focused view')).toBeVisible();
    const slider = screen.getByLabelText('Target BPB');
    await user.click(screen.getByRole('button', { name: 'Enter an exact target loss' }));
    const edit = screen.getByRole('spinbutton', { name: 'Exact target loss' });
    await user.clear(edit);
    await user.type(edit, '0.8735{Enter}');
    expect(slider).toHaveValue('0.8735');
    expect(screen.getByText('No internal trajectory crosses this target.')).toBeVisible();
    fireEvent.change(slider, { target: { value: '4' } });
    expect(screen.getByText('run-8', { selector: 'p' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Reset target loss' }));
    expect(slider).toHaveValue('0.8');
  });

  it('ignores late responses when switching domains quickly', async () => {
    let finishCode!: (res: Response) => void;
    const slow = new Promise<Response>((resolve) => {
      finishCode = resolve;
    });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => {
      if (String(url).includes('domain=code')) return slow;
      const id = String(url).includes('domain=math') ? 'math-run' : 'initial';
      return Response.json(response([trajectory(id, 0.81)]));
    });
    const user = userEvent.setup();
    render(<FrontierView refreshToken={0} />);
    const domain = await screen.findByLabelText('Evaluation domain selector');
    await user.selectOptions(domain, 'code');
    await user.selectOptions(domain, 'math');
    expect(await screen.findByText('math-run', { selector: 'p' })).toBeVisible();
    finishCode(Response.json(response([trajectory('stale-run', 0.7)])));
    await user.click(screen.getByRole('button', { name: 'Chart settings' }));
    expect(screen.queryByText('stale-run')).toBeNull();
    expect(domain).toHaveValue('math');
  });

  it('plots accounted CPT runs at cumulative FLOPs and passes cpt_policy when switching Origin', async () => {
    const cptSeries: FrontierInternalSeries = {
      ...trajectory('exp0008-e1-r1-stem50m', 1.0337),
      training_origin: 'continued_pretrain_accounted',
      is_continued_pretrain: true,
      upstream_flops_accounted: true,
      parent_checkpoint_run_id: 'exp0008-e1-r0',
      points: [
        {
          x: 1.344e17,
          bpb: 1.0337,
          step: 100,
          tokens_seen: 50_000_000,
          ts: '2026-01-02T00:00:00Z',
          direct_flops: 1.5e16,
          all_in_flops: 1.344e17,
          wallclock_gpu_hours: 1.2,
        },
      ],
    };
    const coldStartSeries = trajectory('exp13-cold', 1.0696);
    const prepared = prepareFrontier(
      {
        ...response([cptSeries, coldStartSeries]),
        cpt_policy: 'accounted_only',
        excluded_unaccounted_cpt_runs: ['cpt90s-arm3-fullstack'],
      },
      'direct_flops',
      false,
      '',
    );
    const cptPrepared = prepared.runs.find((r) => r.run_id === 'exp0008-e1-r1-stem50m');
    expect(cptPrepared?.best.x).toBe(1.344e17);

    const fetchedUrls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
      fetchedUrls.push(url);
      const isColdOnly = url.includes('cpt_policy=from_scratch_only');
      return Response.json({
        ...response(isColdOnly ? [coldStartSeries] : [cptSeries, coldStartSeries]),
        cpt_policy: isColdOnly ? 'from_scratch_only' : 'accounted_only',
        excluded_unaccounted_cpt_runs: ['cpt90s-arm3-fullstack'],
      });
    });

    const user = userEvent.setup();
    render(<FrontierView refreshToken={0} />);
    expect(await screen.findByText(/1 unaccounted CPT run excluded/i)).toBeVisible();
    const origin = screen.getByLabelText('Training origin policy');
    await user.selectOptions(origin, 'from_scratch_only');
    expect(await screen.findByText('exp13-cold', { selector: 'p' })).toBeVisible();
    expect(fetchedUrls.some((u) => u.includes('cpt_policy=from_scratch_only'))).toBe(true);
  });
});
