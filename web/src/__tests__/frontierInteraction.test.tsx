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

  it('switches the graph directly to Continued pretrain checkpoints with Stage vs Cumulative FLOPs', async () => {
    const accountedCpt: FrontierInternalSeries = {
      ...trajectory('exp0008-e1-r1-stem50m', 1.0337),
      training_origin: 'continued_pretrain_accounted',
      is_continued_pretrain: true,
      upstream_flops_accounted: true,
      parent_checkpoint_run_id: 'exp0008-e1-r0',
      points: [
        {
          x: 4.41e16,
          bpb: 1.0337,
          step: 763,
          tokens_seen: 50_000_000,
          ts: '2026-01-02T00:00:00Z',
          direct_flops: 4.41e16,
          all_in_flops: 1.344e17,
          wallclock_gpu_hours: 0.087,
        },
      ],
    };
    const stageOnlyCpt: FrontierInternalSeries = {
      ...trajectory('cpt90s-arm3-fullstack', 0.9418, false),
      training_origin: 'continued_pretrain_unaccounted',
      is_continued_pretrain: true,
      upstream_flops_accounted: false,
      points: [
        {
          x: 7.38e15,
          bpb: 0.9418,
          step: 879,
          tokens_seen: 5_000_000,
          ts: '2026-01-02T00:00:00Z',
          direct_flops: 7.38e15,
          all_in_flops: 7.38e15,
          wallclock_gpu_hours: 0.025,
        },
      ],
    };
    const coldStart = trajectory('exp13-cold', 1.0696);

    // Verify prepareFrontier uses stage FLOPs on direct_flops and cumulative FLOPs on all_in_flops in cpt_only mode
    const stagePrep = prepareFrontier(
      response([accountedCpt, stageOnlyCpt]),
      'direct_flops',
      false,
      '',
      'cpt_only',
    );
    expect(stagePrep.runs.find((r) => r.run_id === 'exp0008-e1-r1-stem50m')?.best.x).toBe(4.41e16);
    const cumPrep = prepareFrontier(
      response([accountedCpt, stageOnlyCpt]),
      'all_in_flops',
      false,
      '',
      'cpt_only',
    );
    expect(cumPrep.runs.find((r) => r.run_id === 'exp0008-e1-r1-stem50m')?.best.x).toBe(1.344e17);

    const fetchedUrls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
      fetchedUrls.push(url);
      const isCptOnly = url.includes('cpt_policy=cpt_only');
      return Response.json({
        ...response(isCptOnly ? [accountedCpt, stageOnlyCpt] : [accountedCpt, coldStart]),
        cpt_policy: isCptOnly ? 'cpt_only' : 'accounted_only',
        cpt_run_count: 2,
        from_scratch_run_count: 1,
        excluded_unaccounted_cpt_runs: isCptOnly ? [] : ['cpt90s-arm3-fullstack'],
      });
    });

    const user = userEvent.setup();
    render(<FrontierView refreshToken={0} />);
    const cptToggle = await screen.findByTestId('toggle-cpt-view');
    expect(cptToggle).toHaveTextContent('Continued pretrain');
    expect(cptToggle).toHaveTextContent('2');

    await user.click(cptToggle);
    expect(await screen.findByRole('heading', { name: 'Continued pretrain checkpoints' })).toBeVisible();
    const axisGroup = screen.getByRole('group', { name: 'Compute axis' });
    expect(within(axisGroup).getByRole('button', { name: 'Stage FLOPs' })).toBeVisible();
    expect(within(axisGroup).getByRole('button', { name: 'Cumulative FLOPs' })).toBeVisible();
    expect(screen.getByText('cpt90s-arm3-fullstack', { selector: 'p' })).toBeVisible();
    expect(fetchedUrls.some((u) => u.includes('cpt_policy=cpt_only'))).toBe(true);

    // Switching back to Pretraining restores default frontier
    await user.click(screen.getByRole('button', { name: 'Pretraining' }));
    expect(await screen.findByRole('heading', { name: 'Compute frontier' })).toBeVisible();
  });

  it('isolates a pruned Inkling base checkpoint via one-click pill and computes baseline CPT multiplier', async () => {
    const exp54: FrontierInternalSeries = {
      ...trajectory('exp54-inkling2-3.76b-fast-wave2-10m', 0.5131, false),
      eval_suite_id: 'osai_wave2_4dom_holdout_v1',
      experiment_short_code: 'EXP-0054',
      training_origin: 'continued_pretrain_accounted',
      is_continued_pretrain: true,
      upstream_flops_accounted: true,
      base_checkpoint_id: 'inkling2-3.6b-osai-graft-v1',
      baseline_step0_bpb: 0.5496,
      points: [
        {
          x: 6.0e16,
          bpb: 0.5376,
          step: 100,
          tokens_seen: 3_280_000,
          ts: '2026-12-25T00:10:00Z',
          direct_flops: 6.0e16,
          all_in_flops: 1.000006e22,
          wallclock_gpu_hours: 0.17,
        },
        {
          x: 1.8e17,
          bpb: 0.515,
          step: 300,
          tokens_seen: 9_830_000,
          ts: '2026-12-25T00:29:00Z',
          direct_flops: 1.8e17,
          all_in_flops: 1.000018e22,
          wallclock_gpu_hours: 0.52,
        },
      ],
    };
    const exp55: FrontierInternalSeries = {
      ...trajectory('exp55-inkling2-3.76b-normuon', 0.515, false),
      eval_suite_id: 'osai_wave2_4dom_holdout_v1',
      experiment_short_code: 'EXP-0055',
      training_origin: 'continued_pretrain_accounted',
      is_continued_pretrain: true,
      upstream_flops_accounted: true,
      base_checkpoint_id: 'inkling2-3.6b-osai-graft-v1',
      baseline_step0_bpb: 0.5496,
      points: [
        {
          x: 4.5e16,
          bpb: 0.53,
          step: 75,
          tokens_seen: 2_460_000,
          ts: '2026-12-25T01:10:00Z',
          direct_flops: 4.5e16,
          all_in_flops: 1.0000045e22,
          wallclock_gpu_hours: 0.13,
        },
        {
          x: 9.0e16,
          bpb: 0.515,
          step: 150,
          tokens_seen: 4_920_000,
          ts: '2026-12-25T01:20:00Z',
          direct_flops: 9.0e16,
          all_in_flops: 1.000009e22,
          wallclock_gpu_hours: 0.26,
        },
        {
          x: 1.8e17,
          bpb: 0.5105,
          step: 300,
          tokens_seen: 9_830_000,
          ts: '2026-12-25T01:35:00Z',
          direct_flops: 1.8e17,
          all_in_flops: 1.000018e22,
          wallclock_gpu_hours: 0.52,
        },
      ],
    };
    const coldStart = trajectory('exp13-cold', 1.0696);
    const ckptMeta = [
      {
        checkpoint_id: 'inkling2-3.6b-osai-graft-v1',
        raw_ref: 'OSAILABS/model1-seed-ckpt/checkpoints/inkling2-3.6b-osai-graft-v1',
        run_count: 2,
        active_or_queued_count: 0,
        eval_suites: ['osai_wave2_4dom_holdout_v1'],
        best_bpb: 0.515,
      },
    ];

    const fetchedUrls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
      fetchedUrls.push(url);
      const isInkling = url.includes('base_checkpoint=inkling2-3.6b-osai-graft-v1');
      return Response.json({
        ...response(isInkling ? [exp54, exp55] : [coldStart]),
        eval_suite_id: isInkling ? 'osai_wave2_4dom_holdout_v1' : 'osai_stem_4dom_v1',
        available_eval_suites: isInkling
          ? ['osai_wave2_4dom_holdout_v1']
          : ['osai_stem_4dom_v1', 'osai_wave2_4dom_holdout_v1'],
        cpt_policy: isInkling ? 'cpt_only' : 'accounted_only',
        base_checkpoint: isInkling ? 'inkling2-3.6b-osai-graft-v1' : null,
        available_base_checkpoints: ckptMeta,
      });
    });

    const user = userEvent.setup();
    render(<FrontierView refreshToken={0} />);
    const inkPill = await screen.findByTestId('ckpt-pill-inkling2-3.6b-osai-graft-v1');
    await user.click(inkPill);

    expect(await screen.findByRole('heading', { name: 'Continued pretrain checkpoints' })).toBeVisible();
    // Verifies Stage-FLOPs head-to-head compute multiplier automatically targets exp54's best (0.5150)
    // even though exp55 finishes lower (0.5105): 1.8e17 / 9.0e16 = 2.00×
    expect(await screen.findByText('2.00×')).toBeVisible();
    expect(screen.getByText(/-0\.0391 BPB vs step 0 \(0\.5496\)/)).toBeVisible();
    expect(
      fetchedUrls.some((u) => u.includes('base_checkpoint=inkling2-3.6b-osai-graft-v1')),
    ).toBe(true);
  });
});
