import type {
  CptFrontierPolicy,
  FrontierInternalSeries,
  FrontierViewResponse,
  FrontierXAxis,
} from '../../api/types';
import { resolveFrontierPointX } from '../../utils/format';
import { computeNiceLinearTicks } from '../../utils/primeChartTheme';

export const AXIS_LABELS: Record<FrontierXAxis, string> = {
  direct_flops: 'Direct FLOPs',
  all_in_flops: 'All-In FLOPs',
  wallclock: 'GPU hours',
};

export const CPT_AXIS_LABELS: Record<FrontierXAxis, string> = {
  direct_flops: 'Stage FLOPs',
  all_in_flops: 'Cumulative FLOPs',
  wallclock: 'GPU hours',
};

export function getAxisLabels(cptMode = false): Record<FrontierXAxis, string> {
  return cptMode ? CPT_AXIS_LABELS : AXIS_LABELS;
}

export type LossScale = 'focused' | 'full' | 'log';

export function seriesIdentity(run: FrontierInternalSeries): string {
  return JSON.stringify([run.run_id, run.eval_suite_id, run.domain ?? 'overall']);
}

/** Every plot, count and comparison uses the same set of valid observations. */
export function prepareFrontier(
  data: FrontierViewResponse,
  axis: FrontierXAxis,
  paretoOnly: boolean,
  filter: string,
  cptPolicy: CptFrontierPolicy = 'accounted_only',
) {
  const isCptOnly = cptPolicy === 'cpt_only';
  const runs = data.internal_series
    .filter((run) => (!paretoOnly || run.is_pareto_frontier) && (!filter || run.axis === filter))
    .map((run) => {
      const preferCum = isCptOnly
        ? axis === 'all_in_flops'
        : Boolean(run.is_continued_pretrain && run.upstream_flops_accounted !== false);
      return {
        ...run,
        points: run.points
          .map((p) => ({ ...p, x: resolveFrontierPointX(p, axis, preferCum) }))
          .filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.bpb) && p.bpb > 0)
          .sort((a, b) => a.x - b.x),
      };
    })
    .filter((run) => run.points.length > 0)
    .map((run) => ({
      ...run,
      key: seriesIdentity(run),
      best: run.points.reduce((a, b) => (a.bpb <= b.bpb ? a : b)),
    }))
    .sort((a, b) => a.best.bpb - b.best.bpb || a.best.x - b.best.x);

  const external =
    axis === 'wallclock'
      ? []
      : data.external_models.filter(
          (m) =>
            m.bpb !== null &&
            m.bpb > 0 &&
            Number.isFinite(m.bpb) &&
            m.pretrain_flops > 0 &&
            Number.isFinite(m.pretrain_flops),
        );
  const pareto = runs.filter((r) => r.is_pareto_frontier);
  const leader = isCptOnly ? runs[0] : (pareto[0] ?? runs[0]);
  const step0Candidates = runs
    .map((r) => r.baseline_step0_bpb)
    .filter((v): v is number => v != null && Number.isFinite(v) && v > 0);
  const step0BaselineBpb = step0Candidates.length > 0 ? step0Candidates[0] : null;
  const losses = [
    ...runs.flatMap((r) => r.points.map((p) => p.bpb)),
    ...external.map((m) => m.bpb as number),
  ].sort((a, b) => a - b);
  const median = losses[Math.floor((losses.length - 1) / 2)];
  // In CPT mode with >=2 runs, default the iso-loss target to the baseline run's final/best BPB
  // whenever the leader crosses it, so the head-to-head compute multiplier renders immediately
  // even when the winning run beats the baseline's lowest loss.
  let target: number | null = leader?.best.bpb ?? median ?? null;
  if (isCptOnly && leader && runs.length >= 2) {
    const nonLeaders = runs.filter((r) => r.run_id !== leader.run_id);
    const defaultBaseline = nonLeaders.length > 0 ? nonLeaders[nonLeaders.length - 1] : null;
    if (defaultBaseline) {
      const leaderMaxBpb = leader.points.reduce((m, p) => Math.max(m, p.bpb), leader.best.bpb);
      if (defaultBaseline.best.bpb >= leader.best.bpb && defaultBaseline.best.bpb <= leaderMaxBpb) {
        target = defaultBaseline.best.bpb;
      }
    }
  }
  return { runs, external, leader, losses, target, paretoCount: pareto.length, step0BaselineBpb };
}

export type FrontierData = ReturnType<typeof prepareFrontier>;

/** Preserve low-loss observations and label any points beyond the focused range.
 * Use the upper Tukey fence only when there are enough samples to estimate quartiles.
 */
export function lossBounds(losses: number[], mode: LossScale, leaderLoss?: number) {
  const min = losses[0];
  const max = losses[losses.length - 1];
  if (mode === 'log') {
    return { min: min * 0.92, max: max * 1.08, step: undefined, hidden: 0 };
  }
  let upper = max;
  if (mode === 'focused' && losses.length >= 10) {
    const q1 = losses[Math.floor((losses.length - 1) * 0.25)];
    const q3 = losses[Math.floor((losses.length - 1) * 0.75)];
    const fence = q3 + 1.5 * Math.max(q3 - q1, 0.02);
    const firstHigh = losses.findIndex((y) => y > fence);
    if (firstHigh > 0) upper = Math.max(leaderLoss ?? min, losses[firstHigh - 1]);
  }
  const spec = computeNiceLinearTicks(min, upper, 7);
  return { ...spec, hidden: losses.filter((y) => y > spec.max).length };
}
