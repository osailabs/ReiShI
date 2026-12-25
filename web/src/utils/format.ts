import type {
  ExternalModelPoint,
  FrontierAnchor,
  FrontierInternalSeries,
  FrontierPoint,
  FrontierXAxis,
} from '../api/types';

export function formatSci(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  const abs = Math.abs(value);
  if (abs >= 1e6 || abs < 1e-3) {
    return value.toExponential(digits);
  }
  if (abs >= 1000) {
    return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
  }
  return value.toFixed(digits);
}

export function resolveFrontierPointX(
  p: FrontierPoint,
  xAxis: FrontierXAxis,
  preferCumulative = false,
): number {
  if (xAxis === 'wallclock') {
    return Number.isFinite(p.wallclock_gpu_hours) && p.wallclock_gpu_hours > 0
      ? p.wallclock_gpu_hours
      : p.x;
  }
  if (xAxis === 'all_in_flops') {
    const allIn = Number.isFinite(p.all_in_flops) && p.all_in_flops > 0 ? p.all_in_flops : 0;
    const srv = Number.isFinite(p.x) && p.x > 0 ? p.x : 0;
    return preferCumulative ? Math.max(allIn, srv) : allIn || srv;
  }
  if (preferCumulative) {
    const srv = Number.isFinite(p.x) && p.x > 0 ? p.x : 0;
    const allIn = Number.isFinite(p.all_in_flops) && p.all_in_flops > 0 ? p.all_in_flops : 0;
    const dir = Number.isFinite(p.direct_flops) && p.direct_flops > 0 ? p.direct_flops : 0;
    return Math.max(srv, allIn, dir);
  }
  return Number.isFinite(p.direct_flops) && p.direct_flops > 0 ? p.direct_flops : p.x;
}

export function formatWallclockTick(hours: number): string {
  if (!Number.isFinite(hours) || hours <= 0) return '0h';
  if (hours < 1 / 60) {
    return `${Math.max(1, Math.round(hours * 3600))}s`;
  }
  if (hours < 1) {
    return `${Number((hours * 60).toFixed(1))}m`;
  }
  if (hours < 1000) {
    return `${Number(hours.toFixed(hours < 10 ? 2 : 1))}h`;
  }
  return `${formatSci(hours, 1)}h`;
}

export function formatXValue(value: number | null | undefined, xAxis: FrontierXAxis): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  if (xAxis === 'wallclock') {
    if (value < 0.1) return `${value.toFixed(4)} GPU-h (${formatWallclockTick(value)})`;
    if (value < 1000) return `${value < 10 ? value.toFixed(2) : value.toFixed(1)} GPU-h`;
    return `${formatSci(value, 2)} GPU-h`;
  }
  return `${formatSci(value, 2)} FLOPs`;
}

export function formatBpb(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

export function formatMultiplier(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)}×`;
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)}%`;
}

export function formatTimestamp(ts: string | null | undefined): string {
  if (!ts) return '—';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toISOString().replace('T', ' ').slice(0, 19);
}

export function formatShortDate(ts: string | null | undefined): string {
  if (!ts) return '—';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toISOString().slice(0, 10);
}

export function toNumeric(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function firstFinite(values: (number | undefined)[]): number | undefined {
  return values.find((v): v is number => v !== undefined && Number.isFinite(v));
}

/**
 * Evaluate anchor scaling curve `bpb(x)` if `curve_fit_params` specifies standard power-law parameters:
 *   - { scale_a | a | A, alpha, irreducible_e | e | E | c } -> e + a * x^(-alpha)
 *   - { scale, exponent, offset } -> offset + scale * x^exponent
 *   - { slope, intercept } -> intercept + slope * log10(x)
 */
export function evaluateAnchorCurve(
  params: Record<string, number> | undefined | null,
  x: number,
): number | null {
  if (!params || !Number.isFinite(x) || x <= 0) return null;
  const aVal = firstFinite([params.scale_a, params.a, params.A]);
  const eVal = firstFinite([params.irreducible_e, params.e, params.E, params.c]) ?? 0;
  const alphaVal = params.alpha;
  if (aVal !== undefined && Number.isFinite(alphaVal)) {
    return eVal + aVal * Math.pow(x, -Math.abs(alphaVal));
  }
  const { slope, intercept, scale, exponent, offset } = params;
  if (Number.isFinite(scale) && Number.isFinite(exponent)) {
    const base = Number.isFinite(offset) ? offset : 0;
    return base + scale * Math.pow(x, exponent);
  }
  if (Number.isFinite(slope) && Number.isFinite(intercept)) {
    return intercept + slope * Math.log10(x);
  }
  return null;
}

/**
 * Invert anchor curve to find required X for target BPB, when valid parameters exist.
 */
export function invertAnchorCurve(
  params: Record<string, number> | undefined | null,
  targetBpb: number,
): number | null {
  if (!params || !Number.isFinite(targetBpb)) return null;
  const aVal = firstFinite([params.scale_a, params.a, params.A]);
  const eVal = firstFinite([params.irreducible_e, params.e, params.E, params.c]) ?? 0;
  const alphaVal = params.alpha;
  if (aVal !== undefined && Number.isFinite(alphaVal) && alphaVal !== 0) {
    const diff = targetBpb - eVal;
    if (diff > 0 && aVal > 0) {
      return Math.pow(diff / aVal, -1 / Math.abs(alphaVal));
    }
    return null;
  }
  const { slope, intercept, scale, exponent, offset } = params;
  if (Number.isFinite(scale) && Number.isFinite(exponent) && exponent !== 0) {
    const base = Number.isFinite(offset) ? offset : 0;
    const diff = targetBpb - base;
    if (diff > 0 && scale > 0) {
      return Math.pow(diff / scale, 1 / exponent);
    }
    return null;
  }
  if (Number.isFinite(slope) && Number.isFinite(intercept) && slope !== 0) {
    return Math.pow(10, (targetBpb - intercept) / slope);
  }
  return null;
}

/**
 * Log-linear interpolation of X where a trajectory crosses `targetBpb`.
 */
export function interpolateCrossX(
  points: FrontierPoint[],
  targetBpb: number,
  xAxis: FrontierXAxis,
  preferCumulative = false,
): number | null {
  const valid = points
    .map((p) => ({ x: resolveFrontierPointX(p, xAxis, preferCumulative), bpb: p.bpb }))
    .filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.bpb) && p.bpb > 0)
    .sort((a, b) => a.x - b.x);
  if (valid.length === 0) return null;

  for (let i = 0; i < valid.length; i += 1) {
    const p1 = valid[i];
    // A direct observation also counts for single checkpoints and flat segments.
    if (targetBpb === p1.bpb) return p1.x;
    if (i === valid.length - 1) break;
    const p2 = valid[i + 1];
    const minB = Math.min(p1.bpb, p2.bpb);
    const maxB = Math.max(p1.bpb, p2.bpb);
    if (targetBpb > minB && targetBpb < maxB) {
      const t = (targetBpb - p1.bpb) / (p2.bpb - p1.bpb);
      const logX = Math.log10(p1.x) + t * (Math.log10(p2.x) - Math.log10(p1.x));
      return Math.pow(10, logX);
    }
  }
  return null;
}

export interface IsoLossCrosshairResult {
  targetBpb: number;
  bestInternalRunId: string | null;
  bestInternalLabel: string | null;
  bestInternalX: number | null;
  anchorX: number | null;
  effectiveMultiplierVsAnchor: number | null;
  baselineRunId: string | null;
  baselineRunLabel: string | null;
  baselineRunX: number | null;
  effectiveMultiplierVsBaseline: number | null;
  nearestExternal: {
    modelName: string;
    organization: string;
    x: number;
    bpb: number;
    multiplierVsBest: number | null;
  } | null;
}

export function computeIsoLossCrosshair(
  targetBpb: number,
  internalSeries: FrontierInternalSeries[],
  anchor: FrontierAnchor | null,
  externalModels: ExternalModelPoint[],
  xAxis: FrontierXAxis,
  opts?: { cptMode?: boolean; baselineRunId?: string | null },
): IsoLossCrosshairResult {
  const cptMode = Boolean(opts?.cptMode);
  const requestedBaselineId = opts?.baselineRunId ?? null;
  let bestInternalX: number | null = null;
  let bestInternalRunId: string | null = null;
  let bestInternalLabel: string | null = null;
  let baselineRunX: number | null = null;
  let baselineRunLabel: string | null = null;

  for (const series of internalSeries) {
    const preferCum = cptMode
      ? xAxis === 'all_in_flops'
      : Boolean(series.is_continued_pretrain && series.upstream_flops_accounted !== false);
    const crossX = interpolateCrossX(series.points, targetBpb, xAxis, preferCum);
    const label = series.experiment_short_code
      ? `${series.experiment_short_code} (${series.run_id})`
      : series.run_id;
    if (requestedBaselineId && series.run_id === requestedBaselineId && crossX !== null) {
      baselineRunX = baselineRunX === null ? crossX : Math.min(baselineRunX, crossX);
      baselineRunLabel = label;
    }
    if (crossX !== null && (bestInternalX === null || crossX < bestInternalX)) {
      bestInternalX = crossX;
      bestInternalRunId = series.run_id;
      bestInternalLabel = label;
    }
  }

  let anchorX: number | null = null;
  if (anchor) {
    anchorX = invertAnchorCurve(anchor.curve_fit_params, targetBpb);
  }
  const effectiveMultiplierVsAnchor =
    bestInternalX !== null && anchorX !== null && bestInternalX > 0
      ? anchorX / bestInternalX
      : null;
  const effectiveMultiplierVsBaseline =
    bestInternalX !== null && baselineRunX !== null && bestInternalX > 0
      ? baselineRunX / bestInternalX
      : null;

  let nearestExternal: IsoLossCrosshairResult['nearestExternal'] = null;
  if (xAxis !== 'wallclock') {
    let bestDiff = Infinity;
    for (const model of externalModels) {
      if (model.bpb === null || !Number.isFinite(model.bpb) || model.pretrain_flops <= 0) continue;
      const diff = Math.abs(model.bpb - targetBpb);
      if (diff < bestDiff) {
        bestDiff = diff;
        nearestExternal = {
          modelName: model.model_name,
          organization: model.organization,
          x: model.pretrain_flops,
          bpb: model.bpb,
          multiplierVsBest:
            bestInternalX !== null && bestInternalX > 0
              ? model.pretrain_flops / bestInternalX
              : null,
        };
      }
    }
  }

  return {
    targetBpb,
    bestInternalRunId,
    bestInternalLabel,
    bestInternalX,
    anchorX,
    effectiveMultiplierVsAnchor,
    baselineRunId: requestedBaselineId,
    baselineRunLabel,
    baselineRunX,
    effectiveMultiplierVsBaseline,
    nearestExternal,
  };
}

export function extractAnchorCurvePoints(
  anchor: FrontierAnchor | null,
  xValues: number[],
  samples = 48,
): [number, number][] {
  if (!anchor) return [];
  const valid = xValues.filter((v) => Number.isFinite(v) && v > 0);
  if (valid.length === 0) return [];
  const minLog = Math.log10(Math.min(...valid));
  const maxLog = Math.log10(Math.max(...valid));
  const span = maxLog - minLog;
  const start = span > 0 ? minLog - span * 0.05 : minLog - 0.5;
  const end = span > 0 ? maxLog + span * 0.05 : maxLog + 0.5;
  const pts: [number, number][] = [];
  for (let i = 0; i <= samples; i += 1) {
    const x = Math.pow(10, start + (i / samples) * (end - start));
    const y = evaluateAnchorCurve(anchor.curve_fit_params, x);
    if (y !== null && Number.isFinite(y) && y > 0 && y < 10) {
      pts.push([x, y]);
    }
  }
  return pts;
}
