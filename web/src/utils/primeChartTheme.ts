export const PRIME_COLORS = {
  stageBg: '#12151d',
  hero: '#91afff',
  heroBright: '#c9dbff',
  heroGlow: 'rgba(147, 180, 255, 0.22)',
  candidate: '#91a0b8',
  compareSeries: ['#93b4ff', '#f8fafc', '#6ee7b7', '#fcd34d', '#f472b6', '#7dd3fc'],
  white: '#f8fafc',
  textPrimary: '#e5e7eb',
  textMuted: '#adb7c9',
  textDim: '#929db1',
  spine: 'rgba(255, 255, 255, 0.28)',
  spineSubtle: 'rgba(255, 255, 255, 0.14)',
  gridDotted: 'rgba(255, 255, 255, 0.12)',
  gridSubtle: 'rgba(255, 255, 255, 0.06)',
  threshold: '#efb76a',
  emerald: '#56dbbc',
  rose: '#fda4af',
  tooltipBg: 'rgba(4, 6, 10, 0.96)',
  tooltipBorder: 'rgba(255, 255, 255, 0.14)',
} as const;

export const PRIME_MONO_FONT = 'JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, monospace';
export const PRIME_SANS_FONT = 'Inter, ui-sans-serif, system-ui, -apple-system, sans-serif';

export function chartAreaFill() {
  return {
    type: 'linear',
    x: 0, y: 0, x2: 0, y2: 1,
    colorStops: [
      { offset: 0, color: 'rgba(126, 160, 255, 0.32)' },
      { offset: 1, color: 'rgba(126, 160, 255, 0.015)' },
    ],
  };
}

/** Escape API strings interpolated into ECharts HTML tooltips. */
export function tooltipText(text?: string | null): string {
  return (text ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

/** Format relative compute ratios cleanly like `0.1×`, `0.2×`, `0.5×`, `1×`, `2×`, `5×`, `10×`. */
export function formatRelativeRatio(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return '—';
  if (value >= 10) return `${Math.round(value)}×`;
  if (value >= 1) {
    const rounded = Number(value.toFixed(1));
    return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)}×`;
  }
  if (value >= 0.095) {
    const rounded = Number(value.toFixed(2));
    return `${rounded}×`;
  }
  if (value >= 0.0095) {
    const rounded = Number(value.toFixed(3));
    return `${rounded}×`;
  }
  return `${value.toExponential(0)}×`;
}

/**
 * Format FLOPs ticks cleanly without ugly `1.0e+16` clutter: `1e15`, `2e15`, `5e15`, `1e16`.
 */
export function formatCompactFlops(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return '—';
  const exp = Math.floor(Math.log10(value));
  const mantissa = value / Math.pow(10, exp);
  const rounded = Math.round(mantissa * 10) / 10;
  if (Math.abs(rounded - Math.round(rounded)) < 0.05) {
    const intM = Math.round(rounded);
    if (intM === 10) return `1e${exp + 1}`;
    return `${intM}e${exp}`;
  }
  return `${rounded.toFixed(1)}e${exp}`;
}

/** Format token counts like Prime Intellect curves: `50M`, `200M`, `1B`, `100B`, `1.5T`, `5.5T`. */
export function formatCompactTokens(value: number): string {
  if (!Number.isFinite(value)) return '—';
  if (value === 0) return '0';
  const abs = Math.abs(value);
  const units: [number, string][] = [
    [1e12, 'T'],
    [1e9, 'B'],
    [1e6, 'M'],
    [1e3, 'K'],
  ];
  for (const [scale, suffix] of units) {
    if (abs >= scale) {
      const scaled = value / scale;
      const rounded = Number(scaled.toFixed(abs >= scale * 10 ? 0 : 1));
      return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)}${suffix}`;
    }
  }
  return String(Math.round(value));
}

export interface LogAxisSpec {
  min: number;
  max: number;
  ticks: number[];
}

/**
 * Generate tight, well-padded logarithmic axis bounds and 1-2-5 major ticks
 * (matching Prime Intellect's `0.1×, 0.2×, 0.5×, 1×, 2×, 5×, 10×` tick cadence).
 */
export function generateLog125Ticks(
  minVal: number,
  maxVal: number,
  maxTicks = 9,
): LogAxisSpec {
  const safeMin = Number.isFinite(minVal) && minVal > 0 ? minVal : 1;
  const safeMax = Number.isFinite(maxVal) && maxVal > 0 ? Math.max(maxVal, safeMin) : safeMin * 10;
  const logMin = Math.log10(safeMin);
  const logMax = Math.log10(safeMax);
  const rawSpan = Math.max(logMax - logMin, 0.35);
  const padLeft = Math.max(rawSpan * 0.11, 0.09);
  const padRight = Math.max(rawSpan * 0.14, 0.11);
  const paddedLogMin = logMin - padLeft;
  const paddedLogMax = logMax + padRight;
  const min = Math.pow(10, paddedLogMin);
  const max = Math.pow(10, paddedLogMax);

  const decStart = Math.floor(paddedLogMin) - 1;
  const decEnd = Math.ceil(paddedLogMax) + 1;
  const spanDecades = paddedLogMax - paddedLogMin;

  const multipliers = spanDecades > 4.2 ? [1] : spanDecades > 2.6 ? [1, 2, 5] : [1, 2, 5];
  const buildTicks = (mults: number[]): number[] => {
    const out: number[] = [];
    for (let dec = decStart; dec <= decEnd; dec += 1) {
      const base = Math.pow(10, dec);
      for (const m of mults) {
        const v = Number((m * base).toPrecision(6));
        if (v >= min * 0.999 && v <= max * 1.001) {
          out.push(v);
        }
      }
    }
    return out;
  };

  let ticks = buildTicks(multipliers);
  if (ticks.length > maxTicks) {
    const reduced = buildTicks([1, 5]);
    if (reduced.length >= 3) ticks = reduced;
  }
  if (ticks.length > maxTicks) {
    const powersOnly = buildTicks([1]);
    if (powersOnly.length >= 2) ticks = powersOnly;
  }
  if (ticks.length < 2) {
    const fine = buildTicks([1, 1.5, 2, 3, 5, 7]);
    if (fine.length >= 2) ticks = fine;
  }

  return { min, max, ticks };
}

export interface LinearAxisSpec {
  min: number;
  max: number;
  step: number;
  ticks: number[];
  decimals: number;
}

/**
 * Compute clean, human-readable linear Y-axis bounds and ticks (never awkward `0.301` or `1.514`).
 */
export function computeNiceLinearTicks(
  minVal: number,
  maxVal: number,
  targetCount = 6,
  clampZero = true,
): LinearAxisSpec {
  const safeMin = Number.isFinite(minVal) ? minVal : 0;
  const safeMax = Number.isFinite(maxVal) ? Math.max(maxVal, safeMin) : safeMin + 1;
  const rawSpan = Math.max(safeMax - safeMin, 0.02);
  const paddedMinRaw = clampZero ? Math.max(0, safeMin - rawSpan * 0.14) : safeMin - rawSpan * 0.14;
  const paddedMaxRaw = safeMax + rawSpan * 0.14;
  const paddedSpan = Math.max(paddedMaxRaw - paddedMinRaw, 0.02);

  const roughStep = paddedSpan / Math.max(targetCount - 1, 2);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let niceNorm = 1;
  if (norm <= 1.15) niceNorm = 1;
  else if (norm <= 2.2) niceNorm = 2;
  else if (norm <= 3.0) niceNorm = 2.5;
  else if (norm <= 6.0) niceNorm = 5;
  else niceNorm = 10;

  const step = Number((niceNorm * mag).toPrecision(6));
  const min = Number((Math.floor(paddedMinRaw / step) * step).toPrecision(10));
  const max = Number((Math.ceil(paddedMaxRaw / step) * step).toPrecision(10));
  const clampedMin = clampZero ? Math.max(0, min) : min;

  const ticks: number[] = [];
  const count = Math.min(Math.round((max - clampedMin) / step) + 1, 20);
  for (let i = 0; i < count; i += 1) {
    const v = Number((clampedMin + i * step).toPrecision(10));
    if (v <= max + step * 1e-6) {
      ticks.push(v);
    }
  }

  const decimals = step >= 1 ? 1 : step >= 0.1 ? 2 : step >= 0.01 ? 3 : 4;
  return { min: clampedMin, max, step, ticks, decimals };
}

export type EditorialLabelPosition =
  | 'top'
  | 'bottom'
  | 'right'
  | 'left'
  | 'topRight'
  | 'topLeft'
  | 'bottomRight'
  | 'bottomLeft';

export interface EditorialLabelInput {
  id: string;
  text: string;
  x: number;
  y: number;
  priority: number;
  alwaysShow?: boolean;
  preferredPositions?: EditorialLabelPosition[];
}

export interface EditorialLabelPlacement {
  show: boolean;
  position: EditorialLabelPosition;
  distance: number;
}

interface NormBox {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

function boxesOverlap(a: NormBox, b: NormBox, pad = 0.006): boolean {
  return !(
    a.x1 + pad < b.x0 ||
    a.x0 - pad > b.x1 ||
    a.y1 + pad < b.y0 ||
    a.y0 - pad > b.y1
  );
}

/**
 * Deterministic 2D viewport collision-avoidance label placer for multi-series scatter/line charts.
 * Ensures zero overlapping text labels across separate ECharts series AND keeps labels off data dots.
 */
export function computeEditorialLabelPlacements(
  items: EditorialLabelInput[],
  bounds: {
    xMin: number;
    xMax: number;
    yMin: number;
    yMax: number;
    xLog?: boolean;
    yLog?: boolean;
  },
  allDots: Array<{ x: number; y: number }> = [],
): Map<string, EditorialLabelPlacement> {
  const result = new Map<string, EditorialLabelPlacement>();
  const xLog = bounds.xLog ?? true;
  const yLog = bounds.yLog ?? false;

  const mapX = (v: number): number => {
    const a = xLog ? Math.log10(Math.max(bounds.xMin, 1e-30)) : bounds.xMin;
    const b = xLog ? Math.log10(Math.max(bounds.xMax, 1e-30)) : bounds.xMax;
    const val = xLog ? Math.log10(Math.max(v, 1e-30)) : v;
    return b > a ? (val - a) / (b - a) : 0.5;
  };
  const mapY = (v: number): number => {
    const a = yLog ? Math.log10(Math.max(bounds.yMin, 1e-30)) : bounds.yMin;
    const b = yLog ? Math.log10(Math.max(bounds.yMax, 1e-30)) : bounds.yMax;
    const val = yLog ? Math.log10(Math.max(v, 1e-30)) : v;
    return b > a ? (val - a) / (b - a) : 0.5;
  };

  const normDots = allDots.map((d) => ({ nx: mapX(d.x), ny: mapY(d.y) }));
  const placedBoxes: NormBox[] = [];
  const sorted = [...items].sort((a, b) => b.priority - a.priority);

  const defaultOrder: EditorialLabelPosition[] = [
    'top',
    'right',
    'bottom',
    'left',
    'topRight',
    'topLeft',
    'bottomRight',
    'bottomLeft',
  ];

  const boxHeight = 0.048;
  const charWidth = 0.0074;

  const candidateBox = (
    nx: number,
    ny: number,
    w: number,
    pos: EditorialLabelPosition,
  ): NormBox => {
    const dx = 0.022;
    const dy = 0.032;
    switch (pos) {
      case 'top':
        return { x0: nx - w / 2, x1: nx + w / 2, y0: ny + dy, y1: ny + dy + boxHeight };
      case 'bottom':
        return { x0: nx - w / 2, x1: nx + w / 2, y0: ny - dy - boxHeight, y1: ny - dy };
      case 'right':
        return { x0: nx + dx, x1: nx + dx + w, y0: ny - boxHeight / 2, y1: ny + boxHeight / 2 };
      case 'left':
        return { x0: nx - dx - w, x1: nx - dx, y0: ny - boxHeight / 2, y1: ny + boxHeight / 2 };
      case 'topRight':
        return { x0: nx + dx * 0.8, x1: nx + dx * 0.8 + w, y0: ny + dy * 0.8, y1: ny + dy * 0.8 + boxHeight };
      case 'topLeft':
        return { x0: nx - dx * 0.8 - w, x1: nx - dx * 0.8, y0: ny + dy * 0.8, y1: ny + dy * 0.8 + boxHeight };
      case 'bottomRight':
        return { x0: nx + dx * 0.8, x1: nx + dx * 0.8 + w, y0: ny - dy * 0.8 - boxHeight, y1: ny - dy * 0.8 };
      case 'bottomLeft':
        return { x0: nx - dx * 0.8 - w, x1: nx - dx * 0.8, y0: ny - dy * 0.8 - boxHeight, y1: ny - dy * 0.8 };
    }
  };

  for (const item of sorted) {
    const nx = mapX(item.x);
    const ny = mapY(item.y);
    const w = Math.min(0.32, Math.max(0.06, item.text.length * charWidth + 0.018));
    const order = item.preferredPositions ?? defaultOrder;

    let chosen: EditorialLabelPosition | null = null;
    let chosenBox: NormBox | null = null;

    for (const pos of order) {
      const box = candidateBox(nx, ny, w, pos);
      const inBounds = box.x0 >= 0.005 && box.x1 <= 0.995 && box.y0 >= 0.025 && box.y1 <= 0.975;
      if (!inBounds) continue;
      if (placedBoxes.some((other) => boxesOverlap(box, other))) continue;
      const hitsDot = normDots.some((dot) => {
        if (Math.abs(dot.nx - nx) < 1e-4 && Math.abs(dot.ny - ny) < 1e-4) return false;
        return (
          dot.nx >= box.x0 - 0.014 &&
          dot.nx <= box.x1 + 0.014 &&
          dot.ny >= box.y0 - 0.024 &&
          dot.ny <= box.y1 + 0.024
        );
      });
      if (hitsDot) continue;
      chosen = pos;
      chosenBox = box;
      break;
    }

    if (chosen && chosenBox) {
      placedBoxes.push(chosenBox);
      result.set(item.id, { show: true, position: chosen, distance: 9 });
    } else if (item.alwaysShow) {
      const fallback = order[0] ?? 'bottom';
      placedBoxes.push(candidateBox(nx, ny, w, fallback));
      result.set(item.id, { show: true, position: fallback, distance: 10 });
    } else {
      result.set(item.id, { show: false, position: 'top', distance: 8 });
    }
  }

  return result;
}

/** Shared tooltip styling for Prime editorial charts. */
export function primeTooltipBase(trigger: 'item' | 'axis' = 'item'): Record<string, unknown> {
  return {
    trigger,
    confine: true,
    transitionDuration: 0.08,
    axisPointer: { lineStyle: { color: PRIME_COLORS.textDim, type: 'dashed' } },
    backgroundColor: PRIME_COLORS.tooltipBg,
    borderColor: PRIME_COLORS.tooltipBorder,
    borderWidth: 1,
    padding: [10, 13],
    textStyle: {
      color: PRIME_COLORS.textPrimary,
      fontFamily: PRIME_MONO_FONT,
      fontSize: 12,
      lineHeight: 21,
    },
    extraCssText: 'max-width: min(340px, 90%); white-space: normal; overflow-wrap: anywhere; box-shadow: 0 8px 24px #0005;',
  };
}

/** Shared subtle dark-obsidian slider styling for optional ECharts `dataZoom`. */
export function primeDataZoomSlider(
  overrides: Record<string, unknown>,
): Record<string, unknown> {
  return {
    type: 'slider',
    filterMode: 'none',
    borderColor: 'rgba(255, 255, 255, 0.08)',
    backgroundColor: 'rgba(255, 255, 255, 0.02)',
    fillerColor: 'rgba(147, 180, 255, 0.14)',
    dataBackground: {
      lineStyle: { color: 'rgba(147, 180, 255, 0.25)', width: 1 },
      areaStyle: { color: 'rgba(147, 180, 255, 0.06)' },
    },
    selectedDataBackground: {
      lineStyle: { color: PRIME_COLORS.hero, width: 1 },
      areaStyle: { color: 'rgba(147, 180, 255, 0.14)' },
    },
    handleStyle: {
      color: PRIME_COLORS.hero,
      borderColor: '#000000',
      borderWidth: 1,
    },
    moveHandleStyle: {
      color: 'rgba(147, 180, 255, 0.35)',
    },
    textStyle: {
      color: PRIME_COLORS.textDim,
      fontFamily: PRIME_MONO_FONT,
      fontSize: 9,
    },
    ...overrides,
  };
}

/** ECharts expresses zoom as percentages of the raw data extent, even on a log
 * axis. Center zoom buttons in screen space so the point under the center stays put. */
export function zoomWindow(
  start: number,
  end: number,
  factor: number,
  axis?: { type?: string; min?: number; max?: number },
) {
  const min = axis?.min ?? 0;
  const max = axis?.max ?? 0;
  const log = axis?.type === 'log' && min > 0 && max > min;
  const toScreen = (p: number) => log
    ? Math.log(1 + (max / min - 1) * p / 100) * 100 / Math.log(max / min)
    : p;
  const toData = (p: number) => log
    ? (Math.pow(max / min, p / 100) - 1) * 100 / (max / min - 1)
    : p;
  const left = toScreen(start);
  const right = toScreen(end);
  const width = Math.min(100, Math.max(1, (right - left) * factor));
  const x = Math.max(0, Math.min(100 - width, (left + right - width) / 2));
  return { start: toData(x), end: toData(x + width) };
}
