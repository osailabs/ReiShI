/**
 * Prime Intellect-inspired editorial scientific chart theme utilities for ECharts.
 *
 * Pure pitch-black `#000000` plot stages, luminous periwinkle-ice `#93b4ff` primary
 * trajectories, vertical scanline curtain fills, ultra-subtle dotted gridlines, and
 * high-contrast crisp white typography.
 */

export const PRIME_COLORS = {
  stageBg: '#000000',
  hero: '#93b4ff',
  heroBright: '#bfd2ff',
  heroGlow: 'rgba(147, 180, 255, 0.24)',
  secondaryPareto: ['#93b4ff', '#7dd3fc', '#6ee7b7', '#c4b5fd'],
  candidate: [
    'rgba(148, 163, 184, 0.55)',
    'rgba(100, 116, 139, 0.52)',
    'rgba(147, 180, 255, 0.42)',
    'rgba(125, 211, 252, 0.42)',
  ],
  compareSeries: ['#93b4ff', '#f8fafc', '#6ee7b7', '#fcd34d', '#f472b6', '#7dd3fc'],
  white: '#f8fafc',
  textPrimary: '#e5e7eb',
  textMuted: '#9ca3af',
  textDim: '#6b7280',
  spine: 'rgba(255, 255, 255, 0.24)',
  gridDotted: 'rgba(255, 255, 255, 0.11)',
  gridSubtle: 'rgba(255, 255, 255, 0.06)',
  threshold: '#fcd34d',
  emerald: '#6ee7b7',
  rose: '#fda4af',
  tooltipBg: 'rgba(6, 7, 10, 0.96)',
  tooltipBorder: 'rgba(255, 255, 255, 0.14)',
} as const;

export const PRIME_MONO_FONT = 'JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, monospace';

/**
 * Create a crisp vertical-line curtain pattern (`CanvasPattern` source) matching
 * Prime Intellect's vertical scanline area fill under hero scaling curves.
 * Safely degrades to a clean vertical linear gradient in non-canvas / JSDOM environments.
 */
export function createVerticalCurtainFill(
  strokeRgba = 'rgba(147, 180, 255, 0.24)',
  spacingPx = 5,
): Record<string, unknown> {
  if (
    typeof document !== 'undefined' &&
    !(typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent))
  ) {
    try {
      const tile = document.createElement('canvas');
      tile.width = spacingPx;
      tile.height = 180;
      const ctx = tile.getContext('2d');
      if (ctx) {
        const grad = ctx.createLinearGradient(0, 0, 0, tile.height);
        grad.addColorStop(0, strokeRgba);
        grad.addColorStop(0.75, 'rgba(147, 180, 255, 0.10)');
        grad.addColorStop(1, 'rgba(147, 180, 255, 0.02)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 1, tile.height);
        return {
          image: tile,
          repeat: 'repeat',
        };
      }
    } catch {
      // Fall through to gradient fill.
    }
  }

  return {
    type: 'linear',
    x: 0,
    y: 0,
    x2: 0,
    y2: 1,
    colorStops: [
      { offset: 0, color: 'rgba(147, 180, 255, 0.24)' },
      { offset: 0.75, color: 'rgba(147, 180, 255, 0.08)' },
      { offset: 1, color: 'rgba(147, 180, 255, 0.01)' },
    ],
  };
}

/** Format relative compute ratios cleanly like `0.1×`, `0.5×`, `1×`, `2×`, `10×`, `50×`. */
export function formatRelativeRatio(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return '—';
  if (value >= 10) return `${Math.round(value)}×`;
  if (value >= 1) {
    const rounded = Number(value.toFixed(1));
    return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)}×`;
  }
  if (value >= 0.1) return `${Number(value.toFixed(2))}×`;
  return `${value.toExponential(0)}×`;
}

/** Shared tooltip styling for Prime editorial charts. */
export function primeTooltipBase(trigger: 'item' | 'axis' = 'item'): Record<string, unknown> {
  return {
    trigger,
    backgroundColor: PRIME_COLORS.tooltipBg,
    borderColor: PRIME_COLORS.tooltipBorder,
    borderWidth: 1,
    padding: [10, 12],
    textStyle: {
      color: PRIME_COLORS.textPrimary,
      fontFamily: PRIME_MONO_FONT,
      fontSize: 11,
      lineHeight: 17,
    },
    extraCssText: 'box-shadow: 0 12px 32px rgba(0, 0, 0, 0.65); backdrop-filter: blur(8px);',
  };
}

/** Shared subtle dark-obsidian slider styling for interactive ECharts `dataZoom`. */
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
