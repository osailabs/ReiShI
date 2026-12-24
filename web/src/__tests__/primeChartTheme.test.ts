import { describe, expect, it } from 'vitest';
import {
  computeEditorialLabelPlacements,
  computeNiceLinearTicks,
  formatCompactFlops,
  formatCompactTokens,
  formatRelativeRatio,
  generateLog125Ticks,
  zoomWindow,
} from '../utils/primeChartTheme';

describe('Prime Intellect editorial chart math & layout helpers', () => {
  it('keeps the center of the visible compute range fixed on logarithmic zoom', () => {
    const axis = { type: 'log', min: 1e15, max: 1e17 };
    const range = zoomWindow(0, 100, 0.5, axis);
    const valueAt = (p: number) => axis.min + (axis.max - axis.min) * p / 100;
    expect(Math.log10(valueAt(range.start))).toBeCloseTo(15.5);
    expect(Math.log10(valueAt(range.end))).toBeCloseTo(16.5);
    expect(zoomWindow(0, 100, 0.5)).toEqual({ start: 25, end: 75 });
  });

  it('generates clean 1-2-5 log ticks with balanced padding', () => {
    const spec = generateLog125Ticks(1.317e15, 4.41e16);
    expect(spec.min).toBeLessThan(1.317e15);
    expect(spec.max).toBeGreaterThan(4.41e16);
    expect(spec.ticks).toContain(2e15);
    expect(spec.ticks).toContain(5e15);
    expect(spec.ticks).toContain(1e16);
    expect(spec.ticks).toContain(2e16);
    expect(spec.ticks).toContain(5e16);
    expect(spec.ticks.length).toBeGreaterThanOrEqual(4);
    expect(spec.ticks.length).toBeLessThanOrEqual(9);
  });

  it('computes clean rounded linear Y ticks without jagged boundary decimals', () => {
    const spec = computeNiceLinearTicks(0.9418, 1.1294, 6);
    expect(spec.min).toBeLessThan(0.9418);
    expect(spec.max).toBeGreaterThan(1.1294);
    expect(spec.step).toBe(0.05);
    expect(spec.ticks).toEqual([0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2]);
  });

  it('formats compact FLOPs, tokens, and relative compute ratios cleanly', () => {
    expect(formatCompactFlops(1e15)).toBe('1e15');
    expect(formatCompactFlops(2e16)).toBe('2e16');
    expect(formatCompactFlops(5e16)).toBe('5e16');
    expect(formatCompactTokens(50_000_000)).toBe('50M');
    expect(formatCompactTokens(1_500_000_000_000)).toBe('1.5T');
    expect(formatRelativeRatio(0.1)).toBe('0.1×');
    expect(formatRelativeRatio(1)).toBe('1×');
    expect(formatRelativeRatio(20)).toBe('20×');
  });

  it('prevents overlapping labels when multiple Pareto runs cluster tightly at identical FLOPs', () => {
    const dots = [
      { x: 7.38e15, y: 0.9418 },
      { x: 1.278e16, y: 1.1011 },
      { x: 1.278e16, y: 1.1005 },
    ];
    const placements = computeEditorialLabelPlacements(
      [
        {
          id: 'hero',
          text: 'cpt90s-arm3-fullstack',
          x: 7.38e15,
          y: 0.9418,
          priority: 1000,
          alwaysShow: true,
        },
        {
          id: 'attn2',
          text: 'attn-a2-gaussian-lens-50m',
          x: 1.278e16,
          y: 1.1011,
          priority: 300,
        },
        {
          id: 'attn3',
          text: 'attn-a3-deltanet-hybrid-50m',
          x: 1.278e16,
          y: 1.1005,
          priority: 290,
        },
      ],
      { xMin: 1e15, xMax: 6e16, yMin: 0.9, yMax: 1.2, xLog: true, yLog: false },
      dots,
    );

    expect(placements.get('hero')?.show).toBe(true);
    const a2 = placements.get('attn2');
    const a3 = placements.get('attn3');
    // Tightly clustered runs at identical FLOPs & ~0.0006 BPB separation must never collide top-on-top
    if (a2?.show && a3?.show) {
      expect(a2.position).not.toBe(a3.position);
    }
  });
});
