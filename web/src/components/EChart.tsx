import { useEffect, useMemo, useRef } from 'react';
import * as echarts from 'echarts';
import type { ECharts, EChartsCoreOption } from 'echarts';

export interface EChartProps {
  option: EChartsCoreOption;
  className?: string;
  height?: number | string;
  ariaLabel?: string;
  testId?: string;
  onPointClick?: (params: {
    seriesName?: string;
    value?: unknown;
    data?: unknown;
  }) => void;
  onZrClickY?: (yValue: number) => void;
}

function canUseCanvas(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return false;
  }
  // JSDOM logs errors on getContext('2d') unless mocked; detect it safely.
  if (typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent)) {
    return false;
  }
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext && canvas.getContext('2d'));
  } catch {
    return false;
  }
}

function getSeriesCount(option: EChartsCoreOption): number {
  const series = (option as { series?: unknown }).series;
  if (Array.isArray(series)) return series.length;
  return series ? 1 : 0;
}

function getSeriesNames(option: EChartsCoreOption): string[] {
  const series = (option as { series?: unknown }).series;
  if (!Array.isArray(series)) return [];
  return series
    .map((item) => {
      if (item && typeof item === 'object' && 'name' in item) {
        return String((item as { name?: unknown }).name ?? '');
      }
      return '';
    })
    .filter(Boolean);
}

export function EChart({
  option,
  className = '',
  height = 360,
  ariaLabel = 'Telemetry chart',
  testId = 'echart-container',
  onPointClick,
  onZrClickY,
}: EChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<ECharts | null>(null);
  const canvasSupported = useMemo(() => canUseCanvas(), []);
  const seriesCount = getSeriesCount(option);
  const seriesNames = useMemo(() => getSeriesNames(option), [option]);

  useEffect(() => {
    if (!canvasSupported || !containerRef.current) return;

    const chart = echarts.init(containerRef.current, undefined, { renderer: 'canvas' });
    instanceRef.current = chart;

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => {
        chart.resize();
      });
      observer.observe(containerRef.current);
    }

    const handleResize = () => chart.resize();
    window.addEventListener('resize', handleResize);

    return () => {
      window.removeEventListener('resize', handleResize);
      observer?.disconnect();
      chart.dispose();
      instanceRef.current = null;
    };
  }, [canvasSupported]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    chart.setOption(option, { notMerge: true, lazyUpdate: false });
  }, [option]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;

    const handleClick = (params: unknown) => {
      if (onPointClick && params && typeof params === 'object') {
        onPointClick(params as { seriesName?: string; value?: unknown; data?: unknown });
      }
    };

    const zr = chart.getZr();
    const handleZrClick = (event: { offsetX: number; offsetY: number }) => {
      if (!onZrClickY) return;
      const pointInPixel = [event.offsetX, event.offsetY];
      if (!chart.containPixel('grid', pointInPixel)) return;
      const coord = chart.convertFromPixel({ seriesIndex: 0 }, pointInPixel);
      if (Array.isArray(coord) && typeof coord[1] === 'number' && Number.isFinite(coord[1])) {
        onZrClickY(coord[1]);
      }
    };

    chart.on('click', handleClick);
    zr.on('click', handleZrClick);

    return () => {
      chart.off('click', handleClick);
      zr.off('click', handleZrClick);
    };
  }, [onPointClick, onZrClickY]);

  const heightStyle = typeof height === 'number' ? `${height}px` : height;

  if (!canvasSupported) {
    return (
      <div
        data-testid={testId}
        data-chart-fallback="true"
        data-chart-series-count={seriesCount}
        aria-label={ariaLabel}
        role="img"
        className={`flex flex-col items-center justify-center rounded-lg border border-slate-800/70 bg-obsidian-950/60 p-4 text-xs text-slate-400 ${className}`}
        style={{ height: heightStyle }}
      >
        <div className="font-mono text-slate-300">{ariaLabel}</div>
        <div className="mt-1 font-mono text-[11px] text-slate-500">
          {seriesCount} series{seriesNames.length > 0 ? `: ${seriesNames.slice(0, 6).join(', ')}` : ''}
        </div>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      data-testid={testId}
      data-chart-series-count={seriesCount}
      aria-label={ariaLabel}
      role="img"
      className={`w-full ${className}`}
      style={{ height: heightStyle }}
    />
  );
}
