import { useEffect, useId, useMemo, useRef, type ReactNode } from 'react';
import { Minus, Plus, RotateCcw } from 'lucide-react';
import * as echarts from 'echarts/core';
import type { ECharts, EChartsCoreOption } from 'echarts/core';
import { BarChart, LineChart, ScatterChart } from 'echarts/charts';
import {
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
} from 'echarts/components';
import { LabelLayout } from 'echarts/features';
import { CanvasRenderer } from 'echarts/renderers';
import { zoomWindow } from '../utils/primeChartTheme';

echarts.use([
  BarChart,
  LineChart,
  ScatterChart,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
  LabelLayout,
  CanvasRenderer,
]);

export interface EChartProps {
  option: EChartsCoreOption;
  className?: string;
  height?: number | string;
  ariaLabel?: string;
  testId?: string;
  footer?: ReactNode;
  /** Keep the viewport when only an annotation changes. */
  zoomKey?: string;
  group?: string;
  hideZoomTools?: boolean;
  onPointClick?: (params: { seriesName?: string; value?: unknown; data?: unknown }) => void;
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

/** Connect plots sharing a horizontal axis for synchronized hover and zoom. */
export function useChartGroup() {
  const group = useId();
  useEffect(() => {
    echarts.connect(group);
    return () => echarts.disconnect(group);
  }, [group]);
  return group;
}

export function EChart({
  option,
  className = '',
  height = 360,
  ariaLabel = 'Telemetry chart',
  testId = 'echart-container',
  footer,
  zoomKey,
  group,
  hideZoomTools,
  onPointClick,
  onZrClickY,
}: EChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<ECharts | null>(null);
  const previousZoomKey = useRef<string>(undefined);
  const canvasSupported = useMemo(() => canUseCanvas(), []);
  const seriesCount = getSeriesCount(option);
  const seriesNames = useMemo(() => getSeriesNames(option), [option]);

  useEffect(() => {
    if (!canvasSupported || !containerRef.current) return;

    const chart = echarts.init(containerRef.current, undefined, { renderer: 'canvas' });
    if (group) chart.group = group;
    instanceRef.current = chart;

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => {
        chart.resize();
      });
      observer.observe(containerRef.current);
    }

    const handleResize = () => chart.resize();
    // Repaint axis labels if the first render beat the local fonts.
    void document.fonts?.ready.then(() => {
      if (!chart.isDisposed()) chart.resize();
    });
    window.addEventListener('resize', handleResize);

    return () => {
      window.removeEventListener('resize', handleResize);
      observer?.disconnect();
      chart.dispose();
      instanceRef.current = null;
    };
  }, [canvasSupported, group]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    let next = option;
    if (zoomKey && previousZoomKey.current === zoomKey && Array.isArray(option.dataZoom)) {
      const ranges = chart.getOption().dataZoom as
        Array<{ start: number; end: number }> | undefined;
      next = {
        ...option,
        dataZoom: option.dataZoom.map((zoom, i) => ({
          ...zoom,
          start: ranges?.[i]?.start ?? 0,
          end: ranges?.[i]?.end ?? 100,
        })),
      };
    }
    previousZoomKey.current = zoomKey;
    chart.setOption({ ...next, animation: false }, { notMerge: true });
  }, [option, zoomKey, group]);

  function zoom(factor: number) {
    const chart = instanceRef.current;
    if (!chart) return;
    if (factor === 0) {
      chart.dispatchAction({ type: 'dataZoom', start: 0, end: 100 });
      return;
    }
    const [range] = chart.getOption().dataZoom as Array<{ start: number; end: number }>;
    const axis = Array.isArray(option.xAxis) ? option.xAxis[0] : option.xAxis;
    const window = zoomWindow(range.start, range.end, factor, axis);
    chart.dispatchAction({ type: 'dataZoom', dataZoomIndex: 0, ...window });
  }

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
  }, [onPointClick, onZrClickY, group]);

  const heightStyle = typeof height === 'number' ? `${height}px` : height;

  const plot = !canvasSupported ? (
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
        {seriesCount} series
        {seriesNames.length > 0 ? `: ${seriesNames.slice(0, 6).join(', ')}` : ''}
      </div>
    </div>
  ) : (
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

  if (hideZoomTools || (!Array.isArray(option.dataZoom) && !footer)) return plot;
  return (
    <>
      {plot}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-3 text-xs text-slate-400">
        {footer ?? <span className="hidden sm:block">Ctrl + scroll to zoom · Drag to pan</span>}
        {canvasSupported && (
          <div role="group" aria-label={`${ariaLabel} zoom`} className="ml-auto flex gap-0.5">
            <button
              type="button"
              className="icon-btn"
              title="Zoom out"
              aria-label="Zoom out"
              onClick={() => zoom(1.5)}
            >
              <Minus size={16} />
            </button>
            <button
              type="button"
              className="icon-btn"
              title="Zoom in"
              aria-label="Zoom in"
              onClick={() => zoom(1 / 1.5)}
            >
              <Plus size={16} />
            </button>
            <button
              type="button"
              className="icon-btn"
              title="Reset zoom"
              aria-label="Reset zoom"
              onClick={() => zoom(0)}
            >
              <RotateCcw size={15} />
            </button>
          </div>
        )}
      </div>
    </>
  );
}
