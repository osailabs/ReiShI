import type { EChartsCoreOption } from 'echarts';
import type { FrontierAnchor, FrontierXAxis } from '../../api/types';
import {
  extractAnchorCurvePoints,
  formatBpb,
  formatMultiplier,
  formatSci,
  formatWallclockTick,
  formatXValue,
} from '../../utils/format';
import {
  PRIME_COLORS as palette,
  PRIME_MONO_FONT,
  PRIME_SANS_FONT,
  chartAreaFill,
  formatCompactFlops,
  formatRelativeRatio,
  generateLog125Ticks,
  primeDataZoomSlider,
  primeTooltipBase,
  tooltipText,
} from '../../utils/primeChartTheme';
import { AXIS_LABELS, type FrontierData, type LossScale, type lossBounds } from './data';

interface PlotOptions {
  data: FrontierData;
  axis: FrontierXAxis;
  anchor: FrontierAnchor | null;
  scale: LossScale;
  bounds: ReturnType<typeof lossBounds>;
  target: number;
  relative: boolean;
  sliders: boolean;
  labels: boolean;
}

interface Observation {
  value: [number, number];
  rawX: number;
  title: string;
  subtitle?: string;
  step?: number;
  tokens?: number;
  relativeFlops?: number | null;
}

function observationTooltip(p: Observation, axis: FrontierXAxis, relative: boolean) {
  const ratio = relative ? ` (${formatRelativeRatio(p.value[0])})` : '';
  return [
    `<strong>${tooltipText(p.title)}</strong>`,
    p.subtitle && `<span style="color:${palette.textMuted}">${tooltipText(p.subtitle)}</span>`,
    `Loss <b style="color:${palette.heroBright}">${formatBpb(p.value[1])} BPB</b>`,
    `${AXIS_LABELS[axis]} · ${formatXValue(p.rawX, axis)}${ratio}`,
    p.step != null && `Step ${p.step.toLocaleString()}`,
    p.tokens != null && `Tokens ${formatSci(p.tokens)}`,
    p.relativeFlops != null && `Relative FLOPs · ${formatMultiplier(p.relativeFlops)}`,
  ]
    .filter(Boolean)
    .join('<br/>');
}

export function buildFrontierChart({
  data,
  axis,
  anchor,
  scale,
  bounds,
  target,
  relative,
  sliders,
  labels,
}: PlotOptions): EChartsCoreOption {
  const { runs, leader, external } = data;
  const divisor = relative && leader ? leader.best.x : 1;
  const xs = [
    ...runs.flatMap((r) => r.points.map((p) => p.x)),
    ...external.map((m) => m.pretrain_flops),
  ];
  const xRange = generateLog125Ticks(Math.min(...xs) / divisor, Math.max(...xs) / divisor);
  const series: Record<string, unknown>[] = [];
  const annotation = {
    show: true,
    position: 'top',
    distance: 7,
    color: palette.textPrimary,
    fontFamily: PRIME_SANS_FONT,
    fontSize: 11,
    backgroundColor: palette.stageBg,
    padding: [2, 4],
    borderRadius: 4,
    width: 130,
    overflow: 'truncate',
  };

  for (const run of runs) {
    const leading = leader === run;
    const pareto = run.is_pareto_frontier;
    const color = leading ? palette.hero : pareto ? palette.emerald : palette.candidate;
    const title = [run.experiment_short_code, run.run_id].filter(Boolean).join(' · ');
    const subtitle = [run.eval_suite_id, run.domain].filter(Boolean).join(' · ');
    const points = run.points.map((p) => ({
      value: [p.x / divisor, p.bpb],
      rawX: p.x,
      seriesKey: run.key,
      title,
      subtitle,
      step: p.step,
      tokens: p.tokens_seen,
      ...(p === run.best && labels && !leading && pareto
        ? { label: { ...annotation, formatter: () => run.run_id } }
        : {}),
    }));
    series.push({
      name: title,
      type: 'line',
      data: points,
      symbol: 'circle',
      showSymbol: true,
      symbolSize: points.length > 50 ? 4 : leading ? 9 : pareto ? 8 : 6.5,
      labelLayout: { hideOverlap: true },
      lineStyle: {
        color,
        width: leading ? 3 : pareto ? 2.3 : 1.5,
        type: leading || pareto ? 'solid' : [5, 4],
        opacity: leading || pareto ? 1 : 0.75,
      },
      itemStyle: {
        color: leading || pareto ? color : palette.stageBg,
        borderColor: leading ? palette.heroBright : color,
        borderWidth: 1.5,
      },
      emphasis: { focus: 'series', lineStyle: { width: 3, opacity: 1 } },
      ...(leading && points.length > 1
        ? { areaStyle: { color: chartAreaFill(), origin: 'start' } }
        : {}),
      z: leading ? 9 : pareto ? 6 : 3,
    });
  }

  for (const published of [true, false]) {
    const refs = external.filter((m) => (m.flops_source_type === 'published') === published);
    if (!refs.length) continue;
    series.push({
      name: published ? 'Published FLOPs' : 'Estimated FLOPs',
      type: 'scatter',
      symbol: published ? 'circle' : 'diamond',
      symbolSize: published ? 9 : 11,
      data: refs.map((m) => ({
        value: [m.pretrain_flops / divisor, m.bpb],
        rawX: m.pretrain_flops,
        title: m.model_name,
        subtitle: [m.organization, m.flops_source_type].filter(Boolean).join(' · '),
        relativeFlops: m.relative_flops,
        label: { ...annotation, formatter: () => m.model_name },
      })),
      itemStyle: {
        color: published ? palette.white : palette.stageBg,
        borderColor: palette.white,
        borderWidth: 1.5,
      },
      labelLayout: { hideOverlap: true },
      z: 8,
    });
  }

  const curve = extractAnchorCurvePoints(anchor, xs);
  if (anchor && curve.length) {
    series.push({
      name: 'Anchor',
      type: 'line',
      showSymbol: false,
      data: curve.map(([x, y]) => ({
        value: [x / divisor, y],
        rawX: x,
        title: anchor.version_tag,
      })),
      lineStyle: { color: palette.threshold, width: 1.8, type: [7, 5] },
      z: 4,
    });
  }

  const primary = series[leader ? runs.indexOf(leader) : 0];
  if (primary) {
    const guides: unknown[] = xRange.ticks.map((xAxis) => ({
      xAxis,
      lineStyle: { color: palette.gridSubtle, type: [3, 4] },
    }));
    guides.push({
      yAxis: target,
      lineStyle: { color: palette.hero, width: 1.2, type: [4, 4], opacity: 0.78 },
    });
    if (leader) {
      const x = leader.best.x / divisor;
      guides.push([
        { coord: [x, bounds.min], lineStyle: { color: palette.hero, type: [4, 4], opacity: 0.7 } },
        { coord: [x, leader.best.bpb] },
      ]);
      primary.markPoint = {
        silent: true,
        symbol: 'circle',
        symbolSize: 21,
        data: [
          {
            coord: [x, leader.best.bpb],
            itemStyle: { color: palette.heroGlow, borderColor: palette.hero, borderWidth: 1.5 },
            label: {
              ...annotation,
              width: undefined,
              distance: 6,
              fontWeight: 600,
              formatter: formatBpb(leader.best.bpb),
              color: palette.heroBright,
              backgroundColor: '#263553',
              padding: [4, 7],
              borderRadius: 5,
            },
          },
        ],
      };
    }
    primary.markLine = { silent: true, symbol: 'none', label: { show: false }, data: guides };
  }

  const tick = {
    color: palette.textMuted,
    fontFamily: PRIME_MONO_FONT,
    fontSize: 11,
    margin: 12,
    hideOverlap: true,
  };
  const xName = `${relative ? 'Relative compute (×)' : AXIS_LABELS[axis]}  ·  log scale`;
  return {
    backgroundColor: palette.stageBg,
    grid: { top: 22, left: 52, right: sliders ? 38 : 22, bottom: sliders ? 86 : 65 },
    tooltip: {
      ...primeTooltipBase('item'),
      formatter: ({ data: point }: { data: Observation }) =>
        observationTooltip(point, axis, relative),
    },
    dataZoom: [
      { type: 'inside', xAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'ctrl' },
      { type: 'inside', yAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'shift' },
      ...(sliders
        ? [
            primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 16 }),
            primeDataZoomSlider({ yAxisIndex: 0, right: 4, top: 20, bottom: 86, width: 12 }),
          ]
        : []),
    ],
    xAxis: {
      type: 'log',
      min: xRange.min,
      max: xRange.max,
      name: xName,
      nameLocation: 'middle',
      nameGap: 39,
      nameTextStyle: { color: palette.textMuted, fontFamily: PRIME_SANS_FONT, fontSize: 12 },
      axisLine: { lineStyle: { color: palette.spine } },
      axisTick: { show: true, customValues: xRange.ticks, lineStyle: { color: palette.spine } },
      splitLine: { show: false },
      axisLabel: {
        ...tick,
        customValues: xRange.ticks,
        formatter: relative
          ? formatRelativeRatio
          : axis === 'wallclock'
            ? formatWallclockTick
            : formatCompactFlops,
      },
    },
    yAxis: {
      type: scale === 'log' ? 'log' : 'value',
      min: bounds.min,
      max: bounds.max,
      interval: bounds.step,
      ...(scale === 'log'
        ? { logBase: 2, minorSplitLine: { show: true, lineStyle: { color: palette.gridSubtle } } }
        : {}),
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: palette.gridDotted, type: [3, 4] } },
      axisLabel: {
        ...tick,
        formatter: (v: number) => v.toFixed(bounds.step != null && bounds.step < 0.01 ? 3 : 2),
      },
    },
    series,
  };
}
