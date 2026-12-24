import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsCoreOption } from 'echarts';
import { LineChart, SlidersHorizontal } from 'lucide-react';
import { reishiApi } from '../api/client';
import type { CapabilityThreshold, MonorepoPoint, MonorepoViewResponse } from '../api/types';
import { EChart, useChartGroup } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge } from '../components/StatusBadges';
import { formatBpb, formatShortDate, formatTimestamp } from '../utils/format';
import {
  PRIME_COLORS,
  PRIME_MONO_FONT,
  PRIME_SANS_FONT,
  tooltipText,
  computeNiceLinearTicks,
  chartAreaFill,
  primeDataZoomSlider,
  primeTooltipBase,
} from '../utils/primeChartTheme';

interface MonorepoViewProps {
  refreshToken: number;
}

function formatThresholdLabel(th: CapabilityThreshold): string {
  const numStr = th.target_value.toFixed(2);
  if (th.label.includes(numStr) || th.label.includes(th.target_value.toFixed(1))) {
    return th.label;
  }
  return `${th.label} (${th.target_value.toFixed(2)})`;
}

export function MonorepoView({ refreshToken }: MonorepoViewProps) {
  const [data, setData] = useState<MonorepoViewResponse | null>(() =>
    reishiApi.peekCache<MonorepoViewResponse>('/api/views/monorepo'),
  );
  const [loading, setLoading] = useState<boolean>(
    () => reishiApi.peekCache<MonorepoViewResponse>('/api/views/monorepo') === null,
  );
  const [error, setError] = useState<string | null>(null);
  const [yScale, setYScale] = useState<'focused' | 'full' | 'log'>('focused');
  const [xMode, setXMode] = useState<'sequence' | 'time'>('sequence');
  const [paretoOnly, setParetoOnly] = useState(false);
  const group = useChartGroup();
  const [showSliders, setShowSliders] = useState(false);

  const fetchData = useCallback(async () => {
    if (reishiApi.peekCache<MonorepoViewResponse>('/api/views/monorepo') === null) {
      setLoading(true);
    }
    setError(null);
    try {
      const res = await reishiApi.getMonorepoView();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchData();
  }, [fetchData, refreshToken]);

  const sortedPoints = useMemo(() => {
    if (!data) return [];
    return [...data.points].sort((a, b) => {
      const diff = new Date(a.ts).getTime() - new Date(b.ts).getTime();
      if (diff !== 0) return diff;
      return a.run_id.localeCompare(b.run_id);
    }).map((point, i) => ({ ...point, checkpoint: i + 1 }));
  }, [data]);

  // Compute robust focused Y bounds around the main progression + capability thresholds
  // so diverged/failed runs (e.g. 9.1 nats) or OOD zeroshot spikes don't crush the progression.
  const focusedAnalysis = useMemo(() => {
    const basePoints = paretoOnly
      ? sortedPoints.filter((p) => p.is_pareto_frontier)
      : sortedPoints;
    const validAll = basePoints.filter((p) => p.status !== 'failed');
    const pool = validAll.length > 0 ? validAll : basePoints;

    const evalVals = pool
      .map((p) => p.eval_log_ppl)
      .filter((v): v is number => v !== null && Number.isFinite(v) && v > 0)
      .sort((a, b) => a - b);
    const preVals = pool
      .map((p) => p.pretrain_log_ppl)
      .filter((v): v is number => v !== null && Number.isFinite(v) && v > 0)
      .sort((a, b) => a - b);
    const thVals = (data?.capability_thresholds ?? [])
      .map((t) => t.target_value)
      .filter((v) => Number.isFinite(v) && v > 0);

    if (evalVals.length === 0 && preVals.length === 0) {
      return {
        displayPoints: basePoints,
        outlierPoints: [] as MonorepoPoint[],
        ySpec: null,
        upperCutoff: Infinity,
      };
    }

    const q25 = evalVals[Math.floor((evalVals.length - 1) * 0.25)] ?? preVals[0] ?? 1.5;
    const q75 = evalVals[Math.floor((evalVals.length - 1) * 0.75)] ?? evalVals[evalVals.length - 1] ?? 2.5;
    const iqr = Math.max(q75 - q25, 0.25);
    const thMax = thVals.length > 0 ? Math.max(...thVals) : q75;
    const upperCutoff = Math.max(q75 + 2.2 * iqr, thMax + 0.45);

    const isOutlier = (p: MonorepoPoint): boolean => {
      if (p.status === 'failed') return true;
      if (p.eval_log_ppl !== null && p.eval_log_ppl > upperCutoff) return true;
      return false;
    };

    const outlierPoints = basePoints.filter(isOutlier);
    const inlierPoints =
      yScale === 'focused' && outlierPoints.length > 0 && basePoints.length > outlierPoints.length
        ? basePoints.filter((p) => !isOutlier(p))
        : basePoints;

    const visibleVals: number[] = [];
    for (const p of inlierPoints) {
      if (p.eval_log_ppl !== null && Number.isFinite(p.eval_log_ppl)) visibleVals.push(p.eval_log_ppl);
      if (p.pretrain_log_ppl !== null && Number.isFinite(p.pretrain_log_ppl)) {
        visibleVals.push(p.pretrain_log_ppl);
      }
    }
    if (yScale === 'focused') {
      for (const tv of thVals) visibleVals.push(tv);
    }

    const minV = visibleVals.length > 0 ? Math.min(...visibleVals) : 1.0;
    const maxV = visibleVals.length > 0 ? Math.max(...visibleVals) : 3.0;
    const ySpec = yScale === 'log' ? null : computeNiceLinearTicks(minV, maxV, 6, true);

    return {
      displayPoints: inlierPoints,
      outlierPoints: inlierPoints === basePoints ? [] : outlierPoints,
      ySpec,
      upperCutoff,
    };
  }, [data, sortedPoints, paretoOnly, yScale]);

  const summary = useMemo(() => {
    if (!data || sortedPoints.length === 0) return null;
    const latest = sortedPoints[sortedPoints.length - 1];
    const evalValues = sortedPoints
      .filter((p) => p.status !== 'failed')
      .map((p) => p.eval_log_ppl)
      .filter((v): v is number => v !== null && Number.isFinite(v));
    const bestEval = evalValues.length > 0 ? Math.min(...evalValues) : null;
    const paretoCount = sortedPoints.filter((p) => p.is_pareto_frontier).length;
    return {
      latestGap: latest.generalization_gap_log_ppl,
      latestTs: latest.ts,
      bestEval,
      paretoCount,
      thresholdCount: data.capability_thresholds.length,
    };
  }, [data, sortedPoints]);

  const chartOption = useMemo<EChartsCoreOption>(() => {
    const pts = focusedAnalysis.displayPoints;
    if (!data || pts.length === 0) return {};

    const categories = pts.map(p => `#${p.checkpoint}`);
    const useSeq = xMode === 'sequence';

    const pretrainSeries = pts
      .map((p, idx) => {
        if (p.pretrain_log_ppl === null) return null;
        return {
          value: useSeq ? [idx, p.pretrain_log_ppl] : [p.ts, p.pretrain_log_ppl],
          runId: p.run_id,
          shortCode: p.experiment_short_code,
          ts: p.ts,
          isPareto: p.is_pareto_frontier,
          status: p.status ?? 'completed',
          gap: p.generalization_gap_log_ppl,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);

    const evalSeries = pts
      .map((p, idx) => {
        if (p.eval_log_ppl === null) return null;
        const isFailed = p.status === 'failed';
        return {
          value: useSeq ? [idx, p.eval_log_ppl] : [p.ts, p.eval_log_ppl],
          runId: p.run_id,
          shortCode: p.experiment_short_code,
          ts: p.ts,
          isPareto: p.is_pareto_frontier,
          status: p.status ?? 'completed',
          gap: p.generalization_gap_log_ppl,
          ...(isFailed
            ? {
                symbol: 'path://M-4,-4 L4,4 M4,-4 L-4,4',
                symbolSize: 10,
                itemStyle: { color: PRIME_COLORS.rose, borderColor: PRIME_COLORS.rose, borderWidth: 2 },
              }
            : p.is_pareto_frontier
              ? {
                  symbolSize: 8,
                  itemStyle: { color: PRIME_COLORS.stageBg, borderColor: PRIME_COLORS.hero, borderWidth: 2.2 },
                }
              : {
                  symbolSize: 5.5,
                  itemStyle: {
                    color: PRIME_COLORS.stageBg,
                    borderColor: 'rgba(147, 180, 255, 0.55)',
                    borderWidth: 1.4,
                  },
                }),
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);

    const eligible = evalSeries.filter(p => p.status !== 'failed');
    const bestEvalPoint =
      eligible.length > 0
        ? eligible.reduce((best, cur) =>
            Number(cur.value[1]) < Number(best.value[1]) ? cur : best,
          )
        : null;

    const ySpec = focusedAnalysis.ySpec;
    const markLineData = data.capability_thresholds
      .filter((th) => {
        if (!ySpec) return true;
        return th.target_value >= ySpec.min && th.target_value <= ySpec.max;
      })
      .map((th) => ({
        yAxis: th.target_value,
        name: th.label,
        label: {
          formatter: `Target · ${th.target_value.toFixed(2)}`,
          position: 'insideEndTop',
          distance: 6,
          color: PRIME_COLORS.threshold,
          backgroundColor: PRIME_COLORS.stageBg,
          padding: [2, 6],
          borderRadius: 2,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 11,
        },
      }));

    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: {
        ...primeTooltipBase('axis'),
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : [params];
          const first = items[0] as {
            data?: {
              runId?: string;
              shortCode?: string | null;
              ts?: string;
              status?: string;
              isPareto?: boolean;
              gap?: number | null;
            };
          };
          const meta = first?.data;
          const lines: string[] = [];
          if (meta?.runId) {
            lines.push(
              `<strong style="color:#f8fafc">${meta.shortCode ? `${tooltipText(meta.shortCode)} · ` : ''}${tooltipText(meta.runId)}</strong>`,
            );
            lines.push(
              `<span style="color:#9ca3af">${tooltipText(formatTimestamp(meta.ts))}${meta.isPareto ? ' · Pareto' : ''}${meta.status === 'failed' ? ' · FAILED' : ''}</span>`,
            );
          }
          for (const raw of items) {
            const p = raw as { seriesName?: string; value?: unknown[]; color?: string };
            const yv = Array.isArray(p.value) ? Number(p.value[1]) : Number.NaN;
            if (Number.isFinite(yv)) {
              lines.push(
                `<span style="color:${p.color ?? '#93b4ff'}">●</span> ${p.seriesName}: <strong style="color:#f8fafc">${yv.toFixed(4)}</strong>`,
              );
            }
          }
          if (meta?.gap !== undefined && meta.gap !== null && Number.isFinite(meta.gap)) {
            lines.push(
              `Generalization gap: <span style="color:#6ee7b7">${meta.gap >= 0 ? '+' : ''}${meta.gap.toFixed(4)} nats</span>`,
            );
          }
          return lines.join('<br/>');
        },
      },
      legend: {
        top: 2,
        right: 12,
        itemGap: 18,
        textStyle: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_SANS_FONT, fontSize: 12 },
      },
      grid: {
        top: 38,
        left: 64,
        right: showSliders ? 36 : 24,
        bottom: showSliders ? 84 : useSeq ? 64 : 52,
      },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'ctrl' },
        ...(showSliders
          ? [
              primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 14 }),
            ]
          : []),
      ],
      xAxis: useSeq
        ? {
            type: 'category',
            data: categories,
            boundaryGap: true,
            name: 'Checkpoint number',
            nameLocation: 'middle',
            nameGap: 35,
            nameTextStyle: {
              color: PRIME_COLORS.textMuted,
              fontSize: 12,
              fontFamily: PRIME_SANS_FONT,
            },
            axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
            axisTick: { show: true, length: 5, alignWithLabel: true, lineStyle: { color: PRIME_COLORS.spine } },
            splitLine: { show: false },
            axisLabel: {
              color: PRIME_COLORS.textMuted,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 10,
              hideOverlap: true,
              margin: 10,
            },
          }
        : {
            type: 'time',
            min: new Date(pts[0].ts).getTime(),
            max: new Date(pts[pts.length - 1].ts).getTime(),
            name: 'Evaluation time',
            nameLocation: 'middle',
            nameGap: 30,
            nameTextStyle: {
              color: PRIME_COLORS.textMuted,
              fontSize: 12,
              fontFamily: PRIME_SANS_FONT,
            },
            axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
            axisTick: { show: true, length: 5, lineStyle: { color: PRIME_COLORS.spine } },
            splitLine: { show: false },
            axisLabel: {
              color: PRIME_COLORS.textMuted,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 10.5,
              margin: 10,
            },
          },
      yAxis: {
        type: yScale === 'log' ? 'log' : 'value',
        scale: true,
        ...(ySpec ? { min: ySpec.min, max: ySpec.max } : {}),
        axisLine: { show: false },
        axisTick: {
          show: true,
          length: 4,
          ...(ySpec ? { customValues: ySpec.ticks } : {}),
          lineStyle: { color: PRIME_COLORS.spine },
        },
        splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
        axisLabel: {
          ...(ySpec ? { customValues: ySpec.ticks } : {}),
          color: PRIME_COLORS.textMuted,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 11,
          margin: 12,
          formatter: (val: number) => val.toFixed(2),
        },
      },
      series: [
        {
          name: 'Pretraining',
          type: 'line',
          data: pretrainSeries,
          smooth: false,
          symbol: 'circle',
          symbolSize: 5.5,
          lineStyle: { color: PRIME_COLORS.emerald, width: 1.8, type: [5, 4] },
          itemStyle: { color: PRIME_COLORS.stageBg, borderColor: PRIME_COLORS.emerald, borderWidth: 1.5 },
          z: 5,
        },
        {
          name: 'Evaluation',
          type: 'line',
          data: evalSeries,
          smooth: false,
          symbol: 'circle',
          symbolSize: 7,
          lineStyle: {
            color: PRIME_COLORS.hero,
            width: 2.5,
            shadowBlur: 12,
            shadowColor: 'rgba(147, 180, 255, 0.30)',
          },
          itemStyle: { color: PRIME_COLORS.stageBg, borderColor: PRIME_COLORS.hero, borderWidth: 2 },
          areaStyle: {
            color: chartAreaFill(),
            origin: 'start',
          },
          markPoint: bestEvalPoint
            ? {
                silent: true,
                animation: false,
                data: [
                  {
                    coord: bestEvalPoint.value,
                    symbol: 'circle',
                    symbolSize: 22,
                    itemStyle: {
                      color: PRIME_COLORS.heroGlow,
                      borderColor: PRIME_COLORS.hero,
                      borderWidth: 1.7,
                    },
                    label: {
                      show: true,
                      position: 'bottom',
                      distance: 10,
                      formatter: `Best · ${Number(bestEvalPoint.value[1]).toFixed(4)}`,
                      color: PRIME_COLORS.heroBright,
                      backgroundColor: '#263553',
                      padding: [4, 7],
                      borderRadius: 5,
                      fontFamily: PRIME_MONO_FONT,
                      fontSize: 10,
                    },
                  },
                ],
              }
            : undefined,
          markLine:
            markLineData.length > 0
              ? {
                  silent: true,
                  symbol: 'none',
                  animation: false,
                  lineStyle: { color: PRIME_COLORS.threshold, type: [4, 5], width: 1.15, opacity: 0.75 },
                  data: markLineData,
                }
              : undefined,
          z: 8,
        },
      ],
    };
  }, [data, focusedAnalysis, xMode, yScale, showSliders]);

  // Align both plots to the same checkpoint indices, including runs without a reported gap.
  const gapOption = useMemo<EChartsCoreOption | null>(() => {
    const pts = focusedAnalysis.displayPoints;
    if (pts.length === 0) return null;
    const useSeq = xMode === 'sequence';
    const categories = pts.map(p => `#${p.checkpoint}`);
    const gapData = pts
      .map((p, idx) => {
        if (p.generalization_gap_log_ppl === null || !Number.isFinite(p.generalization_gap_log_ppl)) {
          return null;
        }
        return {
          value: useSeq ? [idx, p.generalization_gap_log_ppl] : [p.ts, p.generalization_gap_log_ppl],
          runId: p.run_id,
          ts: p.ts,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);
    if (gapData.length === 0) return null;

    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: {
        ...primeTooltipBase('axis'),
        formatter: (params: unknown) => {
          const item = (Array.isArray(params) ? params[0] : params) as {
            data?: { runId?: string; ts?: string; value?: unknown[] };
          };
          const g = Array.isArray(item?.data?.value) ? Number(item.data.value[1]) : Number.NaN;
          if (!Number.isFinite(g)) return '';
          return [
            `<strong style="color:#f8fafc">${tooltipText(item.data?.runId)}</strong>`,
            `Eval − Pretrain: <span style="color:#93b4ff">${g >= 0 ? '+' : ''}${g.toFixed(4)} nats</span>`,
          ].join('<br/>');
        },
      },
      dataZoom: [{ type: 'inside', xAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'ctrl' }],
      grid: { top: 18, left: 64, right: showSliders ? 36 : 24, bottom: useSeq ? 54 : 40 },
      xAxis: useSeq
        ? {
            type: 'category',
            data: categories,
            boundaryGap: true,
            axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
            axisTick: { show: true, length: 4, alignWithLabel: true, lineStyle: { color: PRIME_COLORS.spine } },
            splitLine: { show: false },
            axisLabel: {
              color: PRIME_COLORS.textMuted,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 11,
              hideOverlap: true,
              margin: 8,
            },
          }
        : {
            type: 'time',
            min: new Date(pts[0].ts).getTime(),
            max: new Date(pts[pts.length - 1].ts).getTime(),
            axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
            axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
            splitLine: { show: false },
            axisLabel: { color: PRIME_COLORS.textDim, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
          },
      yAxis: {
        type: 'value',
        scale: true,
        axisLine: { show: false },
        axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
        splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
        axisLabel: {
          color: PRIME_COLORS.textMuted,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 10,
          margin: 12,
          formatter: (val: number) => `${val >= 0 ? '+' : ''}${val.toFixed(2)}`,
        },
      },
      series: [
        {
          name: 'Generalization gap',
          type: 'line',
          data: gapData,
          smooth: false,
          symbol: 'circle',
          symbolSize: 6.5,
          lineStyle: { color: PRIME_COLORS.hero, width: 2 },
          itemStyle: { color: PRIME_COLORS.stageBg, borderColor: PRIME_COLORS.hero, borderWidth: 1.9 },
          areaStyle: {
            color: 'rgba(147, 180, 255, 0.12)',
            origin: 0,
          },
          markLine: {
            silent: true,
            symbol: 'none',
            animation: false,
            lineStyle: { color: 'rgba(255, 255, 255, 0.32)', type: [3, 4], width: 1 },
            data: [{ yAxis: 0, label: { show: false } }],
          },
        },
      ],
    };
  }, [focusedAnalysis, xMode, showSliders]);

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={fetchData} />}

      {loading && !data ? (
        <div className="telemetry-panel flex h-80 items-center justify-center font-mono text-xs text-slate-400">
          Loading monorepo progression…
        </div>
      ) : data && data.points.length === 0 ? (
        <EmptyState
          icon={<LineChart className="h-5 w-5" />}
          title="No Monorepo Log-PPL Evaluations Recorded"
          description="Time-series progression comparing pretrain_log_ppl vs. eval_log_ppl and capability thresholds will appear once runs report monorepo evaluation metrics."
          commandHint="reishi ingest --help"
        />
      ) : data && summary ? (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            {[
              ['Best evaluation', formatBpb(summary.bestEval), 'Log-PPL · lower is better'],
              ['Latest gap', summary.latestGap != null
                ? `${summary.latestGap >= 0 ? '+' : ''}${summary.latestGap.toFixed(4)}` : '—',
                `Nats · ${formatShortDate(summary.latestTs)}`],
              ['Pareto checkpoints', `${summary.paretoCount} / ${data.points.length}`, 'Across all evaluations'],
              ['Capability targets', summary.thresholdCount, 'Calibrated thresholds'],
            ].map(([label, value, detail]) => (
              <div key={label} className="telemetry-panel p-4">
                <p className="text-xs font-medium text-slate-300">{label}</p>
                <div className="my-1 text-2xl font-semibold tracking-tight text-slate-50 tabular-nums">{value}</div>
                <p className="text-xs text-slate-400">{detail}</p>
              </div>
            ))}
          </div>

          <div className="prime-chart-stage p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <h2 className="section-title">Pretraining and evaluation loss</h2>
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" aria-pressed={paretoOnly} onClick={() => setParetoOnly(!paretoOnly)}
                  className="telemetry-btn-secondary aria-pressed:text-emerald-300">
                  {paretoOnly ? 'Pareto Only' : 'All Runs'}
                </button>
                <div role="group" aria-label="Checkpoint order" className="segmented">
                  {(['sequence', 'time'] as const).map(mode => (
                    <button key={mode} type="button" aria-pressed={xMode === mode} onClick={() => setXMode(mode)}>
                      {mode === 'sequence' ? 'Sequence' : 'Timeline'}
                    </button>
                  ))}
                </div>
                <div role="group" aria-label="Loss scale" className="segmented">
                  {(['focused', 'full', 'log'] as const).map(mode => (
                    <button key={mode} type="button" aria-pressed={yScale === mode} onClick={() => setYScale(mode)}>
                      {mode === 'focused' ? 'Focused' : mode === 'full' ? 'Full range' : 'Log scale'}
                    </button>
                  ))}
                </div>
                <button type="button" onClick={() => setShowSliders(!showSliders)}
                  aria-label="Show zoom slider" title="Show zoom slider" aria-pressed={showSliders} className="icon-btn">
                  <SlidersHorizontal size={16} />
                </button>
              </div>
            </div>

            {focusedAnalysis.outlierPoints.length > 0 && (
              <div className="mb-3 flex flex-wrap items-baseline gap-2 text-xs text-slate-400">
                <details>
                  <summary className="cursor-pointer hover:text-slate-100">
                    {focusedAnalysis.outlierPoints.length} failed or high-loss checkpoints hidden
                  </summary>
                  <p className="mt-2 max-w-xl font-mono text-[12px] leading-relaxed">
                    {focusedAnalysis.outlierPoints.map(p => p.run_id).join(', ')}
                  </p>
                </details>
                <button type="button" className="text-[#abc1ff] hover:underline" onClick={() => setYScale('full')}>Show all</button>
              </div>
            )}
            {focusedAnalysis.displayPoints.some(p => p.eval_log_ppl != null || p.pretrain_log_ppl != null) ? (
              <>
                <EChart option={chartOption} group={group} height="clamp(320px, 46vh, 480px)"
                  ariaLabel="Monorepo log-PPL progression chart" testId="monorepo-chart"
                  footer={data.capability_thresholds.length ? (
                    <details className="text-xs">
                      <summary className="cursor-pointer hover:text-white">Capability targets · Log-PPL in nats</summary>
                      <ul className="mt-2 space-y-1">
                        {data.capability_thresholds.map(th => (
                          <li key={th.threshold_id} className="text-[#efb76a]">{formatThresholdLabel(th)}</li>
                        ))}
                      </ul>
                    </details>
                  ) : <span>Log-PPL in nats</span>} />
                {gapOption && (
                  <div className="mt-4 border-t border-white/[0.08] pt-4">
                    <h3 className="text-sm font-medium">Generalization gap</h3>
                    <p className="mb-2 mt-1 text-xs text-slate-400">Evaluation minus pretraining loss in nats. The dashed line marks zero.</p>
                    <EChart option={gapOption} group={group} hideZoomTools height={200}
                      ariaLabel="Monorepo generalization gap chart" testId="monorepo-gap-chart" />
                  </div>
                )}
              </>
            ) : (
              <EmptyState title="No matching checkpoints" description="No loss values are available for the current selection."
                action={paretoOnly && <button type="button" className="telemetry-btn-secondary" onClick={() => setParetoOnly(false)}>Show all runs</button>} />
            )}
          </div>

          <div className="telemetry-panel overflow-hidden">
            <div className="border-b border-slate-800 px-4 py-3 text-xs font-semibold text-slate-200">
              Recorded checkpoints ({data.points.length})
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 bg-obsidian-950/70 font-mono text-[10px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5">#</th>
                    <th className="px-4 py-2.5">Timestamp</th>
                    <th className="px-4 py-2.5">Run</th>
                    <th className="px-4 py-2.5">Exp</th>
                    <th className="px-4 py-2.5 text-right">Pretrain Log-PPL</th>
                    <th className="px-4 py-2.5 text-right">Eval Log-PPL</th>
                    <th className="px-4 py-2.5 text-right">Eval BPB</th>
                    <th className="px-4 py-2.5 text-right">Gen Gap</th>
                    <th className="px-4 py-2.5">Frontier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono text-[11px] tabular-nums">
                  {sortedPoints.map((pt) => (
                    <tr key={`${pt.run_id}-${pt.ts}`} className="hover:bg-obsidian-850/60">
                      <td className="px-4 py-2 text-slate-400">{pt.checkpoint}</td>
                      <td className="px-4 py-2 text-slate-400">{formatTimestamp(pt.ts)}</td>
                      <td className="px-4 py-2 text-slate-200">
                        {pt.run_id}
                        {pt.status === 'failed' && (
                          <span className="ml-2 text-[10px] text-rose-400">[failed]</span>
                        )}
                      </td>
                      <td className="px-4 py-2 text-cyan-300">
                        {pt.experiment_short_code ?? '—'}
                      </td>
                      <td className="px-4 py-2 text-right text-sky-300">
                        {formatBpb(pt.pretrain_log_ppl, 4)}
                      </td>
                      <td className="px-4 py-2 text-right text-emerald-300">
                        {formatBpb(pt.eval_log_ppl, 4)}
                      </td>
                      <td className="px-4 py-2 text-right text-slate-300">
                        {formatBpb(pt.eval_bpb, 4)}
                      </td>
                      <td className="px-4 py-2 text-right text-amber-200">
                        {pt.generalization_gap_log_ppl !== null
                          ? `${pt.generalization_gap_log_ppl >= 0 ? '+' : ''}${pt.generalization_gap_log_ppl.toFixed(4)}`
                          : '—'}
                      </td>
                      <td className="px-4 py-2">
                        {pt.is_pareto_frontier ? (
                          <Badge tone="emerald">pareto</Badge>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
