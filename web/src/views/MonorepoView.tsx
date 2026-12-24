import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsCoreOption } from 'echarts';
import { LineChart, SlidersHorizontal } from 'lucide-react';
import { reishiApi } from '../api/client';
import type { CapabilityThreshold, MonorepoPoint, MonorepoViewResponse } from '../api/types';
import { EChart } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge } from '../components/StatusBadges';
import { formatBpb, formatShortDate, formatTimestamp } from '../utils/format';
import {
  PRIME_COLORS,
  PRIME_MONO_FONT,
  computeNiceLinearTicks,
  createVerticalCurtainFill,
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

function compactRunTick(pt: MonorepoPoint, idx: number): string {
  const short = pt.run_id
    .replace(/^frontier-a2-/, '')
    .replace(/^exp000/, 'e')
    .replace(/^exp/, 'e')
    .replace(/-50m$/, '');
  return short.length > 14 ? `${short.slice(0, 13)}…` : short || `#${idx + 1}`;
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
    });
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
      outlierPoints,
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

    const categories = pts.map((p, idx) => compactRunTick(p, idx));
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
                  itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 2.2 },
                }
              : {
                  symbolSize: 5.5,
                  itemStyle: {
                    color: '#000000',
                    borderColor: 'rgba(147, 180, 255, 0.55)',
                    borderWidth: 1.4,
                  },
                }),
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);

    const bestEvalPoint =
      evalSeries.length > 0
        ? evalSeries.reduce((best, cur) =>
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
          formatter: formatThresholdLabel(th),
          position: 'insideStartTop',
          distance: 6,
          color: PRIME_COLORS.threshold,
          backgroundColor: 'rgba(0, 0, 0, 0.84)',
          padding: [2, 6],
          borderRadius: 2,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 10,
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
              `<strong style="color:#f8fafc">${meta.shortCode ? `${meta.shortCode} · ` : ''}${meta.runId}</strong>`,
            );
            lines.push(
              `<span style="color:#9ca3af">${formatTimestamp(meta.ts)}${meta.isPareto ? ' · ★ Pareto' : ''}${meta.status === 'failed' ? ' · FAILED' : ''}</span>`,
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
              `Gen Gap: <span style="color:#6ee7b7">${meta.gap >= 0 ? '+' : ''}${meta.gap.toFixed(4)} nats</span>`,
            );
          }
          return lines.join('<br/>');
        },
      },
      legend: {
        top: 2,
        right: 12,
        itemGap: 18,
        textStyle: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
      },
      grid: {
        top: 38,
        left: 64,
        right: showSliders ? 36 : 24,
        bottom: showSliders ? 84 : useSeq ? 64 : 52,
      },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
        { type: 'inside', yAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'shift' },
        ...(showSliders
          ? [
              primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 14 }),
              primeDataZoomSlider({ yAxisIndex: 0, right: 6, top: 38, bottom: 84, width: 11 }),
            ]
          : []),
      ],
      xAxis: useSeq
        ? {
            type: 'category',
            data: categories,
            boundaryGap: true,
            name: 'CHRONOLOGICAL CHECKPOINTS',
            nameLocation: 'middle',
            nameGap: 42,
            nameTextStyle: {
              color: PRIME_COLORS.textMuted,
              fontSize: 10,
              fontFamily: PRIME_MONO_FONT,
              letterSpacing: 1.2,
            },
            axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
            axisTick: { show: true, length: 5, alignWithLabel: true, lineStyle: { color: PRIME_COLORS.spine } },
            splitLine: { show: false },
            axisLabel: {
              color: PRIME_COLORS.textMuted,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 10,
              rotate: categories.length > 10 ? 28 : 0,
              margin: 10,
            },
          }
        : {
            type: 'time',
            name: 'DATE / TIME',
            nameLocation: 'middle',
            nameGap: 30,
            nameTextStyle: {
              color: PRIME_COLORS.textMuted,
              fontSize: 10,
              fontFamily: PRIME_MONO_FONT,
              letterSpacing: 1.2,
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
          name: 'pretrain_log_ppl',
          type: 'line',
          data: pretrainSeries,
          smooth: false,
          symbol: 'circle',
          symbolSize: 5.5,
          lineStyle: { color: 'rgba(248, 250, 252, 0.58)', width: 1.5, type: [4, 4] },
          itemStyle: { color: '#000000', borderColor: 'rgba(248, 250, 252, 0.8)', borderWidth: 1.5 },
          z: 5,
        },
        {
          name: 'eval_log_ppl',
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
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 2 },
          areaStyle: {
            color: createVerticalCurtainFill('rgba(147, 180, 255, 0.22)', 4),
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
                      formatter: `${bestEvalPoint.runId} (${Number(bestEvalPoint.value[1]).toFixed(4)})`,
                      color: PRIME_COLORS.heroBright,
                      backgroundColor: 'rgba(0, 0, 0, 0.86)',
                      padding: [2, 6],
                      borderRadius: 3,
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
                  lineStyle: { color: PRIME_COLORS.threshold, type: [2, 5], width: 1.15, opacity: 0.72 },
                  data: markLineData,
                }
              : undefined,
          z: 8,
        },
      ],
    };
  }, [data, focusedAnalysis, xMode, yScale, showSliders]);

  // Synchronized Prime-style Generalization Gap delta panel (inspired by Prime Intellect Fig 4)
  const gapOption = useMemo<EChartsCoreOption | null>(() => {
    const pts = focusedAnalysis.displayPoints;
    if (pts.length === 0) return null;
    const useSeq = xMode === 'sequence';
    const categories = pts.map((p, idx) => compactRunTick(p, idx));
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
            `<strong style="color:#f8fafc">${item.data?.runId ?? ''}</strong>`,
            `Eval − Pretrain: <span style="color:#93b4ff">${g >= 0 ? '+' : ''}${g.toFixed(4)} nats</span>`,
          ].join('<br/>');
        },
      },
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
              color: PRIME_COLORS.textDim,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 9.5,
              rotate: categories.length > 10 ? 28 : 0,
              margin: 8,
            },
          }
        : {
            type: 'time',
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
          name: 'generalization_gap',
          type: 'line',
          data: gapData,
          smooth: false,
          symbol: 'circle',
          symbolSize: 6.5,
          lineStyle: { color: PRIME_COLORS.hero, width: 2 },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 1.9 },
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
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="telemetry-panel p-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                Latest Generalization Gap
              </div>
              <div className="mt-1.5 font-mono text-xl font-semibold text-cyan-300 tabular-nums">
                {summary.latestGap !== null && Number.isFinite(summary.latestGap)
                  ? `${summary.latestGap >= 0 ? '+' : ''}${summary.latestGap.toFixed(4)}`
                  : '—'}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-500">
                as of {formatShortDate(summary.latestTs)}
              </div>
            </div>
            <div className="telemetry-panel p-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                Best Eval Log-PPL
              </div>
              <div className="mt-1.5 font-mono text-xl font-semibold text-emerald-300 tabular-nums">
                {formatBpb(summary.bestEval, 4)}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-500">lower is better</div>
            </div>
            <div className="telemetry-panel p-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                Pareto Frontier Points
              </div>
              <div className="mt-1.5 font-mono text-xl font-semibold text-slate-100 tabular-nums">
                {summary.paretoCount} / {data.points.length}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-500">
                runs evaluated on monorepo
              </div>
            </div>
            <div className="telemetry-panel p-4">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                Capability Thresholds
              </div>
              <div className="mt-1.5 font-mono text-xl font-semibold text-amber-300 tabular-nums">
                {summary.thresholdCount}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-500">
                calibrated target bands
              </div>
            </div>
          </div>

          <div className="prime-chart-stage space-y-5 p-6">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="prime-axis-kicker">
                  LOG-PPL PROGRESSION ↓ {yScale === 'log' ? '· LOG SCALE' : ''}
                </div>
                <h2 className="mt-1 text-lg font-medium tracking-tight text-white">
                  Monorepo Progression — pretrain_log_ppl vs. eval_log_ppl
                </h2>
                <p className="prime-editorial-caption mt-0.5">
                  Chronological evaluation progression against calibrated capability thresholds.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  aria-pressed={paretoOnly}
                  onClick={() => setParetoOnly((prev) => !prev)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-[10px] transition ${
                    paretoOnly
                      ? 'border-[#93b4ff]/60 bg-[#93b4ff]/15 text-[#c9dbff]'
                      : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/25'
                  }`}
                >
                  {paretoOnly ? 'Pareto Only' : 'All Runs'}
                </button>
                <div className="flex items-center gap-0.5 rounded-md border border-white/10 bg-white/[0.03] p-0.5 font-mono text-[10px]">
                  {(
                    [
                      ['sequence', 'Sequence'],
                      ['time', 'Timeline'],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setXMode(mode)}
                      className={`rounded px-2 py-0.5 transition ${
                        xMode === mode
                          ? 'bg-[#93b4ff]/20 text-[#c9dbff]'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-0.5 rounded-md border border-white/10 bg-white/[0.03] p-0.5 font-mono text-[10px]">
                  {(
                    [
                      ['focused', 'Focused Y'],
                      ['full', 'Full Y'],
                      ['log', 'Log Y'],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setYScale(mode)}
                      className={`rounded px-2 py-0.5 transition ${
                        yScale === mode
                          ? 'bg-[#93b4ff]/20 text-[#c9dbff]'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => setShowSliders((prev) => !prev)}
                  aria-pressed={showSliders}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 font-mono text-[10px] transition ${
                    showSliders
                      ? 'border-[#93b4ff]/50 bg-[#93b4ff]/15 text-[#c9dbff]'
                      : 'border-white/10 bg-white/[0.03] text-slate-400 hover:border-white/25 hover:text-slate-200'
                  }`}
                >
                  <SlidersHorizontal className="h-3 w-3" />
                  Sliders
                </button>
                {summary.latestGap !== null && (
                  <Badge tone={summary.latestGap <= 0.15 ? 'emerald' : 'amber'}>
                    gap: {summary.latestGap >= 0 ? '+' : ''}
                    {summary.latestGap.toFixed(4)}
                  </Badge>
                )}
              </div>
            </div>

            {yScale === 'focused' && focusedAnalysis.outlierPoints.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2 font-mono text-[11px] text-slate-300">
                <span>
                  Focused Y omits{' '}
                  <span className="text-[#c9dbff]">
                    {focusedAnalysis.outlierPoints.length} high-PPL / failed{' '}
                    {focusedAnalysis.outlierPoints.length === 1 ? 'outlier' : 'outliers'}
                  </span>{' '}
                  ({focusedAnalysis.outlierPoints.map((p) => p.run_id).join(', ')}) so the core
                  progression and threshold bands remain readable.
                </span>
                <button
                  type="button"
                  onClick={() => setYScale('log')}
                  className="shrink-0 rounded border border-[#93b4ff]/40 bg-[#93b4ff]/10 px-2 py-0.5 text-[10px] text-[#c9dbff] hover:bg-[#93b4ff]/20"
                >
                  Show all (Log Y)
                </button>
              </div>
            )}

            <EChart
              option={chartOption}
              height={460}
              ariaLabel="Monorepo log-PPL progression chart"
              testId="monorepo-chart"
            />

            {gapOption && (
              <div className="border-t border-white/[0.08] pt-4">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="inline-block h-2 w-2 rounded-full bg-[#93b4ff]" />
                    <span className="prime-axis-kicker">
                      GENERALIZATION GAP · EVAL − PRETRAIN (NATS)
                    </span>
                  </div>
                  <span className="font-mono text-[10px] text-slate-500">
                    dashed line = 0.00 (zero gap)
                  </span>
                </div>
                <EChart
                  option={gapOption}
                  height={210}
                  ariaLabel="Monorepo generalization gap chart"
                  testId="monorepo-gap-chart"
                />
              </div>
            )}
          </div>

          <div className="telemetry-panel overflow-hidden">
            <div className="border-b border-slate-800 px-4 py-3 text-xs font-semibold text-slate-200">
              Recorded Monorepo Checkpoints ({data.points.length})
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 bg-obsidian-950/70 font-mono text-[10px] uppercase text-slate-400">
                  <tr>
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
