import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsCoreOption } from 'echarts';
import { Crosshair, Filter, Layers, Maximize2, Minimize2, Search, TrendingDown, X } from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  EXPERIMENT_AXES,
  type ExperimentItem,
  type FrontierInternalSeries,
  type FrontierViewResponse,
  type FrontierXAxis,
} from '../api/types';
import { EChart } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, NoveltyBadge, VerdictBadge } from '../components/StatusBadges';
import {
  computeIsoLossCrosshair,
  extractAnchorCurvePoints,
  formatBpb,
  formatMultiplier,
  formatSci,
  formatTimestamp,
  formatXValue,
} from '../utils/format';

interface FrontierViewProps {
  refreshToken: number;
}

const AXIS_LABELS: Record<FrontierXAxis, string> = {
  direct_flops: 'Direct FLOPs',
  all_in_flops: 'All-In FLOPs',
  wallclock: 'Wallclock GPU-hrs',
};

const PARETO_COLORS = ['#22d3ee', '#34d399', '#38bdf8', '#a78bfa'];
const CANDIDATE_COLORS = ['#64748b', '#475569', '#60a5fa', '#818cf8'];

export function FrontierView({ refreshToken }: FrontierViewProps) {
  const [xAxis, setXAxis] = useState<FrontierXAxis>('direct_flops');
  const [suiteInput, setSuiteInput] = useState('');
  const [evalSuiteId, setEvalSuiteId] = useState('');
  const [data, setData] = useState<FrontierViewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isoLossBpb, setIsoLossBpb] = useState<number | null>(null);
  const [waterfallMode, setWaterfallMode] = useState<'both' | 'flop' | 'wallclock'>('both');
  const [waterfallScale, setWaterfallScale] = useState<'dual' | 'log'>('dual');
  const [yAxisMode, setYAxisMode] = useState<'auto_tight' | 'full' | 'log'>('auto_tight');
  const [tallCharts, setTallCharts] = useState(false);
  const [frontierOnly, setFrontierOnly] = useState(false);
  const [axisFilter, setAxisFilter] = useState('');
  const [clickMode, setClickMode] = useState<'crosshair' | 'inspect'>('crosshair');
  const [inspectedRun, setInspectedRun] = useState<FrontierInternalSeries | null>(null);
  const [inspectedExp, setInspectedExp] = useState<ExperimentItem | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);

  const openExperimentInspector = useCallback(async (run: FrontierInternalSeries) => {
    setInspectedRun(run);
    setInspectedExp(null);
    setInspectError(null);
    if (!run.experiment_short_code) {
      setInspectLoading(false);
      return;
    }
    setInspectLoading(true);
    try {
      const exp = await reishiApi.getExperiment(run.experiment_short_code);
      setInspectedExp(exp);
    } catch (err) {
      setInspectError(err instanceof Error ? err.message : String(err));
    } finally {
      setInspectLoading(false);
    }
  }, []);

  const closeExperimentInspector = useCallback(() => {
    setInspectedRun(null);
    setInspectedExp(null);
    setInspectError(null);
  }, []);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await reishiApi.getFrontierView({
        evalSuiteId: evalSuiteId || undefined,
        xAxis,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [evalSuiteId, xAxis]);

  useEffect(() => {
    void fetchData();
  }, [fetchData, refreshToken]);

  const filteredSeries = useMemo(() => {
    if (!data) return [];
    return data.internal_series.filter((run) => {
      if (frontierOnly && !run.is_pareto_frontier) return false;
      if (axisFilter && run.axis !== axisFilter) return false;
      return true;
    });
  }, [data, frontierOnly, axisFilter]);

  const availableAxes = useMemo(() => {
    const axes = new Set<string>(EXPERIMENT_AXES);
    if (data) {
      for (const s of data.internal_series) {
        if (s.axis) axes.add(s.axis);
      }
    }
    return Array.from(axes);
  }, [data]);

  const bpbStats = useMemo(() => {
    if (!data) return null;
    const values: number[] = [];
    for (const s of filteredSeries) {
      for (const p of s.points) {
        if (Number.isFinite(p.bpb) && p.bpb > 0) values.push(p.bpb);
      }
    }
    if (xAxis !== 'wallclock') {
      for (const m of data.external_models) {
        if (m.bpb !== null && Number.isFinite(m.bpb) && m.bpb > 0) values.push(m.bpb);
      }
    }
    if (values.length === 0) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const min = sorted[0];
    const max = sorted[sorted.length - 1];
    const median = sorted[Math.floor((sorted.length - 1) * 0.5)];
    const p90 = sorted[Math.floor((sorted.length - 1) * 0.9)];
    return { min, max, median, p90 };
  }, [data, filteredSeries, xAxis]);

  const bpbRange = bpbStats ? { min: bpbStats.min, max: bpbStats.max } : null;

  useEffect(() => {
    if (!bpbStats) {
      setIsoLossBpb(null);
      return;
    }
    setIsoLossBpb((prev) => {
      if (prev !== null && prev >= bpbStats.min && prev <= bpbStats.max) {
        return prev;
      }
      return Number(bpbStats.median.toFixed(4));
    });
  }, [bpbStats]);

  const isoCrosshair = useMemo(() => {
    if (!data || isoLossBpb === null) return null;
    return computeIsoLossCrosshair(
      isoLossBpb,
      filteredSeries,
      data.active_anchor,
      data.external_models,
      xAxis,
    );
  }, [data, filteredSeries, isoLossBpb, xAxis]);

  const frontierOption = useMemo<EChartsCoreOption>(() => {
    if (!data) return {};
    const allX: number[] = [];
    const series: Record<string, unknown>[] = [];

    let paretoIdx = 0;
    let candidateIdx = 0;

    for (const run of filteredSeries) {
      const pts = run.points
        .filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.bpb))
        .sort((a, b) => a.x - b.x)
        .map((p) => {
          allX.push(p.x);
          return {
            value: [p.x, p.bpb],
            runId: run.run_id,
            experimentShortCode: run.experiment_short_code,
            step: p.step,
            tokensSeen: p.tokens_seen,
            wallclock: p.wallclock_gpu_hours,
            ts: p.ts,
          };
        });
      if (pts.length === 0) continue;

      const baseLabel = run.experiment_short_code
        ? `${run.experiment_short_code} · ${run.run_id}`
        : run.run_id;
      const label =
        evalSuiteId === '__all__' && run.eval_suite_id
          ? `${baseLabel} [${run.eval_suite_id}]`
          : baseLabel;
      const color = run.is_pareto_frontier
        ? PARETO_COLORS[paretoIdx++ % PARETO_COLORS.length]
        : CANDIDATE_COLORS[candidateIdx++ % CANDIDATE_COLORS.length];

      series.push({
        name: label,
        type: 'line',
        data: pts,
        showSymbol: pts.length <= 12,
        symbolSize: run.is_pareto_frontier ? 7 : 5,
        smooth: false,
        lineStyle: {
          color,
          width: run.is_pareto_frontier ? 2.8 : 1.5,
          type: run.is_pareto_frontier ? 'solid' : 'dashed',
          opacity: run.is_pareto_frontier ? 1 : 0.72,
        },
        itemStyle: { color },
        z: run.is_pareto_frontier ? 5 : 2,
      });
    }

    if (xAxis !== 'wallclock') {
      const publishedData = data.external_models
        .filter((m) => m.bpb !== null && m.pretrain_flops > 0 && m.flops_source_type === 'published')
        .map((m) => {
          allX.push(m.pretrain_flops);
          return {
            name: m.model_name,
            value: [m.pretrain_flops, m.bpb],
            organization: m.organization,
            sourceType: m.flops_source_type,
            relativeFlops: m.relative_flops,
          };
        });

      if (publishedData.length > 0) {
        series.push({
          name: 'External (published FLOPs)',
          type: 'scatter',
          symbol: 'diamond',
          symbolSize: 12,
          data: publishedData,
          itemStyle: { color: '#f59e0b', borderColor: '#fef3c7', borderWidth: 1 },
          label: {
            show: true,
            position: 'top',
            formatter: (p: { data?: { name?: string } }) => p.data?.name ?? '',
            color: '#fcd34d',
            fontSize: 10,
          },
          z: 8,
        });
      }

      const estimatedData = data.external_models
        .filter((m) => m.bpb !== null && m.pretrain_flops > 0 && m.flops_source_type !== 'published')
        .map((m) => {
          allX.push(m.pretrain_flops);
          return {
            name: m.model_name,
            value: [m.pretrain_flops, m.bpb],
            organization: m.organization,
            sourceType: m.flops_source_type,
            relativeFlops: m.relative_flops,
          };
        });

      if (estimatedData.length > 0) {
        series.push({
          name: 'External (estimated FLOPs)',
          type: 'scatter',
          symbol: 'triangle',
          symbolSize: 11,
          data: estimatedData,
          itemStyle: { color: '#fb7185', borderColor: '#ffe4e6', borderWidth: 1 },
          label: {
            show: true,
            position: 'top',
            formatter: (p: { data?: { name?: string } }) => p.data?.name ?? '',
            color: '#fda4af',
            fontSize: 10,
          },
          z: 7,
        });
      }
    }

    const anchorCurve = extractAnchorCurvePoints(data.active_anchor, allX);
    if (anchorCurve.length > 0) {
      series.push({
        name: `Anchor (${data.active_anchor?.version_tag ?? 'active'})`,
        type: 'line',
        data: anchorCurve,
        showSymbol: false,
        smooth: true,
        lineStyle: {
          color: '#e2e8f0',
          width: 1.8,
          type: 'dotted',
          opacity: 0.85,
        },
        itemStyle: { color: '#e2e8f0' },
        z: 4,
      });
    }

    if (isoLossBpb !== null && series.length > 0) {
      series[0] = {
        ...series[0],
        markLine: {
          silent: true,
          symbol: 'none',
          lineStyle: {
            color: '#22d3ee',
            type: 'dashed',
            width: 1.4,
            opacity: 0.8,
          },
          label: {
            show: true,
            position: 'insideEndTop',
            formatter: `Iso-loss ${isoLossBpb.toFixed(4)} BPB`,
            color: '#67e8f9',
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: 10,
          },
          data: [{ yAxis: isoLossBpb }],
        },
      };
    }

    const computeYBounds = (): { min?: number; max?: number } => {
      if (!bpbStats || yAxisMode === 'log') return {};
      const upperBase =
        yAxisMode === 'auto_tight' && bpbStats.max > bpbStats.p90 * 1.6
          ? bpbStats.p90
          : bpbStats.max;
      const span = Math.max(upperBase - bpbStats.min, 0.04);
      const pad = span * 0.12;
      return {
        min: Number(Math.max(0, bpbStats.min - pad).toFixed(4)),
        max: Number((upperBase + pad).toFixed(4)),
      };
    };
    const yBounds = computeYBounds();

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item',
        backgroundColor: '#0b1018',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
        formatter: (params: unknown) => {
          const p = params as {
            seriesName?: string;
            value?: number[];
            data?: {
              name?: string;
              organization?: string;
              sourceType?: string;
              step?: number;
              tokensSeen?: number;
              relativeFlops?: number | null;
            };
          };
          const val = p.value ?? [];
          const xText = formatXValue(val[0], xAxis);
          const yText = formatBpb(val[1], 4);
          if (p.data?.organization) {
            return [
              `<strong>${p.data.name ?? p.seriesName}</strong>`,
              `${p.data.organization} (${p.data.sourceType})`,
              `${AXIS_LABELS[xAxis]}: ${xText}`,
              `BPB: ${yText}`,
              p.data.relativeFlops != null ? `Relative FLOPs: ${formatMultiplier(p.data.relativeFlops)}` : '',
            ]
              .filter(Boolean)
              .join('<br/>');
          }
          return [
            `<strong>${p.seriesName}</strong>`,
            `${AXIS_LABELS[xAxis]}: ${xText}`,
            `BPB: ${yText}`,
            p.data?.step !== undefined ? `Step: ${p.data.step.toLocaleString()}` : '',
            p.data?.tokensSeen !== undefined ? `Tokens: ${formatSci(p.data.tokensSeen, 2)}` : '',
          ]
            .filter(Boolean)
            .join('<br/>');
        },
      },
      legend: {
        type: 'scroll',
        bottom: 4,
        itemGap: 14,
        textStyle: { color: '#94a3b8', fontSize: 11 },
        pageIconColor: '#22d3ee',
        pageTextStyle: { color: '#94a3b8' },
      },
      grid: { top: 48, left: 76, right: 56, bottom: 112 },
      dataZoom: [
        {
          type: 'inside',
          xAxisIndex: 0,
          filterMode: 'none',
        },
        {
          type: 'inside',
          yAxisIndex: 0,
          filterMode: 'none',
          zoomOnMouseWheel: 'shift',
        },
        {
          type: 'slider',
          xAxisIndex: 0,
          bottom: 36,
          height: 18,
          filterMode: 'none',
          borderColor: '#1e293b',
          backgroundColor: '#0b1018',
          fillerColor: 'rgba(34, 211, 238, 0.16)',
          handleStyle: { color: '#22d3ee', borderColor: '#22d3ee' },
          textStyle: { color: '#64748b', fontSize: 9 },
        },
        {
          type: 'slider',
          yAxisIndex: 0,
          right: 8,
          top: 48,
          bottom: 112,
          width: 16,
          filterMode: 'none',
          borderColor: '#1e293b',
          backgroundColor: '#0b1018',
          fillerColor: 'rgba(34, 211, 238, 0.16)',
          handleStyle: { color: '#22d3ee', borderColor: '#22d3ee' },
          textStyle: { color: '#64748b', fontSize: 9 },
        },
      ],
      xAxis: {
        type: 'log',
        name: AXIS_LABELS[xAxis],
        nameLocation: 'middle',
        nameGap: 32,
        nameTextStyle: { color: '#94a3b8', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' },
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
        axisLabel: {
          color: '#94a3b8',
          fontFamily: 'JetBrains Mono, monospace',
          fontSize: 10,
          formatter: (val: number) => (xAxis === 'wallclock' ? `${val}` : formatSci(val, 1)),
        },
      },
      yAxis: {
        type: yAxisMode === 'log' ? 'log' : 'value',
        name: 'BPB ↓',
        nameGap: 14,
        nameTextStyle: { color: '#94a3b8', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' },
        scale: true,
        ...(yBounds.min !== undefined ? { min: yBounds.min } : {}),
        ...(yBounds.max !== undefined ? { max: yBounds.max } : {}),
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
        axisLabel: {
          color: '#94a3b8',
          fontFamily: 'JetBrains Mono, monospace',
          fontSize: 10,
          formatter: (val: number) => val.toFixed(3),
        },
      },
      series,
    };
  }, [data, filteredSeries, xAxis, isoLossBpb, evalSuiteId, bpbStats, yAxisMode]);

  const waterfallOption = useMemo<EChartsCoreOption>(() => {
    if (!data || data.waterfall.length === 0) return {};
    const sorted = [...data.waterfall].sort((a, b) => a.generation_seq - b.generation_seq);
    const labels = sorted.map((w) => `G${w.generation_seq}: ${w.label}`);
    const useDualAxis = waterfallScale === 'dual';
    const barAxisIndex = useDualAxis ? 1 : 0;
    const series: Record<string, unknown>[] = [];

    if (waterfallMode === 'both' || waterfallMode === 'flop') {
      series.push(
        {
          name: 'Incremental M_FLOP',
          type: 'bar',
          yAxisIndex: barAxisIndex,
          data: sorted.map((w) => w.incremental_m_flop),
          itemStyle: { color: '#06b6d4', borderRadius: [4, 4, 0, 0] },
          barMaxWidth: 32,
          barGap: '20%',
          label: {
            show: true,
            position: 'top',
            formatter: (p: { value?: unknown }) =>
              typeof p.value === 'number' ? `${p.value.toFixed(2)}×` : '',
            color: '#67e8f9',
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: 10,
          },
        },
        {
          name: 'Cumulative M_FLOP',
          type: 'line',
          yAxisIndex: 0,
          data: sorted.map((w) => w.cumulative_m_flop),
          lineStyle: { color: '#22d3ee', width: 2.5 },
          itemStyle: { color: '#22d3ee' },
          symbolSize: 8,
        },
      );
    }

    if (waterfallMode === 'both' || waterfallMode === 'wallclock') {
      series.push(
        {
          name: 'Incremental M_wallclock',
          type: 'bar',
          yAxisIndex: barAxisIndex,
          data: sorted.map((w) => w.incremental_m_wallclock),
          itemStyle: { color: '#10b981', borderRadius: [4, 4, 0, 0] },
          barMaxWidth: 32,
          label: {
            show: true,
            position: 'top',
            formatter: (p: { value?: unknown }) =>
              typeof p.value === 'number' ? `${p.value.toFixed(2)}×` : '',
            color: '#6ee7b7',
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: 10,
          },
        },
        {
          name: 'Cumulative M_wallclock',
          type: 'line',
          yAxisIndex: 0,
          data: sorted.map((w) => w.cumulative_m_wallclock),
          lineStyle: { color: '#34d399', width: 2.5, type: 'dashed' },
          itemStyle: { color: '#34d399' },
          symbolSize: 8,
        },
      );
    }

    const yAxisConfig = useDualAxis
      ? [
          {
            type: 'value',
            name: 'Cumulative (×)',
            nameGap: 14,
            nameTextStyle: { color: '#cbd5e1', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' },
            axisLine: { lineStyle: { color: '#334155' } },
            splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
            axisLabel: {
              color: '#94a3b8',
              fontFamily: 'JetBrains Mono, monospace',
              fontSize: 10,
              formatter: (val: number) => `${val}×`,
            },
          },
          {
            type: 'value',
            name: 'Incremental (×)',
            nameGap: 14,
            nameTextStyle: { color: '#67e8f9', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' },
            axisLine: { lineStyle: { color: '#334155' } },
            splitLine: { show: false },
            axisLabel: {
              color: '#67e8f9',
              fontFamily: 'JetBrains Mono, monospace',
              fontSize: 10,
              formatter: (val: number) => `${val}×`,
            },
          },
        ]
      : {
          type: 'log',
          name: 'Multiplier (×, log)',
          nameGap: 14,
          min: 0.8,
          nameTextStyle: { color: '#94a3b8', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' },
          axisLine: { lineStyle: { color: '#334155' } },
          splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
          axisLabel: {
            color: '#94a3b8',
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: 10,
            formatter: (val: number) => `${val}×`,
          },
        };

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0b1018',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
      },
      legend: {
        bottom: 4,
        itemGap: 16,
        textStyle: { color: '#94a3b8', fontSize: 11 },
      },
      grid: { top: 48, left: 68, right: useDualAxis ? 68 : 32, bottom: 96 },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: {
          color: '#cbd5e1',
          fontSize: 10,
          interval: 0,
          width: 150,
          overflow: 'break',
          lineHeight: 14,
        },
      },
      yAxis: yAxisConfig,
      series,
    };
  }, [data, waterfallMode, waterfallScale]);

  const isEmpty =
    !loading &&
    data !== null &&
    data.internal_series.length === 0 &&
    data.external_models.length === 0;

  return (
    <div className="space-y-5">
      {/* Header Controls */}
      <div className="telemetry-panel flex flex-wrap items-center justify-between gap-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1">
            {(['direct_flops', 'all_in_flops', 'wallclock'] as FrontierXAxis[]).map((axis) => (
              <button
                key={axis}
                type="button"
                onClick={() => setXAxis(axis)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  xAxis === axis
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-obsidian-800 hover:text-slate-200'
                }`}
              >
                {AXIS_LABELS[axis]}
              </button>
            ))}
          </div>

          <form
            className="flex items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              setIsoLossBpb(null);
              setEvalSuiteId(suiteInput.trim());
            }}
          >
            <Filter className="h-3.5 w-3.5 text-slate-500" />
            {data?.available_eval_suites && data.available_eval_suites.length > 0 ? (
              <select
                value={evalSuiteId || data.eval_suite_id}
                onChange={(e) => {
                  const next = e.target.value;
                  setIsoLossBpb(null);
                  setEvalSuiteId(next);
                  setSuiteInput(next === '__all__' ? '' : next);
                }}
                aria-label="Evaluation suite selector"
                className="telemetry-input font-mono text-xs"
              >
                {data.available_eval_suites.map((suite) => (
                  <option key={suite} value={suite}>
                    {suite}
                  </option>
                ))}
                <option value="__all__">All suites (separate lines)</option>
              </select>
            ) : (
              <>
                <input
                  type="text"
                  value={suiteInput}
                  onChange={(e) => setSuiteInput(e.target.value)}
                  placeholder="eval_suite_id (optional)"
                  aria-label="Evaluation suite ID filter"
                  className="telemetry-input w-48 font-mono text-xs"
                />
                <button type="submit" className="telemetry-btn-secondary">
                  Apply
                </button>
              </>
            )}
            {evalSuiteId && (
              <button
                type="button"
                onClick={() => {
                  setIsoLossBpb(null);
                  setSuiteInput('');
                  setEvalSuiteId('');
                }}
                className="text-xs text-slate-400 hover:text-slate-200"
              >
                Reset
              </button>
            )}
          </form>

          <button
            type="button"
            aria-pressed={frontierOnly}
            onClick={() => setFrontierOnly((prev) => !prev)}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition ${
              frontierOnly
                ? 'border-emerald-500/50 bg-emerald-500/20 text-emerald-200'
                : 'border-slate-800 bg-obsidian-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            {frontierOnly ? 'Frontier Only' : 'All Runs'}
          </button>

          <select
            value={axisFilter}
            onChange={(e) => setAxisFilter(e.target.value)}
            aria-label="Filter frontier by axis"
            className="telemetry-input font-mono text-xs"
          >
            <option value="">All axes</option>
            {availableAxes.map((axis) => (
              <option key={axis} value={axis}>
                {axis}
              </option>
            ))}
          </select>

          <div
            role="group"
            aria-label="Chart click mode"
            className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1"
          >
            <button
              type="button"
              onClick={() => setClickMode('crosshair')}
              className={`flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition ${
                clickMode === 'crosshair'
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Crosshair className="h-3 w-3" />
              Crosshair
            </button>
            <button
              type="button"
              onClick={() => setClickMode('inspect')}
              className={`flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition ${
                clickMode === 'inspect'
                  ? 'bg-violet-500/20 text-violet-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Search className="h-3 w-3" />
              Inspect Run
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {data?.eval_suite_id && (
            <Badge tone="cyan">suite: {data.eval_suite_id}</Badge>
          )}
          {data?.bootstrap_mode && (
            <Badge tone="amber">bootstrap mode</Badge>
          )}
          {data?.active_anchor ? (
            <Badge tone="emerald">
              anchor: {data.active_anchor.version_tag}
            </Badge>
          ) : (
            <Badge tone="slate">no active anchor</Badge>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={fetchData} />}

      {loading && !data ? (
        <div className="telemetry-panel flex h-80 items-center justify-center font-mono text-xs text-slate-400">
          Loading frontier telemetry…
        </div>
      ) : isEmpty ? (
        <EmptyState
          icon={<TrendingDown className="h-5 w-5" />}
          title="No Frontier Runs or External Reference Models Yet"
          description="The backend returned 0 internal evaluation trajectories and 0 external reference models for this suite. ReiShI never plots simulated scaling curves—ingest real experiment runs or external model baselines to populate the BPB vs. Compute frontier."
          commandHint="reishi ingest --help&#10;reishi eval-suite list"
        />
      ) : data ? (
        <>
          {/* Main Frontier Chart + Iso-Loss Readout */}
          <div className="grid gap-5 xl:grid-cols-4">
            <div className="telemetry-panel p-4 xl:col-span-3">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    Uncheatable Scaling Frontier — BPB ↓ vs. {AXIS_LABELS[xAxis]}
                  </h2>
                  <p className="text-[11px] text-slate-400">
                    Click chart area or adjust target BPB to compute live iso-loss effective compute multipliers.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
                  <div
                    role="group"
                    aria-label="Frontier Y-axis scale"
                    className="flex items-center gap-0.5 rounded-md border border-slate-800 bg-obsidian-950 p-0.5"
                  >
                    {(
                      [
                        ['auto_tight', 'Focused Y'],
                        ['full', 'Full Y'],
                        ['log', 'Log Y'],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => setYAxisMode(mode)}
                        className={`rounded px-2 py-0.5 text-[10px] transition ${
                          yAxisMode === mode
                            ? 'bg-cyan-500/20 text-cyan-200'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => setTallCharts((prev) => !prev)}
                    aria-pressed={tallCharts}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-800 bg-obsidian-950 px-2 py-1 text-[10px] text-slate-300 hover:border-slate-600 hover:text-slate-100"
                  >
                    {tallCharts ? (
                      <>
                        <Minimize2 className="h-3 w-3" /> Standard
                      </>
                    ) : (
                      <>
                        <Maximize2 className="h-3 w-3" /> Expand
                      </>
                    )}
                  </button>
                  <span className="text-slate-700">•</span>
                  <span>
                    {filteredSeries.length}
                    {filteredSeries.length !== data.internal_series.length
                      ? ` / ${data.internal_series.length}`
                      : ''}{' '}
                    runs
                  </span>
                  <span className="text-slate-700">•</span>
                  <span>
                    {filteredSeries.filter((r) => r.is_pareto_frontier).length} Pareto
                  </span>
                  <span className="text-slate-700">•</span>
                  <span>{data.external_models.length} external</span>
                </div>
              </div>
              <EChart
                option={frontierOption}
                height={tallCharts ? 680 : 540}
                ariaLabel={`Frontier chart BPB vs ${AXIS_LABELS[xAxis]}`}
                testId="frontier-chart"
                onPointClick={(params) => {
                  if (clickMode !== 'inspect') return;
                  const payload = params.data as { runId?: string } | undefined;
                  if (payload?.runId) {
                    const matched = data.internal_series.find((r) => r.run_id === payload.runId);
                    if (matched) {
                      void openExperimentInspector(matched);
                    }
                  }
                }}
                onZrClickY={(yVal) => {
                  if (clickMode !== 'crosshair') return;
                  if (bpbRange && yVal >= bpbRange.min && yVal <= bpbRange.max) {
                    setIsoLossBpb(Number(yVal.toFixed(4)));
                  }
                }}
              />

              {/* Clickable Run Chips */}
              <div className="mt-3 border-t border-slate-800/80 pt-3">
                <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                  <span>Inspect run trajectory &amp; experiment prior-art</span>
                  <span className="font-mono text-[10px] text-slate-500">
                    {filteredSeries.length} shown
                  </span>
                </div>
                {filteredSeries.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    No internal runs match the active frontier / axis filter.
                  </p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {filteredSeries.map((run) => {
                      const chipKey = `${run.run_id}::${run.eval_suite_id ?? ''}`;
                      const active =
                        inspectedRun?.run_id === run.run_id &&
                        inspectedRun?.eval_suite_id === run.eval_suite_id;
                      return (
                        <button
                          key={chipKey}
                          type="button"
                          onClick={() => void openExperimentInspector(run)}
                          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] transition ${
                            active
                              ? 'border-violet-400 bg-violet-500/20 text-violet-100'
                              : run.is_pareto_frontier
                                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/20'
                                : 'border-slate-700 bg-obsidian-950 text-slate-300 hover:border-slate-500 hover:text-slate-100'
                          }`}
                        >
                          <span>{run.experiment_short_code ?? run.run_id}</span>
                          {run.experiment_short_code && (
                            <span className="text-slate-400">· {run.run_id}</span>
                          )}
                          {run.is_pareto_frontier && (
                            <span className="text-[10px] text-emerald-300">★</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Experiment & Prior-Art Inspector Panel */}
              {inspectedRun && (
                <div
                  data-testid="experiment-inspector"
                  className="mt-4 rounded-xl border border-violet-500/40 bg-obsidian-950/95 p-4"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs font-bold text-violet-300">
                          {inspectedExp?.short_code ??
                            inspectedRun.experiment_short_code ??
                            inspectedRun.run_id}
                        </span>
                        {(inspectedExp?.axis ?? inspectedRun.axis) && (
                          <Badge tone="blue">{inspectedExp?.axis ?? inspectedRun.axis}</Badge>
                        )}
                        {inspectedExp && <VerdictBadge verdict={inspectedExp.verdict} />}
                        {inspectedExp && <NoveltyBadge novelty={inspectedExp.novelty_status} />}
                      </div>
                      <h3 className="mt-1 text-sm font-semibold text-slate-100">
                        {inspectedExp?.title ?? inspectedRun.experiment_title ?? inspectedRun.run_id}
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={closeExperimentInspector}
                      className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-obsidian-900 px-2.5 py-1 text-xs text-slate-300 hover:border-slate-500 hover:text-slate-100"
                    >
                      <X className="h-3.5 w-3.5" />
                      Close
                    </button>
                  </div>

                  {inspectLoading ? (
                    <p className="mt-3 font-mono text-xs text-slate-400">
                      Loading experiment details…
                    </p>
                  ) : inspectError ? (
                    <div className="mt-3">
                      <ErrorBanner
                        title="Experiment Lookup Failed"
                        message={inspectError}
                        onRetry={() => void openExperimentInspector(inspectedRun)}
                      />
                    </div>
                  ) : inspectedExp ? (
                    <div className="mt-3 space-y-3 text-xs">
                      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">M_FLOP</div>
                          <div className="mt-0.5 text-sm font-semibold text-emerald-300 tabular-nums">
                            {formatMultiplier(inspectedExp.best_m_flop ?? inspectedRun.m_flop)}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">M_wallclock</div>
                          <div className="mt-0.5 text-sm font-semibold text-sky-300 tabular-nums">
                            {formatMultiplier(
                              inspectedExp.best_m_wallclock ?? inspectedRun.m_wallclock,
                            )}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">Run / Tier</div>
                          <div className="mt-0.5 truncate text-slate-200">
                            {inspectedRun.run_id} ({inspectedRun.tier})
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">Hardware</div>
                          <div className="mt-0.5 text-slate-200">{inspectedRun.hardware_sku}</div>
                        </div>
                      </div>

                      <div className="rounded-lg border border-slate-800 bg-obsidian-900/60 p-3">
                        <div className="font-mono text-[10px] uppercase text-slate-500">
                          Hypothesis
                        </div>
                        <p className="mt-1 text-slate-200">{inspectedExp.hypothesis}</p>
                      </div>

                      <div className="rounded-lg border border-slate-800 bg-obsidian-900/60 p-3">
                        <div className="font-mono text-[10px] uppercase text-slate-500">
                          Diagnosis
                        </div>
                        <p className="mt-1 text-slate-300">
                          {inspectedExp.diagnosis ?? 'No diagnosis recorded yet.'}
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="mt-3 space-y-2 text-xs text-slate-400">
                      <p>No experiment short code linked to run {inspectedRun.run_id}.</p>
                      <div className="flex flex-wrap gap-4 font-mono">
                        <span>M_FLOP: {formatMultiplier(inspectedRun.m_flop)}</span>
                        <span>M_wallclock: {formatMultiplier(inspectedRun.m_wallclock)}</span>
                        <span>Hardware: {inspectedRun.hardware_sku}</span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="space-y-4">
              {/* Iso-Loss Crosshair Control & Readout */}
              <div className="telemetry-panel p-4">
                <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
                  <Crosshair className="h-4 w-4" />
                  Iso-Loss Crosshair
                </div>
                {bpbRange ? (
                  <div className="mt-3 space-y-3">
                    <div>
                      <div className="flex items-center justify-between text-[11px] text-slate-400">
                        <label htmlFor="iso-loss-slider">Target BPB</label>
                        <span className="font-mono text-cyan-200 tabular-nums">
                          {isoLossBpb !== null ? isoLossBpb.toFixed(4) : '—'}
                        </span>
                      </div>
                      <input
                        id="iso-loss-slider"
                        type="range"
                        min={bpbRange.min}
                        max={bpbRange.max}
                        step={Math.max((bpbRange.max - bpbRange.min) / 200, 0.0001)}
                        value={isoLossBpb ?? bpbRange.min}
                        onChange={(e) => setIsoLossBpb(Number(e.target.value))}
                        className="mt-1.5 w-full accent-cyan-400"
                      />
                    </div>

                    <div className="space-y-2 rounded-lg border border-slate-800 bg-obsidian-950 p-3 font-mono text-[11px] tabular-nums">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-400">Best Internal</span>
                        <span className="truncate text-slate-100">
                          {isoCrosshair?.bestInternalLabel ?? '—'}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-400">Required X</span>
                        <span className="text-cyan-300">
                          {formatXValue(isoCrosshair?.bestInternalX, xAxis)}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-400">Anchor X</span>
                        <span className="text-slate-200">
                          {formatXValue(isoCrosshair?.anchorX, xAxis)}
                        </span>
                      </div>
                      <div className="border-t border-slate-800 pt-2 flex items-center justify-between gap-2">
                        <span className="text-slate-400">Effective Mult.</span>
                        <span className="text-sm font-semibold text-emerald-300">
                          {formatMultiplier(isoCrosshair?.effectiveMultiplierVsAnchor)}
                        </span>
                      </div>
                    </div>

                    {isoCrosshair?.nearestExternal && (
                      <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-3 font-mono text-[11px]">
                        <div className="text-amber-300">Nearest External</div>
                        <div className="mt-1 font-semibold text-slate-100">
                          {isoCrosshair.nearestExternal.modelName}
                        </div>
                        <div className="text-slate-400">
                          {isoCrosshair.nearestExternal.organization} · BPB{' '}
                          {formatBpb(isoCrosshair.nearestExternal.bpb)}
                        </div>
                        <div className="mt-1 text-amber-200">
                          vs Best Internal:{' '}
                          {formatMultiplier(isoCrosshair.nearestExternal.multiplierVsBest)}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    No BPB trajectory points available for crosshair interpolation.
                  </p>
                )}
              </div>

              {/* Active Anchor Metadata */}
              <div className="telemetry-panel p-4">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                  <Layers className="h-4 w-4 text-slate-400" />
                  Active Anchor
                </div>
                {data.active_anchor ? (
                  <dl className="mt-3 space-y-1.5 font-mono text-[11px]">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Tag</dt>
                      <dd className="text-slate-100">{data.active_anchor.version_tag}</dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Promoted From</dt>
                      <dd className="truncate text-cyan-300">
                        {data.active_anchor.promoted_from_run_id ?? '—'}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Created</dt>
                      <dd className="text-slate-300">
                        {formatTimestamp(data.active_anchor.created_at)}
                      </dd>
                    </div>
                    {Object.keys(data.active_anchor.curve_fit_params).length > 0 && (
                      <div className="mt-2 rounded border border-slate-800 bg-obsidian-950 p-2 text-[10px] text-slate-400">
                        {Object.entries(data.active_anchor.curve_fit_params).map(([k, v]) => (
                          <div key={k} className="flex justify-between">
                            <span>{k}</span>
                            <span className="text-slate-200">{formatSci(v, 3)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </dl>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    No active frontier anchor promoted yet for this suite and axis.
                  </p>
                )}
              </div>
            </div>
          </div>

          {/* Compounded Multiplier Waterfall */}
          <div className="telemetry-panel p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Compounded Multiplier Waterfall
                </h2>
                <p className="text-[11px] text-slate-400">
                  Incremental and cumulative M_FLOP &amp; M_wallclock per promoted frontier generation.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1">
                  {(
                    [
                      ['dual', 'Dual Axis'],
                      ['log', 'Log Scale'],
                    ] as const
                  ).map(([scale, label]) => (
                    <button
                      key={scale}
                      type="button"
                      onClick={() => setWaterfallScale(scale)}
                      className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                        waterfallScale === scale
                          ? 'bg-emerald-500/20 text-emerald-200'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1">
                  {(['both', 'flop', 'wallclock'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setWaterfallMode(m)}
                      className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                        waterfallMode === m
                          ? 'bg-cyan-500/20 text-cyan-200'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {m === 'both' ? 'Both' : m === 'flop' ? 'M_FLOP' : 'M_wallclock'}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            {data.waterfall.length === 0 ? (
              <EmptyState
                title="No Frontier Promotions Recorded"
                description="Compounded multiplier bars appear automatically as candidate runs beat the active frontier anchor and are promoted."
              />
            ) : (
              <EChart
                option={waterfallOption}
                height={tallCharts ? 460 : 380}
                ariaLabel="Compounded multiplier waterfall chart"
                testId="waterfall-chart"
              />
            )}
          </div>
        </>
      ) : null}
    </div>
  );
}
