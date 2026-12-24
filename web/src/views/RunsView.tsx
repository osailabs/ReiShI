import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsCoreOption } from 'echarts';
import { Activity, AlertOctagon, GitCompare, Search, SlidersHorizontal, X } from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  RUN_STATUS_OPTIONS,
  type AnomalyForensicsResponse,
  type CompareRunsResponse,
  type CompareXAxis,
  type EntityIntegritySummary,
  type IntegrityReportResponse,
  type RunItem,
  type RunsResponse,
  type RunTelemetryResponse,
} from '../api/types';
import { EChart } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, RunStatusBadge } from '../components/StatusBadges';
import {
  formatBpb,
  formatMultiplier,
  formatSci,
  formatWallclockTick,
  toNumeric,
} from '../utils/format';
import {
  PRIME_COLORS,
  PRIME_MONO_FONT,
  createVerticalCurtainFill,
  formatCompactFlops,
  formatCompactTokens,
  primeDataZoomSlider,
  primeTooltipBase,
} from '../utils/primeChartTheme';

interface RunsViewProps {
  refreshToken: number;
}

function RunInlineTrustBadge({
  summary,
  testId,
}: {
  summary: EntityIntegritySummary;
  testId?: string;
}) {
  const tooltip =
    summary.findings.length > 0
      ? summary.findings.map((f) => `[${f.severity.toUpperCase()}] ${f.title}`).join('\n')
      : 'Verified — no active integrity findings';
  if (summary.trust_status === 'suspect' || summary.critical_count > 0) {
    const count = summary.critical_count > 0 ? summary.critical_count : summary.findings.length;
    return (
      <span title={tooltip} data-testid={testId} className="inline-flex shrink-0">
        <Badge tone="rose">{count} suspect</Badge>
      </span>
    );
  }
  if (summary.trust_status === 'flagged' || summary.warning_count > 0) {
    const count = summary.warning_count > 0 ? summary.warning_count : summary.findings.length;
    return (
      <span title={tooltip} data-testid={testId} className="inline-flex shrink-0">
        <Badge tone="amber">{count} warn</Badge>
      </span>
    );
  }
  return (
    <span title={tooltip} data-testid={testId} className="inline-flex shrink-0">
      <Badge tone="emerald">Verified</Badge>
    </span>
  );
}

function renderCellValue(val: unknown): string {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return '—';
    if (Math.abs(val) >= 1e5 || (val !== 0 && Math.abs(val) < 1e-3)) return val.toExponential(2);
    return Number.isInteger(val) ? String(val) : val.toFixed(4);
  }
  if (typeof val === 'boolean') return val ? 'true' : 'false';
  if (typeof val === 'object') return JSON.stringify(val);
  return String(val);
}

function CompactTelemetryTable({
  title,
  rows,
  preferredColumns,
  emptyMessage,
}: {
  title: string;
  rows: Record<string, unknown>[];
  preferredColumns: string[];
  emptyMessage: string;
}) {
  const columns = useMemo(() => {
    if (rows.length === 0) return [];
    const present = preferredColumns.filter((col) => rows.some((r) => col in r));
    if (present.length > 0) return present;
    return Object.keys(rows[0]).slice(0, 8);
  }, [rows, preferredColumns]);

  return (
    <div className="telemetry-panel overflow-hidden">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5">
        <h3 className="text-xs font-semibold text-slate-200">{title}</h3>
        <span className="font-mono text-[10px] text-slate-500">{rows.length} rows</span>
      </div>
      {rows.length === 0 ? (
        <div className="px-4 py-6 text-center text-xs text-slate-500">{emptyMessage}</div>
      ) : (
        <div className="max-h-60 overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 border-b border-slate-800 bg-obsidian-950 font-mono text-[10px] uppercase text-slate-400">
              <tr>
                {columns.map((col) => (
                  <th key={col} className="px-3 py-2 whitespace-nowrap">
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-[11px] tabular-nums">
              {rows.slice(0, 30).map((row, idx) => (
                <tr key={idx} className="hover:bg-obsidian-850/60">
                  {columns.map((col) => (
                    <td key={col} className="px-3 py-1.5 text-slate-300 whitespace-nowrap">
                      {renderCellValue(row[col])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

const COMPARE_AXIS_LABELS: Record<CompareXAxis, string> = {
  step: 'Step',
  tokens: 'Tokens',
  direct_flops: 'Direct FLOPs',
  all_in_flops: 'All-In FLOPs',
  wallclock: 'Wallclock',
};

const COMPARE_COLORS = [
  ...PRIME_COLORS.compareSeries,
  '#c4b5fd',
  '#fda4af',
  '#fde68a',
  '#94a3b8',
];

const DEFAULT_RUNS_CACHE_KEY = '/api/runs?limit=50';

function buildRunsCacheKey(status?: string): string {
  const sp = new URLSearchParams();
  if (status) sp.set('status', status);
  sp.set('limit', '50');
  return `/api/runs?${sp.toString()}`;
}

export function RunsView({ refreshToken }: RunsViewProps) {
  const [runs, setRuns] = useState<RunItem[]>(
    () => reishiApi.peekCache<RunsResponse>(DEFAULT_RUNS_CACHE_KEY)?.items ?? [],
  );
  const [totalRuns, setTotalRuns] = useState<number>(
    () => reishiApi.peekCache<RunsResponse>(DEFAULT_RUNS_CACHE_KEY)?.total ?? 0,
  );
  const [statusFilter, setStatusFilter] = useState('');
  const [selectedRunId, setSelectedRunId] = useState<string | null>(
    () => reishiApi.peekCache<RunsResponse>(DEFAULT_RUNS_CACHE_KEY)?.items[0]?.run_id ?? null,
  );
  const [telemetry, setTelemetry] = useState<RunTelemetryResponse | null>(() => {
    const firstRunId =
      reishiApi.peekCache<RunsResponse>(DEFAULT_RUNS_CACHE_KEY)?.items[0]?.run_id;
    if (!firstRunId) return null;
    return reishiApi.peekCache<RunTelemetryResponse>(
      `/api/runs/${encodeURIComponent(firstRunId)}/telemetry?limit=500`,
    );
  });
  const [runsLoading, setRunsLoading] = useState<boolean>(
    () => reishiApi.peekCache<RunsResponse>(DEFAULT_RUNS_CACHE_KEY) === null,
  );
  const [telemetryLoading, setTelemetryLoading] = useState(false);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [runIntegrity, setRunIntegrity] = useState<Record<string, EntityIntegritySummary>>(
    () =>
      reishiApi.peekCache<IntegrityReportResponse>('/api/integrity/report')?.run_summaries ?? {},
  );

  // Multi-run comparison state
  const [compareRunIds, setCompareRunIds] = useState<string[]>([]);
  const [compareAxis, setCompareAxis] = useState<CompareXAxis>('step');
  const [compareMetric, setCompareMetric] = useState<'bpb' | 'loss'>('bpb');
  const [compareData, setCompareData] = useState<CompareRunsResponse | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);

  // Anomaly forensics inspector state
  const [inspectedStep, setInspectedStep] = useState<number | null>(null);
  const [forensics, setForensics] = useState<AnomalyForensicsResponse | null>(null);
  const [forensicsLoading, setForensicsLoading] = useState(false);
  const [forensicsError, setForensicsError] = useState<string | null>(null);

  // Editorial chart axis / slider controls
  const [stepXAxis, setStepXAxis] = useState<'tokens' | 'step'>('tokens');
  const [showSliders, setShowSliders] = useState(false);

  const toggleCompareRun = useCallback((runId: string) => {
    setCompareRunIds((prev) => {
      if (prev.includes(runId)) return prev.filter((id) => id !== runId);
      if (prev.length >= 10) return prev;
      return [...prev, runId];
    });
  }, []);

  const fetchComparison = useCallback(async (runIds: string[], axis: CompareXAxis) => {
    if (runIds.length === 0) {
      setCompareData(null);
      setCompareError(null);
      return;
    }
    const compareSp = new URLSearchParams({ run_ids: runIds.join(','), x_axis: axis });
    const cachedCompare = reishiApi.peekCache<CompareRunsResponse>(
      `/api/views/compare?${compareSp.toString()}`,
    );
    if (cachedCompare) {
      setCompareData(cachedCompare);
    } else {
      setCompareLoading(true);
    }
    setCompareError(null);
    try {
      const res = await reishiApi.compareRuns(runIds, axis);
      setCompareData(res);
    } catch (err) {
      setCompareError(err instanceof Error ? err.message : String(err));
      setCompareData(null);
    } finally {
      setCompareLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchComparison(compareRunIds, compareAxis);
  }, [compareRunIds, compareAxis, fetchComparison, refreshToken]);

  const inspectAnomalyStep = useCallback(async (runId: string, step: number) => {
    setInspectedStep(step);
    setForensics(null);
    setForensicsError(null);
    setForensicsLoading(true);
    try {
      const res = await reishiApi.getAnomalyForensics(runId, step);
      setForensics(res);
    } catch (err) {
      setForensicsError(err instanceof Error ? err.message : String(err));
    } finally {
      setForensicsLoading(false);
    }
  }, []);

  const closeForensics = useCallback(() => {
    setInspectedStep(null);
    setForensics(null);
    setForensicsError(null);
  }, []);

  const fetchRuns = useCallback(async () => {
    const cacheKey = buildRunsCacheKey(statusFilter || undefined);
    const cached = reishiApi.peekCache<RunsResponse>(cacheKey);
    if (cached) {
      setRuns(cached.items);
      setTotalRuns(cached.total);
    } else {
      setRunsLoading(true);
    }
    setRunsError(null);
    try {
      const res = await reishiApi.getRuns({
        status: statusFilter || undefined,
        limit: 50,
      });
      setRuns(res.items);
      setTotalRuns(res.total);
      setSelectedRunId((prev) => {
        if (prev && res.items.some((r) => r.run_id === prev)) return prev;
        return res.items[0]?.run_id ?? null;
      });
    } catch (err) {
      setRunsError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunsLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    void fetchRuns();
  }, [fetchRuns, refreshToken]);

  useEffect(() => {
    let active = true;
    void reishiApi
      .getIntegrityReport()
      .then((res) => {
        if (active) {
          setRunIntegrity(res.run_summaries ?? {});
        }
      })
      .catch(() => null);
    return () => {
      active = false;
    };
  }, [refreshToken]);

  const fetchTelemetry = useCallback(async (runId: string) => {
    const cacheKey = `/api/runs/${encodeURIComponent(runId)}/telemetry?limit=500`;
    const cached = reishiApi.peekCache<RunTelemetryResponse>(cacheKey);
    if (cached) {
      setTelemetry(cached);
    } else {
      setTelemetryLoading(true);
    }
    setTelemetryError(null);
    try {
      const res = await reishiApi.getRunTelemetry(runId, 500);
      setTelemetry(res);
    } catch (err) {
      setTelemetryError(err instanceof Error ? err.message : String(err));
      setTelemetry(null);
    } finally {
      setTelemetryLoading(false);
    }
  }, []);

  useEffect(() => {
    setInspectedStep(null);
    setForensics(null);
    setForensicsError(null);
    if (!selectedRunId) {
      setTelemetry(null);
      return;
    }
    void fetchTelemetry(selectedRunId);
  }, [selectedRunId, fetchTelemetry, refreshToken]);

  const compareChartOption = useMemo<EChartsCoreOption>(() => {
    if (!compareData || compareData.series.length === 0) return {};
    const series: Record<string, unknown>[] = [];
    compareData.series.forEach((s, idx) => {
      const color = COMPARE_COLORS[idx % COMPARE_COLORS.length];
      const baseName = s.experiment_short_code ? `${s.experiment_short_code} · ${s.run_id}` : s.run_id;
      const pts = [...s.points]
        .sort((a, b) => a.x - b.x)
        .map((p) => {
          const y = compareMetric === 'loss' ? p.train_loss : (p.train_bpb ?? p.val_bpb_overall);
          return y !== null ? [p.x, y] : null;
        })
        .filter((pair): pair is [number, number] => pair !== null);

      if (pts.length > 0) {
        series.push({
          name: `${baseName} (${compareMetric === 'loss' ? 'loss' : 'train_bpb'})`,
          type: 'line',
          data: pts,
          showSymbol: pts.length <= 16,
          symbolSize: 5,
          lineStyle: { color, width: 2 },
          itemStyle: { color },
        });
      }

      if (compareMetric === 'bpb') {
        const valPts = [...s.points]
          .sort((a, b) => a.x - b.x)
          .filter((p) => p.val_bpb_overall !== null)
          .map((p) => [p.x, p.val_bpb_overall as number]);
        if (valPts.length > 0) {
          series.push({
            name: `${baseName} (val_bpb)`,
            type: 'line',
            data: valPts,
            showSymbol: true,
            symbolSize: 6,
            lineStyle: { color, width: 1.8, type: 'dashed' },
            itemStyle: { color },
          });
        }
      }
    });

    const isLogX = compareAxis === 'direct_flops' || compareAxis === 'all_in_flops';
    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: primeTooltipBase('axis'),
      legend: {
        type: 'scroll',
        top: 2,
        right: 12,
        itemGap: 14,
        textStyle: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
        pageIconColor: PRIME_COLORS.hero,
        pageTextStyle: { color: PRIME_COLORS.textMuted },
      },
      grid: { top: 44, left: 70, right: showSliders ? 36 : 24, bottom: showSliders ? 84 : 56 },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
        { type: 'inside', yAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'shift' },
        ...(showSliders
          ? [primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 14 })]
          : []),
      ],
      xAxis: {
        type: isLogX ? 'log' : 'value',
        name: `${COMPARE_AXIS_LABELS[compareAxis].toUpperCase()}${isLogX ? ' · LOG SCALE' : ''}`,
        nameLocation: 'middle',
        nameGap: 32,
        nameTextStyle: {
          color: PRIME_COLORS.textMuted,
          fontSize: 10,
          fontFamily: PRIME_MONO_FONT,
          letterSpacing: 1.1,
        },
        axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
        axisTick: { show: true, length: 5, lineStyle: { color: PRIME_COLORS.spine } },
        splitLine: { show: false },
        axisLabel: {
          color: PRIME_COLORS.textMuted,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 10.5,
          margin: 10,
          formatter: (val: number) => {
            if (compareAxis === 'step') return String(Math.round(val));
            if (compareAxis === 'tokens') return formatCompactTokens(val);
            if (compareAxis === 'wallclock') return formatWallclockTick(val);
            return formatCompactFlops(val);
          },
        },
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
          fontSize: 10.5,
          margin: 10,
        },
      },
      series,
    };
  }, [compareData, compareAxis, compareMetric, showSliders]);

  const selectedRun = useMemo(
    () => runs.find((r) => r.run_id === selectedRunId) ?? null,
    [runs, selectedRunId],
  );

  const hasTokensAxis = useMemo(() => {
    const rows = telemetry?.step_metrics ?? [];
    return rows.some((r) => {
      const t = toNumeric(r.tokens_seen);
      return t !== null && t > 0;
    });
  }, [telemetry]);

  const effectiveStepXAxis: 'tokens' | 'step' =
    stepXAxis === 'tokens' && hasTokensAxis ? 'tokens' : 'step';

  const stepChartOption = useMemo<EChartsCoreOption>(() => {
    const rows = telemetry?.step_metrics ?? [];
    if (rows.length === 0) return {};
    const sorted = [...rows].sort(
      (a, b) => (toNumeric(a.step) ?? 0) - (toNumeric(b.step) ?? 0),
    );
    const getX = (r: Record<string, unknown>, idx: number): number => {
      if (effectiveStepXAxis === 'tokens') {
        const tok = toNumeric(r.tokens_seen);
        if (tok !== null && tok >= 0) return tok;
      }
      return toNumeric(r.step) ?? idx;
    };

    const denseCloud = sorted.length > 60;
    const series: Record<string, unknown>[] = [];

    const cooldownXs: number[] = [];
    sorted.forEach((r, idx) => {
      if (r.is_wsd_cooldown === true || r.schedule_phase === 'wsd_cooldown') {
        cooldownXs.push(getX(r, idx));
      }
    });
    const cooldownArea =
      cooldownXs.length >= 2
        ? {
            silent: true,
            itemStyle: { color: 'rgba(147, 180, 255, 0.08)' },
            label: {
              show: true,
              position: 'insideTop',
              formatter: 'LEARNING RATE DECAY',
              color: PRIME_COLORS.heroBright,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 9.5,
              letterSpacing: 1.1,
            },
            data: [[{ xAxis: cooldownXs[0] }, { xAxis: cooldownXs[cooldownXs.length - 1] }]],
          }
        : undefined;

    const trainBpb = sorted
      .map((r, idx) => {
        const y = toNumeric(r.train_bpb);
        return y !== null ? [getX(r, idx), y] : null;
      })
      .filter((pt): pt is [number, number] => pt !== null);

    if (trainBpb.length > 0) {
      if (denseCloud) {
        series.push({
          name: 'train_bpb',
          type: 'scatter',
          data: trainBpb,
          symbolSize: 3.0,
          itemStyle: { color: 'rgba(147, 180, 255, 0.48)' },
          ...(cooldownArea ? { markArea: cooldownArea } : {}),
        });
      } else {
        series.push({
          name: 'train_bpb',
          type: 'line',
          data: trainBpb,
          smooth: false,
          symbol: 'circle',
          showSymbol: trainBpb.length <= 24,
          symbolSize: 6.5,
          lineStyle: {
            color: PRIME_COLORS.hero,
            width: 2.3,
            shadowBlur: 10,
            shadowColor: 'rgba(147, 180, 255, 0.28)',
          },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 2 },
          areaStyle: {
            color: createVerticalCurtainFill('rgba(147, 180, 255, 0.22)', 4),
            origin: 'start',
          },
          ...(cooldownArea ? { markArea: cooldownArea } : {}),
        });
      }
    }

    const valBpb = sorted
      .map((r, idx) => {
        const y = toNumeric(r.val_bpb_overall);
        return y !== null ? [getX(r, idx), y] : null;
      })
      .filter((pt): pt is [number, number] => pt !== null);

    if (valBpb.length > 0) {
      series.push({
        name: 'val_bpb_overall',
        type: 'line',
        data: valBpb,
        connectNulls: true,
        symbol: 'circle',
        symbolSize: 7,
        lineStyle: { color: PRIME_COLORS.white, width: 2.1 },
        itemStyle: { color: '#000000', borderColor: PRIME_COLORS.white, borderWidth: 2 },
      });
    }

    const trainLoss = sorted
      .map((r, idx) => {
        const y = toNumeric(r.train_loss);
        return y !== null ? [getX(r, idx), y] : null;
      })
      .filter((pt): pt is [number, number] => pt !== null);

    if (trainLoss.length > 0) {
      series.push({
        name: 'train_loss',
        type: denseCloud ? 'scatter' : 'line',
        yAxisIndex: 1,
        data: trainLoss,
        ...(denseCloud
          ? { symbolSize: 2.6, itemStyle: { color: 'rgba(203, 213, 225, 0.34)' } }
          : {
              showSymbol: trainLoss.length <= 4,
              symbolSize: 5,
              lineStyle: { color: 'rgba(203, 213, 225, 0.58)', width: 1.4, type: [4, 4] },
              itemStyle: { color: PRIME_COLORS.textPrimary },
            }),
      });
    }

    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: primeTooltipBase('axis'),
      legend: {
        top: 2,
        right: 12,
        itemGap: 14,
        textStyle: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
      },
      grid: { top: 40, left: 62, right: 62, bottom: showSliders ? 76 : 52 },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
        ...(showSliders ? [primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 14 })] : []),
      ],
      xAxis: {
        type: 'value',
        scale: true,
        name: effectiveStepXAxis === 'tokens' ? 'TRAINING TOKENS' : 'TRAINING STEPS',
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
          formatter: (val: number) =>
            effectiveStepXAxis === 'tokens' ? formatCompactTokens(val) : String(Math.round(val)),
        },
      },
      yAxis: [
        {
          type: 'value',
          name: 'BPB',
          nameGap: 14,
          nameTextStyle: { color: PRIME_COLORS.hero, fontSize: 10, fontFamily: PRIME_MONO_FONT },
          scale: true,
          axisLine: { show: false },
          axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
          splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
          axisLabel: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10.5 },
        },
        {
          type: 'value',
          name: 'LOSS',
          nameGap: 14,
          nameTextStyle: {
            color: PRIME_COLORS.textMuted,
            fontSize: 10,
            fontFamily: PRIME_MONO_FONT,
          },
          scale: true,
          axisLine: { show: false },
          axisTick: { show: false },
          splitLine: { show: false },
          axisLabel: { color: PRIME_COLORS.textDim, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
        },
      ],
      series,
    };
  }, [telemetry, effectiveStepXAxis, showSliders]);

  const gradNormChartOption = useMemo<EChartsCoreOption | null>(() => {
    const stepRows = telemetry?.step_metrics ?? [];
    const points: [number, number][] = [];
    for (const r of stepRows) {
      const x =
        effectiveStepXAxis === 'tokens'
          ? (toNumeric(r.tokens_seen) ?? toNumeric(r.step))
          : toNumeric(r.step);
      const g =
        toNumeric(r.grad_norm_global) ??
        toNumeric(r.grad_norm) ??
        toNumeric(r.global_grad_norm);
      if (x !== null && g !== null && g >= 0) {
        points.push([x, g]);
      }
    }
    if (points.length === 0) return null;
    points.sort((a, b) => a[0] - b[0]);
    const dense = points.length > 60;
    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: primeTooltipBase('axis'),
      grid: { top: 18, left: 62, right: 24, bottom: 48 },
      xAxis: {
        type: 'value',
        scale: true,
        name: effectiveStepXAxis === 'tokens' ? 'TRAINING TOKENS' : 'TRAINING STEPS',
        nameLocation: 'middle',
        nameGap: 28,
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
          formatter: (val: number) =>
            effectiveStepXAxis === 'tokens' ? formatCompactTokens(val) : String(Math.round(val)),
        },
      },
      yAxis: {
        type: 'value',
        min: 0,
        axisLine: { show: false },
        axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
        splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
        axisLabel: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10.5 },
      },
      series: [
        {
          name: 'grad_l2_norm',
          type: dense ? 'scatter' : 'line',
          data: points,
          ...(dense
            ? {
                symbolSize: 2.6,
                itemStyle: { color: 'rgba(147, 180, 255, 0.46)' },
              }
            : {
                symbol: 'circle',
                symbolSize: 5.5,
                lineStyle: { color: PRIME_COLORS.hero, width: 1.8 },
                itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 1.8 },
                areaStyle: {
                  color: createVerticalCurtainFill('rgba(147, 180, 255, 0.16)', 5),
                  origin: 'start',
                },
              }),
        },
      ],
    };
  }, [telemetry, effectiveStepXAxis]);

  const resourceChartOption = useMemo<EChartsCoreOption>(() => {
    const rows = telemetry?.resource_profiles ?? [];
    if (rows.length === 0) return {};
    const sorted = [...rows].sort(
      (a, b) => (toNumeric(a.step) ?? 0) - (toNumeric(b.step) ?? 0),
    );
    const steps = sorted.map((r) => String(r.step ?? ''));
    const showDots = sorted.length <= 24;

    const smUtil = sorted.map((r) => toNumeric(r.gpu_sm_util_pct));
    const mfuPct = sorted.map((r) => {
      const pct = toNumeric(r.mfu_pct);
      if (pct !== null) return pct;
      const frac = toNumeric(r.mfu);
      return frac !== null ? (frac <= 1 ? frac * 100 : frac) : null;
    });
    const hbmAlloc = sorted.map((r) => toNumeric(r.hbm_alloc_gb));
    const stepTimeMs = sorted.map((r) => toNumeric(r.step_time_ms));

    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: primeTooltipBase('axis'),
      legend: {
        top: 2,
        right: 12,
        itemGap: 14,
        textStyle: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
      },
      grid: { top: 40, left: 56, right: 64, bottom: showSliders ? 76 : 52 },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
        ...(showSliders ? [primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 14 })] : []),
      ],
      xAxis: {
        type: 'category',
        data: steps,
        name: 'STEP',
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
        axisLabel: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10.5 },
      },
      yAxis: [
        {
          type: 'value',
          name: '%',
          nameGap: 14,
          min: 0,
          max: 100,
          nameTextStyle: { color: PRIME_COLORS.hero, fontSize: 10, fontFamily: PRIME_MONO_FONT },
          axisLine: { show: false },
          axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
          splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
          axisLabel: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10.5 },
        },
        {
          type: 'value',
          name: 'GB / ms',
          nameGap: 14,
          scale: true,
          nameTextStyle: {
            color: PRIME_COLORS.textMuted,
            fontSize: 10,
            fontFamily: PRIME_MONO_FONT,
          },
          axisLine: { show: false },
          axisTick: { show: false },
          splitLine: { show: false },
          axisLabel: { color: PRIME_COLORS.textDim, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
        },
      ],
      series: [
        {
          name: 'gpu_sm_util_pct',
          type: 'line',
          data: smUtil,
          showSymbol: showDots,
          symbol: 'circle',
          symbolSize: 7,
          lineStyle: { color: PRIME_COLORS.hero, width: 2.2 },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 2 },
        },
        {
          name: 'mfu_pct',
          type: 'line',
          data: mfuPct,
          showSymbol: showDots,
          symbol: 'circle',
          symbolSize: 7,
          lineStyle: { color: PRIME_COLORS.emerald, width: 2.2 },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.emerald, borderWidth: 2 },
        },
        {
          name: 'hbm_alloc_gb',
          type: 'line',
          yAxisIndex: 1,
          data: hbmAlloc,
          showSymbol: showDots,
          symbol: 'diamond',
          symbolSize: 7,
          lineStyle: { color: PRIME_COLORS.threshold, width: 1.8 },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.threshold, borderWidth: 1.8 },
        },
        {
          name: 'step_time_ms',
          type: 'line',
          yAxisIndex: 1,
          data: stepTimeMs,
          showSymbol: showDots,
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: { color: PRIME_COLORS.rose, width: 1.5, type: [4, 4] },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.rose, borderWidth: 1.6 },
        },
      ],
    };
  }, [telemetry, showSliders]);

  return (
    <div className="space-y-5">
      {runsError && <ErrorBanner message={runsError} onRetry={fetchRuns} />}

      {runsLoading && runs.length === 0 ? (
        <div className="telemetry-panel flex h-64 items-center justify-center font-mono text-xs text-slate-400">
          Loading runs…
        </div>
      ) : runs.length === 0 ? (
        <EmptyState
          icon={<Activity className="h-5 w-5" />}
          title="No Training Runs Found"
          description="No runs match this filter yet. Launch or ingest a training run to inspect step-level loss/BPB trajectories, GPU utilization, optimizer diagnostics, and loss anomalies."
          commandHint="reishi ingest --help"
        />
      ) : (
        <div className="grid gap-5 xl:grid-cols-12">
          {/* Run Selector Sidebar */}
          <div className="telemetry-panel flex flex-col overflow-hidden xl:col-span-3">
            <div className="space-y-2 border-b border-slate-800 p-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-xs font-semibold text-slate-100">Runs ({totalRuns})</h2>
                {compareRunIds.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setCompareRunIds([])}
                    className="font-mono text-[10px] text-cyan-300 hover:text-cyan-200"
                  >
                    Clear ({compareRunIds.length})
                  </button>
                )}
              </div>
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                aria-label="Filter runs by status"
                className="telemetry-input w-full font-mono text-xs"
              >
                <option value="">All statuses</option>
                {RUN_STATUS_OPTIONS.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <div className="text-[10px] text-slate-500">
                Check runs to overlay in Multi-Run Comparison (max 10).
              </div>
            </div>
            <div className="max-h-[700px] divide-y divide-slate-800/70 overflow-y-auto">
              {runs.map((run) => {
                const active = run.run_id === selectedRunId;
                const checked = compareRunIds.includes(run.run_id);
                return (
                  <div
                    key={run.run_id}
                    className={`flex items-start gap-2.5 px-3 py-3 transition ${
                      active
                        ? 'border-l-2 border-cyan-400 bg-cyan-500/10'
                        : 'hover:bg-obsidian-850/70'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleCompareRun(run.run_id)}
                      aria-label={`Compare ${run.run_id}`}
                      className="mt-0.5 h-3.5 w-3.5 rounded border-slate-600 bg-obsidian-950 accent-cyan-400"
                    />
                    <button
                      type="button"
                      onClick={() => setSelectedRunId(run.run_id)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span className="truncate font-mono text-xs font-semibold text-slate-100">
                            {run.run_id}
                          </span>
                          {runIntegrity[run.run_id] && (
                            <RunInlineTrustBadge
                              summary={runIntegrity[run.run_id]}
                              testId={`run-trust-badge-${run.run_id}`}
                            />
                          )}
                        </div>
                        <RunStatusBadge status={run.status} />
                      </div>
                      {run.experiment_short_code && (
                        <div className="mt-1 truncate text-[11px] text-cyan-300">
                          {run.experiment_short_code}
                          {run.experiment_title ? ` · ${run.experiment_title}` : ''}
                        </div>
                      )}
                      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                        <Badge tone="slate">{run.tier}</Badge>
                        <Badge tone="blue">{run.hardware_sku}</Badge>
                        {run.is_pareto_frontier && <Badge tone="emerald">pareto</Badge>}
                      </div>
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Telemetry Detail Panel */}
          <div className="space-y-5 xl:col-span-9">
            {/* Multi-Run Comparison Panel */}
            {compareRunIds.length > 0 && (
              <div
                data-testid="multi-run-compare-panel"
                className="prime-chart-stage space-y-3 p-5"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="prime-axis-kicker">
                      ● {compareMetric === 'loss' ? 'TRAIN LOSS' : 'BITS PER BYTE'} · MULTI-RUN OVERLAY
                    </div>
                    <div className="mt-0.5 flex items-center gap-2">
                      <GitCompare className="h-4 w-4 text-[#93b4ff]" />
                      <h2 className="text-sm font-medium text-white">
                        Multi-Run Comparison ({compareRunIds.length} selected)
                      </h2>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <div
                      role="group"
                      aria-label="Comparison X-axis"
                      className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1"
                    >
                      {(
                        [
                          'step',
                          'tokens',
                          'direct_flops',
                          'all_in_flops',
                          'wallclock',
                        ] as CompareXAxis[]
                      ).map((axis) => (
                        <button
                          key={axis}
                          type="button"
                          onClick={() => setCompareAxis(axis)}
                          className={`rounded px-2 py-1 font-mono text-[11px] transition ${
                            compareAxis === axis
                              ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {COMPARE_AXIS_LABELS[axis]}
                        </button>
                      ))}
                    </div>
                    <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1">
                      {(['bpb', 'loss'] as const).map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => setCompareMetric(m)}
                          className={`rounded px-2 py-1 font-mono text-[11px] ${
                            compareMetric === m
                              ? 'bg-emerald-500/20 text-emerald-200'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {m === 'bpb' ? 'BPB' : 'Loss'}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {compareError && (
                  <ErrorBanner
                    title="Comparison Load Failed"
                    message={compareError}
                    onRetry={() => void fetchComparison(compareRunIds, compareAxis)}
                  />
                )}

                {compareLoading && !compareData ? (
                  <div className="flex h-56 items-center justify-center font-mono text-xs text-slate-400">
                    Loading comparison trajectories…
                  </div>
                ) : compareData && compareData.series.some((s) => s.points.length > 0) ? (
                  <EChart
                    option={compareChartOption}
                    height={440}
                    ariaLabel={`Multi-run comparison chart (${COMPARE_AXIS_LABELS[compareAxis]})`}
                    testId="compare-chart"
                  />
                ) : (
                  <div className="flex h-40 items-center justify-center text-xs text-slate-500">
                    No step_metrics points available yet for the selected run(s).
                  </div>
                )}
              </div>
            )}

            {selectedRun && (
              <div className="telemetry-panel flex flex-wrap items-center justify-between gap-3 p-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-mono text-sm font-bold text-slate-100">
                      {selectedRun.run_id}
                    </h2>
                    {runIntegrity[selectedRun.run_id] && (
                      <RunInlineTrustBadge summary={runIntegrity[selectedRun.run_id]} />
                    )}
                    <RunStatusBadge status={selectedRun.status} />
                    <Badge tone="slate">{selectedRun.tier}</Badge>
                    <Badge tone="blue">{selectedRun.hardware_sku}</Badge>
                  </div>
                  {selectedRun.experiment_title && (
                    <p className="mt-1 text-xs text-slate-400">
                      {selectedRun.experiment_short_code} — {selectedRun.experiment_title}
                    </p>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums">
                  <div>
                    <div className="text-[10px] text-slate-500">BPB</div>
                    <div className="text-cyan-300">
                      {formatBpb(toNumeric(selectedRun.final_uncheatable_bpb))}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">M_FLOP</div>
                    <div className="text-emerald-300">
                      {formatMultiplier(toNumeric(selectedRun.m_flop))}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">M_wall</div>
                    <div className="text-sky-300">
                      {formatMultiplier(toNumeric(selectedRun.m_wallclock))}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500">Direct FLOPs</div>
                    <div className="text-slate-200">
                      {formatSci(toNumeric(selectedRun.direct_flops), 2)}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {telemetryError && (
              <ErrorBanner
                title="Telemetry Load Failed"
                message={telemetryError}
                onRetry={selectedRunId ? () => fetchTelemetry(selectedRunId) : undefined}
              />
            )}

            {telemetryLoading && !telemetry ? (
              <div className="telemetry-panel flex h-64 items-center justify-center font-mono text-xs text-slate-400">
                Loading run telemetry…
              </div>
            ) : telemetry ? (
              <>
                <div className="grid gap-5 lg:grid-cols-2">
                  <div className="prime-chart-stage p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="inline-block h-2 w-2 rounded-full bg-[#93b4ff]" />
                        <span className="prime-axis-kicker">
                          LOSS &amp; BPB ·{' '}
                          {effectiveStepXAxis === 'tokens' ? 'TOKENS' : 'STEP'} TRAJECTORY
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 font-mono text-[10px]">
                        {hasTokensAxis && (
                          <div className="flex items-center gap-0.5 rounded border border-white/10 bg-white/[0.03] p-0.5">
                            {(['tokens', 'step'] as const).map((axisMode) => (
                              <button
                                key={axisMode}
                                type="button"
                                onClick={() => setStepXAxis(axisMode)}
                                className={`rounded px-1.5 py-0.5 transition ${
                                  effectiveStepXAxis === axisMode
                                    ? 'bg-[#93b4ff]/20 text-[#c9dbff]'
                                    : 'text-slate-400 hover:text-slate-200'
                                }`}
                              >
                                {axisMode === 'tokens' ? 'Tokens' : 'Step'}
                              </button>
                            ))}
                          </div>
                        )}
                        <button
                          type="button"
                          onClick={() => setShowSliders((prev) => !prev)}
                          aria-pressed={showSliders}
                          className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 transition ${
                            showSliders
                              ? 'border-[#93b4ff]/50 bg-[#93b4ff]/15 text-[#c9dbff]'
                              : 'border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <SlidersHorizontal className="h-2.5 w-2.5" />
                          Sliders
                        </button>
                      </div>
                    </div>
                    {telemetry.step_metrics.length === 0 ? (
                      <div className="flex h-60 flex-col items-center justify-center gap-3 text-center text-xs text-slate-500">
                        <div>No step_metrics emitted for this run yet.</div>
                        {selectedRun &&
                          (toNumeric(selectedRun.final_uncheatable_bpb) !== null ||
                            toNumeric(selectedRun.realized_tokens) !== null) && (
                            <div className="grid grid-cols-2 gap-3 rounded-lg border border-white/[0.07] bg-white/[0.02] px-4 py-2.5 font-mono text-[11px] tabular-nums">
                              <div>
                                <div className="text-[9px] uppercase text-slate-500">
                                  Archive Final BPB
                                </div>
                                <div className="mt-0.5 text-[#93b4ff]">
                                  {formatBpb(toNumeric(selectedRun.final_uncheatable_bpb))}
                                </div>
                              </div>
                              <div>
                                <div className="text-[9px] uppercase text-slate-500">
                                  Realized Tokens
                                </div>
                                <div className="mt-0.5 text-slate-200">
                                  {toNumeric(selectedRun.realized_tokens) !== null
                                    ? formatCompactTokens(
                                        toNumeric(selectedRun.realized_tokens)!,
                                      )
                                    : '—'}
                                </div>
                              </div>
                            </div>
                          )}
                      </div>
                    ) : (
                      <div className="space-y-4">
                        <EChart
                          option={stepChartOption}
                          height={350}
                          ariaLabel={`Step loss and BPB chart for ${telemetry.run_id}`}
                          testId="run-step-chart"
                        />
                        {gradNormChartOption && (
                          <div className="border-t border-white/[0.08] pt-3">
                            <div className="mb-1.5 flex items-center gap-2">
                              <span className="inline-block h-2 w-2 rounded-full bg-[#93b4ff]" />
                              <span className="prime-axis-kicker">
                                GRADIENT L₂ NORM · BEFORE GLOBAL CLIPPING
                              </span>
                            </div>
                            <EChart
                              option={gradNormChartOption}
                              height={210}
                              ariaLabel={`Gradient L2 norm chart for ${telemetry.run_id}`}
                              testId="run-grad-norm-chart"
                            />
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="prime-chart-stage p-5">
                    <div className="mb-3 flex items-center gap-2">
                      <span className="inline-block h-2 w-2 rounded-full bg-[#6ee7b7]" />
                      <span className="prime-axis-kicker">CONTINUOUS RESOURCE TIMELINE</span>
                    </div>
                    {telemetry.resource_profiles.length === 0 ? (
                      <div className="flex h-60 items-center justify-center text-xs text-slate-500">
                        No resource_profiles emitted for this run yet.
                      </div>
                    ) : (
                      <EChart
                        option={resourceChartOption}
                        height={350}
                        ariaLabel={`Resource timeline chart for ${telemetry.run_id}`}
                        testId="run-resource-chart"
                      />
                    )}
                  </div>
                </div>

                {telemetry.loss_anomalies.length > 0 && (
                  <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-3 text-xs text-rose-200">
                    <div className="flex items-center gap-2 font-semibold">
                      <AlertOctagon className="h-4 w-4 text-rose-400" />
                      {telemetry.loss_anomalies.length} Loss Anomal
                      {telemetry.loss_anomalies.length === 1 ? 'y' : 'ies'} Detected
                    </div>
                  </div>
                )}

                <div className="grid gap-5 lg:grid-cols-2">
                  <CompactTelemetryTable
                    title="Optimizer Metrics"
                    rows={telemetry.optimizer_metrics}
                    preferredColumns={[
                      'step',
                      'param_group',
                      'optimizer_name',
                      'effective_lr',
                      'rms_update_norm',
                      'update_effective_rank',
                      'grad_noise_scale_b_simple',
                      'ortho_residual_err',
                    ]}
                    emptyMessage="No optimizer_metrics recorded for this run."
                  />
                  <CompactTelemetryTable
                    title="Precision & Quantization"
                    rows={telemetry.precision_metrics}
                    preferredColumns={[
                      'step',
                      'layer_idx',
                      'tensor_role',
                      'numeric_format',
                      'sqnr_db',
                      'clip_saturation_frac',
                      'underflow_zero_frac',
                      'precision_gap_bpb',
                    ]}
                    emptyMessage="No precision_metrics recorded for this run."
                  />
                  <CompactTelemetryTable
                    title="Weight Spectrum / Grokking Radar"
                    rows={telemetry.weight_spectrum_metrics}
                    preferredColumns={[
                      'step',
                      'layer_idx',
                      'component',
                      'effective_rank',
                      'stable_rank',
                      'spectral_norm',
                      'esd_powerlaw_alpha',
                      'sam_sharpness_proxy',
                    ]}
                    emptyMessage="No weight_spectrum_metrics recorded for this run."
                  />
                  <div className="telemetry-panel overflow-hidden">
                    <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5">
                      <h3 className="text-xs font-semibold text-slate-200">Loss Anomalies</h3>
                      <span className="font-mono text-[10px] text-slate-500">
                        {telemetry.loss_anomalies.length} rows
                      </span>
                    </div>
                    {telemetry.loss_anomalies.length === 0 ? (
                      <div className="px-4 py-6 text-center text-xs text-slate-500">
                        No loss anomalies recorded for this run.
                      </div>
                    ) : (
                      <div className="max-h-60 overflow-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 border-b border-slate-800 bg-obsidian-950 font-mono text-[10px] uppercase text-slate-400">
                            <tr>
                              <th className="px-3 py-2 whitespace-nowrap">step</th>
                              <th className="px-3 py-2 whitespace-nowrap">anomaly_type</th>
                              <th className="px-3 py-2 whitespace-nowrap">delta_loss</th>
                              <th className="px-3 py-2 whitespace-nowrap">suspected_cause</th>
                              <th className="px-3 py-2 whitespace-nowrap">action</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 font-mono text-[11px] tabular-nums">
                            {telemetry.loss_anomalies.slice(0, 30).map((row, idx) => {
                              const stepVal = toNumeric(row.step);
                              const active = stepVal !== null && inspectedStep === stepVal;
                              return (
                                <tr
                                  key={idx}
                                  onClick={() => {
                                    if (stepVal !== null && selectedRunId) {
                                      void inspectAnomalyStep(selectedRunId, stepVal);
                                    }
                                  }}
                                  className={`cursor-pointer transition ${
                                    active
                                      ? 'bg-rose-500/15'
                                      : 'hover:bg-obsidian-850/60'
                                  }`}
                                >
                                  <td className="px-3 py-1.5 text-rose-300 whitespace-nowrap">
                                    {renderCellValue(row.step)}
                                  </td>
                                  <td className="px-3 py-1.5 text-slate-200 whitespace-nowrap">
                                    {renderCellValue(row.anomaly_type)}
                                  </td>
                                  <td className="px-3 py-1.5 text-slate-300 whitespace-nowrap">
                                    {renderCellValue(row.delta_loss)}
                                  </td>
                                  <td className="px-3 py-1.5 text-slate-300 whitespace-nowrap">
                                    {renderCellValue(row.suspected_cause)}
                                  </td>
                                  <td className="px-3 py-1.5 whitespace-nowrap">
                                    <button
                                      type="button"
                                      disabled={stepVal === null || !selectedRunId}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        if (stepVal !== null && selectedRunId) {
                                          void inspectAnomalyStep(selectedRunId, stepVal);
                                        }
                                      }}
                                      className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-500/20 disabled:opacity-40"
                                    >
                                      <Search className="h-3 w-3" />
                                      Inspect Step
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>

                {/* Spike Forensic Inspector */}
                {inspectedStep !== null && selectedRunId && (
                  <div
                    data-testid="spike-forensics-inspector"
                    className="telemetry-panel space-y-4 border-rose-500/40 p-4"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <AlertOctagon className="h-4 w-4 text-rose-400" />
                          <h3 className="text-sm font-semibold text-slate-100">
                            Spike Forensic Inspector — {selectedRunId} @ step {inspectedStep}
                          </h3>
                        </div>
                        {forensics?.anomalies[0] && (
                          <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-300">
                            <Badge tone="rose">
                              {renderCellValue(forensics.anomalies[0].anomaly_type)}
                            </Badge>
                            {forensics.anomalies[0].delta_loss !== undefined && (
                              <span>
                                Δloss: {renderCellValue(forensics.anomalies[0].delta_loss)}
                              </span>
                            )}
                            {forensics.anomalies[0].z_score !== undefined && (
                              <span>
                                z-score: {renderCellValue(forensics.anomalies[0].z_score)}
                              </span>
                            )}
                            {forensics.anomalies[0].suspected_cause !== undefined &&
                              forensics.anomalies[0].suspected_cause !== null && (
                                <span className="text-slate-400">
                                  cause: {renderCellValue(forensics.anomalies[0].suspected_cause)}
                                </span>
                              )}
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={closeForensics}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-obsidian-950 px-2.5 py-1 text-xs text-slate-300 hover:text-slate-100"
                      >
                        <X className="h-3.5 w-3.5" />
                        Close
                      </button>
                    </div>

                    {forensicsError && (
                      <ErrorBanner
                        title="Forensics Load Failed"
                        message={forensicsError}
                        onRetry={() => void inspectAnomalyStep(selectedRunId, inspectedStep)}
                      />
                    )}

                    {forensicsLoading ? (
                      <div className="py-6 text-center font-mono text-xs text-slate-400">
                        Loading anomaly forensics…
                      </div>
                    ) : forensics ? (
                      <div className="space-y-4">
                        <div className="grid gap-4 lg:grid-cols-2">
                          <CompactTelemetryTable
                            title="Surrounding Step Window (±5 steps)"
                            rows={forensics.step_window}
                            preferredColumns={[
                              'step',
                              'train_loss',
                              'train_bpb',
                              'val_bpb_overall',
                              'lr',
                              'grad_norm_global',
                            ]}
                            emptyMessage="No surrounding step_metrics found in this window."
                          />
                          <CompactTelemetryTable
                            title="Top Layer Gradient Norms at Step"
                            rows={forensics.layer_metrics}
                            preferredColumns={[
                              'layer_idx',
                              'component',
                              'grad_norm',
                              'act_max',
                              'param_norm',
                              'outlier_kurtosis',
                            ]}
                            emptyMessage="No layer_metrics recorded at this step."
                          />
                        </div>

                        <CompactTelemetryTable
                          title="Simultaneous GPU Hardware Telemetry"
                          rows={forensics.resource_profiles}
                          preferredColumns={[
                            'rank',
                            'gpu_sm_util_pct',
                            'hbm_alloc_gb',
                            'step_time_ms',
                            'mfu',
                            'ecc_xid_count',
                          ]}
                          emptyMessage="No resource_profiles recorded at this step."
                        />

                        <div className="rounded-xl border border-slate-800 bg-obsidian-950/80 p-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <h4 className="text-xs font-semibold text-slate-200">
                              Offending Batch &amp; Ranked Suspect Documents
                            </h4>
                            <span className="font-mono text-[10px] text-slate-400">
                              batch_hash:{' '}
                              <span className="text-cyan-300">
                                {forensics.bad_batch_hash ?? 'none recorded'}
                              </span>
                            </span>
                          </div>
                          {forensics.suspect_documents.length === 0 ? (
                            <p className="mt-2 text-xs text-slate-500">
                              No forensics batch manifest recorded for this run and step yet.
                            </p>
                          ) : (
                            <div className="mt-2 max-h-56 overflow-auto">
                              <table className="w-full text-left text-xs">
                                <thead className="sticky top-0 border-b border-slate-800 bg-obsidian-950 font-mono text-[10px] uppercase text-slate-400">
                                  <tr>
                                    <th className="px-3 py-1.5 whitespace-nowrap">doc_id</th>
                                    <th className="px-3 py-1.5 whitespace-nowrap">domain</th>
                                    <th className="px-3 py-1.5 whitespace-nowrap">mean_nll</th>
                                    <th className="px-3 py-1.5 whitespace-nowrap">quality_score</th>
                                    <th className="px-3 py-1.5 whitespace-nowrap">token_count</th>
                                    <th className="px-3 py-1.5 whitespace-nowrap">nonfinite_nll</th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-800/60 font-mono text-[11px] tabular-nums">
                                  {forensics.suspect_documents.map((doc) => (
                                    <tr key={doc.doc_id} className="hover:bg-obsidian-850/60">
                                      <td className="px-3 py-1.5 text-rose-300 whitespace-nowrap">
                                        {doc.doc_id}
                                      </td>
                                      <td className="px-3 py-1.5 text-slate-300 whitespace-nowrap">
                                        {doc.domain}
                                      </td>
                                      <td className="px-3 py-1.5 text-slate-200 whitespace-nowrap">
                                        {renderCellValue(doc.mean_nll)}
                                      </td>
                                      <td className="px-3 py-1.5 text-slate-300 whitespace-nowrap">
                                        {renderCellValue(doc.quality_score)}
                                      </td>
                                      <td className="px-3 py-1.5 text-slate-300 whitespace-nowrap">
                                        {doc.token_count}
                                      </td>
                                      <td className="px-3 py-1.5 text-amber-300 whitespace-nowrap">
                                        {doc.has_nonfinite_nll ? 'true' : 'false'}
                                      </td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </div>
                      </div>
                    ) : null}
                  </div>
                )}
              </>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}
