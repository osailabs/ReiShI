import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsCoreOption } from 'echarts';
import { LineChart } from 'lucide-react';
import { reishiApi } from '../api/client';
import type { MonorepoViewResponse } from '../api/types';
import { EChart } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge } from '../components/StatusBadges';
import { formatBpb, formatShortDate, formatTimestamp } from '../utils/format';

interface MonorepoViewProps {
  refreshToken: number;
}

export function MonorepoView({ refreshToken }: MonorepoViewProps) {
  const [data, setData] = useState<MonorepoViewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [yScale, setYScale] = useState<'linear' | 'log'>('linear');

  const fetchData = useCallback(async () => {
    setLoading(true);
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

  const summary = useMemo(() => {
    if (!data || data.points.length === 0) return null;
    const sorted = [...data.points].sort(
      (a, b) => new Date(a.ts).getTime() - new Date(b.ts).getTime(),
    );
    const latest = sorted[sorted.length - 1];
    const evalValues = sorted
      .map((p) => p.eval_log_ppl)
      .filter((v): v is number => v !== null && Number.isFinite(v));
    const bestEval = evalValues.length > 0 ? Math.min(...evalValues) : null;
    const paretoCount = sorted.filter((p) => p.is_pareto_frontier).length;
    return {
      latestGap: latest.generalization_gap_log_ppl,
      latestTs: latest.ts,
      bestEval,
      paretoCount,
      thresholdCount: data.capability_thresholds.length,
    };
  }, [data]);

  const chartOption = useMemo<EChartsCoreOption>(() => {
    if (!data || data.points.length === 0) return {};
    const sorted = [...data.points].sort(
      (a, b) => new Date(a.ts).getTime() - new Date(b.ts).getTime(),
    );

    const pretrainSeries = sorted
      .filter((p) => p.pretrain_log_ppl !== null)
      .map((p) => ({
        value: [p.ts, p.pretrain_log_ppl],
        runId: p.run_id,
        shortCode: p.experiment_short_code,
        isPareto: p.is_pareto_frontier,
      }));

    const evalSeries = sorted
      .filter((p) => p.eval_log_ppl !== null)
      .map((p) => ({
        value: [p.ts, p.eval_log_ppl],
        runId: p.run_id,
        shortCode: p.experiment_short_code,
        isPareto: p.is_pareto_frontier,
        gap: p.generalization_gap_log_ppl,
      }));

    const markLineData = data.capability_thresholds.map((th) => ({
      yAxis: th.target_value,
      name: th.label,
      label: {
        formatter: `${th.label} (${th.target_value.toFixed(3)})`,
        position: 'insideEndTop',
        color: '#fcd34d',
        fontFamily: 'JetBrains Mono, monospace',
        fontSize: 10,
      },
    }));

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
      grid: { top: 48, left: 72, right: 44, bottom: 100 },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
        { type: 'inside', yAxisIndex: 0, filterMode: 'none', zoomOnMouseWheel: 'shift' },
        {
          type: 'slider',
          xAxisIndex: 0,
          bottom: 36,
          height: 18,
          filterMode: 'none',
          borderColor: '#1e293b',
          backgroundColor: '#0b1018',
          fillerColor: 'rgba(52, 211, 153, 0.16)',
          handleStyle: { color: '#34d399', borderColor: '#34d399' },
          textStyle: { color: '#64748b', fontSize: 9 },
        },
        {
          type: 'slider',
          yAxisIndex: 0,
          right: 8,
          top: 48,
          bottom: 100,
          width: 14,
          filterMode: 'none',
          borderColor: '#1e293b',
          backgroundColor: '#0b1018',
          fillerColor: 'rgba(52, 211, 153, 0.16)',
          handleStyle: { color: '#34d399', borderColor: '#34d399' },
          textStyle: { color: '#64748b', fontSize: 9 },
        },
      ],
      xAxis: {
        type: 'time',
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
        axisLabel: {
          color: '#94a3b8',
          fontFamily: 'JetBrains Mono, monospace',
          fontSize: 10,
        },
      },
      yAxis: {
        type: yScale === 'log' ? 'log' : 'value',
        name: yScale === 'log' ? 'Log-PPL ↓ (log)' : 'Log-PPL ↓',
        nameGap: 14,
        scale: true,
        nameTextStyle: { color: '#94a3b8', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' },
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
        axisLabel: {
          color: '#94a3b8',
          fontFamily: 'JetBrains Mono, monospace',
          fontSize: 10,
          formatter: (val: number) => val.toFixed(2),
        },
      },
      series: [
        {
          name: 'pretrain_log_ppl',
          type: 'line',
          data: pretrainSeries,
          smooth: false,
          symbolSize: 7,
          lineStyle: { color: '#38bdf8', width: 2 },
          itemStyle: { color: '#38bdf8' },
        },
        {
          name: 'eval_log_ppl',
          type: 'line',
          data: evalSeries,
          smooth: false,
          symbolSize: 8,
          lineStyle: { color: '#34d399', width: 2.4 },
          itemStyle: { color: '#34d399' },
          markLine:
            markLineData.length > 0
              ? {
                  silent: true,
                  symbol: 'none',
                  lineStyle: { color: '#f59e0b', type: 'dashed', width: 1.4 },
                  data: markLineData,
                }
              : undefined,
        },
      ],
    };
  }, [data, yScale]);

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
              <div className="mt-1 font-mono text-[10px] text-slate-500">
                lower is better
              </div>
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
                horizontal mark lines
              </div>
            </div>
          </div>

          <div className="telemetry-panel p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Monorepo Progression — pretrain_log_ppl vs. eval_log_ppl
                </h2>
                <p className="text-[11px] text-slate-400">
                  Tracks real-world generalization over time with calibrated capability threshold lines.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-0.5 rounded-md border border-slate-800 bg-obsidian-950 p-0.5 font-mono text-[10px]">
                  {(
                    [
                      ['linear', 'Linear Y'],
                      ['log', 'Log Y'],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setYScale(mode)}
                      className={`rounded px-2 py-0.5 transition ${
                        yScale === mode
                          ? 'bg-emerald-500/20 text-emerald-200'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                {summary.latestGap !== null && (
                  <Badge tone={summary.latestGap <= 0.15 ? 'emerald' : 'amber'}>
                    gap: {summary.latestGap >= 0 ? '+' : ''}
                    {summary.latestGap.toFixed(4)}
                  </Badge>
                )}
              </div>
            </div>
            <EChart
              option={chartOption}
              height={500}
              ariaLabel="Monorepo log-PPL progression chart"
              testId="monorepo-chart"
            />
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
                  {data.points.map((pt) => (
                    <tr key={`${pt.run_id}-${pt.ts}`} className="hover:bg-obsidian-850/60">
                      <td className="px-4 py-2 text-slate-400">{formatTimestamp(pt.ts)}</td>
                      <td className="px-4 py-2 text-slate-200">{pt.run_id}</td>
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
