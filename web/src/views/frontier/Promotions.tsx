import { useMemo, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import type { WaterfallItem } from '../../api/types';
import { EChart } from '../../components/EChart';
import { EmptyState } from '../../components/EmptyState';
import { formatMultiplier } from '../../utils/format';
import {
  PRIME_COLORS as colors,
  PRIME_MONO_FONT,
  PRIME_SANS_FONT,
  primeTooltipBase,
} from '../../utils/primeChartTheme';

const metrics = [
  { id: 'flop', label: 'FLOPs', color: colors.hero },
  { id: 'wallclock', label: 'Wallclock', color: colors.emerald },
] as const;

export function Promotions({ items }: { items: WaterfallItem[] }) {
  const [mode, setMode] = useState('both');
  const [log, setLog] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const rows = useMemo(
    () => [...items].sort((a, b) => a.generation_seq - b.generation_seq),
    [items],
  );
  const active = rows.find((row) => row.generation_seq === selected) ?? rows[rows.length - 1];
  const cumulative = rows
    .flatMap((r) => [r.cumulative_m_flop, r.cumulative_m_wallclock])
    .filter((v) => v > 0);
  const low = Math.log(Math.min(1, ...cumulative));
  const high = Math.log(Math.max(1, ...cumulative));
  const position = (v: number) => (high === low ? 50 : ((Math.log(v) - low) * 100) / (high - low));
  const option = useMemo(() => {
    const ticks = {
      color: colors.textMuted,
      fontFamily: PRIME_MONO_FONT,
      fontSize: 11,
      formatter: (v: number) => `${Number(v.toPrecision(3))}×`,
      hideOverlap: true,
    };
    const series = metrics
      .filter((m) => mode === 'both' || mode === m.id)
      .flatMap(({ id, label, color }) => [
        {
          name: `${label} per generation`,
          type: 'bar',
          yAxisIndex: log ? 0 : 1,
          data: rows.map((r) => r[`incremental_m_${id}`]),
          barMaxWidth: 22,
          itemStyle: { color, opacity: 0.35, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: `${label} cumulative`,
          type: 'line',
          symbol: id === 'flop' ? 'circle' : 'diamond',
          data: rows.map((r) => r[`cumulative_m_${id}`]),
          symbolSize: 8,
          itemStyle: { color, borderWidth: 1, borderColor: colors.stageBg },
          lineStyle: { color, width: 2.5, type: id === 'flop' ? 'solid' : 'dashed' },
        },
      ]);
    return {
      backgroundColor: colors.stageBg,
      tooltip: { ...primeTooltipBase('axis'), valueFormatter: (v: number) => formatMultiplier(v) },
      legend: {
        type: 'scroll',
        left: 'center',
        itemGap: 14,
        itemWidth: 17,
        itemHeight: 9,
        textStyle: { color: colors.textMuted, fontFamily: PRIME_SANS_FONT, fontSize: 11 },
        pageIconColor: colors.hero,
        pageTextStyle: { color: colors.textMuted },
      },
      grid: { top: 48, left: 48, right: log ? 22 : 54, bottom: 42 },
      xAxis: {
        type: 'category',
        data: rows.map((r) => `G${r.generation_seq} · ${r.label}`),
        axisLine: { lineStyle: { color: colors.spine } },
        axisTick: { show: false },
        axisLabel: { ...ticks, margin: 12, formatter: (v: string) => v.split(' · ')[0] },
      },
      yAxis: [
        {
          type: log ? 'log' : 'value',
          axisLabel: ticks,
          splitLine: { lineStyle: { color: colors.gridDotted, type: [3, 4] } },
        },
        ...(!log ? [{ type: 'value', axisLabel: ticks, splitLine: { show: false } }] : []),
      ],
      series,
    };
  }, [rows, mode, log]);

  return (
    <section className="telemetry-panel min-w-0 p-5">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h2 className="section-title">Efficiency gains</h2>
        {active && (
          <div className="flex items-center gap-2">
            <select
              className="telemetry-input"
              value={mode}
              aria-label="Efficiency metric"
              onChange={(e) => setMode(e.target.value)}
            >
              <option value="both">Both metrics</option>
              {metrics.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="telemetry-btn-secondary"
              aria-pressed={log}
              title={log ? 'Switch to dual axes' : 'Switch to a shared log scale'}
              onClick={() => setLog(!log)}
            >
              {log ? 'Log scale' : 'Dual axis'}
            </button>
          </div>
        )}
      </div>
      {!active ? (
        <EmptyState
          title="No Frontier Promotions Recorded"
          description="Efficiency gains appear when a run is promoted to the frontier."
        />
      ) : (
        <>
          <p className="mb-4 text-xs text-slate-400">
            {log
              ? 'Lines and bars share a logarithmic scale.'
              : 'Lines show cumulative gains (left). Bars show each generation’s gain (right).'}
          </p>
          <EChart
            option={option}
            height={280}
            ariaLabel="Compounded multiplier waterfall chart"
            testId="waterfall-chart"
          />
          <details className="border-t border-white/10 pt-3">
            <summary className="flex cursor-pointer list-none items-center justify-between gap-3 text-xs text-slate-300">
              <span>Generation details ({rows.length})</span>
              <ChevronDown size={16} />
            </summary>
            <div className="mt-3 space-y-1">
              <p className="mb-2 text-[12px] text-slate-400">
                Cumulative multipliers on a log scale ·{' '}
                <span className="text-[#a8bfff]">FLOPs</span> and{' '}
                <span className="text-emerald-300">wallclock</span>
              </p>
              {rows.map((r) => (
                <button
                  type="button"
                  key={r.generation_seq}
                  onClick={() => setSelected(r.generation_seq)}
                  aria-pressed={active === r}
                  className="w-full rounded-lg px-2 py-2 text-left text-xs text-slate-300 hover:bg-white/5 aria-pressed:bg-[#93b4ff]/10"
                >
                  <span className="flex justify-between gap-2">
                    <span>
                      G{r.generation_seq} · {r.label}
                    </span>
                    <span className="shrink-0 font-mono text-[#a8bfff]">
                      {formatMultiplier(r.cumulative_m_flop)}{' '}
                      <span className="text-emerald-300">
                        {formatMultiplier(r.cumulative_m_wallclock)}
                      </span>
                    </span>
                  </span>
                  <span
                    className="relative mx-1 mt-2 block h-2 rounded bg-white/5"
                    aria-hidden="true"
                  >
                    <span
                      className="absolute inset-y-0 w-px bg-slate-400"
                      style={{ left: `${position(1)}%` }}
                    />
                    {r.cumulative_m_flop > 0 && r.cumulative_m_wallclock > 0 && (
                      <span
                        className="absolute inset-y-0 bg-[#91afff]/25"
                        style={{
                          left: `${position(Math.min(r.cumulative_m_flop, r.cumulative_m_wallclock))}%`,
                          width: `${Math.abs(position(r.cumulative_m_flop) - position(r.cumulative_m_wallclock))}%`,
                        }}
                      />
                    )}
                    {metrics.map(
                      (m) =>
                        r[`cumulative_m_${m.id}`] > 0 && (
                          <span
                            key={m.id}
                            className="absolute h-2 w-2 -translate-x-1/2 rounded-full"
                            style={{
                              backgroundColor: m.color,
                              left: `${position(r[`cumulative_m_${m.id}`])}%`,
                            }}
                          />
                        ),
                    )}
                  </span>
                  {active === r && (
                    <span className="mt-2 block leading-relaxed text-slate-400">
                      {r.promoted_run_id} · {r.axis}
                      <br />
                      Incremental FLOPs {formatMultiplier(r.incremental_m_flop)} · Wallclock{' '}
                      {formatMultiplier(r.incremental_m_wallclock)}
                    </span>
                  )}
                </button>
              ))}
            </div>
          </details>
        </>
      )}
    </section>
  );
}
