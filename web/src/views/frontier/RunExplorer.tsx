import { useState } from 'react';
import { ArrowDown, ArrowUp, ChevronRight, Search } from 'lucide-react';
import type { FrontierInternalSeries, FrontierXAxis } from '../../api/types';
import { formatBpb, formatWallclockTick } from '../../utils/format';
import { formatCompactFlops } from '../../utils/primeChartTheme';
import { getAxisLabels, type FrontierData } from './data';

interface RunExplorerProps {
  data: FrontierData;
  axis: FrontierXAxis;
  inspect: (run: FrontierInternalSeries) => void;
  showSuite: boolean;
  showDomain: boolean;
  cptMode?: boolean;
}

export function RunExplorer({
  data,
  axis,
  inspect,
  showSuite,
  showDomain,
  cptMode = false,
}: RunExplorerProps) {
  const axisLabels = getAxisLabels(cptMode);
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState<'bpb' | 'x' | 'run'>('bpb');
  const [descending, setDescending] = useState(false);
  const rows = data.runs
    .filter((run) =>
      [
        run.run_id,
        run.experiment_short_code,
        run.experiment_title,
        run.axis,
        run.domain,
        run.eval_suite_id,
      ]
        .join(' ')
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
    )
    .sort(
      (a, b) =>
        (descending ? -1 : 1) *
        (sort === 'run' ? a.run_id.localeCompare(b.run_id) : a.best[sort] - b.best[sort]),
    );
  return (
    <section className="telemetry-panel overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
        <h2 className="section-title">
          Run explorer{' '}
          <span className="ml-1 text-sm font-normal text-slate-400">{rows.length}</span>
        </h2>
        <label className="relative">
          <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            aria-label="Search frontier runs"
            placeholder="Search runs…"
            value={query}
            className="telemetry-input w-48 pl-9"
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
      </div>
      <div className="max-h-[358px] overflow-auto">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-[#191d26] text-slate-400">
            <tr>
              {(
                [
                  ['run', 'Run'],
                  ['x', axisLabels[axis]],
                  ['bpb', 'Best BPB'],
                ] as const
              ).map(([key, label]) => (
                <th
                  key={key}
                  className={key === 'run' ? 'pl-5' : 'pl-3 text-right'}
                  aria-sort={sort !== key ? 'none' : descending ? 'descending' : 'ascending'}
                >
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 whitespace-nowrap py-2.5 text-xs font-medium hover:text-white"
                    onClick={() => {
                      setSort(key);
                      setDescending(sort === key && !descending);
                    }}
                  >
                    <span className={key === 'x' ? 'max-sm:sr-only' : ''}>{label}</span>
                    {key === 'x' && (
                      <span className="sm:hidden" aria-hidden>
                        {axis === 'wallclock' ? 'GPU-h' : 'FLOPs'}
                      </span>
                    )}
                    {sort === key && (descending ? <ArrowDown size={13} /> : <ArrowUp size={13} />)}
                  </button>
                </th>
              ))}
              <th aria-label="Inspect" />
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.06]">
            {rows.map((run) => (
              <tr
                key={run.key}
                className="cursor-pointer hover:bg-white/[0.04] focus-within:bg-white/[0.04]"
                onClick={() => inspect(run)}
              >
                <td className="py-2.5 pl-5 pr-2">
                  <button
                    type="button"
                    className="flex items-center gap-2.5 text-left"
                    aria-haspopup="dialog"
                  >
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${run === data.leader ? 'bg-[#91afff]' : run.is_pareto_frontier ? 'bg-[#56dbbc]' : 'border border-slate-400'}`}
                    />
                    <span>
                      <span className="block font-medium text-slate-100 [overflow-wrap:anywhere]">
                        {run.run_id}
                      </span>
                      <span className="mt-0.5 block text-[11px] text-slate-400 [overflow-wrap:anywhere]">
                        {[
                          run.experiment_short_code,
                          run.is_continued_pretrain
                            ? run.upstream_flops_accounted === false
                              ? 'CPT (unaccounted)'
                              : 'CPT (cumulative)'
                            : null,
                          showSuite && run.eval_suite_id,
                          showDomain && run.domain,
                          run.axis?.replaceAll('_', ' '),
                        ]
                          .filter(Boolean)
                          .join(' · ')}
                      </span>
                    </span>
                  </button>
                </td>
                <td className="px-1 text-right font-mono text-[12px] text-slate-300">
                  {axis === 'wallclock'
                    ? formatWallclockTick(run.best.x)
                    : formatCompactFlops(run.best.x)}
                </td>
                <td className="pl-2 text-right font-mono text-[12px]">{formatBpb(run.best.bpb)}</td>
                <td className="pl-2 pr-4 text-slate-500">
                  <ChevronRight size={15} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!rows.length && (
          <p className="p-6 text-center text-sm text-slate-400">No runs match this search.</p>
        )}
      </div>
    </section>
  );
}
