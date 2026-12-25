import {
  ArrowUpRight,
  ChevronDown,
  Crosshair,
  Info,
  Layers3,
  RotateCcw,
  Trophy,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import type { FrontierAnchor, FrontierInternalSeries, FrontierXAxis } from '../../api/types';
import { Popover } from '../../components/Popover';
import {
  computeIsoLossCrosshair,
  formatBpb,
  formatMultiplier,
  formatSci,
  formatTimestamp,
  formatXValue,
} from '../../utils/format';
import type { FrontierData } from './data';

interface LossComparisonProps {
  data: FrontierData;
  axis: FrontierXAxis;
  anchor: FrontierAnchor | null;
  target: number;
  setTarget: (value: number) => void;
  inspect: (run: FrontierInternalSeries) => void;
  cptMode?: boolean;
  baseCheckpoint?: string | null;
  queuedInCheckpoint?: number;
}

function ComparisonBar({
  name,
  value,
  max,
  axis,
  color,
}: {
  name: string;
  value: number | null;
  max: number;
  axis: FrontierXAxis;
  color: string;
}) {
  return (
    <div>
      <div className="flex flex-wrap justify-between gap-1 text-[13px]">
        <span className="text-slate-400">{name}</span>
        <span className="font-mono text-[12px] text-slate-100">{formatXValue(value, axis)}</span>
      </div>
      {value != null && max > 0 && (
        <div className="mt-1.5 h-1.5 overflow-hidden rounded bg-white/[0.07]">
          <div className={`h-full rounded ${color}`} style={{ width: `${(100 * value) / max}%` }} />
        </div>
      )}
    </div>
  );
}

export function LossComparison({
  data,
  axis,
  anchor,
  target,
  setTarget,
  inspect,
  cptMode = false,
  baseCheckpoint = null,
  queuedInCheckpoint = 0,
}: LossComparisonProps) {
  const [editing, setEditing] = useState(false);
  const [selectedBaselineId, setSelectedBaselineId] = useState<string>('');
  const { leader, runs, external, losses, step0BaselineBpb } = data;
  const min = losses[0];
  const max = losses[losses.length - 1];

  // In CPT mode with >=2 runs, allow selecting any checkpoint run as the compute-multiplier baseline
  // (defaulting to the highest-compute non-leader run so head-to-head multipliers appear automatically).
  const distinctRuns = useMemo(() => {
    const seen = new Map<string, (typeof runs)[number]>();
    for (const r of runs) {
      if (!seen.has(r.run_id)) seen.set(r.run_id, r);
    }
    return Array.from(seen.values());
  }, [runs]);

  const effectiveBaselineId = useMemo(() => {
    if (!cptMode || distinctRuns.length < 2) return null;
    if (selectedBaselineId && distinctRuns.some((r) => r.run_id === selectedBaselineId)) {
      return selectedBaselineId;
    }
    const nonLeaders = distinctRuns.filter((r) => r.run_id !== leader?.run_id);
    if (!nonLeaders.length) return distinctRuns[0].run_id;
    return nonLeaders[nonLeaders.length - 1].run_id;
  }, [cptMode, distinctRuns, selectedBaselineId, leader]);

  const effectiveBaselineRun = useMemo(
    () => distinctRuns.find((r) => r.run_id === effectiveBaselineId) ?? null,
    [distinctRuns, effectiveBaselineId],
  );

  const comparison = useMemo(
    () =>
      computeIsoLossCrosshair(target, runs, anchor, external, axis, {
        cptMode,
        baselineRunId: effectiveBaselineId,
      }),
    [target, runs, anchor, external, axis, cptMode, effectiveBaselineId],
  );
  const {
    bestInternalX,
    anchorX,
    effectiveMultiplierVsAnchor,
    baselineRunX,
    baselineRunLabel,
    effectiveMultiplierVsBaseline,
    nearestExternal,
  } = comparison;
  const largest = Math.max(bestInternalX ?? 0, anchorX ?? 0, baselineRunX ?? 0);
  const progress = max === min ? 0 : ((target - min) / (max - min)) * 100;
  const deltaFromStep0 =
    cptMode && leader && step0BaselineBpb != null ? leader.best.bpb - step0BaselineBpb : null;

  return (
    <aside className="frontier-summary">
      {leader && (
        <section className="telemetry-panel leader-panel p-5">
          <h2 className="flex items-center gap-2 text-sm font-medium text-slate-200">
            <Trophy size={16} className="text-[#a6bcff]" />
            {cptMode
              ? 'Leading CPT checkpoint'
              : leader.is_pareto_frontier
                ? 'Leading Pareto run'
                : 'Lowest loss run'}
          </h2>
          <div className="my-2 flex flex-wrap items-baseline gap-x-2">
            <strong className="text-[32px] font-semibold leading-tight tracking-[-0.045em] tabular-nums">
              {formatBpb(leader.best.bpb)}
            </strong>
            <span className="text-[13px] text-slate-400">
              BPB at {formatXValue(leader.best.x, axis)}
            </span>
          </div>
          <button
            type="button"
            onClick={() => inspect(leader)}
            aria-haspopup="dialog"
            className="inline-flex max-w-full items-center gap-1.5 text-left font-mono text-[12px] text-[#a6bcff] hover:underline"
          >
            {leader.run_id}
            <ArrowUpRight size={14} className="shrink-0" />
          </button>
          {deltaFromStep0 != null && step0BaselineBpb != null && (
            <p className="mt-2 font-mono text-[11px] text-emerald-300 tabular-nums">
              {deltaFromStep0 <= 0 ? '' : '+'}
              {deltaFromStep0.toFixed(4)} BPB vs step 0 ({formatBpb(step0BaselineBpb)})
            </p>
          )}
        </section>
      )}

      <section className="telemetry-panel flex-1 p-5" aria-label="Iso-loss comparison">
        <div className="flex items-center gap-2">
          <Crosshair size={17} className="text-[#a6bcff]" />
          <h2 className="section-title">Iso-loss comparison</h2>
          <div className="ml-auto">
            <Popover
              label="About iso-loss comparison"
              className="icon-btn -my-2 -mr-2"
              trigger={<Info size={16} />}
            >
              Compare the compute needed to reach the same loss. Between checkpoints, ReiShI
              estimates compute on a logarithmic scale. The multiplier divides the anchor’s estimate
              by the lowest compute among matching runs.
            </Popover>
          </div>
        </div>

        <div className="mt-5 flex items-center justify-between gap-2">
          <label htmlFor="iso-loss-slider" className="text-[13px] text-slate-300">
            Target BPB
          </label>
          <div className="flex items-center gap-1.5">
            {target !== data.target && data.target != null && (
              <button
                type="button"
                className="icon-btn -my-1 h-7 min-h-7 w-7"
                title="Reset target loss"
                aria-label="Reset target loss"
                onClick={() => {
                  if (data.target != null) setTarget(data.target);
                }}
              >
                <RotateCcw size={13} />
              </button>
            )}
            {editing ? (
              <input
                type="number"
                autoFocus
                aria-label="Exact target loss"
                min={min}
                max={max}
                step="any"
                className="telemetry-input h-8 w-28 px-2 font-mono"
                defaultValue={target}
                onFocus={(e) => e.currentTarget.select()}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') setEditing(false);
                  if (e.key === 'Enter') {
                    if (e.currentTarget.reportValidity()) e.currentTarget.blur();
                  }
                }}
                onBlur={(e) => {
                  if (
                    e.currentTarget.validity.valid &&
                    Number.isFinite(e.currentTarget.valueAsNumber)
                  ) {
                    setTarget(e.currentTarget.valueAsNumber);
                  }
                  setEditing(false);
                }}
              />
            ) : (
              <button
                type="button"
                disabled={min === max}
                title="Enter an exact target loss"
                aria-label="Enter an exact target loss"
                onClick={() => setEditing(true)}
                className="rounded-md bg-[#91afff]/10 px-2 py-1 font-mono text-sm font-medium text-[#abc1ff] hover:bg-[#91afff]/20"
              >
                {formatBpb(target)}
              </button>
            )}
          </div>
        </div>
        <input
          id="iso-loss-slider"
          type="range"
          min={min}
          max={max}
          step="any"
          className="loss-slider mt-2"
          disabled={min === max}
          value={target}
          style={{
            background: `linear-gradient(to right, var(--accent) ${progress}%, #353b49 ${progress}%)`,
          }}
          onChange={(event) => setTarget(Number(event.target.value))}
        />
        <div className="flex justify-between font-mono text-[11px] text-slate-400">
          <span>{formatBpb(min)}</span>
          <span>{formatBpb(max)}</span>
        </div>

        <div className="my-4 space-y-3.5 border-t border-white/[0.08] pt-4">
          {comparison.bestInternalLabel ? (
            <div className="space-y-1">
              <p className="text-xs text-slate-400">Most efficient run at target</p>
              <p className="font-mono text-[12px] text-slate-100">{comparison.bestInternalLabel}</p>
            </div>
          ) : (
            <p className="text-xs leading-relaxed text-slate-400">
              No internal trajectory crosses this target.
            </p>
          )}
          {bestInternalX != null && (
            <ComparisonBar
              name="Run"
              value={bestInternalX}
              max={largest}
              axis={axis}
              color="bg-[#91afff]"
            />
          )}
          {anchor && (
            <ComparisonBar
              name="Anchor"
              value={anchorX}
              max={largest}
              axis={axis}
              color="bg-[#efb76a]"
            />
          )}
          {cptMode && distinctRuns.length >= 2 && (
            <div className="space-y-2.5 border-t border-white/[0.06] pt-3">
              <label className="block text-[11px] text-slate-400">
                Baseline run for multiplier
                <select
                  aria-label="CPT baseline run"
                  value={effectiveBaselineId ?? ''}
                  onChange={(e) => setSelectedBaselineId(e.target.value)}
                  className="telemetry-input mt-1 w-full font-mono text-[11px]"
                >
                  {distinctRuns.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.experiment_short_code ? `${r.experiment_short_code} · ${r.run_id}` : r.run_id}
                    </option>
                  ))}
                </select>
              </label>
              {baselineRunX != null && (
                <ComparisonBar
                  name={baselineRunLabel ? `Baseline · ${baselineRunLabel}` : 'Baseline'}
                  value={baselineRunX}
                  max={largest}
                  axis={axis}
                  color="bg-[#efb76a]"
                />
              )}
              {effectiveMultiplierVsBaseline != null ? (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[13px] text-slate-300">Multiplier vs. baseline</span>
                  <strong
                    className={`text-xl font-semibold tracking-tight tabular-nums ${effectiveMultiplierVsBaseline >= 1 ? 'text-emerald-300' : 'text-amber-300'}`}
                  >
                    {formatMultiplier(effectiveMultiplierVsBaseline)}
                  </strong>
                </div>
              ) : (
                effectiveBaselineRun && (
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                    <span>
                      Baseline best is {formatBpb(effectiveBaselineRun.best.bpb)} BPB (no crossing
                      at {formatBpb(target)}).
                    </span>
                    <button
                      type="button"
                      onClick={() => setTarget(effectiveBaselineRun.best.bpb)}
                      className="rounded border border-amber-400/35 bg-amber-500/10 px-2 py-0.5 font-mono text-[11px] text-amber-200 transition hover:bg-amber-500/20"
                    >
                      Match {formatBpb(effectiveBaselineRun.best.bpb)}
                    </button>
                  </div>
                )
              )}
            </div>
          )}
          {effectiveMultiplierVsAnchor != null && (
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] text-slate-300">Efficiency vs. anchor</span>
              <strong
                className={`text-xl font-semibold tracking-tight tabular-nums ${effectiveMultiplierVsAnchor >= 1 ? 'text-emerald-300' : 'text-amber-300'}`}
              >
                {formatMultiplier(effectiveMultiplierVsAnchor)}
              </strong>
            </div>
          )}
          {nearestExternal && (
            <div className="rounded-lg bg-white/[0.04] p-3 text-xs text-slate-400">
              Closest external model
              <p className="my-1 font-medium text-white">{nearestExternal.modelName}</p>
              {nearestExternal.organization} · {formatBpb(nearestExternal.bpb)} BPB
              {nearestExternal.multiplierVsBest != null && (
                <p>{formatMultiplier(nearestExternal.multiplierVsBest)} the run’s compute</p>
              )}
            </div>
          )}
        </div>
        {anchor ? (
          <details className="border-t border-white/[0.08] pt-4 text-xs">
            <summary className="flex cursor-pointer list-none items-center gap-2 text-slate-300 hover:text-white">
              <Layers3 size={15} className="shrink-0 text-[#efb76a]" />
              <span className="min-w-0 truncate" title={anchor.version_tag}>
                anchor: {anchor.version_tag}
              </span>
              <ChevronDown size={15} className="ml-auto shrink-0" />
            </summary>
            <dl className="metric-list mt-4">
              <div>
                <dt>Run</dt>
                <dd>{anchor.promoted_from_run_id ?? '—'}</dd>
              </div>
              <div>
                <dt>Created</dt>
                <dd>{formatTimestamp(anchor.created_at)} UTC</dd>
              </div>
              {Object.entries(anchor.curve_fit_params).map(([key, value]) => (
                <div key={key}>
                  <dt>{key}</dt>
                  <dd>{formatSci(value, 3)}</dd>
                </div>
              ))}
            </dl>
          </details>
        ) : (
          <p className="text-xs text-slate-400">
            {cptMode
              ? distinctRuns.length >= 2
                ? 'Comparing CPT checkpoints directly against the selected baseline run above.'
                : queuedInCheckpoint > 0
                  ? `From-scratch anchor hidden in CPT mode. ${queuedInCheckpoint} queued/running ${queuedInCheckpoint === 1 ? 'experiment' : 'experiments'} on ${baseCheckpoint ?? 'this checkpoint'} will unlock head-to-head compute multipliers once evaluated.`
                  : 'From-scratch scaling anchor is hidden in continued pretrain mode.'
              : 'No active anchor for this suite and axis.'}
          </p>
        )}
      </section>
    </aside>
  );
}
