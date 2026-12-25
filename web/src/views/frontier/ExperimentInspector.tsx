import { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { reishiApi } from '../../api/client';
import type { ExperimentItem, FrontierInternalSeries } from '../../api/types';
import { Badge, NoveltyBadge, VerdictBadge } from '../../components/StatusBadges';
import { ErrorBanner } from '../../components/ErrorBanner';
import { formatMultiplier } from '../../utils/format';

interface ExperimentInspectorProps {
  run: FrontierInternalSeries;
  onClose: () => void;
}

export function ExperimentInspector({ run: inspectedRun, onClose }: ExperimentInspectorProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [inspectedExp, setInspectedExp] = useState<ExperimentItem | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const code = inspectedRun.experiment_short_code;
  const inspectLoading = code && !inspectedExp && !inspectError;

  useEffect(() => {
    const el = dialog.current;
    if (!el) return;
    if (el.showModal) el.showModal();
    else el.open = true;
    return () => el.close?.();
  }, []);

  useEffect(() => {
    if (!code) return;
    let current = true;
    setInspectError(null);
    void reishiApi.getExperiment(code).then(
      (result) => {
        if (current) setInspectedExp(result);
      },
      (error) => {
        if (current) setInspectError(error instanceof Error ? error.message : String(error));
      },
    );
    return () => {
      current = false;
    };
  }, [code, retry]);

  return (
    <dialog
      ref={dialog}
      data-testid="experiment-inspector"
      aria-labelledby="experiment-title"
      onCancel={onClose}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      className="telemetry-panel !m-auto w-[min(760px,94vw)] text-slate-100 backdrop:bg-black/65 backdrop:backdrop-blur-sm"
    >
      <div className="p-5 sm:p-6">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs font-bold text-[#a6bcff]">
                {inspectedExp?.short_code ??
                  inspectedRun.experiment_short_code ??
                  inspectedRun.run_id}
              </span>
              {(inspectedExp?.axis ?? inspectedRun.axis) && (
                <Badge tone="blue">{inspectedExp?.axis ?? inspectedRun.axis}</Badge>
              )}
              {inspectedRun.is_continued_pretrain && (
                <Badge tone={inspectedRun.upstream_flops_accounted === false ? 'amber' : 'violet'}>
                  {inspectedRun.upstream_flops_accounted === false
                    ? 'CPT (unaccounted FLOPs)'
                    : 'CPT (cumulative FLOPs)'}
                </Badge>
              )}
              {inspectedExp && <VerdictBadge verdict={inspectedExp.verdict} />}
              {inspectedExp && <NoveltyBadge novelty={inspectedExp.novelty_status} />}
            </div>
            <h3 id="experiment-title" className="mt-2 text-lg font-semibold text-slate-100">
              {inspectedExp?.title ?? inspectedRun.experiment_title ?? inspectedRun.run_id}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="icon-btn -mr-1 -mt-1"
            aria-label="Close"
            title="Close"
          >
            <X size={18} />
          </button>
        </div>

        <dl className="my-4 grid grid-cols-2 gap-x-5 gap-y-4 border-y border-white/10 py-4 text-xs">
          <div>
            <dt className="text-slate-400">Run</dt>
            <dd className="mt-1 font-mono">{inspectedRun.run_id}</dd>
          </div>
          <div>
            <dt className="text-slate-400">Hardware · {inspectedRun.tier}</dt>
            <dd className="mt-1">{inspectedRun.hardware_sku}</dd>
          </div>
          <div>
            <dt className="text-slate-400">Evaluation suite</dt>
            <dd className="mt-1">{inspectedRun.eval_suite_id ?? '—'}</dd>
          </div>
          <div>
            <dt className="text-slate-400">Domain</dt>
            <dd className="mt-1">{inspectedRun.domain ?? '—'}</dd>
          </div>
          {inspectedRun.is_continued_pretrain && (
            <>
              <div>
                <dt className="text-slate-400">Base checkpoint</dt>
                <dd className="mt-1 font-mono text-violet-200">
                  {inspectedRun.base_checkpoint_id ?? 'Unspecified'}
                </dd>
              </div>
              <div>
                <dt className="text-slate-400">Parent run</dt>
                <dd className="mt-1 font-mono text-slate-200">
                  {inspectedRun.parent_checkpoint_run_id ?? '—'}
                </dd>
              </div>
            </>
          )}
          <div>
            <dt className="text-slate-400">
              {inspectedRun.m_flop == null && inspectedExp?.best_m_flop != null
                ? 'Best experiment FLOP multiplier'
                : 'Run FLOP multiplier'}
            </dt>
            <dd className="mt-1 text-base font-semibold text-emerald-300 tabular-nums">
              {formatMultiplier(inspectedRun.m_flop ?? inspectedExp?.best_m_flop)}
            </dd>
          </div>
          <div>
            <dt className="text-slate-400">
              {inspectedRun.m_wallclock == null && inspectedExp?.best_m_wallclock != null
                ? 'Best experiment time multiplier'
                : 'Run time multiplier'}
            </dt>
            <dd className="mt-1 text-base font-semibold text-[#a6bcff] tabular-nums">
              {formatMultiplier(inspectedRun.m_wallclock ?? inspectedExp?.best_m_wallclock)}
            </dd>
          </div>
        </dl>
        {inspectLoading ? (
          <p className="text-xs text-slate-400">Loading experiment details…</p>
        ) : inspectError ? (
          <ErrorBanner
            title="Experiment lookup failed"
            message={inspectError}
            onRetry={() => setRetry((n) => n + 1)}
          />
        ) : inspectedExp ? (
          <div className="space-y-4 text-sm leading-relaxed">
            <section>
              <h4 className="mb-1 font-semibold">Hypothesis</h4>
              <p className="whitespace-pre-wrap text-slate-300">{inspectedExp.hypothesis}</p>
            </section>
            <section>
              <h4 className="mb-1 font-semibold">Diagnosis</h4>
              <p className="whitespace-pre-wrap text-slate-300">
                {inspectedExp.diagnosis ?? 'No diagnosis recorded yet.'}
              </p>
            </section>
          </div>
        ) : (
          <p className="text-sm text-slate-400">No experiment is linked to this run.</p>
        )}
      </div>
    </dialog>
  );
}
